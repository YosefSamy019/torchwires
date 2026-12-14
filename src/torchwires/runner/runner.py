from typing import Any, Callable, Literal

import torch

from ..callbacks.autosave_callback import AutoSaveCallback
from ..callbacks.checkpoint_callback import CheckpointCallback
from ..callbacks.early_stopping_callback import EarlyStoppingCallback
from ..callbacks.reduce_lr_on_plateau_callback import ReduceLROnPlateauCallback
from ..common.logger.logger import print_log
from ..optimizers.optimizer_unit import OptimizerUnit
from ..pass_state.pass_state import PassState
from ..repo.repo import Repo
from ..tqdm.tqdm import Tqdm


class Runner:
    def __init__(
            self,
            repo: Repo
    ):
        self._repo = repo
        self._models_repo = repo.models_repo
        self._optimizers_repo = repo.optimizers_repo
        self._observer = repo.observer

        self._callbacks_repo = repo.callbacks_repo

        print_log(
            title="Runner has been initialized",
            content=f"last complete epoch={self._get_last_complete_epoch()}",
        )

    def _make_save_fn(self, push_to_huggingface: bool) -> Callable[[str], None]:
        def _save(checkpoint: str):
            self._repo.save(checkpoint=checkpoint)
            if push_to_huggingface:
                self._repo.push_to_huggingface()

        return _save

    def enable_autosave(
            self,
            interval: int,
            push_to_huggingface: bool = False,
    ):
        self._repo.register_callback(
            AutoSaveCallback(
                interval=interval,
                save_function=self._make_save_fn(push_to_huggingface),
            )
        )

    def enable_checkpointing(
            self,
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
            push_to_huggingface: bool = False,
    ):
        self._repo.register_callback(
            CheckpointCallback(
                save_function=self._make_save_fn(push_to_huggingface),
                split=split,
                monitor=monitor,
                mode=mode,
                aggregate_mode=aggregate_mode,
            )
        )

    def enable_early_stopping(
            self,
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
            patience: int,
    ):
        self._repo.register_callback(
            EarlyStoppingCallback(
                split=split,
                monitor=monitor,
                mode=mode,
                aggregate_mode=aggregate_mode,
                patience=patience
            )
        )

    def enable_reduce_lr_on_plateau(
            self,
            optimizer_name: str,
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
            patience: int,
            factor: float = 0.1,
            min_lr: float = 1e-5,
    ):
        optimizer: OptimizerUnit = self._optimizers_repo.get(optimizer_name)

        self._repo.register_callback(
            ReduceLROnPlateauCallback(
                optimizer=optimizer,
                split=split,
                monitor=monitor,
                mode=mode,
                aggregate_mode=aggregate_mode,
                patience=patience,
                factor=factor,
                min_lr=min_lr,
            )
        )

    def _get_last_complete_epoch(self) -> int | None:
        last_complete_epoch = max([-1] + [x.get('epoch', -1) for x in self._observer.history_dict])

        if last_complete_epoch == -1:
            return None
        else:
            return last_complete_epoch

    def _run_batch(
            self,
            state: PassState,
            backprob_losses: list[str] | None = None,
            grad_accum_steps: int = 1,
            should_zero_grad: bool = True,
            should_step: bool = True,
            observe: bool = True,
    ) -> dict[str, Any]:
        # FLAGS
        flag_train = state.split in ['train']
        flag_inference = state.split in ['val', 'test']

        # check flags
        if not (flag_train or flag_inference):
            raise ValueError(f"Unknown split {state.split}")
        if len(backprob_losses or []) > 0 and flag_inference:
            raise ValueError(f"'backprob_losses' must be None in '{state.split}' Mode")

        # set proper device
        self._models_repo.to(state.device)
        state.to(state.device)

        # configure models
        if flag_train:
            self._models_repo.train()

        if flag_inference:
            self._models_repo.eval()

        # reset optimizers
        if flag_train and should_zero_grad:
            self._optimizers_repo.zero_grad()

        if flag_train:
            self._flow_graph_back_prob_opt_step(
                state=state,
                backprob_losses=backprob_losses,
                flag_train=flag_train,
                grad_accum_steps=grad_accum_steps,
                should_step=should_step,
            )

        if flag_inference:
            with torch.no_grad():
                self._flow_graph_back_prob_opt_step(
                    state=state,
                    backprob_losses=backprob_losses,
                    flag_train=flag_train,
                    grad_accum_steps=grad_accum_steps,
                    should_step=should_step,
                )

        # observer
        if observe:
            new_record = self._observer.observe(state=state)

            # observer save
            self._observer.save(
                repo_name=self._repo.repo_name,
                experiment=self._repo.experiment,
                silent=True
            )
        else:
            new_record = self._observer.build_record(state=state)

        return new_record

    def _flow_graph_back_prob_opt_step(
            self,
            state: PassState,
            backprob_losses: list[str] | None,
            flag_train: bool,
            grad_accum_steps: int = 1,
            should_step: bool = True,
    ):
        # execute wires
        for node in self._repo.nodes_repo.nodes:
            intermediate_state = node.forward(state=state)

            state.update(intermediate_state)

        # back prob
        if flag_train:
            for backprob_loss in backprob_losses or []:
                loss_tensor = state[backprob_loss]
                if loss_tensor is None:
                    raise KeyError(f"Backprop loss '{backprob_loss}' was not produced in PassState")
                if grad_accum_steps > 1:
                    (loss_tensor / grad_accum_steps).backward()
                else:
                    loss_tensor.backward()

        # optimizer step
        if flag_train and should_step:
            optimizers_state = self._optimizers_repo.step()
            state.update(optimizers_state)

    def train(
            self,
            epochs: int,
            backprob_losses: list[str],
            device: str | torch.device,
            train_loader: torch.utils.data.DataLoader,
            val_loader: torch.utils.data.DataLoader | None = None,
            grad_accum_steps: int = 1,
    ):
        if grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")

        tqdm = Tqdm()

        total_train_batches = len(train_loader) if hasattr(train_loader, "__len__") else None
        total_val_batches = (
            len(val_loader) if val_loader is not None and hasattr(val_loader, "__len__") else None
        )

        last_complete_epoch = self._get_last_complete_epoch()
        resume_epoch = 0 if last_complete_epoch is None else last_complete_epoch + 1

        if resume_epoch >= epochs:
            print_log(
                title="Nothing to train",
                content=f"last complete epoch={last_complete_epoch}",
            )
            return
        else:
            print_log(
                title="Start training",
                content=f"from epoch={resume_epoch} to epoch={epochs}",
            )

        self._callbacks_repo.notify_train_start()

        for epoch in range(resume_epoch, epochs):

            if self._callbacks_repo.should_stop_training():
                break

            tqdm.new_line()

            self._callbacks_repo.notify_epoch_start()

            for batch_idx, train_values in enumerate(train_loader):

                # TRAIN
                train_app_state = PassState(
                    epoch=epoch,
                    batch=batch_idx,
                    device=device,
                    split='train',
                )

                # inject train values
                if isinstance(train_values, dict):
                    train_app_state.update(train_values)
                else:
                    raise TypeError('train_loader must return a dict')

                is_last_batch = (
                    total_train_batches is not None and (batch_idx + 1) == total_train_batches
                )
                should_zero_grad = (batch_idx % grad_accum_steps) == 0
                should_step = ((batch_idx + 1) % grad_accum_steps) == 0 or is_last_batch

                new_record = self._run_batch(
                    train_app_state,
                    backprob_losses=backprob_losses,
                    grad_accum_steps=grad_accum_steps,
                    should_zero_grad=should_zero_grad,
                    should_step=should_step,
                )

                tqdm.update(new_record, total_batches=total_train_batches)

                self._callbacks_repo.notify_train_batch(
                    train_record=train_app_state.__dict__,
                )

            tqdm.new_line()

            if val_loader is not None:
                for batch_idx, val_values in enumerate(val_loader):

                    # VAL
                    val_app_state = PassState(
                        epoch=epoch,
                        batch=batch_idx,
                        device=device,
                        split='val',
                    )

                    # inject val values
                    if isinstance(val_values, dict):
                        val_app_state.update(val_values)
                    else:
                        raise TypeError('val_loader must return a dict')

                    new_record = self._run_batch(
                        val_app_state,
                        backprob_losses=None
                    )

                    tqdm.update(new_record, total_batches=total_val_batches)

                    self._callbacks_repo.notify_val_batch(
                        val_record=val_app_state.__dict__,
                    )

            # Epoch is done
            tqdm.new_line()
            self._callbacks_repo.notify_epoch_end()

        self._callbacks_repo.notify_train_end()

    def evaluate(
            self,
            loader: torch.utils.data.DataLoader,
            device: str | torch.device,
            split: Literal["val", "test"] = "test",
            observe: bool = False,
    ) -> dict[str, float]:
        """Run a full evaluation pass over a DataLoader and return mean tracked metrics."""
        if split not in ("val", "test"):
            raise ValueError(f"split must be 'val' or 'test', got '{split}'")

        tqdm = Tqdm()
        total_batches = len(loader) if hasattr(loader, "__len__") else None
        last_complete_epoch = self._get_last_complete_epoch()
        eval_epoch = 0 if last_complete_epoch is None else last_complete_epoch

        metric_sums: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        base_keys = {"epoch", "batch", "split", "device"}

        for batch_idx, batch_values in enumerate(loader):
            if not isinstance(batch_values, dict):
                raise TypeError("loader must return a dict")

            eval_state = PassState(
                epoch=eval_epoch,
                batch=batch_idx,
                device=device,
                split=split,
            )
            eval_state.update(batch_values)

            new_record = self._run_batch(
                eval_state,
                backprob_losses=None,
                observe=observe,
            )
            tqdm.update(new_record, total_batches=total_batches)

            for key, value in new_record.items():
                if key in base_keys or value is None:
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
                    metric_counts[key] = metric_counts.get(key, 0) + 1

        tqdm.new_line()

        return {
            key: metric_sums[key] / metric_counts[key]
            for key in metric_sums
        }

    def inference(
            self,
            device: str | torch.device,
            inputs: dict[str, Any],
    ) -> dict[str, Any]:
        test_app_state = PassState(
            epoch=0,
            batch=0,
            device=device,
            split='test',
        )

        # inject test values
        if isinstance(inputs, dict):
            test_app_state.update(inputs)
        else:
            raise TypeError('inputs must be a dict')

        _ = self._run_batch(
            test_app_state,
            backprob_losses=None,
            observe=False,
        )

        return test_app_state.__dict__
