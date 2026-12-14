from typing import Any, Literal

from .base_callback import MetricMonitorCallback
from ..common.logger.logger import print_log
from ..optimizers.optimizer_unit import OptimizerUnit


class ReduceLROnPlateauCallback(MetricMonitorCallback):
    def __init__(
            self,
            split: Literal["train", "val"],
            monitor: str,
            optimizer: OptimizerUnit,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
            patience: int,
            factor: float = 0.1,
            min_lr: float = 1e-5,
    ):
        if factor <= 0 or factor >= 1:
            raise ValueError("factor must be between 0 and 1")
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if min_lr < 0:
            raise ValueError("min_lr must be >= 0")

        super().__init__(
            split=split,
            monitor=monitor,
            mode=mode,
            aggregate_mode=aggregate_mode,
        )
        self._optimizer = optimizer
        self._patience = patience
        self._factor = factor
        self._min_lr = min_lr
        self._counter = 0

    @property
    def state_key(self) -> str:
        return (
            f"reduce_lr_on_plateau:{self._optimizer.name}:"
            f"{self._split}:{self._monitor}:{self._mode}:{self._aggregate_mode}"
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            **super().state_dict(),
            "counter": self._counter,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        if "counter" in state:
            self._counter = int(state["counter"])

    def on_epoch_end(self):
        try:
            cur_agg_val = self._aggregate_epoch_values()

            if self._is_improvement(cur_agg_val):
                self._best_value = cur_agg_val
                self._counter = 0
            else:
                self._counter += 1

            if self._counter >= self._patience:
                self._reduce_lr()
                self._counter = 0

            print_log(
                title=f"Reduce LR On Plateau for {self._optimizer.name}",
                content=", ".join(
                    [
                        f"{self._split}-{self._monitor}={cur_agg_val} ",
                        f"best={self._best_value} ",
                        f"counter={self._counter:d}/{self._patience} ",
                        f"lr={self._optimizer.lr}",
                    ]
                ),
            )
        finally:
            self._stores_values.clear()

    def _reduce_lr(self):
        new_lr = max(
            self._optimizer.lr * self._factor,
            self._min_lr,
        )

        if new_lr == self._optimizer.lr:
            print_log(
                title=f"Reduce LR On Plateau for {self._optimizer.name}",
                content=f"learning rate already reached min_lr={self._min_lr}",
            )
            return

        print_log(
            title=f"Reduce LR On Plateau for {self._optimizer.name}",
            content=f"reducing learning rate from {self._optimizer.lr} to {new_lr}",
        )

        self._optimizer.set_lr(new_lr)
