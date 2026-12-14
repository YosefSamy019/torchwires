import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from torchwires import PassState, Repo, Runner
from torchwires.callbacks.base_callback import BaseCallback


class _ToyDataset(Dataset):
    def __init__(self, n: int = 16):
        torch.manual_seed(0)
        self.x = torch.randn(n, 4)
        self.y = (self.x.sum(dim=1) > 0).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx: int):
        return {"x": self.x[idx], "y": self.y[idx]}


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


class _AppState(PassState):
    x = None
    y = None
    y_hat = None
    ce_loss = None
    accuracy = None


def _setup_experiment(tmpdir: Path, experiment: str = "exp1", load: bool = False, metric_override=None):
    repo = Repo(repo_name=str(tmpdir), experiment=experiment, load=load)
    model = _TinyNet()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    repo.register("model", model)
    repo.register("opt", opt)

    def fwd(state: _AppState):
        return {"y_hat": model(state.x)}

    def ce_loss(state: _AppState):
        loss = F.cross_entropy(state.y_hat, state.y)
        return {"ce_loss": loss}

    def accuracy(state: _AppState):
        if metric_override is not None:
            return {"accuracy": metric_override(state)}
        return {"accuracy": (state.y_hat.argmax(dim=1) == state.y).float().mean()}

    repo.wire("fwd", fwd)
    repo.wire("ce_loss", ce_loss, tracked_features=["ce_loss"])
    repo.wire("accuracy", accuracy, tracked_features=["accuracy"])

    runner = Runner(repo)
    return repo, runner, model, opt


class TestTorchywiresFixes(unittest.TestCase):
    def test_inference_and_evaluate_do_not_pollute_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo, runner, _, _ = _setup_experiment(tmp_path)
            loader = DataLoader(_ToyDataset(16), batch_size=8)

            runner.train(
                epochs=2,
                backprob_losses=["ce_loss"],
                device="cpu",
                train_loader=loader,
                val_loader=loader,
            )

            history_path = tmp_path / "exp1" / "history.json"
            rows_after_train = len(repo.observer.history_dict)
            saved_after_train = json.loads(history_path.read_text())
            self.assertEqual(len(saved_after_train), rows_after_train)

            sample = next(iter(loader))
            out = runner.inference(device="cpu", inputs=sample)
            self.assertEqual(out["y_hat"].shape, (8, 2))
            self.assertEqual(len(repo.observer.history_dict), rows_after_train)
            self.assertEqual(json.loads(history_path.read_text()), saved_after_train)

            metrics = runner.evaluate(loader, device="cpu", split="test")
            self.assertEqual(set(metrics.keys()), {"ce_loss", "accuracy"})
            self.assertEqual(len(repo.observer.history_dict), rows_after_train)
            self.assertEqual(json.loads(history_path.read_text()), saved_after_train)

            metrics_obs = runner.evaluate(loader, device="cpu", split="test", observe=True)
            self.assertAlmostEqual(metrics_obs["ce_loss"], metrics["ce_loss"], places=6)
            self.assertAlmostEqual(metrics_obs["accuracy"], metrics["accuracy"], places=6)
            self.assertEqual(len(repo.observer.history_dict), rows_after_train + 2)
            saved_after_obs = json.loads(history_path.read_text())
            self.assertEqual(len(saved_after_obs), rows_after_train + 2)
            self.assertTrue(all(r["split"] == "test" for r in saved_after_obs[-2:]))

    def test_callbacks_persist_and_restore_from_json_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            epoch_metrics = iter([1.0, 2.0, 2.0])
            current_val = {"v": 1.0}

            def metric_fn(state: _AppState):
                if state.split == "val" and state.batch == 0:
                    current_val["v"] = next(epoch_metrics)
                return torch.tensor(current_val["v"], dtype=torch.float32)

            repo1, runner1, _, _ = _setup_experiment(
                tmp_path, experiment="cb_exp", load=False, metric_override=metric_fn
            )
            runner1.enable_autosave(interval=1)
            runner1.enable_checkpointing(split="val", monitor="accuracy", mode="min", aggregate_mode="mean")
            runner1.enable_reduce_lr_on_plateau(
                optimizer_name="opt",
                split="val",
                monitor="accuracy",
                mode="min",
                aggregate_mode="mean",
                patience=2,
                factor=0.5,
                min_lr=1e-4,
            )
            runner1.enable_early_stopping(
                split="val",
                monitor="accuracy",
                mode="min",
                aggregate_mode="mean",
                patience=2,
            )

            loader = DataLoader(_ToyDataset(16), batch_size=8)
            runner1.train(epochs=2, backprob_losses=["ce_loss"], device="cpu", train_loader=loader, val_loader=loader)
            repo1.save()

            callbacks_json_path = tmp_path / "cb_exp" / "last" / "callbacks.json"
            self.assertTrue(callbacks_json_path.is_file())
            saved_cb = json.loads(callbacks_json_path.read_text())
            self.assertAlmostEqual(saved_cb["checkpoint:val:accuracy:min:mean"]["best_value"], 1.0)
            self.assertEqual(saved_cb["early_stopping:val:accuracy:min:mean"], {"best_value": 1.0, "counter": 1})
            self.assertEqual(
                saved_cb["reduce_lr_on_plateau:opt:val:accuracy:min:mean"],
                {"best_value": 1.0, "counter": 1},
            )
            self.assertEqual(saved_cb["autosave:1"], {"last_epoch_no": 1})

            autosave_cb = json.loads((tmp_path / "cb_exp" / "auto_save epoch 1" / "callbacks.json").read_text())
            self.assertEqual(autosave_cb["early_stopping:val:accuracy:min:mean"]["counter"], 1)

            repo2, runner2, _, opt2 = _setup_experiment(
                tmp_path, experiment="cb_exp", load=True, metric_override=metric_fn
            )
            runner2.enable_autosave(interval=1)
            runner2.enable_checkpointing(split="val", monitor="accuracy", mode="min", aggregate_mode="mean")
            runner2.enable_reduce_lr_on_plateau(
                optimizer_name="opt",
                split="val",
                monitor="accuracy",
                mode="min",
                aggregate_mode="mean",
                patience=2,
                factor=0.5,
                min_lr=1e-4,
            )
            runner2.enable_early_stopping(
                split="val",
                monitor="accuracy",
                mode="min",
                aggregate_mode="mean",
                patience=2,
            )

            runner2.train(epochs=5, backprob_losses=["ce_loss"], device="cpu", train_loader=loader, val_loader=loader)

            df = repo2.observer.get_pandas()
            self.assertEqual(sorted(df["epoch"].unique().tolist()), [0, 1, 2])
            self.assertAlmostEqual(opt2.param_groups[0]["lr"], 0.05)

            best_cb = json.loads(
                (tmp_path / "cb_exp" / "checkpoint val-accuracy-min" / "callbacks.json").read_text()
            )
            self.assertAlmostEqual(best_cb["checkpoint:val:accuracy:min:mean"]["best_value"], 1.0)

    def test_explicit_checkpoint_load_restores_callbacks_and_inf_json_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo1, runner1, _, _ = _setup_experiment(tmp_path, experiment="explicit_exp", load=False)
            runner1.enable_checkpointing(split="val", monitor="ce_loss", mode="min", aggregate_mode="mean")
            repo1.save(checkpoint="initial")

            raw_text = (tmp_path / "explicit_exp" / "initial" / "callbacks.json").read_text()
            parsed = json.loads(raw_text)
            self.assertEqual(parsed["checkpoint:val:ce_loss:min:mean"]["best_value"], "inf")

            repo2, runner2, _, _ = _setup_experiment(tmp_path, experiment="explicit_exp", load=False)
            runner2.enable_checkpointing(split="val", monitor="ce_loss", mode="min", aggregate_mode="mean")
            repo2.load(checkpoint="initial")

            cb = repo2.callbacks_repo._callbacks_list[0]
            self.assertEqual(cb._best_value, float("inf"))

    def test_duplicate_custom_callbacks_get_unique_keys(self):
        class _CounterCallback(BaseCallback):
            def __init__(self, value: int):
                self.value = value

            def state_dict(self):
                return {"value": self.value}

            def load_state_dict(self, state):
                self.value = state["value"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = Repo(repo_name=str(tmp_path), experiment="dup_cb", load=False)
            c1 = _CounterCallback(10)
            c2 = _CounterCallback(20)
            k1 = repo.register_callback(c1)
            k2 = repo.register_callback(c2)
            self.assertNotEqual(k1, k2)
            repo.save(checkpoint="snap")

            repo2 = Repo(repo_name=str(tmp_path), experiment="dup_cb", load=False)
            r1 = _CounterCallback(0)
            r2 = _CounterCallback(0)
            repo2.register_callback(r1)
            repo2.register_callback(r2)
            repo2.load(checkpoint="snap")
            self.assertEqual(r1.value, 10)
            self.assertEqual(r2.value, 20)


if __name__ == "__main__":
    unittest.main()
