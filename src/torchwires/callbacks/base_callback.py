from abc import ABC
import math
from typing import Any, Literal

import numpy as np
import torch


class BaseCallback(ABC):
    _epoch_end_priority: int = 0

    @property
    def state_key(self) -> str:
        return self.__class__.__name__

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass

    def on_train_start(self):
        pass

    def on_train_end(self):
        pass

    def on_epoch_start(
            self
    ):
        pass

    def on_train_batch(
            self,
            train_record: dict[str, Any],
    ):
        pass

    def on_val_batch(
            self,
            val_record: dict[str, Any],
    ):
        pass

    def on_epoch_end(
            self,
    ):
        pass

    def should_stop_training(self):
        return False


class MetricMonitorCallback(BaseCallback):
    """Base class for callbacks that aggregate a monitored metric over an epoch."""

    def __init__(
            self,
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
    ):
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"Invalid split: {split}")
        if mode not in ("min", "max"):
            raise ValueError(f"Invalid mode: {mode}")
        if aggregate_mode not in ("mean", "sum", "last"):
            raise ValueError(f"Invalid aggregate_mode: {aggregate_mode}")

        self._split = split
        self._monitor = monitor
        self._mode = mode
        self._aggregate_mode = aggregate_mode
        self._stores_values: list[float] = []
        self._best_value = float("inf") if mode == "min" else float("-inf")

    def _collect_record(self, record: dict[str, Any]):
        if self._monitor not in record:
            raise KeyError(f"Key '{self._monitor}' not found in batch record")

        value = record[self._monitor]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        self._stores_values.append(float(value))

    def on_train_batch(self, train_record: dict[str, Any]):
        if self._split == "train":
            self._collect_record(train_record)

    def on_val_batch(self, val_record: dict[str, Any]):
        if self._split == "val":
            self._collect_record(val_record)

    def _aggregate_epoch_values(self) -> float:
        if not self._stores_values:
            raise RuntimeError(
                f"No values were collected for {self._split}-{self._monitor}"
            )

        if self._aggregate_mode == "mean":
            return float(np.mean(self._stores_values))
        if self._aggregate_mode == "sum":
            return float(np.sum(self._stores_values))
        return float(self._stores_values[-1])

    def _is_improvement(self, value: float) -> bool:
        if self._mode == "min":
            return value < self._best_value
        return value > self._best_value

    def state_dict(self) -> dict[str, Any]:
        if math.isinf(self._best_value):
            best_value: float | str = "inf" if self._best_value > 0 else "-inf"
        else:
            best_value = self._best_value
        return {"best_value": best_value}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "best_value" not in state:
            return
        value = state["best_value"]
        if value == "inf":
            self._best_value = float("inf")
        elif value == "-inf":
            self._best_value = float("-inf")
        elif value is None:
            self._best_value = float("inf") if self._mode == "min" else float("-inf")
        else:
            self._best_value = float(value)
