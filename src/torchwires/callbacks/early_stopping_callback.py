from typing import Any, Literal

from .base_callback import MetricMonitorCallback
from ..common.logger.logger import print_log


class EarlyStoppingCallback(MetricMonitorCallback):
    def __init__(
            self,
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
            patience: int,
    ):
        if patience < 1:
            raise ValueError("patience must be >= 1")

        super().__init__(
            split=split,
            monitor=monitor,
            mode=mode,
            aggregate_mode=aggregate_mode,
        )
        self._patience = patience
        self._counter = 0

    @property
    def state_key(self) -> str:
        return f"early_stopping:{self._split}:{self._monitor}:{self._mode}:{self._aggregate_mode}"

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

            if self.should_stop_training():
                print_log(
                    title="Early Stopping",
                    content="the training has been stopped",
                )
            else:
                print_log(
                    title="Early Stopping",
                    content=f"counter={self._counter:d}/{self._patience}, best={self._best_value}",
                )
        finally:
            self._stores_values.clear()

    def should_stop_training(self) -> bool:
        return self._counter >= self._patience
