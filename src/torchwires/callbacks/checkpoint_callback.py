from typing import Literal, Callable

from .base_callback import MetricMonitorCallback
from ..common.logger.logger import print_log


class CheckpointCallback(MetricMonitorCallback):
    _epoch_end_priority = 1

    def __init__(
            self,
            save_function: Callable[[str], None],
            split: Literal["train", "val"],
            monitor: str,
            mode: Literal["min", "max"],
            aggregate_mode: Literal["mean", "sum", "last"],
    ):
        super().__init__(
            split=split,
            monitor=monitor,
            mode=mode,
            aggregate_mode=aggregate_mode,
        )
        self._save_function = save_function
        self._checkpoint_name = f"checkpoint {self._split}-{self._monitor}-{self._mode}"

    @property
    def state_key(self) -> str:
        return f"checkpoint:{self._split}:{self._monitor}:{self._mode}:{self._aggregate_mode}"

    def on_epoch_end(self):
        try:
            cur_agg_val = self._aggregate_epoch_values()

            if self._is_improvement(cur_agg_val):
                print_log(
                    title="Checkpoint",
                    content=(
                        f"{self._split}-{self._monitor} improved from {self._best_value} to {cur_agg_val}"
                        " | "
                        f"checkpoint name: {self._checkpoint_name}"
                    ),
                )
                self._best_value = cur_agg_val
                self._save_function(self._checkpoint_name)
        finally:
            self._stores_values.clear()
