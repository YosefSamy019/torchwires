import json
import os
from typing import List, Any

from .base_callback import BaseCallback
from ..common.logger.logger import print_log
from ..constants.constants import DEFAULT_CHECKPOINT_NAME


class CallbacksRepo:
    _CALLBACKS_FILE = "callbacks.json"

    def __init__(self):
        self._callbacks_list: List[BaseCallback] = []
        self._callback_keys: List[str] = []

    def _unique_key(self, callback: BaseCallback) -> str:
        base_key = callback.state_key
        existing = set(self._callback_keys)
        if base_key not in existing:
            return base_key
        idx = 2
        while f"{base_key}#{idx}" in existing:
            idx += 1
        return f"{base_key}#{idx}"

    def register_callback(
            self,
            callback: BaseCallback
    ) -> str:
        key = self._unique_key(callback)
        self._callbacks_list.append(callback)
        self._callback_keys.append(key)
        return key

    def register_callbacks(
            self,
            callbacks: List[BaseCallback]
    ):
        for callback in callbacks:
            self.register_callback(callback)

    @staticmethod
    def _callbacks_path(repo_name: str, experiment: str, checkpoint: str) -> str:
        return os.path.join(repo_name, experiment, checkpoint, CallbacksRepo._CALLBACKS_FILE)

    def save(
            self,
            repo_name: str,
            experiment: str,
            checkpoint: str = DEFAULT_CHECKPOINT_NAME,
    ):
        states = {
            key: state
            for key, callback in zip(self._callback_keys, self._callbacks_list)
            if (state := callback.state_dict())
        }
        if not states:
            return

        path = self._callbacks_path(repo_name, experiment, checkpoint)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(states, f, indent=4)

        print_log(
            title="Callbacks saved",
            content=f"path={path}",
        )

    def load(
            self,
            repo_name: str,
            experiment: str,
            checkpoint: str = DEFAULT_CHECKPOINT_NAME,
    ):
        if not self._callbacks_list:
            return

        path = self._callbacks_path(repo_name, experiment, checkpoint)
        if os.path.isfile(path):
            with open(path, "r") as f:
                data = json.load(f)

            for key, callback in zip(self._callback_keys, self._callbacks_list):
                if key in data:
                    callback.load_state_dict(data[key])

            print_log(
                title="Callbacks loaded",
                content=f"path={path}",
            )
        else:
            print_log(
                title="Callbacks cache not found",
                content=f"path={path}",
            )

    def load_callback(
            self,
            key: str,
            callback: BaseCallback,
            repo_name: str,
            experiment: str,
            checkpoint: str = DEFAULT_CHECKPOINT_NAME,
    ):
        path = self._callbacks_path(repo_name, experiment, checkpoint)
        if not os.path.isfile(path):
            return

        with open(path, "r") as f:
            data = json.load(f)

        if key in data:
            callback.load_state_dict(data[key])
            print_log(
                title=f"Callback {key} loaded",
                content=f"path={path}",
            )

    def notify_train_start(self) -> None:
        for callback in self._callbacks_list:
            callback.on_train_start()

    def notify_train_end(self) -> None:
        for callback in self._callbacks_list:
            callback.on_train_end()

    def notify_epoch_start(
            self
    ) -> None:
        for callback in self._callbacks_list:
            callback.on_epoch_start()

    def notify_epoch_end(
            self,
    ) -> None:
        for callback in sorted(self._callbacks_list, key=lambda cb: cb._epoch_end_priority):
            callback.on_epoch_end()

    def notify_train_batch(
            self,
            train_record: dict[str, Any],
    ):
        for callback in self._callbacks_list:
            callback.on_train_batch(train_record=train_record)

    def notify_val_batch(
            self,
            val_record: dict[str, Any],
    ):
        for callback in self._callbacks_list:
            callback.on_val_batch(val_record=val_record)

    def should_stop_training(self) -> bool:
        for callback in self._callbacks_list:
            if callback.should_stop_training():
                return True

        return False
