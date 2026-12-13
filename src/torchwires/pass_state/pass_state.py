from typing import Any

import torch

from ..constants.constants import SPLIT


def _move_to_device(value: Any, device: str | torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device) for v in value)
    return value


class PassState:
    def __init__(
            self,
            epoch: int,
            batch: int,
            split: SPLIT,
            device: str | torch.device,
    ):
        self.epoch = epoch
        self.batch = batch
        self.split = split
        self.device = device

    def update(self, state: dict[str, Any]):
        for k, v in state.items():
            setattr(self, k, v)

    def to(self, device: str | torch.device):
        self.device = device
        for k, v in self.__dict__.items():
            if k not in ("epoch", "batch", "split", "device"):
                setattr(self, k, _move_to_device(v, device))

    def get_base_record(self) -> dict[str, Any]:
        return {
            'epoch': self.epoch,
            'batch': self.batch,
            'split': self.split,
            'device': str(self.device),
        }

    def __getitem__(self, item):
        return getattr(self, item, None)
