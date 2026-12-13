import os.path

import torch

from ..common.logger.logger import print_log


class ModelUnit:
    _WEIGHTS_EXTENSION = ".weights.pth"

    def __init__(
            self,
            name: str,
            model: torch.nn.Module,
            device: torch.device | str | None = None,
    ):
        self._name = name
        self._model = model
        self._device = device
        if self._device is not None:
            self._model.to(self._device)

    @property
    def device(self) -> torch.device | str | None:
        return self._device

    def set_device(self, device: torch.device | str | None):
        self._device = device
        if self._device is not None:
            self._model.to(self._device)

    def load_model(
            self,
            repo_name: str,
            experiment: str,
            checkpoint: str,
    ):

        path = str(
            os.path.join(
                repo_name, experiment, checkpoint, self._name + ModelUnit._WEIGHTS_EXTENSION
            )
        )

        if os.path.isfile(path):
            self._model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
            if self._device is not None:
                self._model.to(self._device)
            print_log(
                title=f"Model {self._name} weights loaded",
                content=f"path={path}",
            )
        else:
            print_log(
                title=f"Model {self._name} weights not found",
                content=f"path={path}",
            )

    def save_model(
            self,
            repo_name: str,
            experiment: str,
            checkpoint: str,
    ):
        path = str(
            os.path.join(
                repo_name, experiment, checkpoint, self._name + ModelUnit._WEIGHTS_EXTENSION
            )
        )

        os.makedirs(os.path.dirname(path), exist_ok=True)

        torch.save(self._model.state_dict(), path)
        print_log(
            title=f"Model {self._name} weights saved",
            content=f"path={path}",
        )

    def to(self, device: torch.device | str):
        target_device = self._device if self._device is not None else device
        self._model.to(target_device)

    def train(self):
        self._model.train()

    def eval(self):
        self._model.eval()

    def get_nn_model(self) -> torch.nn.Module:
        return self._model
