# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- Nothing

### Fixed

- Nothing

## [1.1.1] - 2026-12-13

### Added

- Support `load: bool = True` in `Repo.__init__` to allow starting fresh runs without auto-loading existing checkpoints.
- Automatic tensor device movement (`PassState.to(device)`) for batch inputs and nested structures in `Runner._run_batch`.
- Notebook test suite under `tests/` covering quickstart/inference, callbacks & epoch resume, conditional wires & dependency injection, and `Visualizer`.
- GPU MNIST classification example notebook in `examples/mnist_classifier.ipynb`.
- Updated `README.md` with `v1.1.0`+ API examples and clearer walkthroughs.

### Fixed

- Removed unused `jinja2` import from `Runner` and cleaned up trailing space in `huggingface_hub` dependency in `pyproject.toml`.
- Fixed falsy-zero bug in `Runner.train` where resuming after epoch `0` re-ran epoch `0`.
- Fixed callback lifecycle hooks (`notify_train_start` vs premature `notify_epoch_start`) and added explicit validation for `backprob_losses`, split checks, and `AutoSaveCallback` / `EarlyStoppingCallback` parameters.
- Deduplicated metric-monitoring callbacks via `MetricMonitorCallback`, fixing crashes when aggregating `torch.Tensor` values with `requires_grad=True` or on CUDA, and fixing `EarlyStoppingCallback` plateau counting.
- Added `map_location="cpu"` to `OptimizerUnit.load_optimizer` and updated `OptimizerUnit.set_lr` to update all `param_groups`.
- Guarded `NodeUnit._dynamic_call` against non-class type hints and `None`-returning wires.
- Fixed `Visualizer` crashes on empty DataFrames and single-feature (`1x1` / 1-row) subplots using `squeeze=False`.

## [1.1.0] - 2026-09-19

### Changes

- Add Hugging Face integration
- Experiment accessibility
- Automatic experiment detection in visualizer
- Optimizer LR tracking during training
- Add new callback: ReduceLROnPlateauCallback

## [1.0.0] - 2026-09-17

### Changes

- Refactor the entire library to be cleaner

## [0.0.4] - 2026-08-18

### Added

- Add README file
- Add classification-mnist example

### Fixed

- Fix some device management issues.

## [0.0.3] - 2026-08-18

### Added

- No improvements released yet

### Fixed

- Fix some device management issues.

## [0.0.2] - 2026-08-18

### Added

- No improvements released yet

### Fixed

- Fix some CI/CD problems.

## [0.0.1] - 2026-08-18

### Added

- Improved documentation and installation examples.
- Initial public release of `torchwires`.
- Training orchestration through the `Trainer` class.
- Repository management through the `Repo` class.
- Callback support for autosaving, checkpoints, and early stopping.
- Training history tracking and visualization utilities.
- Support for PyTorch models, optimizers, data loaders, training steps, and metrics.

### Fixed

- No fixes released yet.

