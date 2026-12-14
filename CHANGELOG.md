# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- Nothing

### Fixed

- Nothing

## [1.1.2] - 2026-12-14

### Added

- Callback state persistence via JSON (`<checkpoint>/callbacks.json`) with `state_key`, `state_dict`, and `load_state_dict` on `BaseCallback`, `MetricMonitorCallback`, `CheckpointCallback`, `EarlyStoppingCallback`, `ReduceLROnPlateauCallback`, and `AutoSaveCallback`, integrated with `CallbacksRepo` and `Repo.save()` / `Repo.load()` / `Repo.register_callback()`.
- Opt-in `observe: bool = False` parameter on `Runner.evaluate(...)` to allow recording evaluation batches to `Observer` / `history.json` only when explicitly requested.

### Fixed

- Prevented `Runner.inference()` and `Runner.evaluate()` from polluting `Observer` history and overwriting `history.json` by separating `Observer.build_record()` from `Observer.observe()` and adding `observe: bool` to `Runner._run_batch()`.
- Preserved `EarlyStoppingCallback` and `ReduceLROnPlateauCallback` plateau counters across resume (`on_train_start` no longer resets `_counter` to `0`), and restored callback states automatically when resuming with `Repo(..., load=True)` or `Repo.load(...)`.
- Ordered `CallbacksRepo.notify_epoch_end()` so metric/LR callbacks update state before `CheckpointCallback` and `AutoSaveCallback` write checkpoints and `callbacks.json`.

## [1.1.1] - 2026-12-14

### Added

- Support `load: bool = True` in `Repo.__init__` to allow starting fresh runs without auto-loading existing checkpoints.
- Split `Repo.push_to_huggingface()` from `Repo.save()`, and added `push_to_huggingface: bool = False` to `Runner.enable_autosave` and `Runner.enable_checkpointing`.
- Gradient accumulation (`grad_accum_steps: int = 1`) in `Runner.train`.
- Cleaner `Tqdm` progress display (formatted floats, `batch:current/total` counts, and omitting `None` fields in console output).
- Automatic tensor device movement (`PassState.to(device)`) for batch inputs and nested structures in `Runner._run_batch`.
- Notebook test suite under `tests/` covering quickstart/inference, callbacks & epoch resume, conditional wires & dependency injection, `Visualizer`, and optimizer LR schedulers (`05_lr_schedulers`).
- Full-dataset evaluation via `Runner.evaluate(loader, device, split="test")` returning mean-aggregated tracked metrics, with notebook test coverage in `tests/06_evaluate/evaluate.ipynb`.
- Per-model device placement (`device` parameter in `Repo.register` / `ModelsRepo.register` and `ModelUnit.device` / `set_device`) for multi-GPU / multi-device model workflows, with notebook test coverage in `tests/07_multi_device_models/multi_device_models.ipynb`.
- GPU MNIST classification example notebook in `examples/mnist_classifier.ipynb`.
- Updated `README.md` with `v1.1.0`+ API examples, Hugging Face Hub integration guide, and clearer walkthroughs.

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

