# torchwires

[![PyPI](https://img.shields.io/pypi/v/torchwires.svg)](https://pypi.org/project/torchwires/)
[![Python](https://img.shields.io/pypi/pyversions/torchwires.svg)](https://pypi.org/project/torchwires/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Keep your PyTorch code looking like PyTorch—just without the training-loop clutter.**

`torchwires` is a lightweight experiment and training orchestrator for [PyTorch](https://pytorch.org/). Instead of forcing you to rewrite your models into a heavy framework class, it lets you keep your regular `nn.Module`, `Optimizer`, and `DataLoader` objects right where you can see them, and connects your training steps as small, readable functions called **wires**.

---

## Why `torchwires`?

If you've ever started a PyTorch experiment and watched your `train()` loop slowly turn into a 200-line tangle of `model.train()`, `zero_grad()`, `torch.no_grad()`, metric tracking, checkpointing, and plotting—`torchwires` is built for you.

With `torchwires`, you get:
- **Plain PyTorch**: Standard `nn.Module`, `torch.optim.Optimizer`, and `DataLoader` (just yield `dict` batches).
- **Modular "wires"**: Break forward passes, losses, regularizers, and metrics into small functions that read from and write to a shared `PassState`.
- **Automatic dependency injection**: Annotate a wire's parameters (`AppState`, `ModelsRepo`, `OptimizersRepo`, `Observer`) and `torchwires` passes them in automatically.
- **Built-in experiment tracking**: Selected metrics and optimizer learning rates are saved to `history.json` and ready as a `pandas.DataFrame`.
- **Batteries included callbacks**: Autosave, best-model checkpointing, early stopping, and `ReduceLROnPlateau`.
- **Easy plotting & comparison**: Plot a single run or compare multiple experiments side by side with `matplotlib`.
- **Optional Hugging Face Hub sync**: Download and push experiment folders with `huggingface_repo_id`.

---

## Installation

`torchwires` requires **Python 3.12+**. Install it from PyPI:

```bash
python -m pip install torchwires
```

Or install from source for local development:

```bash
git clone https://github.com/YosefSamy019/torchwires.git
cd torchwires
python -m pip install -e .
```

> **Tip:** If you want a specific CPU or CUDA build of PyTorch, install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/), then install `torchwires`.

---

## The Mental Model (in 30 seconds)

Think of `torchwires` as three simple pieces working together:

1. **`Repo`** — Your experiment folder (`<repo_name>/<experiment>/`). It holds your registered models, optimizers, wires, and training history.
2. **`PassState`** — A shared per-batch clipboard. Each batch from your `DataLoader` (e.g. `{"x": ..., "y": ...}`) is placed onto `PassState`, and each wire reads what it needs and returns a `dict` of new values (like `{"y_hat": ...}` or `{"ce_loss": ...}`).
3. **`Runner`** — The engine that loops over epochs and batches, moves models and tensors to `device`, runs your wires in order, backpropagates your chosen losses, steps optimizers, and triggers callbacks.

```text
DataLoader batch: {"x": x, "y": y}
        │
        ▼
   PassState (epoch, batch, split, device, x, y)
        │
        ├──▶ wire: model_pass(state)  ──▶ adds y_hat
        ├──▶ wire: ce_loss(state)     ──▶ adds ce_loss
        └──▶ wire: accuracy(state)    ──▶ adds accuracy
        │
        ▼
  Backprop (train) + Optimizer step + Observer (history.json) + Callbacks
```

---

## Quick Start

Here is a complete, runnable example you can adapt for your own dataset:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from torchwires import PassState, Repo, Runner


# 1. Return dictionaries from your Dataset
class ToyDataset(Dataset):
    def __init__(self, n=512):
        self.x = torch.randn(n, 4)
        self.y = (self.x.sum(dim=1) > 0).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return {"x": self.x[index], "y": self.y[index]}


# 2. Define a normal PyTorch model
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        return self.net(x)


# 3. Describe the fields your wires will share
class AppState(PassState):
    x = None
    y = None
    y_hat = None
    ce_loss = None
    accuracy = None


# 4. Create a Repo and register your model & optimizer
repo = Repo(repo_name="toy_classifier", experiment="exp1", load=False)
model = Classifier()
repo.register(name="classifier", value=model)
repo.register(name="optimizer", value=torch.optim.Adam(model.parameters(), lr=1e-3))


# 5. Wire up your forward pass, loss, and metrics
def model_pass(state: AppState):
    return {"y_hat": model(state.x)}


def cross_entropy(state: AppState):
    return {"ce_loss": F.cross_entropy(state.y_hat, state.y)}


def accuracy(state: AppState):
    return {"accuracy": state.y_hat.argmax(dim=1).eq(state.y).float().mean()}


repo.wire(name="model-pass", body=model_pass)
repo.wire(name="ce-loss", body=cross_entropy, tracked_features=["ce_loss"])
repo.wire(name="accuracy", body=accuracy, tracked_features=["accuracy"])

# 6. Train with Runner!
runner = Runner(repo=repo)
runner.enable_checkpointing(
    split="val",
    monitor="ce_loss",
    mode="min",
    aggregate_mode="mean",
)

train_loader = DataLoader(ToyDataset(512), batch_size=32, shuffle=True)
val_loader = DataLoader(ToyDataset(128), batch_size=32)

runner.train(
    epochs=10,
    backprob_losses=["ce_loss"],
    device="cpu",  # or "cuda"
    train_loader=train_loader,
    val_loader=val_loader,
)

repo.save()
```

---

## Wires & Dependency Injection

### Conditional Wires & Dependency Injection
Wires can request `PassState` (or your subclass), `ModelsRepo`, `OptimizersRepo`, or `Observer` simply by adding type annotations. You can also attach a `condition` so a wire only runs when you want (for example, an L2 regularizer that only runs during training):

```python
from torchwires.models.models_repo import ModelsRepo

def is_train(state: AppState) -> bool:
    return state.split == "train"

def l2_reg(state: AppState, models: ModelsRepo):
    net = models["classifier"].get_nn_model()
    reg = sum((p ** 2).sum() for p in net.parameters()) * 1e-4
    return {"l2_reg": reg}

repo.wire(name="l2-reg", body=l2_reg, condition=is_train, tracked_features=["l2_reg"])
```

### Per-Model Device / Multi-GPU Placement
You can pin each registered model to its own device (such as separate GPUs) via `device` in `repo.register(...)`. Any model registered without `device` automatically uses the `device` passed to `runner.train(...)`:

```python
from torchwires.models.models_repo import ModelsRepo

repo.register(name="encoder", value=encoder, device="cuda:0")
repo.register(name="decoder", value=decoder, device="cuda:1")

def decode(state: AppState, models: ModelsRepo):
    h = state.h.to(models["decoder"].device)
    return {"y_hat": models["decoder"].get_nn_model()(h)}
```

---

## Training Controls & Checkpointing

### Built-in Callbacks
Turn on callbacks right on your `Runner` before calling `runner.train(...)`:

```python
runner.enable_autosave(interval=2)

runner.enable_checkpointing(
    split="val",
    monitor="ce_loss",
    mode="min",             # "min" for losses, "max" for metrics
    aggregate_mode="mean",  # "mean", "sum", or "last"
)

runner.enable_early_stopping(
    split="val",
    monitor="ce_loss",
    mode="min",
    aggregate_mode="mean",
    patience=3,
)

runner.enable_reduce_lr_on_plateau(
    optimizer_name="optimizer",
    split="val",
    monitor="ce_loss",
    mode="min",
    aggregate_mode="mean",
    patience=2,
    factor=0.5,
    min_lr=1e-5,
)
```

### Resuming & Loading Checkpoints
By default, `Repo(..., load=True)` restores saved history and the `"last"` checkpoint if they exist, and `runner.train(...)` picks up automatically from the next epoch. To load a specific checkpoint later:

```python
repo = Repo(repo_name="toy_classifier", experiment="exp1", load=False)
# Re-register the same models, optimizers, and wires first
repo.load(checkpoint="checkpoint val-ce_loss-min")
```

---

## Evaluation & Inference
Evaluate a full `DataLoader` (e.g., on your held-out test set) with `torch.no_grad()` and get mean-aggregated tracked metrics:

```python
test_metrics = runner.evaluate(test_loader, device="cpu", split="test")
print(test_metrics)
```

Or run single-batch inference directly on a `dict` input:

```python
sample = next(iter(val_loader))
state = runner.inference(device="cpu", inputs={"x": sample["x"], "y": sample["y"]})
print(state["y_hat"])
```

---

## Experiment Tracking & Sharing

### Visualizing Results & Comparing Experiments
Inspect your experiment as a `pandas.DataFrame` or plot it with `matplotlib`:

```python
from torchwires import Visualizer

# Epoch-level summary table
summary_df = Visualizer.display_df(repo)

# Plot all tracked features for one experiment
Visualizer.visualize_repo(repo, n_cols=2)

# Compare specific experiments side by side
Visualizer.visualize_comparison([repo_a, repo_b])

# Or auto-discover and compare every experiment folder inside repo_name
Visualizer.visualize_experiments(repo_name="toy_classifier")
```

### Hugging Face Hub Integration
You can back up and share your experiment folder (`repo_name`) on the [Hugging Face Hub](https://huggingface.co/) by passing `huggingface_repo_id` (requires logging in first with `huggingface_hub`, e.g. `hf auth login` or setting `HF_TOKEN`):

```python
repo = Repo(
    repo_name="toy_classifier",
    experiment="exp1",
    huggingface_repo_id="your-username/toy-classifier",
)
```

* **Download on init**: When `huggingface_repo_id` is set, `Repo(...)` downloads the remote repository into `repo_name` via `snapshot_download`.
* **Save locally vs. push**: `repo.save()` only writes checkpoints and `history.json` locally; call `repo.push_to_huggingface()` whenever you want to upload `repo_name` to the Hub.
* **Auto-push during training**: Pass `push_to_huggingface=True` to `enable_autosave` or `enable_checkpointing`:

```python
runner.enable_autosave(interval=2, push_to_huggingface=True)

runner.enable_checkpointing(
    split="val",
    monitor="ce_loss",
    mode="min",
    aggregate_mode="mean",
    push_to_huggingface=True,
)
```

---

## Example Notebooks

* [`examples/mnist_classifier.ipynb`](examples/mnist_classifier.ipynb) — End-to-end GPU MNIST classification example (10% subset split into train/val/test, callbacks, visualization, and test evaluation).

And check out the runnable feature notebooks in [`tests/`](tests/):
- [`tests/01_quickstart_and_inference/quickstart_and_inference.ipynb`](tests/01_quickstart_and_inference/quickstart_and_inference.ipynb) — Training, validation, inference, and saving/reloading checkpoints.
- [`tests/02_callbacks_and_resume/callbacks_and_resume.ipynb`](tests/02_callbacks_and_resume/callbacks_and_resume.ipynb) — Autosave, checkpointing, early stopping, `ReduceLROnPlateau`, and epoch resume.
- [`tests/03_conditional_wires_and_di/conditional_wires_and_di.ipynb`](tests/03_conditional_wires_and_di/conditional_wires_and_di.ipynb) — Conditional wires and type-annotated dependency injection.
- [`tests/04_visualizer_and_comparison/visualizer_and_comparison.ipynb`](tests/04_visualizer_and_comparison/visualizer_and_comparison.ipynb) — `Visualizer` summary tables and multi-experiment plots.
- [`tests/05_lr_schedulers/lr_schedulers.ipynb`](tests/05_lr_schedulers/lr_schedulers.ipynb) — `ReduceLROnPlateau` and custom PyTorch `LRScheduler` callbacks.
- [`tests/06_evaluate/evaluate.ipynb`](tests/06_evaluate/evaluate.ipynb) — Full-dataset evaluation with `Runner.evaluate`.
- [`tests/07_multi_device_models/multi_device_models.ipynb`](tests/07_multi_device_models/multi_device_models.ipynb) — Per-model device / multi-GPU placement and checkpoint reload.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
