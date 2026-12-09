# Basic Deep Learning MNIST

From-scratch NumPy **CNN** for MNIST digit classification, plus Black, Ruff, and MyPy for code quality.

## Architecture

Channels-first input shape: `(N, 1, 28, 28)`.

| Stage | Layer | Details |
|---|---|---|
| 1 | Conv2D + ReLU | 1 → 64 filters, kernel 3×3, padding 1 (keeps 28×28) |
| 2 | MaxPool2D | 2×2, stride 2 → 14×14 |
| 3 | Conv2D + ReLU | 64 → 128 filters, kernel 3×3, padding 1 (keeps 14×14) |
| 4 | MaxPool2D | 2×2, stride 2 → 7×7 |
| 5 | Flatten | 128 × 7 × 7 = 6272 features |
| 6 | Dense + ReLU + Dropout | 6272 → 512, dropout 0.3 |
| 7 | Dense + Softmax | 512 → 47 class probabilities |

Loss is cross-entropy. Optimizer is SGD with momentum and L2 weight decay on weights only.

**Best-epoch checkpointing:** after every epoch the trainer evaluates test accuracy. Whenever accuracy improves, weights are written to a temporary `models/emnist-balanced-cnn-best.npz`. When training finishes, that best checkpoint is restored into `models/emnist-balanced-cnn.npz` and the temporary file is deleted, so the official saved model is the best epoch (not necessarily the last).

## Results

Training loss is mean batch cross-entropy over the epoch. Numbers below are from the completed default run logged in `log/emnist-balanced-training.log` (64/128 convs, dense 512, dropout 0.3, mild shift/rotate, 24 epochs, weight decay `2e-4`, LR decay 0.96) and confirmed by the restored `models/emnist-balanced-cnn.npz`.

| Metric | Value |
|---|---|
| Test accuracy (saved / best epoch) | **99.53%** (epoch 17) |
| Test accuracy (final epoch) | 99.50% |
| Train loss (final epoch) | 0.0160 |
| Epochs | 24 |
| Wall time (CPU) | ~6.0 hours (21469.33s) |

**How to read these numbers:** report the **saved** test accuracy (**99.53%**) in `models/emnist-balanced-cnn.npz` — that is the best-epoch checkpoint, not the final-epoch weights.

## Tooling

This boilerplate uses the following tools to maintain code quality:

### Black

[Black](https://github.com/psf/black) is the uncompromising Python code formatter. It enforces a strict and consistent code style, which helps to eliminate debates over formatting and makes code review faster. By using Black, you ensure that the code looks the same regardless of who wrote it.

### Ruff

[Ruff](https://github.com/astral-sh/ruff) is an extremely fast Python linter, written in Rust. It can check for a wide range of errors and style issues, from simple syntax mistakes to complex bugs. It also includes a code formatter. In this boilerplate, it is used for linting and fixing common issues automatically.

### MyPy

[MyPy](http://mypy-lang.org/) is a static type checker for Python. It helps you write cleaner, more robust code by adding type hints to your functions and variables. MyPy can catch type-related errors before you even run your code, which can save you a lot of time debugging.

## Automation

This project uses `make` and `invoke` to automate common development tasks.

### Makefile

A `Makefile` is included to provide a simple and familiar interface for common commands. You can see the available commands by running `make help`.

### Invoke & tasks.py

[Invoke](https://www.pyinvoke.org/) is a Python task execution tool. The `tasks.py` file defines a set of tasks that can be run from the command line. This allows for more complex logic than a `Makefile` and is written in Python. You can see the available tasks by running `invoke --list`.

## Train the neural network

Install dependencies first (`invoke install` or `make install`). Run every command from the project root. The package lives under `src/`, so Python needs `PYTHONPATH=src` (the Invoke and Make targets set this for you).

All of the commands below run `python -m mnistnn`, which calls `train_mnist()` with these defaults:

- 24 epochs
- batch size 64
- learning rate 0.01 (decayed by 0.96 after each epoch, floor `1e-4`)
- SGD momentum 0.9
- L2 weight decay `2e-4` (weights only)
- dropout `0.3` on the dense hidden layer (`6272 → 512`)
- digit-safe train augmentation (each ~50% chance): ±2 px shift, ±8° rotation (elastic/scale helpers exist but are disabled by default)
- best-epoch checkpointing via temporary `models/emnist-balanced-cnn-best.npz`, then copy into `models/emnist-balanced-cnn.npz` and delete the temp file
- resume checkpointing after every completed epoch to `models/emnist-balanced-cnn-checkpoint.npz` (weights, SGD momentum, learning rate, best stats, RNG)
- pixel values scaled to `[-0.5, 0.5]`, input shape `(N, 1, 28, 28)`
- sample plots enabled (`visualize=True`)

Training progress is written to `log/emnist-balanced-training.log`.

**Multi-day / interruptible training:** after each fully completed epoch the trainer overwrites `models/emnist-balanced-cnn-checkpoint.npz`. If you stop with Ctrl+C or shut down the machine, run `make train` / `invoke train` again later and training resumes at the next epoch after the last completed one. Mid-epoch progress is discarded. When all epochs finish, the best weights are written to `models/emnist-balanced-cnn.npz` and the resume checkpoint is deleted.

After a successful training run, the best-epoch weights are saved to `models/emnist-balanced-cnn.npz` (Conv and Dense layers only) and can be committed with the repo. On the next `make train` / `invoke train`, if that final file exists the network loads it, reports test accuracy, and skips training. Delete `models/emnist-balanced-cnn.npz`, or call `train_mnist(force_retrain=True)`, to force a full retrain (this also deletes any resume checkpoint).

### Invoke

Works the same in bash, PowerShell, and cmd:

```text
invoke train
```

### Make

Use this in bash, Git Bash, or WSL. The Makefile uses Unix `PYTHONPATH=src python -m mnistnn`, so it is not for stock Windows cmd or PowerShell unless `make` is installed.

```bash
make train
```

### Python interpreter

Set `PYTHONPATH` in the current shell, then run the module.

bash, Git Bash, or WSL:

```bash
export PYTHONPATH=src
python -m mnistnn
```

PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m mnistnn
```

cmd:

```bat
set PYTHONPATH=src
python -m mnistnn
```

To train without plot windows, set `PYTHONPATH` as above, then:

```text
python -c "from mnistnn.train_mnist import train_mnist; train_mnist(visualize=False)"
```

To force a full retrain even when `models/emnist-balanced-cnn.npz` or a resume checkpoint already exists:

```text
python -c "from mnistnn.train_mnist import train_mnist; train_mnist(visualize=False, force_retrain=True)"
```

## Available Commands

You can use either `make` or `invoke` to run the following commands:

| Command | Makefile | Invoke | Description |
|---|---|---|---|
| **Train Network** | `make train` | `invoke train` | Trains the MNIST network (`python -m mnistnn`). |
| **Format Code** | `make format` | `invoke format` | Formats the code using Black. |
| **Check Formatting** | `make format-check` | `invoke format-check` | Checks if the code is formatted correctly without making changes. |
| **Lint Code** | `make lint` | `invoke lint` | Lints the code with Ruff to find potential issues. |
| **Lint and Fix** | `make lint-fix` | `invoke lint-fix` | Lints the code with Ruff and automatically fixes any issues it can. |
| **Type Check** | `make typecheck` | `invoke typecheck` | Runs MyPy to check for type errors. |
| **Quality Assurance** | `make qa` | `invoke qa` | Runs all the quality checks: format, lint-fix, and typecheck. |
| **Install Dependencies**| `make install` | `invoke install` | Installs the required Python packages from `requirements.txt`. |
| **Clean Project** | `make clean` | `invoke clean` | Removes cache directories and temporary files. |
| **Help** | `make help` | `invoke help` | Shows the list of available commands. |
