"""Define the typed dictionary for training resume checkpoints."""

from typing import TypedDict

import numpy as np


class TrainingCheckpoint(TypedDict):
    """In-memory training state restored from a resume checkpoint."""

    last_completed_epoch: int
    current_learning_rate: float
    best_accuracy: float
    best_epoch: int
    rng: np.random.Generator


__all__ = ['TrainingCheckpoint']
