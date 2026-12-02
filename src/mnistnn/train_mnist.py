"""Main package to expose the different components."""

from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from mnistnn.data_config import NUM_CLASSES
from mnistnn.log_config import configure_file_logging
from mnistnn.mnist_data_loader import (
    MNISTDataLoader as MNISTDataLoader,
)
from mnistnn.mnist_data_loader import (
    MNISTImagesInfo,
    MNISTLabelsInfo,
)
from mnistnn.utils.images import random_shift_and_rotate
from mnistnn.visualize_mnist import visualize_mnist

if TYPE_CHECKING:
    from mnistnn.mnist_neural_network import MNISTNeuralNetwork

logger = logging.getLogger(__name__)

LEARNING_RATE_DECAY: float = 0.96
LEARNING_RATE_FLOOR: float = 1e-4
MODELS_DIR: Path = Path(__file__).resolve().parents[2] / 'models'
DEFAULT_WEIGHTS_PATH: Path = MODELS_DIR / 'emnist-balanced-cnn.npz'
BEST_WEIGHTS_PATH: Path = MODELS_DIR / 'emnist-balanced-cnn-best.npz'


def _prepare_images(images: np.ndarray, dataset_name: str) -> np.ndarray:
    """Validate MNIST image dimensions and add a channel axis.

    Returns batches shaped ``(N, 1, 28, 28)`` for CNN-style input.
    """
    # if images have correct shape (N, 1, 28, 28), return them
    if images.ndim == 4 and images.shape[1:] == (1, 28, 28):
        return images
    # if images have shape (N, 28, 28), add a channel axis
    if images.ndim == 3 and images.shape[1:] == (28, 28):
        return np.expand_dims(images, axis=1)
    # if images have shape (N, 784), reshape them to (N, 1, 28, 28)
    if images.ndim == 2 and images.shape[1] == 784:
        return images.reshape(images.shape[0], 1, 28, 28)
    raise ValueError(
        f'{dataset_name} images must have shape (N, 28, 28), '
        f'(N, 1, 28, 28), or (N, 784), got {images.shape}'
    )


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale pixels to [0, 1] and mean-center them to [-0.5, 0.5]."""
    return images.astype(np.float64) / 255.0 - 0.5


def _evaluate_test_accuracy(
    network: MNISTNeuralNetwork,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    batch_size: int,
) -> float:
    """Return top-1 accuracy on the normalized MNIST test set."""
    test_size: int = len(test_images)
    correct_predictions: int = 0
    for start in range(0, test_size, batch_size):
        end: int = start + batch_size
        test_batch_images: np.ndarray = _normalize_images(
            test_images[start:end]
        )
        predictions: np.ndarray = network.predict(test_batch_images)
        correct_predictions += int(
            np.count_nonzero(predictions == test_labels[start:end])
        )
    return correct_predictions / test_size


def train_mnist(
    epochs: int = 24,
    batch_size: int = 64,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 2e-4,
    visualize: bool = True,
    append_logs: bool = True,
    force_retrain: bool = False,
) -> MNISTNeuralNetwork:
    """Load MNIST and train the network, optionally starting a fresh log."""
    if epochs <= 0:
        raise ValueError('epochs must be greater than zero')
    if batch_size <= 0:
        raise ValueError('batch_size must be greater than zero')
    if learning_rate <= 0:
        raise ValueError('learning_rate must be greater than zero')
    if momentum < 0.0 or momentum >= 1.0:
        raise ValueError('momentum must be in the range [0, 1)')
    if weight_decay < 0.0:
        raise ValueError('weight_decay must be greater than or equal to zero')

    log_path = configure_file_logging(logger, append=append_logs)
    logger.info('Writing MNIST training logs to %s', log_path)
    logger.info(
        'Starting MNIST training (epochs=%d, batch_size=%d, '
        'learning_rate=%g, momentum=%g, weight_decay=%g, visualize=%s, '
        'force_retrain=%s)',
        epochs,
        batch_size,
        learning_rate,
        momentum,
        weight_decay,
        visualize,
        force_retrain,
    )

    from mnistnn.data_config import dict_config_test, dict_config_train
    from mnistnn.mnist_neural_network import MNISTNeuralNetwork

    data_loader: MNISTDataLoader = MNISTDataLoader(
        dict_config_train, dict_config_test
    )
    train_images_info: MNISTImagesInfo = data_loader.training_info[0]
    train_labels_info: MNISTLabelsInfo = data_loader.training_info[1]
    test_images_info: MNISTImagesInfo = data_loader.test_info[0]
    test_labels_info: MNISTLabelsInfo = data_loader.test_info[1]
    # The image data is stored as a NumPy array of shape (num_images, rows, cols) 3D
    # The label data is stored as a NumPy array of shape (num_labels,) 1D
    train_images_value: np.ndarray = train_images_info['images']
    train_labels_value: np.ndarray = train_labels_info['labels']
    test_images_value: np.ndarray = test_images_info['images']
    test_labels_value: np.ndarray = test_labels_info['labels']

    if not isinstance(train_images_value, np.ndarray):
        raise TypeError('Training images must be a NumPy array')
    if not isinstance(train_labels_value, np.ndarray):
        raise TypeError('Training labels must be a NumPy array')
    if not isinstance(test_images_value, np.ndarray):
        raise TypeError('Test images must be a NumPy array')
    if not isinstance(test_labels_value, np.ndarray):
        raise TypeError('Test labels must be a NumPy array')

    train_images: np.ndarray = train_images_value
    train_labels: np.ndarray = train_labels_value
    test_images: np.ndarray = test_images_value
    test_labels: np.ndarray = test_labels_value

    prepared_train_images: np.ndarray = _prepare_images(
        train_images, 'Training'
    )
    prepared_test_images: np.ndarray = _prepare_images(test_images, 'Test')
    train_size: int = len(prepared_train_images)
    test_size: int = len(prepared_test_images)
    if train_size == 0 or test_size == 0:
        raise ValueError('Training and test datasets must not be empty')

    if train_labels.ndim != 1 or len(train_labels) != train_size:
        raise ValueError(
            'Training labels must be a 1D array with one label per image'
        )
    if test_labels.ndim != 1 or len(test_labels) != test_size:
        raise ValueError(
            'Test labels must be a 1D array with one label per image'
        )
    if not np.issubdtype(train_labels.dtype, np.integer):
        raise TypeError('Training labels must contain integer class indices')
    if not np.issubdtype(test_labels.dtype, np.integer):
        raise TypeError('Test labels must contain integer class indices')
    if np.any((train_labels < 0) | (train_labels >= NUM_CLASSES)):
        raise ValueError(
            f'Training labels must be class indices between 0 and '
            f'{NUM_CLASSES - 1}'
        )
    if np.any((test_labels < 0) | (test_labels >= NUM_CLASSES)):
        raise ValueError(
            f'Test labels must be class indices between 0 and '
            f'{NUM_CLASSES - 1}'
        )

    logger.info(
        'Loaded MNIST datasets (training: %d images, shape=%s, dtype=%s; '
        'test: %d images, shape=%s, dtype=%s)',
        train_size,
        train_images.shape,
        train_images.dtype,
        test_size,
        test_images.shape,
        test_images.dtype,
    )

    # Visualize the MNIST dataset if visualize is True
    visualize_mnist(
        train_images=train_images,
        train_labels=train_labels,
        visualize=visualize,
    )

    network: MNISTNeuralNetwork = MNISTNeuralNetwork()
    train_images = prepared_train_images
    test_images = prepared_test_images

    if DEFAULT_WEIGHTS_PATH.is_file() and not force_retrain:
        logger.info(
            'Found existing weights at %s; loading and skipping training',
            DEFAULT_WEIGHTS_PATH,
        )
        network.load_weights(DEFAULT_WEIGHTS_PATH)
        loaded_test_accuracy: float = _evaluate_test_accuracy(
            network, test_images, test_labels, batch_size
        )
        logger.info(
            'Loaded model test accuracy: %.2f%%',
            loaded_test_accuracy * 100,
        )
        return network

    if force_retrain and DEFAULT_WEIGHTS_PATH.is_file():
        logger.info(
            'force_retrain=True; ignoring existing weights at %s',
            DEFAULT_WEIGHTS_PATH,
        )

    rng: np.random.Generator = np.random.default_rng()
    # One-hot encoded targets for EMNIST Balanced classes (0 .. NUM_CLASSES-1)
    class_targets: np.ndarray = np.eye(NUM_CLASSES, dtype=np.float64)
    current_learning_rate: float = learning_rate
    best_accuracy: float = -1.0
    best_epoch: int = -1
    final_epoch_accuracy: float = 0.0
    # Train for the specified number of epochs
    training_started_at: float = perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        epoch_started_at: float = perf_counter()
        # Shuffle the training data at the beginning of each epoch
        shuffled_indices: npt.NDArray[np.int64] = rng.permutation(train_size)
        total_loss: float = 0.0

        # Train in batches (the loop is done in batches to avoid memory issues)
        for start in range(0, train_size, batch_size):
            batch_indices: npt.NDArray[np.int64] = shuffled_indices[
                start : start + batch_size
            ]
            batch_images: np.ndarray = random_shift_and_rotate(
                _normalize_images(train_images[batch_indices]),
                rng,
            )
            # Get the correct labels for the current batch
            correct_labels: np.ndarray = train_labels[batch_indices]
            # Get the one-hot encoded target vectors for the correct labels
            batch_targets: np.ndarray = class_targets[correct_labels]
            avg_loss: float = network.train_step(
                batch_images,
                batch_targets,
                current_learning_rate,
                momentum,
                weight_decay,
            )
            total_loss += avg_loss * len(batch_indices)
        # Evaluate the model on the test set after each epoch
        average_loss: float = total_loss / train_size
        test_accuracy: float = _evaluate_test_accuracy(
            network, test_images, test_labels, batch_size
        )
        final_epoch_accuracy = test_accuracy
        logger.info(
            'Epoch %d/%d - loss: %.4f - test accuracy: %.2f%% - '
            'learning_rate=%g - duration: %.2fs',
            epoch + 1,
            epochs,
            average_loss,
            test_accuracy * 100,
            current_learning_rate,
            perf_counter() - epoch_started_at,
        )
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_epoch = epoch + 1
            network.save_weights(BEST_WEIGHTS_PATH)
            logger.info(
                'New best test accuracy: %.2f%% (epoch %d); saved to %s',
                best_accuracy * 100,
                best_epoch,
                BEST_WEIGHTS_PATH,
            )
        current_learning_rate = max(
            current_learning_rate * LEARNING_RATE_DECAY,
            LEARNING_RATE_FLOOR,
        )

    network.load_weights(BEST_WEIGHTS_PATH)
    network.save_weights(DEFAULT_WEIGHTS_PATH)
    BEST_WEIGHTS_PATH.unlink(missing_ok=True)
    logger.info(
        'Restored best weights from epoch %d (%.2f%%); saved to %s '
        '(final-epoch accuracy was %.2f%%); removed temporary %s',
        best_epoch,
        best_accuracy * 100,
        DEFAULT_WEIGHTS_PATH,
        final_epoch_accuracy * 100,
        BEST_WEIGHTS_PATH.name,
    )
    logger.info(
        'MNIST training completed in %.2fs',
        perf_counter() - training_started_at,
    )
    return network


__all__ = ['train_mnist']
