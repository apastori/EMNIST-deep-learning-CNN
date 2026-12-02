"""Tests for the MNIST neural network class."""

from pathlib import Path

import numpy as np
import pytest

from mnistnn.mnist_neural_network import MNISTNeuralNetwork


class TestMNISTNeuralNetwork:
    """Test suite for the MNIST CNN class."""

    def test_save_and_load_weights_round_trip(self, tmp_path: Path) -> None:
        """Saved weights must restore identical forward outputs."""
        rng: np.random.Generator = np.random.default_rng(0)
        source: MNISTNeuralNetwork = MNISTNeuralNetwork()
        destination: MNISTNeuralNetwork = MNISTNeuralNetwork()
        batch: np.ndarray = rng.normal(size=(4, 1, 28, 28))

        weight_path: Path = tmp_path / 'emnist-balanced-cnn.npz'
        source.save_weights(weight_path)
        destination.load_weights(weight_path)

        source_probs: np.ndarray = source.forward(batch, training=False)
        destination_probs: np.ndarray = destination.forward(
            batch, training=False
        )
        assert np.allclose(source_probs, destination_probs)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
