"""Provide a neural network for EMNIST Balanced classification.

Architecture (input ``(N, 1, 28, 28)``):
- Conv 1 -> 64 + MaxPool
- Conv 64 -> 128 + MaxPool
- Flatten
- Dense 6272 -> 512 with ReLU and dropout 0.3
- Dense 512 -> 47 with Softmax
"""
