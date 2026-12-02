"""Provide a neural network for EMNIST Balanced classification.

Architecture (input ``(N, 1, 28, 28)``):
- Conv 1 -> 32 + MaxPool
- Conv 32 -> 64 + MaxPool
- Flatten
- Dense 3136 -> 512 with ReLU and dropout 0.3
- Dense 512 -> 47 with Softmax
"""
