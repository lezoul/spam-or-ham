"""Détection de SMS indésirables (UA3, IFM30513).

Le backend Keras est fixé à PyTorch : une seule bibliothèque de deep learning
(torch) sert à la fois à BERT (transformers) et à l'autoencodeur (Keras 3).
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
