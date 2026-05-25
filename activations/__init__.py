"""
§1 Activations and Losses
──────────────────────────
Every activation and loss function is paired with its gradient function.

Naming convention:
  foo(x)               → (out, cache)     cache = whatever backward needs
  foo_backward(dout, cache) → dx

The combined softmax + cross-entropy gradient avoids computing the full
softmax Jacobian and yields the clean form  ŷ − y.
"""
from __future__ import annotations
import numpy as np


# ═══════════════════════════════════════════════════════════════
#  Activations
# ═══════════════════════════════════════════════════════════════

def sigmoid(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    σ(x) = 1 / (1 + e^{−x})

    Cache stores σ(x) because the backward only needs the output value,
    not the original x.
    Returns: (out, cache=out)
    """
    if x.ndim < 1:
        raise ValueError(f"Expected array input, got shape {x.shape}")
    out = 1.0 / (1.0 + np.exp(-x))
    return out, out


def sigmoid_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    """
    dσ/dx = σ(x)(1 − σ(x))
    cache = σ(x)
    """
    s = cache
    return dout * s * (1.0 - s)


def tanh_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    tanh(x) ∈ (−1, 1).

    Derivative 1 − tanh²(x) needs tanh(x), so cache stores the output.
    Returns: (out, cache=out)
    """
    out = np.tanh(x)
    return out, out


def tanh_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    """
    d(tanh)/dx = 1 − tanh²(x)
    cache = tanh(x)
    """
    return dout * (1.0 - cache ** 2)


def relu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    ReLU(x) = max(0, x).

    Cache stores the pre-activation x so backward can reconstruct the mask.
    Returns: (out, cache=x)
    """
    return np.maximum(0.0, x), x


def relu_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    """
    d(ReLU)/dx = 1[x > 0]
    cache = pre-activation x
    """
    return dout * (cache > 0)


def softmax(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax over the last axis.

    Subtracts the row maximum before exponentiating to prevent overflow.
    Never call np.exp on raw logits directly.

    softmax(x)_i = e^{x_i − max(x)} / Σ_j e^{x_j − max(x)}
    """
    if x.ndim < 2:
        raise ValueError(f"softmax expects ≥ 2-D input, got {x.ndim}-D")
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


# ═══════════════════════════════════════════════════════════════
#  Losses
# ═══════════════════════════════════════════════════════════════

def mse_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    """
    Mean squared error: (1/N) Σ (ŷ − y)²
    """
    return float(np.mean((y_hat - y) ** 2))


def mse_grad(y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    ∂MSE/∂ŷ = (2/N)(ŷ − y)
    """
    N = y_hat.shape[0]
    return (2.0 / N) * (y_hat - y)


def cross_entropy_loss(logits: np.ndarray, y: np.ndarray) -> float:
    """
    Softmax cross-entropy loss.

    logits : (N, C) — raw pre-softmax scores
    y      : (N,) int class indices  OR  (N, C) one-hot
    Returns: scalar loss
    """
    probs = softmax(logits)
    N = logits.shape[0]
    if y.ndim == 1:
        correct = np.log(probs[np.arange(N), y.astype(int)] + 1e-12)
        return float(-correct.mean())
    return float(-(y * np.log(probs + 1e-12)).sum(axis=-1).mean())


def cross_entropy_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Combined softmax + cross-entropy gradient: ŷ − y (one-hot targets).

    This clean form avoids computing the full (C×C) softmax Jacobian.
    Derivation: ∂L/∂z_i = ŷ_i − y_i  where ŷ = softmax(z).

    logits : (N, C)
    y      : (N,) int  OR  (N, C) one-hot
    Returns: (N, C) — same shape as logits
    """
    probs = softmax(logits)
    N = logits.shape[0]
    if y.ndim == 1:
        y_oh = np.zeros_like(probs)
        y_oh[np.arange(N), y.astype(int)] = 1.0
        y = y_oh
    return (probs - y) / N
