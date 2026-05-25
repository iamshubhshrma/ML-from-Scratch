"""
§0 Core Utilities
──────────────────
Shared helpers used by all architecture families:
  - RNG seeding (all randomness flows through default_rng)
  - Weight initialization
  - One-hot encoding
  - Central finite-difference gradient checker
  - Config dataclass for all default hyper-parameters
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass
class Config:
    """Central home for every default hyper-parameter.
    Reference Config.lr instead of hard-coding 1e-3 anywhere.
    """
    lr: float = 1e-3
    clip_norm: float = 5.0
    eps: float = 1e-5


def seed_rng(seed: int = 0) -> np.random.Generator:
    """Return a reproducible Generator.  Pass this to all stochastic functions."""
    return np.random.default_rng(seed)


def init_weights(
    shape: tuple[int, ...],
    rng: np.random.Generator,
    scale: float = 0.01,
) -> np.ndarray:
    """Normal(0, scale) weight init — small random values break symmetry."""
    return rng.normal(0.0, scale, shape)


def init_zeros(shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape)


def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Convert integer class indices to a one-hot matrix.

    indices    : (N,) int
    num_classes: C
    Returns    : (N, C) float64
    """
    if indices.ndim != 1:
        raise ValueError(f"indices must be 1-D, got shape {indices.shape}")
    out = np.zeros((len(indices), num_classes))
    out[np.arange(len(indices)), indices.astype(int)] = 1.0
    return out


def numerical_gradient(
    loss_fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """
    Central finite-difference gradient of loss_fn w.r.t. array x.

    grad[i] ≈ (f(x + h·eᵢ) − f(x − h·eᵢ)) / (2h)

    Always use double precision: x.astype(np.float64) before calling.
    """
    x = x.astype(np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]

        x[idx] = orig + h
        f_plus = float(loss_fn(x))

        x[idx] = orig - h
        f_minus = float(loss_fn(x))

        grad[idx] = (f_plus - f_minus) / (2.0 * h)
        x[idx] = orig
        it.iternext()
    return grad


def gradient_check(
    analytic: np.ndarray,
    numeric: np.ndarray,
    tol: float = 1e-6,
) -> float:
    """
    Relative error between analytic and numeric gradients.

    rel_err = ||analytic − numeric|| / (||analytic|| + ||numeric|| + ε)

    Raises AssertionError if rel_err > tol.
    Target: rel_err < 1e-6 (use float64 and h=1e-5).
    """
    num = np.linalg.norm(analytic.ravel() - numeric.ravel())
    den = np.linalg.norm(analytic.ravel()) + np.linalg.norm(numeric.ravel()) + 1e-12
    rel_err = float(num / den)
    assert rel_err < tol, (
        f"Gradient check FAILED: rel_err={rel_err:.2e} (tol={tol:.2e})"
    )
    return rel_err
