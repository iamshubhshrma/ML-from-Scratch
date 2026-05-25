"""
§4 Recurrent Neural Network (RNN)
───────────────────────────────────
A single RNN cell and the full sequence loop with backpropagation
through time (BPTT), plus gradient clipping to tame gradient explosion.

Forward per step:  h_t = tanh(Wxh · x_t + Whh · h_{t-1} + bh)

The key BPTT rule: shared weights (Wxh, Whh, bh) accumulate gradients
across all timesteps with +=.  Never overwrite — always accumulate.

Input layout: (N, T, D_in)  — batch first, then time, then features.

Parameter shapes:
  {"Wxh": (D_in, H), "Whh": (H, H), "bh": (H,)}
"""
from __future__ import annotations
import numpy as np


# ─── Parameter initialization ────────────────────────────────────────────────

def make_rnn_params(
    d_in: int,
    h_dim: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict[str, np.ndarray]:
    return {
        "Wxh": rng.normal(0.0, scale, (d_in, h_dim)),
        "Whh": rng.normal(0.0, scale, (h_dim, h_dim)),
        "bh": np.zeros(h_dim),
    }


# ═══════════════════════════════════════════════════════════════
#  RNN cell (single timestep)
# ═══════════════════════════════════════════════════════════════

def rnn_cell_forward(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    params: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple]:
    """
    One RNN timestep:  h_t = tanh(Wxh · x_t + Whh · h_{t-1} + bh)

    x_t    : (N, D_in)  — input at this step
    h_prev : (N, H)     — hidden state from previous step
    Returns: (h_t: (N, H), cache)
    """
    Wxh, Whh, bh = params["Wxh"], params["Whh"], params["bh"]
    z = x_t @ Wxh + h_prev @ Whh + bh
    h_t = np.tanh(z)
    return h_t, (x_t, h_prev, h_t, params)


def rnn_cell_backward(
    dh_t: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Backward through one RNN step.

    Through tanh:  dtanh = dh_t · (1 − h_t²)
    Then:
      dWxh   = x_t.T · dtanh
      dWhh   = h_prev.T · dtanh
      dbh    = Σ_N dtanh
      dx_t   = dtanh · Wxh.T
      dh_prev= dtanh · Whh.T  (carried back to previous step)

    dh_t : (N, H)
    Returns: (dx_t, dh_prev, grads{"dWxh", "dWhh", "dbh"})
    """
    x_t, h_prev, h_t, params = cache
    Wxh, Whh = params["Wxh"], params["Whh"]

    dtanh = dh_t * (1.0 - h_t ** 2)    # gradient through tanh
    dx_t   = dtanh @ Wxh.T
    dh_prev = dtanh @ Whh.T
    dWxh   = x_t.T @ dtanh
    dWhh   = h_prev.T @ dtanh
    dbh    = dtanh.sum(axis=0)

    return dx_t, dh_prev, {"dWxh": dWxh, "dWhh": dWhh, "dbh": dbh}


# ═══════════════════════════════════════════════════════════════
#  Sequence loop
# ═══════════════════════════════════════════════════════════════

def rnn_forward(
    X: np.ndarray,
    params: dict[str, np.ndarray],
    h0: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    Full-sequence RNN forward pass.

    X      : (N, T, D_in)
    h0     : (N, H) initial hidden state — defaults to zeros
    Returns: (H_all: (N, T, H), cache)

    H_all[:, t, :] is the hidden state after processing X[:, t, :].
    """
    if X.ndim != 3:
        raise ValueError(f"rnn_forward expects 3-D input (N, T, D_in), got {X.ndim}-D")
    N, T, _ = X.shape
    H_dim = params["Wxh"].shape[1]
    h = h0 if h0 is not None else np.zeros((N, H_dim))

    H_all: list[np.ndarray] = []
    step_caches: list[tuple] = []

    for t in range(T):
        h, step_cache = rnn_cell_forward(X[:, t, :], h, params)
        H_all.append(h)
        step_caches.append(step_cache)

    return np.stack(H_all, axis=1), (step_caches, X.shape)


def rnn_backward(
    dH: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Backpropagation Through Time (BPTT).

    dH is the gradient from upstream w.r.t. every hidden state.
    At each step t, the total incoming gradient is:
      dh_t = dH[:, t, :] + dh_next   (from loss + from future steps)

    Shared weight gradients are *accumulated* (+=) across t = T−1 .. 0.
    Overwriting instead of accumulating is a silent bug.

    dH      : (N, T, H)
    Returns : (dX: (N, T, D_in), grads{"dWxh", "dWhh", "dbh"})
    """
    step_caches, X_shape = cache
    N, T, D_in = X_shape
    H_dim = step_caches[0][2].shape[1]     # h_t.shape[1]

    dX = np.zeros(X_shape)
    dh_next = np.zeros((N, H_dim))

    dWxh = np.zeros_like(step_caches[0][3]["Wxh"])
    dWhh = np.zeros_like(step_caches[0][3]["Whh"])
    dbh  = np.zeros_like(step_caches[0][3]["bh"])

    for t in reversed(range(T)):
        dh_t = dH[:, t, :] + dh_next
        dx_t, dh_next, step_grads = rnn_cell_backward(dh_t, step_caches[t])
        dX[:, t, :] = dx_t
        dWxh += step_grads["dWxh"]     # accumulate — never overwrite
        dWhh += step_grads["dWhh"]
        dbh  += step_grads["dbh"]

    return dX, {"dWxh": dWxh, "dWhh": dWhh, "dbh": dbh}


# ═══════════════════════════════════════════════════════════════
#  Gradient clipping
# ═══════════════════════════════════════════════════════════════

def clip_grad(
    grads: dict[str, np.ndarray],
    max_norm: float = 5.0,
) -> dict[str, np.ndarray]:
    """
    Global-norm gradient clipping — essential for vanilla RNNs.

    If ||g|| > max_norm, every gradient is scaled by max_norm / ||g||,
    preserving gradient direction while capping magnitude.

    Returns a new grads dict; inputs are not mutated.
    """
    total_norm = float(np.sqrt(sum(np.sum(g ** 2) for g in grads.values())))
    scale = max_norm / (total_norm + 1e-12)
    if scale < 1.0:
        return {k: v * scale for k, v in grads.items()}
    return dict(grads)
