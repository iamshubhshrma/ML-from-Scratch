"""
§3 Convolutional Neural Network (CNN)
──────────────────────────────────────
2D convolution (cross-correlation), max pooling, and flatten —
each with a matching backward pass.

These are *teaching implementations*: naive nested Python loops
so every index maps directly to the formula.  Speed is secondary.

Input layout: channels-first  (N, C, H, W).

Parameter shapes:
  Conv: {"W": (C_out, C_in, kH, kW), "b": (C_out,)}

Output spatial size formula:
  H' = (H + 2·P − kH) // S + 1      (P = padding, S = stride)
  W' = (W + 2·P − kW) // S + 1
"""
from __future__ import annotations
import numpy as np


# ─── Parameter initialization ────────────────────────────────────────────────

def make_conv_params(
    c_out: int,
    c_in: int,
    kH: int,
    kW: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict[str, np.ndarray]:
    return {"W": rng.normal(0.0, scale, (c_out, c_in, kH, kW)), "b": np.zeros(c_out)}


# ═══════════════════════════════════════════════════════════════
#  2-D Convolution
# ═══════════════════════════════════════════════════════════════

def conv2d_forward(
    X: np.ndarray,
    params: dict[str, np.ndarray],
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, tuple]:
    """
    2-D convolution (cross-correlation, as used in deep learning).

    Formula:
      Y[n, o, i, j] = b[o] + Σ_{c,u,v} X[n, c, i·S+u, j·S+v] · W[o, c, u, v]

    X      : (N, C_in, H, W)
    params : {"W": (C_out, C_in, kH, kW), "b": (C_out,)}
    Returns: (Y: (N, C_out, H', W'), cache)
    """
    if X.ndim != 4:
        raise ValueError(f"conv2d_forward expects 4-D input (N,C,H,W), got {X.ndim}-D")
    W, b = params["W"], params["b"]
    N, C_in, H, W_img = X.shape
    C_out, _, kH, kW = W.shape
    S, P = stride, padding

    H_out = (H + 2 * P - kH) // S + 1
    W_out = (W_img + 2 * P - kW) // S + 1

    X_pad = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode="constant") if P > 0 else X
    Y = np.zeros((N, C_out, H_out, W_out))

    for n in range(N):
        for o in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    patch = X_pad[n, :, i * S:i * S + kH, j * S:j * S + kW]
                    Y[n, o, i, j] = np.sum(patch * W[o]) + b[o]

    return Y, (X, params, stride, padding)


def conv2d_backward(
    dY: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Backward through conv2d_forward.

    dY     : (N, C_out, H', W')
    Returns: (dX: same shape as X, {"dW": ..., "db": ...})

    Gradients:
      db[o]          += Σ_{n,i,j} dY[n,o,i,j]
      dW[o]          += Σ_{n,i,j} dY[n,o,i,j] · patch[n,:,i,j]
      dX_pad[patch]  += Σ_o dY[n,o,i,j] · W[o]   (transposed correlation)
    """
    X, params, S, P = cache
    W = params["W"]
    N, C_in, H, W_img = X.shape
    C_out, _, kH, kW = W.shape
    _, _, H_out, W_out = dY.shape

    X_pad = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode="constant") if P > 0 else X
    dX_pad = np.zeros_like(X_pad)
    dW = np.zeros_like(W)
    db = np.zeros_like(params["b"])

    for n in range(N):
        for o in range(C_out):
            db[o] += dY[n, o].sum()
            for i in range(H_out):
                for j in range(W_out):
                    patch = X_pad[n, :, i * S:i * S + kH, j * S:j * S + kW]
                    dW[o] += dY[n, o, i, j] * patch
                    dX_pad[n, :, i * S:i * S + kH, j * S:j * S + kW] += dY[n, o, i, j] * W[o]

    dX = dX_pad[:, :, P:P + H, P:P + W_img] if P > 0 else dX_pad
    return dX, {"dW": dW, "db": db}


# ═══════════════════════════════════════════════════════════════
#  Max pooling
# ═══════════════════════════════════════════════════════════════

def max_pool_forward(
    X: np.ndarray,
    pool_size: int = 2,
    stride: int | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    Max pooling over k×k windows.

    Y[n, c, i, j] = max of X[n, c, i·S : i·S+k, j·S : j·S+k]

    Stride defaults to pool_size (non-overlapping windows).
    Cache stores a boolean mask of argmax positions for backward.

    X       : (N, C, H, W)
    Returns : (Y: (N, C, H_out, W_out), cache)
    """
    if X.ndim != 4:
        raise ValueError(f"max_pool_forward expects 4-D input, got {X.ndim}-D")
    k = pool_size
    S = stride if stride is not None else k
    N, C, H, W = X.shape
    H_out = (H - k) // S + 1
    W_out = (W - k) // S + 1

    Y = np.zeros((N, C, H_out, W_out))
    mask = np.zeros_like(X, dtype=bool)

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    window = X[n, c, i * S:i * S + k, j * S:j * S + k]
                    flat_idx = int(np.argmax(window))
                    u_idx, v_idx = np.unravel_index(flat_idx, (k, k))
                    Y[n, c, i, j] = window[u_idx, v_idx]
                    mask[n, c, i * S + u_idx, j * S + v_idx] = True

    return Y, (X.shape, mask, k, S)


def max_pool_backward(
    dY: np.ndarray,
    cache: tuple,
) -> np.ndarray:
    """
    Backward through max_pool_forward.

    Gradient flows only to the argmax position in each window;
    all other positions receive gradient 0.

    Returns: dX of same shape as original X.
    """
    X_shape, mask, k, S = cache
    N, C, H, W = X_shape
    _, _, H_out, W_out = dY.shape
    dX = np.zeros(X_shape)

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    dX[n, c, i * S:i * S + k, j * S:j * S + k] += (
                        dY[n, c, i, j] * mask[n, c, i * S:i * S + k, j * S:j * S + k]
                    )
    return dX


# ═══════════════════════════════════════════════════════════════
#  Flatten
# ═══════════════════════════════════════════════════════════════

def flatten(X: np.ndarray) -> tuple[np.ndarray, tuple]:
    """
    (N, C, H, W) → (N, C·H·W).
    Cache = original shape so backward can reshape.
    """
    return X.reshape(X.shape[0], -1), X.shape


def flatten_backward(dout: np.ndarray, cache: tuple) -> np.ndarray:
    """Restore the original (N, C, H, W) shape."""
    return dout.reshape(cache)
