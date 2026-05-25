"""
§2 Multi-Layer Perceptron (MLP)
────────────────────────────────
A dense (affine) layer composed into a multi-layer perceptron,
plus a vanilla SGD parameter update step.

Forward / backward contract (uniform across all families):
  *_forward(X, params)   → (out, cache)
  *_backward(dout, cache) → (dX, grads)

Parameter shapes:
  Dense layer: {"W": (D_in, D_out), "b": (D_out,)}

Gradient keys follow: "d" + param_key  →  e.g. "dW", "db"
"""
from __future__ import annotations
import numpy as np


# ─── Parameter initialization ────────────────────────────────────────────────

def make_dense_params(
    d_in: int,
    d_out: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict[str, np.ndarray]:
    return {"W": rng.normal(0.0, scale, (d_in, d_out)), "b": np.zeros(d_out)}


# ─── Inline activation (canonical docs in activations/) ──────────────────────

def _relu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(0.0, x), x


def _relu_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    return dout * (cache > 0)


# ═══════════════════════════════════════════════════════════════
#  Dense layer
# ═══════════════════════════════════════════════════════════════

def dense_forward(
    X: np.ndarray,
    params: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple]:
    """
    Affine transformation: Z = X · W + b

    X      : (N, D_in)
    params : {"W": (D_in, D_out), "b": (D_out,)}
    Returns: (Z: (N, D_out), cache)

    Input arrays are never mutated — treated as read-only.
    """
    if X.ndim != 2:
        raise ValueError(f"dense_forward expects 2-D input (N, D_in), got {X.ndim}-D")
    W, b = params["W"], params["b"]
    Z = X @ W + b
    return Z, (X, params)


def dense_backward(
    dZ: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Backward through Z = X · W + b.

    Derivations (chain rule):
      dW = Xᵀ · dZ          ← X participated via W
      db = Σ_N dZ            ← bias broadcasts over the batch axis
      dX = dZ · Wᵀ          ← passed back to the preceding layer

    Returns: (dX, {"dW": ..., "db": ...})
    """
    X, params = cache
    W = params["W"]
    dW = X.T @ dZ
    db = dZ.sum(axis=0)
    dX = dZ @ W.T
    return dX, {"dW": dW, "db": db}


# ═══════════════════════════════════════════════════════════════
#  Multi-layer perceptron
# ═══════════════════════════════════════════════════════════════

def mlp_forward(
    X: np.ndarray,
    layer_params: list[dict[str, np.ndarray]],
) -> tuple[np.ndarray, list]:
    """
    Forward through a stack of dense layers.

    Architecture:
      X → dense → ReLU → dense → ReLU → ... → dense (no activation) → logits

    The last layer is purely linear so the caller can apply any loss.

    X            : (N, D_in)
    layer_params : list of {"W": ..., "b": ...} dicts, one per layer
    Returns      : (logits: (N, D_out), caches)
    """
    caches = []
    out = X
    for i, params in enumerate(layer_params):
        z, dense_cache = dense_forward(out, params)
        is_hidden = i < len(layer_params) - 1
        if is_hidden:
            out, act_cache = _relu(z)
            caches.append((dense_cache, act_cache, True))
        else:
            out = z
            caches.append((dense_cache, None, False))
    return out, caches


def mlp_backward(
    dout: np.ndarray,
    caches: list,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """
    Backward through mlp_forward's caches (reversed).

    Returns: (dX_input, layer_grads)
      layer_grads[i] matches layer_params[i] from the forward call,
      with keys "dW" and "db" ready for sgd_step.
    """
    all_grads: list[dict[str, np.ndarray]] = []
    for dense_cache, act_cache, has_act in reversed(caches):
        if has_act:
            dout = _relu_backward(dout, act_cache)
        dout, grads = dense_backward(dout, dense_cache)
        all_grads.append(grads)
    all_grads.reverse()
    return dout, all_grads


# ═══════════════════════════════════════════════════════════════
#  Optimizer
# ═══════════════════════════════════════════════════════════════

def sgd_step(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    lr: float,
) -> dict[str, np.ndarray]:
    """
    Vanilla SGD: θ ← θ − lr · ∇θ

    Returns a *new* param dict — inputs are never mutated.
    Grad keys follow the convention "d" + param_key
    (e.g. params "W" → grads "dW").
    """
    return {k: params[k] - lr * grads["d" + k] for k in params}
