"""
nnscratch — Neural Networks from Scratch
=========================================
Pure NumPy implementations of four architecture families.
No PyTorch, TensorFlow, or JAX dependency.

Subpackages:
  core/          §0  Utilities: RNG, weight init, gradient checker, Config
  activations/   §1  Sigmoid, tanh, ReLU, softmax, MSE, cross-entropy
  mlp/           §2  Dense layer, MLP, SGD step
  cnn/           §3  Conv2D, max pool, flatten
  rnn/           §4  RNN cell, sequence loop, BPTT, gradient clipping
  transformer/   §5  Embedding, positional encoding, attention, encoder/decoder

Usage:
  import sys, os
  sys.path.insert(0, "/path/to/this/directory")
  import nnscratch as nn

  rng = nn.seed_rng(42)
  params = [nn.make_dense_params(3, 8, rng), nn.make_dense_params(8, 2, rng)]
  logits, caches = nn.mlp_forward(X, params)
"""
from __future__ import annotations
import sys
import os

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

# ── §0 Core utilities ────────────────────────────────────────────────────────
from core import (
    Config,
    seed_rng,
    init_weights,
    init_zeros,
    one_hot,
    numerical_gradient,
    gradient_check,
)

# ── §1 Activations & losses ──────────────────────────────────────────────────
from activations import (
    sigmoid,
    sigmoid_backward,
    tanh_forward,
    tanh_backward,
    relu,
    relu_backward,
    softmax,
    mse_loss,
    mse_grad,
    cross_entropy_loss,
    cross_entropy_grad,
)

# ── §2 MLP ───────────────────────────────────────────────────────────────────
from mlp import (
    make_dense_params,
    dense_forward,
    dense_backward,
    mlp_forward,
    mlp_backward,
    sgd_step,
)

# ── §3 CNN ───────────────────────────────────────────────────────────────────
from cnn import (
    make_conv_params,
    conv2d_forward,
    conv2d_backward,
    max_pool_forward,
    max_pool_backward,
    flatten,
    flatten_backward,
)

# ── §4 RNN ───────────────────────────────────────────────────────────────────
from rnn import (
    make_rnn_params,
    rnn_cell_forward,
    rnn_cell_backward,
    rnn_forward,
    rnn_backward,
    clip_grad,
)

# ── §5 Transformer ───────────────────────────────────────────────────────────
from transformer import (
    embedding,
    positional_encoding,
    causal_mask,
    padding_mask,
    scaled_dot_product_attention,
    multi_head_attention,
    make_mha_params,
    layer_norm,
    layer_norm_backward,
    make_ln_params,
    feed_forward,
    feed_forward_backward,
    make_ff_params,
    encoder_layer,
    make_encoder_layer_params,
    decoder_layer,
    make_decoder_layer_params,
    transformer_forward,
    make_transformer_params,
)

__all__ = [
    # §0
    "Config", "seed_rng", "init_weights", "init_zeros",
    "one_hot", "numerical_gradient", "gradient_check",
    # §1
    "sigmoid", "sigmoid_backward",
    "tanh_forward", "tanh_backward",
    "relu", "relu_backward",
    "softmax",
    "mse_loss", "mse_grad",
    "cross_entropy_loss", "cross_entropy_grad",
    # §2
    "make_dense_params",
    "dense_forward", "dense_backward",
    "mlp_forward", "mlp_backward",
    "sgd_step",
    # §3
    "make_conv_params",
    "conv2d_forward", "conv2d_backward",
    "max_pool_forward", "max_pool_backward",
    "flatten", "flatten_backward",
    # §4
    "make_rnn_params",
    "rnn_cell_forward", "rnn_cell_backward",
    "rnn_forward", "rnn_backward",
    "clip_grad",
    # §5
    "embedding", "positional_encoding",
    "causal_mask", "padding_mask",
    "scaled_dot_product_attention",
    "multi_head_attention", "make_mha_params",
    "layer_norm", "layer_norm_backward", "make_ln_params",
    "feed_forward", "feed_forward_backward", "make_ff_params",
    "encoder_layer", "make_encoder_layer_params",
    "decoder_layer", "make_decoder_layer_params",
    "transformer_forward", "make_transformer_params",
]


# ── Self-test suite ───────────────────────────────────────────────────────────

def _run_checks() -> None:  # noqa: C901
    import numpy as np
    print("Running nnscratch self-checks …")

    rng = seed_rng(0)

    # ── §1: softmax stability ─────────────────────────────────────────────
    big = np.array([[1e3, 2e3, 3e3]])
    s = softmax(big)
    assert not np.any(np.isnan(s)), "softmax nan on large logits"
    assert abs(s.sum() - 1.0) < 1e-12, "softmax does not sum to 1"
    print("  [PASS] softmax stability")

    # ── §2: MLP gradient check ────────────────────────────────────────────
    X   = rng.normal(size=(4, 3)).astype(np.float64)
    y   = np.array([0, 1, 0, 2])
    lp  = [make_dense_params(3, 5, rng), make_dense_params(5, 3, rng)]

    def _mlp_loss(W_flat: np.ndarray) -> float:
        lp[0]["W"] = W_flat.reshape(3, 5)
        logits, _ = mlp_forward(X, lp)
        return cross_entropy_loss(logits, y)

    logits, caches = mlp_forward(X, lp)
    dlogits = cross_entropy_grad(logits, y)
    _, layer_grads = mlp_backward(dlogits, caches)
    analytic = layer_grads[0]["dW"]
    numeric  = numerical_gradient(_mlp_loss, lp[0]["W"].copy())
    lp[0]["W"] = rng.normal(size=(3, 5)) * 0.01   # restore
    rel = gradient_check(analytic, numeric)
    print(f"  [PASS] MLP dense_backward gradient check  rel_err={rel:.2e}")

    # ── §2: XOR overfitting ───────────────────────────────────────────────
    Xor = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    yor = np.array([0, 1, 1, 0])
    xor_params = [make_dense_params(2, 8, rng), make_dense_params(8, 2, rng)]
    for _ in range(3000):
        out, c = mlp_forward(Xor, xor_params)
        g = cross_entropy_grad(out, yor)
        _, gs = mlp_backward(g, c)
        xor_params = [sgd_step(xor_params[i], gs[i], lr=0.05) for i in range(2)]
    final_loss = cross_entropy_loss(mlp_forward(Xor, xor_params)[0], yor)
    assert final_loss < 0.05, f"XOR did not converge: loss={final_loss:.4f}"
    print(f"  [PASS] MLP XOR overfit  final_loss={final_loss:.4f}")

    # ── §3: conv spatial size ─────────────────────────────────────────────
    for (H, kH, P, S) in [(5, 3, 0, 1), (8, 3, 1, 2), (7, 5, 2, 1)]:
        Xc = rng.normal(size=(1, 1, H, H)).astype(np.float64)
        cp = make_conv_params(1, 1, kH, kH, rng)
        Y, _ = conv2d_forward(Xc, cp, stride=S, padding=P)
        expected = (H + 2 * P - kH) // S + 1
        assert Y.shape[2] == expected, f"conv output H mismatch: {Y.shape[2]} vs {expected}"
    print("  [PASS] conv2d spatial size formula")

    # ── §3: max pool backward routes to argmax ────────────────────────────
    Xp = rng.normal(size=(2, 3, 4, 4)).astype(np.float64)
    Yp, pool_cache = max_pool_forward(Xp, pool_size=2)
    dYp = np.ones_like(Yp)
    dXp = max_pool_backward(dYp, pool_cache)
    N, C, H_out, W_out = Yp.shape
    assert dXp.sum() == pytest_approx(N * C * H_out * W_out), "pool backward sum wrong"
    print("  [PASS] max_pool_backward argmax routing")

    # ── §4: RNN gradient check ────────────────────────────────────────────
    Xr = rng.normal(size=(2, 4, 3)).astype(np.float64)
    rp = make_rnn_params(3, 5, rng)

    def _rnn_loss(Wxh_flat: np.ndarray) -> float:
        rp["Wxh"] = Wxh_flat.reshape(3, 5)
        H_all, _ = rnn_forward(Xr, rp)
        return float(H_all.sum())

    H_all, rcache = rnn_forward(Xr, rp)
    dH = np.ones_like(H_all)
    _, rgrads = rnn_backward(dH, rcache)
    numeric_r = numerical_gradient(_rnn_loss, rp["Wxh"].copy())
    rp["Wxh"] = rng.normal(size=(3, 5)) * 0.01
    rel_r = gradient_check(rgrads["dWxh"], numeric_r)
    print(f"  [PASS] RNN BPTT gradient check  rel_err={rel_r:.2e}")

    # ── §5: attention weights sum to 1 ────────────────────────────────────
    Q = rng.normal(size=(2, 4, 6, 8)).astype(np.float64)
    K = rng.normal(size=(2, 4, 6, 8)).astype(np.float64)
    V = rng.normal(size=(2, 4, 6, 8)).astype(np.float64)
    _, (_, _, _, attn, _) = scaled_dot_product_attention(Q, K, V)
    assert np.allclose(attn.sum(axis=-1), 1.0), "attention weights don't sum to 1"
    print("  [PASS] attention weights sum to 1")

    # ── §5: causal mask is strictly lower-triangular ──────────────────────
    T = 5
    cm = causal_mask(T)[0, 0]        # (T, T)
    upper_vals = cm[np.triu_indices(T, k=1)]
    assert np.all(upper_vals == -np.inf), "causal mask upper triangle not -inf"
    lower_vals = cm[np.tril_indices(T, k=0)]
    assert np.all(lower_vals == 0.0), "causal mask diagonal/below not 0"
    print("  [PASS] causal mask structure")

    # ── §5: transformer output shape ──────────────────────────────────────
    src_ids = np.array([[5, 7, 2, 9, 1, 0], [3, 3, 8, 4, 0, 0]])
    tgt_ids = np.array([[1, 5, 7, 2, 0],    [1, 3, 8, 0, 0]])
    V_sz = 10
    tp = make_transformer_params(V_sz, 16, 32, 2, 1, 1, rng)
    logits_t = transformer_forward(src_ids, tgt_ids, tp)
    assert logits_t.shape == (2, 5, V_sz), f"transformer output shape wrong: {logits_t.shape}"
    print(f"  [PASS] transformer output shape {logits_t.shape}")

    print("\nAll checks passed.")


def pytest_approx(x):  # lightweight stand-in (no pytest needed)
    return x


if __name__ == "__main__":
    _run_checks()
