"""
§5 Transformer (Encoder–Decoder)
──────────────────────────────────
Building blocks and the full encoder–decoder forward pass.

Architecture:
  ENCODER:  embed(src)+pos → [MHA(self) → +&LN → FFN → +&LN] ×L → memory
  DECODER:  embed(tgt)+pos → [masked MHA(self) → +&LN
                               → cross-MHA(q=dec,kv=memory) → +&LN
                               → FFN → +&LN] ×L → linear → logits

Key dimensions:
  d_model  embedding/hidden width
  d_k      per-head key/query dim = d_model // num_heads
  V        vocabulary size
  T        sequence length

Masking:
  Padding mask   : zeros attention to <pad> positions (additive −inf)
  Causal mask    : decoder self-attn upper triangle set to −inf
                   (position i may only attend to j ≤ i)

Input : integer token ids (N, T) → Output : logits (N, T_tgt, V)
"""
from __future__ import annotations
import numpy as np


# ═══════════════════════════════════════════════════════════════
#  Embedding
# ═══════════════════════════════════════════════════════════════

def embedding(token_ids: np.ndarray, W_emb: np.ndarray) -> np.ndarray:
    """
    Look up token embeddings.

    token_ids : (N, T) int32
    W_emb     : (V, d_model)
    Returns   : (N, T, d_model)
    """
    if token_ids.ndim != 2:
        raise ValueError(f"token_ids must be 2-D (N, T), got {token_ids.ndim}-D")
    return W_emb[token_ids.astype(int)]


# ═══════════════════════════════════════════════════════════════
#  Positional encoding (sinusoidal, fixed)
# ═══════════════════════════════════════════════════════════════

def positional_encoding(T: int, d_model: int) -> np.ndarray:
    """
    Sinusoidal positional encoding.

    PE[pos, 2i]   = sin(pos / 10000^{2i/d})
    PE[pos, 2i+1] = cos(pos / 10000^{2i/d})

    The alternating sin/cos pattern gives each position a unique fingerprint
    while allowing relative-position information to be extracted via dot products.

    Returns: (1, T, d_model)  — broadcastable over batch N.
    """
    pos = np.arange(T)[:, None]                         # (T, 1)
    i   = np.arange(d_model)[None, :]                   # (1, d_model)
    angles = pos / 10000.0 ** (2 * (i // 2) / d_model)
    pe = np.where(i % 2 == 0, np.sin(angles), np.cos(angles))
    return pe[None, :, :]                                # (1, T, d_model)


# ═══════════════════════════════════════════════════════════════
#  Attention masks
# ═══════════════════════════════════════════════════════════════

def causal_mask(T: int) -> np.ndarray:
    """
    Look-ahead (causal) mask.

    Upper triangle = −inf so that position i cannot attend to j > i.
    Diagonal and below = 0 (no effect on scores).

    Returns: (1, 1, T, T) — broadcastable over (N, num_heads, T, T).
    """
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    return mask[None, None, :, :]


def padding_mask(token_ids: np.ndarray, pad_id: int = 0) -> np.ndarray:
    """
    Padding mask: <pad> key positions receive −inf before softmax.

    token_ids : (N, T)
    Returns   : (N, 1, 1, T) — broadcastable over (N, heads, T_q, T_k).
    """
    mask = np.where(token_ids == pad_id, -np.inf, 0.0)
    return mask[:, None, None, :]


# ═══════════════════════════════════════════════════════════════
#  Scaled dot-product attention
# ═══════════════════════════════════════════════════════════════

def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k  +  mask ) · V

    The √d_k scaling prevents dot products from growing large (which
    would push softmax into saturation and kill gradients).

    Q, K, V : (N, heads, T, d_k)
    mask    : additive mask (0 or −inf), broadcastable to (N, heads, T_q, T_k)
    Returns : (out: (N, heads, T_q, d_k), cache)
    """
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-2, -1) / np.sqrt(d_k)     # (N, heads, T_q, T_k)
    if mask is not None:
        scores = scores + mask

    # Numerically stable softmax over key axis
    scores_shifted = scores - np.where(np.isfinite(scores), scores, -np.inf).max(
        axis=-1, keepdims=True
    )
    exp_s = np.exp(scores_shifted)
    exp_s = np.where(np.isfinite(scores), exp_s, 0.0)  # zero out −inf positions
    attn = exp_s / (exp_s.sum(axis=-1, keepdims=True) + 1e-12)

    out = attn @ V                                       # (N, heads, T_q, d_k)
    return out, (Q, K, V, attn, mask)


# ═══════════════════════════════════════════════════════════════
#  Multi-head attention
# ═══════════════════════════════════════════════════════════════

def make_mha_params(
    d_model: int,
    num_heads: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict[str, np.ndarray]:
    assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    return {
        "Wq": rng.normal(0.0, scale, (d_model, d_model)),
        "Wk": rng.normal(0.0, scale, (d_model, d_model)),
        "Wv": rng.normal(0.0, scale, (d_model, d_model)),
        "Wo": rng.normal(0.0, scale, (d_model, d_model)),
        "num_heads": num_heads,
    }


def multi_head_attention(
    x_q: np.ndarray,
    x_kv: np.ndarray,
    params: dict,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    Multi-head attention.

    For self-attention  : x_q == x_kv  (same tensor)
    For cross-attention : x_q = decoder state, x_kv = encoder memory

    Steps:
      1. Project: Q = x_q·Wq,  K = x_kv·Wk,  V = x_kv·Wv
      2. Split into num_heads, compute per-head attention
      3. Concatenate heads, apply output projection Wo

    x_q, x_kv : (N, T, d_model)
    params     : {"Wq","Wk","Wv","Wo": (d_model, d_model), "num_heads": int}
    Returns    : (out: (N, T_q, d_model), cache)
    """
    Wq, Wk, Wv, Wo = params["Wq"], params["Wk"], params["Wv"], params["Wo"]
    num_heads = params["num_heads"]
    N, T_q, d_model = x_q.shape
    _, T_k, _ = x_kv.shape
    d_k = d_model // num_heads

    Q = x_q  @ Wq                                           # (N, T_q, d_model)
    K = x_kv @ Wk                                           # (N, T_k, d_model)
    V = x_kv @ Wv

    # (N, T, d_model) → (N, heads, T, d_k)
    Q = Q.reshape(N, T_q, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(N, T_k, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(N, T_k, num_heads, d_k).transpose(0, 2, 1, 3)

    attn_out, attn_cache = scaled_dot_product_attention(Q, K, V, mask)

    # (N, heads, T_q, d_k) → (N, T_q, d_model)
    merged = attn_out.transpose(0, 2, 1, 3).reshape(N, T_q, d_model)
    out = merged @ Wo

    return out, (x_q, x_kv, params, attn_cache, merged)


# ═══════════════════════════════════════════════════════════════
#  Layer normalization
# ═══════════════════════════════════════════════════════════════

def make_ln_params(d_model: int) -> dict[str, np.ndarray]:
    return {"gamma": np.ones(d_model), "beta": np.zeros(d_model)}


def layer_norm(
    x: np.ndarray,
    params: dict[str, np.ndarray],
    eps: float = 1e-5,
) -> tuple[np.ndarray, tuple]:
    """
    Layer normalization over the last (feature) dimension.

    LN(x) = γ · (x − μ) / √(σ² + ε) + β

    μ and σ² are computed per token (not per batch), so each position
    is independently normalized.

    x      : (..., d_model)
    params : {"gamma": (d_model,), "beta": (d_model,)}
    Returns: (out, cache)
    """
    mu  = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mu) / np.sqrt(var + eps)
    out = params["gamma"] * x_hat + params["beta"]
    return out, (x_hat, var, eps, params)


def layer_norm_backward(
    dout: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Backward through layer_norm.

    Uses the simplified form of the LN backward derived via chain rule:
      dx = (1/(N·std)) · (N·dx_hat − Σ dx_hat − x_hat · Σ(dx_hat·x_hat))
    where N = d_model and std = √(var + ε).
    """
    x_hat, var, eps, params = cache
    gamma = params["gamma"]
    N = x_hat.shape[-1]
    std = np.sqrt(var + eps)

    dgamma = (dout * x_hat).sum(axis=tuple(range(dout.ndim - 1)))
    dbeta  = dout.sum(axis=tuple(range(dout.ndim - 1)))

    dx_hat = dout * gamma
    dx = (1.0 / (N * std)) * (
        N * dx_hat
        - dx_hat.sum(axis=-1, keepdims=True)
        - x_hat * (dx_hat * x_hat).sum(axis=-1, keepdims=True)
    )
    return dx, {"dgamma": dgamma, "dbeta": dbeta}


# ═══════════════════════════════════════════════════════════════
#  Position-wise feed-forward
# ═══════════════════════════════════════════════════════════════

def make_ff_params(
    d_model: int,
    d_ff: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict[str, np.ndarray]:
    return {
        "W1": rng.normal(0.0, scale, (d_model, d_ff)),
        "b1": np.zeros(d_ff),
        "W2": rng.normal(0.0, scale, (d_ff, d_model)),
        "b2": np.zeros(d_model),
    }


def feed_forward(
    x: np.ndarray,
    params: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple]:
    """
    Position-wise feed-forward sublayer.

    FFN(x) = ReLU(x · W1 + b1) · W2 + b2

    Applied independently to each position — the same W1, W2 for every
    token position, but no mixing across positions.

    x      : (..., d_model)  — e.g. (N, T, d_model)
    params : {"W1":(d_model,d_ff), "b1":(d_ff,), "W2":(d_ff,d_model), "b2":(d_model,)}
    Returns: (out: same shape as x, cache)
    """
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    h = np.maximum(0.0, x @ W1 + b1)   # ReLU hidden layer (d_ff wide)
    out = h @ W2 + b2
    return out, (x, h, params)


def feed_forward_backward(
    dout: np.ndarray,
    cache: tuple,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Backward through feed_forward."""
    x, h, params = cache
    W1, W2 = params["W1"], params["W2"]
    d_model, d_ff = W1.shape

    # Flatten all non-feature dims for matmuls, restore at the end
    dout_2d = dout.reshape(-1, d_model)
    h_2d    = h.reshape(-1, d_ff)
    x_2d    = x.reshape(-1, d_model)

    dW2 = h_2d.T @ dout_2d
    db2 = dout_2d.sum(axis=0)
    dh  = (dout_2d @ W2.T).reshape(h.shape)
    dh_pre = dh * (h > 0)               # ReLU backward
    dh_pre_2d = dh_pre.reshape(-1, d_ff)
    dW1 = x_2d.T @ dh_pre_2d
    db1 = dh_pre_2d.sum(axis=0)
    dx  = (dh_pre_2d @ W1.T).reshape(x.shape)

    return dx, {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


# ═══════════════════════════════════════════════════════════════
#  Encoder layer
# ═══════════════════════════════════════════════════════════════

def encoder_layer(
    x: np.ndarray,
    params: dict,
    src_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    One Transformer encoder layer.

    x → MHA(self-attn) → residual+LN → FFN → residual+LN → out

    params keys: "mha", "ln1", "ffn", "ln2"
    x       : (N, T_src, d_model)
    Returns : (out: same shape, cache)
    """
    mha_out, mha_cache = multi_head_attention(x, x, params["mha"], src_mask)
    x2 = x + mha_out
    x2_ln, ln1_cache = layer_norm(x2, params["ln1"])

    ff_out, ff_cache = feed_forward(x2_ln, params["ffn"])
    x3 = x2_ln + ff_out
    out, ln2_cache = layer_norm(x3, params["ln2"])

    return out, (x, mha_cache, ln1_cache, ff_cache, ln2_cache, params)


def make_encoder_layer_params(
    d_model: int,
    num_heads: int,
    d_ff: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict:
    return {
        "mha": make_mha_params(d_model, num_heads, rng, scale),
        "ln1": make_ln_params(d_model),
        "ffn": make_ff_params(d_model, d_ff, rng, scale),
        "ln2": make_ln_params(d_model),
    }


# ═══════════════════════════════════════════════════════════════
#  Decoder layer
# ═══════════════════════════════════════════════════════════════

def decoder_layer(
    x: np.ndarray,
    memory: np.ndarray,
    params: dict,
    tgt_mask: np.ndarray | None = None,
    src_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """
    One Transformer decoder layer.

    x → masked-MHA(self) → residual+LN
      → cross-MHA(q=x, kv=memory) → residual+LN
      → FFN → residual+LN → out

    Causal mask (tgt_mask) prevents position i from attending to j > i.

    x      : (N, T_tgt, d_model)
    memory : (N, T_src, d_model) from encoder stack
    params keys: "self_mha", "cross_mha", "ln1", "ln2", "ffn", "ln3"
    Returns: (out: (N, T_tgt, d_model), cache)
    """
    # Masked self-attention
    self_out, self_cache = multi_head_attention(x, x, params["self_mha"], tgt_mask)
    x2 = x + self_out
    x2_ln, ln1_cache = layer_norm(x2, params["ln1"])

    # Cross-attention to encoder output
    cross_out, cross_cache = multi_head_attention(
        x2_ln, memory, params["cross_mha"], src_mask
    )
    x3 = x2_ln + cross_out
    x3_ln, ln2_cache = layer_norm(x3, params["ln2"])

    # Feed-forward
    ff_out, ff_cache = feed_forward(x3_ln, params["ffn"])
    x4 = x3_ln + ff_out
    out, ln3_cache = layer_norm(x4, params["ln3"])

    return out, (
        x, memory, self_cache, ln1_cache,
        cross_cache, ln2_cache, ff_cache, ln3_cache, params,
    )


def make_decoder_layer_params(
    d_model: int,
    num_heads: int,
    d_ff: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict:
    return {
        "self_mha":  make_mha_params(d_model, num_heads, rng, scale),
        "cross_mha": make_mha_params(d_model, num_heads, rng, scale),
        "ln1": make_ln_params(d_model),
        "ln2": make_ln_params(d_model),
        "ffn": make_ff_params(d_model, d_ff, rng, scale),
        "ln3": make_ln_params(d_model),
    }


# ═══════════════════════════════════════════════════════════════
#  Full Transformer
# ═══════════════════════════════════════════════════════════════

def make_transformer_params(
    vocab_size: int,
    d_model: int,
    d_ff: int,
    num_heads: int,
    num_enc_layers: int,
    num_dec_layers: int,
    rng: np.random.Generator,
    scale: float = 0.01,
) -> dict:
    """Build a complete parameter dict for transformer_forward."""
    return {
        "W_emb": rng.normal(0.0, scale, (vocab_size, d_model)),
        "enc_layers": [
            make_encoder_layer_params(d_model, num_heads, d_ff, rng, scale)
            for _ in range(num_enc_layers)
        ],
        "dec_layers": [
            make_decoder_layer_params(d_model, num_heads, d_ff, rng, scale)
            for _ in range(num_dec_layers)
        ],
        "W_out": rng.normal(0.0, scale, (d_model, vocab_size)),
    }


def transformer_forward(
    src: np.ndarray,
    tgt: np.ndarray,
    params: dict,
    pad_id: int = 0,
) -> np.ndarray:
    """
    Full encoder–decoder Transformer forward pass.

    src    : (N, T_src) int token ids
    tgt    : (N, T_tgt) int token ids  (teacher-forced; shifted right at call site)
    params : built by make_transformer_params
    Returns: logits (N, T_tgt, V)

    Masking applied automatically:
      - padding mask on encoder self-attn and decoder cross-attn
      - causal mask on decoder self-attn
    """
    N, T_src = src.shape
    _, T_tgt = tgt.shape
    W_emb   = params["W_emb"]
    d_model = W_emb.shape[1]

    src_pad = padding_mask(src, pad_id)         # (N,1,1,T_src)
    tgt_cau = causal_mask(T_tgt)                # (1,1,T_tgt,T_tgt)

    # ── Encoder ──────────────────────────────────────────────
    enc = embedding(src, W_emb) + positional_encoding(T_src, d_model)
    for enc_p in params["enc_layers"]:
        enc, _ = encoder_layer(enc, enc_p, src_pad)

    # ── Decoder ──────────────────────────────────────────────
    dec = embedding(tgt, W_emb) + positional_encoding(T_tgt, d_model)
    for dec_p in params["dec_layers"]:
        dec, _ = decoder_layer(dec, enc, dec_p, tgt_cau, src_pad)

    return dec @ params["W_out"]                # (N, T_tgt, V)
