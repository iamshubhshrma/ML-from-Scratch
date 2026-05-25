# §5 · Transformer (Encoder–Decoder)

The Transformer replaces recurrence with **attention**: every token
directly attends to every other token in a single matrix operation.
Long-range dependencies become as cheap as adjacent ones, and the
computation is fully parallelisable over the sequence length.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Token Embeddings](#2-token-embeddings)
3. [Positional Encoding](#3-positional-encoding)
4. [Attention Masks](#4-attention-masks)
5. [Scaled Dot-Product Attention](#5-scaled-dot-product-attention)
6. [Multi-Head Attention](#6-multi-head-attention)
7. [Layer Normalization](#7-layer-normalization)
8. [Position-wise Feed-Forward](#8-position-wise-feed-forward)
9. [Encoder Layer](#9-encoder-layer)
10. [Decoder Layer](#10-decoder-layer)
11. [Full Transformer Forward Pass](#11-full-transformer-forward-pass)
12. [Quick Reference](#12-quick-reference)

---

## 1. Architecture Overview

```
SOURCE TOKENS (N, T_src)          TARGET TOKENS (N, T_tgt)
        │                                   │
   Embedding + PE                      Embedding + PE
        │                                   │
        ▼                                   ▼
 ┌─────────────────┐          ┌──────────────────────────────────┐
 │  Encoder ×L     │          │  Decoder ×L                      │
 │                 │          │                                   │
 │ ┌─────────────┐ │          │ ┌──────────────────────────────┐ │
 │ │ Self-MHA    │ │          │ │ Masked Self-MHA              │ │
 │ └──────┬──────┘ │          │ │ (causal mask)                │ │
 │     Add&LN      │          │ └──────────────┬───────────────┘ │
 │ ┌─────────────┐ │          │             Add&LN               │
 │ │ FFN         │ │  memory  │ ┌──────────────────────────────┐ │
 │ └──────┬──────┘ │ ────────►│ │ Cross-MHA                    │ │
 │     Add&LN      │          │ │ (q=dec, k/v=encoder memory)  │ │
 └─────────┬───────┘          │ └──────────────┬───────────────┘ │
           │                  │             Add&LN               │
        memory                │ ┌──────────────────────────────┐ │
                              │ │ FFN                           │ │
                              │ └──────────────┬───────────────┘ │
                              │             Add&LN               │
                              └──────────────────────────────────┘
                                              │
                                       Linear W_out
                                              │
                                    logits (N, T_tgt, V)
```

**Key dimensions:**

| Symbol | Meaning |
|--------|---------|
| `N` | Batch size |
| `T_src`, `T_tgt` | Source / target sequence length |
| `d_model` | Embedding and hidden width |
| `d_k` | Per-head key/query dimension = `d_model // num_heads` |
| `d_ff` | Feed-forward inner dimension (typically 4 × d_model) |
| `V` | Vocabulary size |
| `L` | Number of encoder/decoder layers |

---

## 2. Token Embeddings

Integer token IDs are converted to dense vectors by a lookup table.

```python
def embedding(token_ids, W_emb):
    # token_ids: (N, T) int
    # W_emb:     (V, d_model)
    return W_emb[token_ids.astype(int)]   # (N, T, d_model)
```

This is just fancy indexing — `W_emb[token_ids]` selects row `id` for
each token. The embedding matrix `W_emb` is a parameter learned during
training (in nnscratch it's initialised randomly and updated via backprop).

```
V=5 vocabulary, d_model=4:
W_emb:            token_ids = [[2, 0, 3],    output:
  0: [0.1, 0.2, 0.3, 0.4]      [1, 3, 0]]   batch 0, pos 0: W_emb[2] = [0.9,...]
  1: [0.5, 0.6, 0.7, 0.8]                   batch 0, pos 1: W_emb[0] = [0.1,...]
  2: [0.9, 1.0, 1.1, 1.2]                   ...
  3: [1.3, 1.4, 1.5, 1.6]
  4: [1.7, 1.8, 1.9, 2.0]
```

---

## 3. Positional Encoding

Attention has no inherent sense of position — the output at each token
is invariant to permuting the other tokens (before adding PE). Positional
encoding injects position information by adding a fixed pattern to each
embedding.


```math
PE_{(pos,\; 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right)
```



```math
PE_{(pos,\; 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
```


### Why sinusoidal?

1. **Unique fingerprint**: every position gets a different vector.
2. **Relative positions**: $PE_{pos+k}$ is a linear function of $PE_{pos}$
   (due to sin/cos angle-sum identities), so the model can learn to attend
   to "the token 3 positions back" by learning appropriate attention weights.
3. **Extrapolation**: the model can handle sequences longer than those seen
   in training (unlike learned positional embeddings).

### Implementation

```python
def positional_encoding(T, d_model):
    pos = np.arange(T)[:, None]                     # (T, 1)
    i   = np.arange(d_model)[None, :]               # (1, d_model)

    angles = pos / 10000.0 ** (2 * (i // 2) / d_model)
    #          ↑ freq decreases for higher dims:
    #            dim 0,1 oscillates fast (period 2π)
    #            dim d-2,d-1 oscillates slowly (period ~62832)

    pe = np.where(i % 2 == 0, np.sin(angles), np.cos(angles))
    #              even dims → sin,  odd dims → cos

    return pe[None, :, :]    # (1, T, d_model) — broadcastable over batch
```

### Visualised (schematic)

```
dim:  0   1   2   3   4   5  ...
pos
 0:  sin cos sin cos sin cos ...
 1:  sin cos sin cos sin cos ...   ← slightly different angles
 2:  sin cos sin cos sin cos ...
 .
 T:  sin cos sin cos sin cos ...

dim 0 oscillates fast (~1 radian per position)
dim d oscillates very slowly (~1/10000 radian per position)
→ each row (position) has a unique binary-like encoding
```

---

## 4. Attention Masks

Masks prevent certain tokens from attending to certain other tokens.
They are added to raw attention scores **before softmax**; positions
with $-\infty$ score get weight $\approx 0$ after softmax.

### Causal (look-ahead) mask

Used in the **decoder self-attention** to enforce autoregressive generation:
position $i$ can only attend to positions $j \le i$.


```math
M_{ij} = \begin{cases}-\infty & j > i \\ 0 & j \le i\end{cases}
```


```python
def causal_mask(T):
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    # np.triu with k=1 keeps upper triangle (diagonal excluded)
    return mask[None, None, :, :]    # (1, 1, T, T) broadcastable
```

```
T=4 causal mask:
     attend to:  j=0  j=1  j=2  j=3
  i=0 (pos 0):  [ 0  -inf -inf -inf ]   can only see itself
  i=1 (pos 1):  [ 0    0  -inf -inf ]   can see 0 and 1
  i=2 (pos 2):  [ 0    0    0  -inf ]
  i=3 (pos 3):  [ 0    0    0    0  ]   can see all previous
```

### Padding mask

Used to zero out attention to `<pad>` tokens in the key dimension.

```python
def padding_mask(token_ids, pad_id=0):
    mask = np.where(token_ids == pad_id, -np.inf, 0.0)
    return mask[:, None, None, :]    # (N, 1, 1, T) broadcastable
```

```
token_ids = [[5, 7, 2, 0, 0]]   (0 = <pad>)
padding_mask: [[[ 0  0  0  -inf  -inf ]]]
→ attention to positions 3 and 4 is blocked
```

---

## 5. Scaled Dot-Product Attention

The core attention mechanism:


```math
\text{Attention}(Q,\, K,\, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
```


**Intuition — a database query:**

| Term | Analogy | Role |
|------|---------|------|
| $Q$ (Query) | What am I looking for? | Current token asks a question |
| $K$ (Key) | What do I contain? | Each token advertises its content |
| $V$ (Value) | What do I return? | The actual information transferred |
| $QK^\top$ | Relevance score | How well each key answers the query |
| softmax | Probability weights | Which tokens to attend to |
| $\cdot V$ | Weighted sum | Retrieve information proportionally |

### The scaling factor $\sqrt{d_k}$

Without scaling, the dot products $QK^\top$ can become large when `d_k`
is large. Large values push softmax into its saturated regime where
gradients vanish.

**Why the dot product grows:** if $Q, K$ have entries $\sim \mathcal{N}(0,1)$,
then $Q \cdot K = \sum_{i=1}^{d_k} Q_i K_i$ has variance $d_k$.
Dividing by $\sqrt{d_k}$ restores variance to 1.

### Numerically stable softmax over masked scores

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-2, -1) / np.sqrt(d_k)   # (N, h, T_q, T_k)
    if mask is not None:
        scores = scores + mask                          # add 0 or -inf

    # Stable softmax: subtract max (ignoring -inf positions)
    finite_max = np.where(np.isfinite(scores), scores, -np.inf).max(
        axis=-1, keepdims=True
    )
    exp_s = np.exp(scores - finite_max)
    exp_s = np.where(np.isfinite(scores), exp_s, 0.0)  # -inf → 0 weight
    attn  = exp_s / (exp_s.sum(axis=-1, keepdims=True) + 1e-12)

    out = attn @ V    # (N, h, T_q, d_k)
    return out, (Q, K, V, attn, mask)
```

**Shape trace:**

```
Q: (N, h, T_q, d_k)
K: (N, h, T_k, d_k)   swapaxes(-2,-1) →  (N, h, d_k, T_k)
scores = Q @ K.T:      (N, h, T_q, T_k)
attn (after softmax):  (N, h, T_q, T_k)   ← rows sum to 1
V:  (N, h, T_k, d_k)
out = attn @ V:        (N, h, T_q, d_k)   ← same shape as Q
```

---

## 6. Multi-Head Attention

Instead of one attention function, we project $Q, K, V$ into $h$
sub-spaces of size $d_k = d_\text{model}/h$ and run attention in parallel.
Each head can specialise in a different type of relationship.

```
  x_q (N, T_q, d_model)
        │  Wq (d_model, d_model)
        ▼
   Q (N, T_q, d_model)
        │  reshape + transpose
        ▼
  ┌──────────────────────────────────────────┐
  │ head 0: Q₀ (N,T_q,d_k)  K₀  V₀ → attn₀ │
  │ head 1: Q₁ (N,T_q,d_k)  K₁  V₁ → attn₁ │
  │   ...                                     │
  │ head h-1:                  → attn_{h-1}  │
  └──────────────────────────────────────────┘
        │  concat + reshape
        ▼
  merged (N, T_q, d_model)
        │  Wo (d_model, d_model)
        ▼
  out (N, T_q, d_model)
```

### Implementation walkthrough

```python
def multi_head_attention(x_q, x_kv, params, mask=None):
    Wq, Wk, Wv, Wo = params["Wq"], params["Wk"], params["Wv"], params["Wo"]
    num_heads = params["num_heads"]
    N, T_q, d_model = x_q.shape
    _, T_k, _ = x_kv.shape
    d_k = d_model // num_heads

    # 1. Linear projections
    Q = x_q  @ Wq     # (N, T_q, d_model)
    K = x_kv @ Wk     # (N, T_k, d_model)
    V = x_kv @ Wv

    # 2. Split into heads: (N, T, d_model) → (N, heads, T, d_k)
    Q = Q.reshape(N, T_q, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(N, T_k, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(N, T_k, num_heads, d_k).transpose(0, 2, 1, 3)

    # 3. Attention (all heads simultaneously)
    attn_out, attn_cache = scaled_dot_product_attention(Q, K, V, mask)

    # 4. Merge heads: (N, heads, T_q, d_k) → (N, T_q, d_model)
    merged = attn_out.transpose(0, 2, 1, 3).reshape(N, T_q, d_model)

    # 5. Output projection
    out = merged @ Wo

    return out, (x_q, x_kv, params, attn_cache, merged)
```

**Self-attention vs cross-attention:**
- Self-attention: `x_q = x_kv` — every token queries all others in the same sequence.
- Cross-attention: `x_q` = decoder state, `x_kv` = encoder memory — decoder queries encoder.

---

## 7. Layer Normalization


```math
\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta
```


where $\mu$ and $\sigma^2$ are computed over the **feature** (last) dimension,
independently for each token position.

### Layer Norm vs Batch Norm

```
Batch Norm normalises over:   (N, features) ← across the batch
Layer Norm normalises over:   (..., d_model) ← across features, per token

For sequences this matters: batch sizes for sequences can be 1 at inference,
making Batch Norm unstable. Layer Norm works for batch_size=1.
```

### Implementation

```python
def layer_norm(x, params, eps=1e-5):
    mu  = x.mean(axis=-1, keepdims=True)   # per-token mean
    var = x.var(axis=-1, keepdims=True)    # per-token variance
    x_hat = (x - mu) / np.sqrt(var + eps)  # normalise

    out = params["gamma"] * x_hat + params["beta"]   # scale and shift
    return out, (x_hat, var, eps, params)
```

**`gamma` and `beta`** start as ones and zeros (no-op) and are learned.

### Backward

The LN backward uses a compact closed-form formula. Let $N = d_\text{model}$:


```math
\frac{\partial L}{\partial x} = \frac{1}{N \cdot \text{std}} \left[ N \cdot \frac{\partial L}{\partial \hat{x}} - \sum_j \frac{\partial L}{\partial \hat{x}_j} - \hat{x} \cdot \sum_j \frac{\partial L}{\partial \hat{x}_j} \cdot \hat{x}_j \right]
```


```python
def layer_norm_backward(dout, cache):
    x_hat, var, eps, params = cache
    gamma = params["gamma"]
    N   = x_hat.shape[-1]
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
```

---

## 8. Position-wise Feed-Forward


```math
\text{FFN}(x) = \text{ReLU}(x \cdot W_1 + b_1) \cdot W_2 + b_2
```


Applied **identically** to each token position — there is no mixing
across positions in this sublayer (that happens in attention).

```
   x (N, T, d_model)
    │  W1 (d_model, d_ff)        d_ff is typically 4 × d_model
    ▼
   h (N, T, d_ff)   ← d_ff can be much larger than d_model
    │  ReLU
    ▼
   h_act (N, T, d_ff)
    │  W2 (d_ff, d_model)
    ▼
   out (N, T, d_model)
```

```python
def feed_forward(x, params):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    h   = np.maximum(0.0, x @ W1 + b1)   # ReLU activation
    out = h @ W2 + b2
    return out, (x, h, params)
```

The FFN introduces non-linearity **per-token** after attention has mixed
information across positions.

---

## 9. Encoder Layer

One encoder layer applies two sublayers, each followed by a residual
connection and layer normalisation (Add & LN):

```
 Input x (N, T_src, d_model)
    │
    ├──────── (residual) ────────────────────────────────┐
    │                                                     │
    ▼                                                     │
 Self-MHA (x attends to x)                               │
    │                                                     │
    └──────────────────────────────────────────────────►Add
                                                         │
                                                      Layer Norm
                                                         │  x2_ln
    ┌──────── (residual) ─────────────────────────────── │
    │                                                     │
    ▼                                                     │
 FFN (position-wise)                                      │
    │                                                     │
    └──────────────────────────────────────────────────►Add
                                                         │
                                                      Layer Norm
                                                         │
                                                     Output (N, T_src, d_model)
```

```python
def encoder_layer(x, params, src_mask=None):
    # Sublayer 1: Self-attention
    mha_out, _ = multi_head_attention(x, x, params["mha"], src_mask)
    x2 = x + mha_out                          # residual connection
    x2_ln, _ = layer_norm(x2, params["ln1"]) # layer norm

    # Sublayer 2: Feed-forward
    ff_out, _ = feed_forward(x2_ln, params["ffn"])
    x3 = x2_ln + ff_out                       # residual connection
    out, _ = layer_norm(x3, params["ln2"])    # layer norm

    return out, (x, ...)
```

**Why residual connections?**
They let gradients flow directly from output to input without passing
through the sublayers. This enables training very deep networks (dozens
of layers) without vanishing gradients.

---

## 10. Decoder Layer

The decoder has **three** sublayers:

```
 Input x (N, T_tgt, d_model)          encoder memory (N, T_src, d_model)
    │                                                │
    ├──── residual ────────────────────┐             │
    ▼                                  │             │
 Masked Self-MHA                       │             │
 (causal mask — can't see future)      │             │
    │                                  │             │
    └─────────────────────────────►Add             │
                                   LN  → x2_ln     │
    ├──── residual ─────────────────────┐           │
    ▼                                   │           │
 Cross-MHA                              │           │
 (q = x2_ln, k/v = memory) ◄───────────┼───────────┘
    │                                   │
    └──────────────────────────────►Add
                                   LN  → x3_ln
    ├──── residual ─────────────────────┐
    ▼                                   │
 FFN                                    │
    │                                   │
    └──────────────────────────────►Add
                                   LN
                                    │
                              Output (N, T_tgt, d_model)
```

```python
def decoder_layer(x, memory, params, tgt_mask=None, src_mask=None):
    # Sublayer 1: Masked self-attention (causal)
    self_out, _ = multi_head_attention(x, x, params["self_mha"], tgt_mask)
    x2 = x + self_out
    x2_ln, _ = layer_norm(x2, params["ln1"])

    # Sublayer 2: Cross-attention to encoder
    cross_out, _ = multi_head_attention(x2_ln, memory, params["cross_mha"], src_mask)
    x3 = x2_ln + cross_out
    x3_ln, _ = layer_norm(x3, params["ln2"])

    # Sublayer 3: Feed-forward
    ff_out, _ = feed_forward(x3_ln, params["ffn"])
    x4 = x3_ln + ff_out
    out, _ = layer_norm(x4, params["ln3"])

    return out, (...)
```

**Which mask goes where:**

| Sublayer | Mask used | Reason |
|----------|-----------|--------|
| Decoder self-attn | `causal_mask(T_tgt)` | Can't peek at future target tokens |
| Cross-attention | `padding_mask(src)` | Ignore `<pad>` source tokens |
| Encoder self-attn | `padding_mask(src)` | Ignore `<pad>` source tokens |

---

## 11. Full Transformer Forward Pass

```python
def transformer_forward(src, tgt, params, pad_id=0):
    N, T_src = src.shape
    _, T_tgt = tgt.shape
    W_emb   = params["W_emb"]
    d_model = W_emb.shape[1]

    # Build masks once
    src_pad = padding_mask(src, pad_id)   # (N, 1, 1, T_src)
    tgt_cau = causal_mask(T_tgt)          # (1, 1, T_tgt, T_tgt)

    # ── Encoder ──────────────────────────────────────────────────
    enc = embedding(src, W_emb) + positional_encoding(T_src, d_model)
    for enc_p in params["enc_layers"]:
        enc, _ = encoder_layer(enc, enc_p, src_pad)

    # ── Decoder ──────────────────────────────────────────────────
    dec = embedding(tgt, W_emb) + positional_encoding(T_tgt, d_model)
    for dec_p in params["dec_layers"]:
        dec, _ = decoder_layer(dec, enc, dec_p, tgt_cau, src_pad)

    return dec @ params["W_out"]    # (N, T_tgt, V)
```

### Quick-start

```python
import sys; sys.path.insert(0, "..")
import nnscratch as nn
import numpy as np

rng = nn.seed_rng(0)

# Build a tiny Transformer: vocab=20, d=16, 2 heads, d_ff=32, 1 enc+dec layer
params = nn.make_transformer_params(
    vocab_size=20, d_model=16, d_ff=32, num_heads=2,
    num_enc_layers=1, num_dec_layers=1, rng=rng,
)

src = np.array([[5, 7, 2, 9, 0, 0],    # 0 = <pad>
                [3, 3, 8, 4, 1, 0]])    # shape (2, 6)

tgt = np.array([[1, 5, 7, 2, 0],       # 1 = <bos>
                [1, 3, 8, 0, 0]])       # shape (2, 5)

logits = nn.transformer_forward(src, tgt, params)
print(logits.shape)    # (2, 5, 20) — logits for each target position
```

---

## 12. Quick Reference

### Functions

| Function | Signature | Input → Output |
|----------|-----------|----------------|
| `embedding` | `(token_ids, W_emb)` | `(N,T)` → `(N,T,d)` |
| `positional_encoding` | `(T, d_model)` | → `(1,T,d)` |
| `causal_mask` | `(T)` | → `(1,1,T,T)` |
| `padding_mask` | `(token_ids, pad_id=0)` | `(N,T)` → `(N,1,1,T)` |
| `scaled_dot_product_attention` | `(Q,K,V,mask=None)` | `(N,h,T,d_k)` → same |
| `multi_head_attention` | `(x_q,x_kv,params,mask=None)` | `(N,T,d)` → same |
| `layer_norm` | `(x, params, eps=1e-5)` | `(...,d)` → same |
| `layer_norm_backward` | `(dout, cache)` | → `(dx, {dgamma,dbeta})` |
| `feed_forward` | `(x, params)` | `(...,d)` → same |
| `feed_forward_backward` | `(dout, cache)` | → `(dx, {dW1,db1,dW2,db2})` |
| `encoder_layer` | `(x, params, src_mask=None)` | `(N,T_src,d)` → same |
| `decoder_layer` | `(x,memory,params,tgt_mask,src_mask)` | `(N,T_tgt,d)` → same |
| `transformer_forward` | `(src,tgt,params,pad_id=0)` | `(N,T_src),(N,T_tgt)` → `(N,T_tgt,V)` |
| `make_transformer_params` | `(vocab,d,d_ff,heads,L_enc,L_dec,rng)` | → nested param dict |

### Parameter dict structure

```
params = {
  "W_emb":     (V, d_model),
  "enc_layers": [
    {
      "mha": {"Wq","Wk","Wv","Wo": (d,d), "num_heads": int},
      "ln1": {"gamma":(d,), "beta":(d,)},
      "ffn": {"W1":(d,d_ff), "b1":(d_ff,), "W2":(d_ff,d), "b2":(d,)},
      "ln2": {"gamma":(d,), "beta":(d,)},
    }, ...
  ],
  "dec_layers": [
    {
      "self_mha":  {...},   ← masked self-attention
      "cross_mha": {...},   ← cross-attention
      "ln1", "ln2", "ln3": {...},
      "ffn": {...},
    }, ...
  ],
  "W_out": (d_model, V),
}
```

### Common pitfalls

| Mistake | Effect | Fix |
|---------|--------|-----|
| Forget causal mask in decoder self-attn | Model can "see the future" — artificially high training accuracy | Pass `causal_mask(T_tgt)` as `tgt_mask` |
| Forget padding mask | Attention polluted by `<pad>` tokens | Pass `padding_mask(src)` as `src_mask` |
| `d_model` not divisible by `num_heads` | `AssertionError` in `make_mha_params` | Ensure `d_model % num_heads == 0` |
| Softmax on raw large logits in attention | NaN scores from overflow | Always apply `/ np.sqrt(d_k)` before softmax |
| Wrong src/tgt mask assignment | Decoder can't see encoder or sees wrong positions | src_mask for cross-attn; causal for decoder self-attn |
