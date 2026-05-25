# §2 · Multi-Layer Perceptron (MLP)

The MLP is the foundational architecture: dense (affine) layers
composed with ReLU activations, trained via backpropagation and SGD.

Every concept here — forward pass, cache, backward pass, optimizer step —
appears in exactly the same shape in CNN, RNN, and Transformer.
Learn it here once; recognise it everywhere.

---

## Table of Contents

1. [The Dense Layer](#1-the-dense-layer)
2. [Forward Pass](#2-forward-pass)
3. [Backward Pass (Backpropagation)](#3-backward-pass-backpropagation)
4. [Stacking Layers: mlp\_forward](#4-stacking-layers-mlp_forward)
5. [Backward Through the Stack: mlp\_backward](#5-backward-through-the-stack-mlp_backward)
6. [SGD Optimizer](#6-sgd-optimizer)
7. [End-to-End Training Loop](#7-end-to-end-training-loop)
8. [Quick Reference](#8-quick-reference)

---

## 1. The Dense Layer

A dense (fully-connected) layer applies an **affine transformation**:
every output neuron is connected to every input neuron.

```
                        Input x (D_in features)
                        ●  ●  ●  ●  ●
                       ╱╲ ╱╲ ╱╲ ╱╲ ╱╲
                      ╱  X  X  X  X  ╲     ← every connection has a weight
                     ●    ●    ●    ●       Output (D_out neurons)
```

**Parameters:**

```python
params = {
    "W": ndarray(D_in, D_out),   # weight matrix
    "b": ndarray(D_out,),        # bias vector
}
```

Initialised with:

```python
def make_dense_params(d_in, d_out, rng, scale=0.01):
    return {
        "W": rng.normal(0.0, scale, (d_in, d_out)),  # small random
        "b": np.zeros(d_out),                          # zeros
    }
```

---

## 2. Forward Pass


```math
Z = X \cdot W + b
```


| Variable | Shape | Description |
|----------|-------|-------------|
| $X$ | $(N, D_{in})$ | Input batch — $N$ samples, $D_{in}$ features each |
| $W$ | $(D_{in}, D_{out})$ | Weight matrix |
| $b$ | $(D_{out},)$ | Bias (broadcasts over $N$) |
| $Z$ | $(N, D_{out})$ | Output before activation |

The matrix multiply `X @ W` computes all $N$ output rows simultaneously —
no Python loop over samples.

```
X: (4, 3) @ W: (3, 5) + b: (5,) = Z: (4, 5)

 sample 1: [x₁₁ x₁₂ x₁₃] ─┐
 sample 2: [x₂₁ x₂₂ x₂₃] ─┤─ matmul ─► [z₁ z₂ z₃ z₄ z₅]  per sample
 sample 3: [x₃₁ x₃₂ x₃₃] ─┤
 sample 4: [x₄₁ x₄₂ x₄₃] ─┘
```

### Implementation

```python
def dense_forward(X, params):
    if X.ndim != 2:
        raise ValueError(...)
    W, b = params["W"], params["b"]
    Z = X @ W + b           # (N, D_in) @ (D_in, D_out) → (N, D_out)
    return Z, (X, params)   # ← cache X and params for backward
```

**Why save both `X` and `params` in the cache?**
- `X` is needed to compute `dW = Xᵀ · dZ`
- `params["W"]` is needed to compute `dX = dZ · Wᵀ`
Neither can be recovered from the output `Z` alone.

---

## 3. Backward Pass (Backpropagation)

Given the gradient flowing back from the loss: $\frac{\partial L}{\partial Z}$
(called `dZ`), compute gradients w.r.t. all inputs and parameters.

### Chain rule derivations

**Gradient of $W$:**

We need $\frac{\partial L}{\partial W}$.

Since $L$ depends on $W$ through $Z = XW + b$, and $Z$ has shape $(N, D_{out})$:


```math
\frac{\partial L}{\partial W_{jk}} = \sum_n \frac{\partial L}{\partial Z_{nk}} \cdot X_{nj}
```


In matrix form:

```math
\frac{\partial L}{\partial W} = X^\top \cdot \frac{\partial L}{\partial Z}
```

Shape check: $(D_{in}, N) \cdot (N, D_{out}) = (D_{in}, D_{out})$ ✓ — same shape as $W$

---

**Gradient of $b$:**

$b$ is added to every row of $Z$ (it broadcasts over $N$), so:


```math
\frac{\partial L}{\partial b_k} = \sum_{n=1}^{N} \frac{\partial L}{\partial Z_{nk}}
```


In code: `dZ.sum(axis=0)` — sum over the batch axis.

---

**Gradient of $X$ (for the preceding layer):**


```math
\frac{\partial L}{\partial X_{ni}} = \sum_k \frac{\partial L}{\partial Z_{nk}} \cdot W_{ik}
```


In matrix form:

```math
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z} \cdot W^\top
```

Shape check: $(N, D_{out}) \cdot (D_{out}, D_{in}) = (N, D_{in})$ ✓ — same shape as $X$

---

### Implementation

```python
def dense_backward(dZ, cache):
    X, params = cache
    W = params["W"]

    dW = X.T @ dZ            # (D_in, N) · (N, D_out) = (D_in, D_out)
    db = dZ.sum(axis=0)      # sum over batch → (D_out,)
    dX = dZ @ W.T            # (N, D_out) · (D_out, D_in) = (N, D_in)

    return dX, {"dW": dW, "db": db}
```

**Dimension trace (concrete example):**

```
Dense layer: D_in=3, D_out=5, batch N=4

Forward:  X(4,3) @ W(3,5) + b(5,) → Z(4,5)
Backward: dZ(4,5)
  dW = X.T(3,4) @ dZ(4,5) → dW(3,5)  ← same shape as W ✓
  db = dZ(4,5).sum(axis=0) → db(5,)   ← same shape as b ✓
  dX = dZ(4,5) @ W.T(5,3) → dX(4,3)  ← same shape as X ✓
```

---

## 4. Stacking Layers: mlp\_forward

An MLP is a sequence of dense layers with ReLU between them.
The **last layer has no activation** — it outputs raw logits
so the caller can apply any loss (cross-entropy, MSE, etc.).

```
 X (N, D_in)
   │
   │  Layer 0
   ├─── dense_forward ──► Z₀ (N, 16)
   │       ↓  ReLU
   │      A₀ (N, 16)
   │  Layer 1
   ├─── dense_forward ──► Z₁ (N, 8)
   │       ↓  ReLU
   │      A₁ (N, 8)
   │  Layer 2 (last)
   └─── dense_forward ──► logits (N, C)    ← no ReLU
```

### Implementation

```python
def mlp_forward(X, layer_params):
    caches = []
    out = X

    for i, params in enumerate(layer_params):
        z, dense_cache = dense_forward(out, params)

        is_hidden = i < len(layer_params) - 1
        if is_hidden:
            out, act_cache = _relu(z)              # apply ReLU
            caches.append((dense_cache, act_cache, True))
        else:
            out = z                                # last layer: no activation
            caches.append((dense_cache, None, False))

    return out, caches
```

**What the caches list looks like after a 3-layer MLP:**

```
caches = [
    (dense_cache_0, relu_cache_0, True),   ← Layer 0 (has ReLU)
    (dense_cache_1, relu_cache_1, True),   ← Layer 1 (has ReLU)
    (dense_cache_2, None,         False),  ← Layer 2 (no ReLU)
]
```

The boolean flag tells `mlp_backward` whether to apply the ReLU
backward at each layer.

---

## 5. Backward Through the Stack: mlp\_backward

Backpropagation traverses the cache list **in reverse order**.

```
 Forward:   Layer 0 → Layer 1 → Layer 2 → Loss
 Backward:  Loss → Layer 2 → Layer 1 → Layer 0
                       ↑
            Start here with dlogits from cross_entropy_grad
```

```python
def mlp_backward(dout, caches):
    all_grads = []

    for dense_cache, act_cache, has_act in reversed(caches):
        if has_act:
            dout = _relu_backward(dout, act_cache)  # undo ReLU first
        dout, grads = dense_backward(dout, dense_cache)
        all_grads.append(grads)

    all_grads.reverse()   # restore original layer order
    return dout, all_grads
```

**Step-by-step for the 3-layer example:**

```
Start: dlogits  (N, C)   from cross_entropy_grad
  ↓
Layer 2 (no ReLU):
  dense_backward(dlogits, cache_2) → dA₁, grads_2
  ↓
Layer 1 (has ReLU):
  _relu_backward(dA₁, relu_cache_1) → dZ₁
  dense_backward(dZ₁,  cache_1)     → dA₀, grads_1
  ↓
Layer 0 (has ReLU):
  _relu_backward(dA₀, relu_cache_0) → dZ₀
  dense_backward(dZ₀,  cache_0)     → dX, grads_0
  ↓
Return: (dX, [grads_0, grads_1, grads_2])
```

`all_grads[i]` contains `{"dW": ..., "db": ...}` for `layer_params[i]`.

---

## 6. SGD Optimizer

Stochastic Gradient Descent: move parameters opposite the gradient.


```math
\theta \leftarrow \theta - \alpha \cdot \frac{\partial L}{\partial \theta}
```


```python
def sgd_step(params, grads, lr):
    return {k: params[k] - lr * grads["d" + k] for k in params}
```

**The `"d" + k` convention:**  
If `params = {"W": ..., "b": ...}` then the expected grad keys are
`"dW"` and `"db"`. This lets `sgd_step` work for any layer type
(dense, conv, rnn, transformer FFN) without knowing the layer type.

**Returns a new dict — inputs are not mutated.**  
This lets you diff before/after:

```python
old_params = params[0].copy()
new_params = sgd_step(params[0], grads[0], lr=0.01)
print("W changed by:", np.linalg.norm(new_params["W"] - old_params["W"]))
```

### Learning Rate Intuition

```
lr too large:  loss oscillates or diverges
lr just right: loss decreases smoothly
lr too small:  loss decreases but very slowly

  loss
   │╲
   │ ╲         lr too large
   │  ╲╱╲╱╲
   │
   │╲
   │ ╲______   lr just right
   │
   │╲
   │  ╲         lr too small
   │   ╲___
   └────────── steps
```

---

## 7. End-to-End Training Loop

```python
import sys; sys.path.insert(0, "..")
import nnscratch as nn
import numpy as np

# ── XOR dataset ──────────────────────────────────────────────────
X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([0, 1, 1, 0])   # XOR labels

# ── Build a 2-layer MLP: 2 → 8 → 2 ──────────────────────────────
rng = nn.seed_rng(42)
params = [
    nn.make_dense_params(2, 8, rng),   # hidden layer
    nn.make_dense_params(8, 2, rng),   # output layer
]

# ── Training ─────────────────────────────────────────────────────
for step in range(3000):
    # Forward
    logits, caches = nn.mlp_forward(X, params)
    loss = nn.cross_entropy_loss(logits, y)

    # Backward
    dlogits = nn.cross_entropy_grad(logits, y)
    _, grads = nn.mlp_backward(dlogits, caches)

    # Update
    params = [nn.sgd_step(params[i], grads[i], lr=0.05) for i in range(2)]

    if step % 500 == 0:
        print(f"step {step:4d}  loss={loss:.4f}")

# ── Check predictions ─────────────────────────────────────────────
logits, _ = nn.mlp_forward(X, params)
preds = logits.argmax(axis=1)
print("Predictions:", preds, "  True:", y)
```

Expected output:
```
step    0  loss=0.6958
step  500  loss=0.4321
step 1000  loss=0.1847
step 1500  loss=0.0723
step 2000  loss=0.0412
step 2500  loss=0.0281
Predictions: [0 1 1 0]   True: [0 1 1 0]
```

---

## 8. Quick Reference

### Functions

| Function | Signature | Input → Output |
|----------|-----------|----------------|
| `make_dense_params` | `(d_in, d_out, rng, scale=0.01)` | → `{"W":(D_in,D_out), "b":(D_out,)}` |
| `dense_forward` | `(X, params)` | `(N,D_in)` → `(N,D_out), cache` |
| `dense_backward` | `(dZ, cache)` | `(N,D_out)` → `(dX, {dW,db})` |
| `mlp_forward` | `(X, layer_params)` | `(N,D_in)` → `(N,D_out), caches` |
| `mlp_backward` | `(dout, caches)` | `(N,D_out)` → `(dX, list[grads])` |
| `sgd_step` | `(params, grads, lr)` | → new `params` dict |

### Shapes through a 3-layer MLP (D_in=4, hidden=16/8, D_out=3, N=32)

```
X            (32, 4)
Z₀ = XW₀+b₀  (32, 16)
A₀ = ReLU(Z₀) (32, 16)
Z₁ = A₀W₁+b₁ (32, 8)
A₁ = ReLU(Z₁) (32, 8)
Z₂ = A₁W₂+b₂ (32, 3)   ← logits
```

### Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Wrong axis in `db` | Shape mismatch on backward | `dZ.sum(axis=0)` not `axis=1` |
| Missing `.T` | Gradient wrong shape | Check `X.T @ dZ` and `dZ @ W.T` |
| Applying ReLU to last layer | Network can't predict negative logits | Set `is_hidden = i < len-1` |
| Mutating `params` in `sgd_step` | Breaks gradient check | Return new dict: `{k: params[k] - lr*...}` |
