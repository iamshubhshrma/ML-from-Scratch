# §4 · Recurrent Neural Network (RNN)

An RNN processes sequences by maintaining a **hidden state** that
summarises everything it has seen so far. The same weights are reused
at every timestep — the network learns a transition function, not
separate weights per position.

---

## Table of Contents

1. [Why RNNs? The Sequence Problem](#1-why-rnns-the-sequence-problem)
2. [The RNN Cell](#2-the-rnn-cell)
3. [Full Sequence Forward: rnn\_forward](#3-full-sequence-forward-rnn_forward)
4. [Backpropagation Through Time (BPTT)](#4-backpropagation-through-time-bptt)
5. [Vanishing and Exploding Gradients](#5-vanishing-and-exploding-gradients)
6. [Gradient Clipping](#6-gradient-clipping)
7. [End-to-End Example](#7-end-to-end-example)
8. [Quick Reference](#8-quick-reference)

---

## 1. Why RNNs? The Sequence Problem

An MLP and a CNN both require a **fixed-size input**. A sentence of 5
words and a sentence of 50 words cannot both enter the same dense layer.

More importantly, order matters:
- "Dog bites man" ≠ "Man bites dog"
- The word "bank" means different things depending on the words before it.

An RNN handles this by processing one step at a time and **carrying
information forward** through a hidden state vector $h_t$.

```
Non-sequential (MLP/CNN):               Sequential (RNN):

  input ──► process ──► output           x₁ ──► cell ──► x₂ ──► cell ──► x₃ ...
  (fixed size)                                     │               │
                                                  h₁              h₂       → hₜ
```

---

## 2. The RNN Cell

The core computation at each timestep:


```math
h_t = \tanh\!\left(x_t \cdot W_{xh} + h_{t-1} \cdot W_{hh} + b_h\right)
```


```
                   Wxh
  x_t (N, D_in) ──────────────────┐
                                   ▼
                               [  +  ] ──► tanh ──► h_t (N, H)
                                   ▲
  h_{t-1} (N, H) ─── Whh ─────────┘
                                   ▲
                   bh ─────────────┘
```

**Parameters:** shared across all $t$:

```python
params = {
    "Wxh": ndarray(D_in, H),   # input  → hidden
    "Whh": ndarray(H, H),      # hidden → hidden (the "recurrent" connection)
    "bh":  ndarray(H,),        # bias
}
```

The `Whh` matrix is what makes this recurrent — it connects the previous
hidden state back into the computation.

### Forward implementation

```python
def rnn_cell_forward(x_t, h_prev, params):
    Wxh, Whh, bh = params["Wxh"], params["Whh"], params["bh"]

    z = x_t @ Wxh + h_prev @ Whh + bh   # linear combination
    h_t = np.tanh(z)                      # squash to (-1, 1)

    return h_t, (x_t, h_prev, h_t, params)
    #            └─────── cache for backward ────────┘
```

**Why tanh (not ReLU)?**
The hidden state is accumulated across timesteps. If `h_t > 1`,
repeated multiplication by `Whh` can cause the hidden state to grow
without bound. Tanh squashes to `(-1, 1)`, bounding the magnitude
naturally.

---

## 3. Full Sequence Forward: rnn\_forward

Loop the cell over all $T$ timesteps, threading the hidden state:

```
h_0 (zeros)
 │
 ▼
[cell] ←── x_1        h_0 → z_1 = x_1·Wxh + h_0·Whh + bh → h_1 = tanh(z_1)
 │
h_1
 │
 ▼
[cell] ←── x_2        h_1 → z_2 = x_2·Wxh + h_1·Whh + bh → h_2 = tanh(z_2)
 │
h_2
 ·
 ·
 ▼
[cell] ←── x_T                                              → h_T
```

```python
def rnn_forward(X, params, h0=None):
    N, T, _ = X.shape
    H_dim = params["Wxh"].shape[1]
    h = h0 if h0 is not None else np.zeros((N, H_dim))  # h_0 = zeros

    H_all = []
    step_caches = []

    for t in range(T):
        h, step_cache = rnn_cell_forward(X[:, t, :], h, params)
        H_all.append(h)           # save every h_t
        step_caches.append(step_cache)

    return np.stack(H_all, axis=1), (step_caches, X.shape)
    #       └─── (N, T, H) ───────┘
```

`np.stack(H_all, axis=1)` assembles the list of `(N, H)` arrays
into a single `(N, T, H)` tensor.

---

## 4. Backpropagation Through Time (BPTT)

The backward pass **unrolls** the RNN over time and applies the chain
rule through every timestep, going backwards from $T$ to $1$.

### Why it's different from a plain MLP backward

In an MLP, each layer has **its own weights**. In an RNN, `Wxh`, `Whh`,
and `bh` are **shared** across all timesteps. The total gradient is the
**sum** of contributions from all timesteps:


```math
\frac{\partial L}{\partial W_{xh}} = \sum_{t=1}^{T} \frac{\partial L}{\partial W_{xh}}\bigg|_t
```


### The gradient flow diagram

```
          L (scalar loss, e.g. sum of all h_t)
          │
     ┌────┴────┐
     │         │
    dh_1      dh_2  ...  dh_T    ← from dH[:, t, :]
     │
     ▼
[cell backward t=T]   → dh_{T-1} (passed back to t=T-1)
     │
     ├─► dWxh_T, dWhh_T, dbh_T   \
     │                             ┣ accumulated with +=
[cell backward t=T-1] ...        /
     ·
     ·
[cell backward t=1]   → dh_0 (gradient w.r.t. initial hidden state)
     │
     ├─► dWxh_1, dWhh_1, dbh_1
```

**At each step, the incoming gradient is:**


```math
\frac{\partial L}{\partial h_t} = \underbrace{\frac{\partial L}{\partial h_t}\bigg|_\text{direct}}_{\text{from loss}} + \underbrace{\frac{\partial L}{\partial h_{t+1}} \cdot \frac{\partial h_{t+1}}{\partial h_t}}_{\text{from future}}
```


In code: `dh_t = dH[:, t, :] + dh_next`

### Cell backward derivation

Given `dh_t`, back through the cell `h_t = tanh(z_t)`:

**Step 1 — through tanh:**


```math
\frac{\partial L}{\partial z_t} = \frac{\partial L}{\partial h_t} \cdot (1 - h_t^2)
```


```python
dtanh = dh_t * (1.0 - h_t ** 2)    # element-wise
```

**Step 2 — through the linear combination:**

```math
z_t = x_t W_{xh} + h_{t-1} W_{hh} + b_h
```



```math
\frac{\partial L}{\partial W_{xh}}\bigg|_t = x_t^\top \cdot \frac{\partial L}{\partial z_t}
```



```math
\frac{\partial L}{\partial W_{hh}}\bigg|_t = h_{t-1}^\top \cdot \frac{\partial L}{\partial z_t}
```



```math
\frac{\partial L}{\partial b_h}\bigg|_t = \sum_N \frac{\partial L}{\partial z_t}
```



```math
\frac{\partial L}{\partial x_t} = \frac{\partial L}{\partial z_t} \cdot W_{xh}^\top
```



```math
\frac{\partial L}{\partial h_{t-1}} = \frac{\partial L}{\partial z_t} \cdot W_{hh}^\top \quad \leftarrow \text{passed to } t-1
```


```python
def rnn_cell_backward(dh_t, cache):
    x_t, h_prev, h_t, params = cache
    Wxh, Whh = params["Wxh"], params["Whh"]

    dtanh  = dh_t * (1.0 - h_t ** 2)   # through tanh
    dx_t   = dtanh @ Wxh.T              # ∂L/∂x_t
    dh_prev = dtanh @ Whh.T             # carried to previous step
    dWxh   = x_t.T @ dtanh             # ∂L/∂Wxh at this step
    dWhh   = h_prev.T @ dtanh           # ∂L/∂Whh at this step
    dbh    = dtanh.sum(axis=0)          # ∂L/∂bh at this step

    return dx_t, dh_prev, {"dWxh": dWxh, "dWhh": dWhh, "dbh": dbh}
```

### Full BPTT

```python
def rnn_backward(dH, cache):
    step_caches, X_shape = cache
    N, T, D_in = X_shape
    H_dim = step_caches[0][2].shape[1]

    dX = np.zeros(X_shape)
    dh_next = np.zeros((N, H_dim))     # gradient from the future (starts at 0)

    # Accumulate shared-weight gradients across all timesteps
    dWxh = np.zeros_like(step_caches[0][3]["Wxh"])
    dWhh = np.zeros_like(step_caches[0][3]["Whh"])
    dbh  = np.zeros_like(step_caches[0][3]["bh"])

    for t in reversed(range(T)):       # go backwards: T-1, T-2, ..., 0
        dh_t = dH[:, t, :] + dh_next  # combine: direct gradient + future gradient
        dx_t, dh_next, step_grads = rnn_cell_backward(dh_t, step_caches[t])

        dX[:, t, :] = dx_t

        # CRITICAL: use += not =  (shared weights → sum contributions)
        dWxh += step_grads["dWxh"]
        dWhh += step_grads["dWhh"]
        dbh  += step_grads["dbh"]

    return dX, {"dWxh": dWxh, "dWhh": dWhh, "dbh": dbh}
```

**The `+=` rule is non-negotiable.** Using `=` instead would discard
all but the last step's gradient — a silent bug that produces a
model that trains slowly or not at all.

---

## 5. Vanishing and Exploding Gradients

### The problem

Gradient at timestep $t$ flows back through all $(T - t)$ cell boundaries:


```math
\frac{\partial h_T}{\partial h_t} = \prod_{k=t}^{T-1} \frac{\partial h_{k+1}}{\partial h_k} = \prod_{k=t}^{T-1} \text{diag}(1 - h_k^2) \cdot W_{hh}
```


If the spectral radius (largest singular value) of $W_{hh}$ is:

```
  > 1  →  product grows exponentially  →  exploding gradients
  < 1  →  product shrinks exponentially →  vanishing gradients
```

In practice:

```
Long sequence T=100, Whh with eigenvalue λ:

   λ=1.1: gradient at t=0 scales by 1.1^100 ≈ 13,780    (explodes)
   λ=0.9: gradient at t=0 scales by 0.9^100 ≈ 0.00003   (vanishes)
```

Vanishing means the network cannot learn long-range dependencies.
Exploding causes NaN losses and parameter updates that jump wildly.

### Solutions

| Problem | Solution |
|---------|----------|
| Exploding | Gradient clipping (implemented here) |
| Vanishing | LSTM / GRU cells (gated memory), or Transformers |

---

## 6. Gradient Clipping

Clipping caps the **global norm** of the gradient, preserving direction
while bounding magnitude.


```math
\text{if}\;\; \|g\| > c: \quad g \leftarrow g \cdot \frac{c}{\|g\|}
```


```
                         c
Before clipping: ─────────────────►  (gradient vector, too long)
                                   ‖g‖

After clipping:  ──────►           (same direction, length = c)
                         c
```

```python
def clip_grad(grads, max_norm=5.0):
    # Compute global norm across all gradient arrays
    total_norm = float(np.sqrt(sum(np.sum(g**2) for g in grads.values())))

    scale = max_norm / (total_norm + 1e-12)
    if scale < 1.0:                        # only clip if too large
        return {k: v * scale for k, v in grads.items()}
    return dict(grads)                     # unchanged if small enough
```

**Global norm** (not per-parameter): if we clipped each gradient
independently, the relative direction of parameter updates would change,
which is usually undesirable.

**Returns a new dict** — inputs are not mutated, so you can compare
before/after for debugging.

---

## 7. End-to-End Example

Sequence classification: predict a label from the **last** hidden state.

```python
import sys; sys.path.insert(0, "..")
import nnscratch as nn
import numpy as np

rng = nn.seed_rng(42)

# ── Data: 8 sequences, 5 timesteps, 4 features, 3 classes ─────────
N, T, D_in, H_dim, num_classes = 8, 5, 4, 16, 3
X = rng.normal(size=(N, T, D_in))
y = rng.integers(0, num_classes, size=N)

# ── Parameters ─────────────────────────────────────────────────────
rnn_p   = nn.make_rnn_params(D_in, H_dim, rng)
dense_p = nn.make_dense_params(H_dim, num_classes, rng)

lr = 0.01
for step in range(200):
    # ── Forward ────────────────────────────────────────────────────
    H_all, rnn_cache = nn.rnn_forward(X, rnn_p)      # (N, T, H_dim)
    h_last = H_all[:, -1, :]                          # (N, H_dim) last step
    logits, dense_cache = nn.dense_forward(h_last, dense_p)

    loss = nn.cross_entropy_loss(logits, y)

    # ── Backward ───────────────────────────────────────────────────
    dlogits = nn.cross_entropy_grad(logits, y)        # (N, num_classes)
    dh_last, dense_grads = nn.dense_backward(dlogits, dense_cache)

    # dH has gradient only at the last timestep
    dH = np.zeros_like(H_all)
    dH[:, -1, :] = dh_last

    _, rnn_grads = nn.rnn_backward(dH, rnn_cache)

    # ── Clip & update ──────────────────────────────────────────────
    rnn_grads = nn.clip_grad(rnn_grads, max_norm=5.0)
    rnn_p   = {k: rnn_p[k]   - lr * rnn_grads["d" + k]   for k in rnn_p}
    dense_p = nn.sgd_step(dense_p, dense_grads, lr=lr)

    if step % 50 == 0:
        print(f"step {step:3d}  loss={loss:.4f}")
```

---

## 8. Quick Reference

### Functions

| Function | Signature | Input → Output |
|----------|-----------|----------------|
| `make_rnn_params` | `(d_in, h_dim, rng, scale=0.01)` | → `{"Wxh":(D,H), "Whh":(H,H), "bh":(H,)}` |
| `rnn_cell_forward` | `(x_t, h_prev, params)` | `(N,D),(N,H)` → `(N,H), cache` |
| `rnn_cell_backward` | `(dh_t, cache)` | `(N,H)` → `(dx_t, dh_prev, grads)` |
| `rnn_forward` | `(X, params, h0=None)` | `(N,T,D)` → `(N,T,H), cache` |
| `rnn_backward` | `(dH, cache)` | `(N,T,H)` → `(dX, grads)` |
| `clip_grad` | `(grads, max_norm=5.0)` | → clipped grads dict |

### Parameter shapes

```
Wxh: (D_in, H)   ← connects input to hidden
Whh: (H, H)      ← connects hidden to hidden (the recurrent part)
bh:  (H,)        ← bias
```

### The BPTT checklist

- [ ] Use `+=` (not `=`) when accumulating `dWxh`, `dWhh`, `dbh`.
- [ ] Start with `dh_next = zeros(N, H)` before the backward loop.
- [ ] At each step: `dh_t = dH[:, t, :] + dh_next` (not just `dH`).
- [ ] Apply `clip_grad` before parameter updates, not after.

### Common pitfalls

| Mistake | Symptom | Fix |
|---------|---------|-----|
| `=` instead of `+=` for shared weights | Network trains but gradient checks fail | Always accumulate with `+=` |
| Forgetting `dh_next` in the loop | Model ignores long-range context | Add `dH[:, t, :] + dh_next` |
| No gradient clipping | Loss becomes NaN after a few steps | Add `clip_grad` |
| `float32` in gradient checks | rel_err ≈ 1e-4 even for correct code | Cast to `float64` first |
