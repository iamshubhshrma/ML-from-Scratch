# §3 · Convolutional Neural Network (CNN)

CNNs exploit the structure of grid data (images, spectrograms) using
**local connectivity** and **parameter sharing**. Instead of connecting
every input pixel to every output neuron, each filter slides across the
input and computes the same dot product at every position.

This module implements 2-D convolution (forward + backward),
max pooling (forward + backward), and flatten as teaching-quality
nested loops where every index maps to its formula.

---

## Table of Contents

1. [Core Idea: The Sliding Filter](#1-core-idea-the-sliding-filter)
2. [Output Size Formula](#2-output-size-formula)
3. [conv2d\_forward](#3-conv2d_forward)
4. [conv2d\_backward](#4-conv2d_backward)
5. [Max Pooling](#5-max-pooling)
6. [Flatten](#6-flatten)
7. [Building a CNN Pipeline](#7-building-a-cnn-pipeline)
8. [Quick Reference](#8-quick-reference)

---

## 1. Core Idea: The Sliding Filter

A 2-D convolution filter (kernel) slides across the spatial dimensions
of an input, computing a dot product at each position.

```
Input image (1 channel, 5×5):        Filter (3×3):

  1  2  3  4  5                         1  0 -1
  6  7  8  9  10                        1  0 -1
  11 12 13 14 15                        1  0 -1
  16 17 18 19 20
  21 22 23 24 25

Step 1: filter at top-left [0,0]:
  ┌───────────┐
  │ 1  2  3  │ 4  5        dot product:
  │ 6  7  8  │ 9  10       1·1 + 2·0 + 3·(-1) +
  │ 11 12 13 │ 14 15       6·1 + 7·0 + 8·(-1) +
  └───────────┘            11·1 + 12·0 + 13·(-1) = (1-3)+(6-8)+(11-13) = -6
  16 17 18 19 20
  21 22 23 24 25

Step 2: filter slides right (stride=1):
  1  ┌───────────┐
  6  │ 2  3  4  │ 5
  11 │ 7  8  9  │ 10
  16 │ 12 13 14 │ 15
     └───────────┘
  21 22 23 24 25
```

**Key properties:**
- The same filter weights are used at **every spatial position** (weight sharing).
- Nearby pixels share the filter → **local connectivity**.
- This means 3×3 filter with C_in channels has only `C_in × 9` parameters,
  vs a dense layer which would need `H × W × C_in` for each output.

### Cross-correlation vs Convolution

What deep learning calls "convolution" is mathematically **cross-correlation** —
the filter is not flipped before sliding. Libraries like PyTorch, TensorFlow,
and NumPy use this convention consistently.

---

## 2. Output Size Formula

Given:
- Input: $(H, W)$ spatial size
- Kernel: $(k_H, k_W)$
- Padding: $P$ (zeros added on each side)
- Stride: $S$ (step size of filter)


```math
H' = \left\lfloor \frac{H + 2P - k_H}{S} \right\rfloor + 1
```



```math
W' = \left\lfloor \frac{W + 2P - k_W}{S} \right\rfloor + 1
```


### Examples

| Input | Kernel | Pad | Stride | Output |
|-------|--------|-----|--------|--------|
| 5×5 | 3×3 | 0 | 1 | 3×3 |
| 5×5 | 3×3 | 1 | 1 | 5×5 (same) |
| 8×8 | 3×3 | 0 | 2 | 3×3 |
| 7×7 | 5×5 | 2 | 1 | 7×7 (same) |

```
                   H=5, k=3, P=0, S=1:
 ┌─────────┐
 │╔═══════╗│         H' = (5 + 0 - 3)/1 + 1 = 3
 │║ 3×3   ║│
 │╚═══════╝│         3 positions horizontally
 │         │         3 positions vertically
 └─────────┘         → output is 3×3
```

---

## 3. conv2d\_forward

### Formula


```math
Y[n,\, o,\, i,\, j] = b_o + \sum_{c=0}^{C_{in}-1}\sum_{u=0}^{k_H-1}\sum_{v=0}^{k_W-1} X[n,\, c,\, i{\cdot}S+u,\, j{\cdot}S+v] \;\cdot\; W[o,\, c,\, u,\, v]
```


**Index meaning:**
- $n$ — sample in the batch
- $o$ — output channel (which filter)
- $i, j$ — spatial position of the output
- $c$ — input channel
- $u, v$ — position within the kernel

### Parameters

```python
params = {
    "W": ndarray(C_out, C_in, kH, kW),   # one filter per output channel
    "b": ndarray(C_out,),                  # one bias per output channel
}
```

### Implementation

```python
def conv2d_forward(X, params, stride=1, padding=0):
    W, b = params["W"], params["b"]
    N, C_in, H, W_img = X.shape
    C_out, _, kH, kW = W.shape
    S, P = stride, padding

    H_out = (H + 2*P - kH) // S + 1           # ← the formula
    W_out = (W_img + 2*P - kW) // S + 1

    # Zero-pad the spatial dimensions
    X_pad = np.pad(X, ((0,0),(0,0),(P,P),(P,P)), mode="constant") if P > 0 else X

    Y = np.zeros((N, C_out, H_out, W_out))

    for n in range(N):            # ← batch sample
        for o in range(C_out):    # ← which filter
            for i in range(H_out):
                for j in range(W_out):
                    # Extract the patch: (C_in, kH, kW)
                    patch = X_pad[n, :, i*S:i*S+kH, j*S:j*S+kW]
                    # Element-wise multiply then sum = dot product
                    Y[n, o, i, j] = np.sum(patch * W[o]) + b[o]

    return Y, (X, params, stride, padding)
```

**Why four nested loops?**
Each loop corresponds to one index in the formula. This makes it
trivial to verify the implementation matches the equation.
In practice, `im2col` would vectorise this, but that hides the logic.

### Padding visualised

```
Original X (1 channel, 3×3):    Padded (P=1):

  1 2 3                         0 0 0 0 0
  4 5 6          →              0 1 2 3 0
  7 8 9                         0 4 5 6 0
                                0 7 8 9 0
                                0 0 0 0 0

Now a 3×3 filter can "see" every edge pixel in context.
```

---

## 4. conv2d\_backward

The backward pass computes three gradients:

### Gradient of bias `db`

Each bias $b_o$ is added to every output position for output channel $o$:


```math
\frac{\partial L}{\partial b_o} = \sum_{n,i,j} \frac{\partial L}{\partial Y[n,o,i,j]}
```


```python
db[o] += dY[n, o].sum()    # sum over all N, H', W' positions
```

### Gradient of filter `dW`


```math
\frac{\partial L}{\partial W[o,c,u,v]} = \sum_{n,i,j} \frac{\partial L}{\partial Y[n,o,i,j]} \cdot X[n,c,\; i{\cdot}S+u,\; j{\cdot}S+v]
```


```python
dW[o] += dY[n, o, i, j] * patch    # outer product (broadcast)
```

### Gradient of input `dX`

This is the **transposed correlation** — each gradient at position $(i,j)$
of the output spreads back through the filter:


```math
\frac{\partial L}{\partial X[n,c,\; i{\cdot}S+u,\; j{\cdot}S+v]} += \frac{\partial L}{\partial Y[n,o,i,j]} \cdot W[o,c,u,v]
```


```python
dX_pad[n, :, i*S:i*S+kH, j*S:j*S+kW] += dY[n, o, i, j] * W[o]
```

Note the `+=` — multiple output positions can overlap the same input
patch (when stride < kernel size). Gradients from all positions accumulate.

### Full backward

```python
def conv2d_backward(dY, cache):
    X, params, S, P = cache
    W = params["W"]
    N, C_in, H, W_img = X.shape
    C_out, _, kH, kW = W.shape
    _, _, H_out, W_out = dY.shape

    X_pad = np.pad(X, ((0,0),(0,0),(P,P),(P,P)), mode="constant") if P > 0 else X
    dX_pad = np.zeros_like(X_pad)
    dW = np.zeros_like(W)
    db = np.zeros_like(params["b"])

    for n in range(N):
        for o in range(C_out):
            db[o] += dY[n, o].sum()          # sum over spatial positions
            for i in range(H_out):
                for j in range(W_out):
                    patch = X_pad[n, :, i*S:i*S+kH, j*S:j*S+kW]
                    dW[o] += dY[n, o, i, j] * patch        # filter grad
                    dX_pad[n, :, i*S:i*S+kH, j*S:j*S+kW] += dY[n, o, i, j] * W[o]

    dX = dX_pad[:, :, P:P+H, P:P+W_img] if P > 0 else dX_pad
    return dX, {"dW": dW, "db": db}
```

---

## 5. Max Pooling

Max pooling **downsamples** by replacing each $k{\times}k$ window with
its maximum value. This reduces spatial size, providing a degree of
**translation invariance** (small shifts in the input don't change which
window the max falls in).

### Forward


```math
Y[n,c,i,j] = \max_{0 \le u,v < k}\; X[n,c,\; i{\cdot}S+u,\; j{\cdot}S+v]
```


```
Input (4×4):                Max pool (k=2, S=2):

  1  3  2  4                  3  4
  5  6  1  2          →       6  8
  3  2  8  7                  3  9
  1  3  9  5
```

### Argmax mask

The backward needs to know **which position held the maximum** so it can
route the gradient back. We record this as a boolean mask:

```python
for i ...:
    for j ...:
        window = X[n, c, i*S:i*S+k, j*S:j*S+k]
        flat_idx = int(np.argmax(window))          # index of max
        u_idx, v_idx = np.unravel_index(flat_idx, (k, k))
        Y[n, c, i, j] = window[u_idx, v_idx]
        mask[n, c, i*S + u_idx, j*S + v_idx] = True  # ← mark argmax
```

### Backward

Gradient flows **only** to the argmax position. All others receive 0.

```python
def max_pool_backward(dY, cache):
    X_shape, mask, k, S = cache
    dX = np.zeros(X_shape)

    for n ...:
        for c ...:
            for i ...:
                for j ...:
                    dX[n, c, i*S:i*S+k, j*S:j*S+k] += (
                        dY[n, c, i, j] * mask[n, c, i*S:i*S+k, j*S:j*S+k]
                    )
    return dX
```

**Visualised:**

```
Forward:
  window = [[1, 3], [5, 6]]   argmax at (1,1) → max = 6
  mask:    [[F, F], [F, T]]

Backward dY[n,c,i,j] = 0.8:
  dX window = [[0, 0], [0, 0.8]]  ← gradient only at True position
```

---

## 6. Flatten

After convolution and pooling, the feature maps must be reshaped into
a 1-D vector per sample before entering dense layers.

```python
def flatten(X):
    return X.reshape(X.shape[0], -1), X.shape
    #          ↑ N stays, everything else collapsed

def flatten_backward(dout, cache):
    return dout.reshape(cache)   # restore original shape
```

```
(N=2, C=8, H=4, W=4)  →  flatten  →  (N=2, 128)
       └──────────────────────────┘
       8 × 4 × 4 = 128 features per sample
```

---

## 7. Building a CNN Pipeline

```python
import sys; sys.path.insert(0, "..")
import nnscratch as nn
import numpy as np

rng = nn.seed_rng(0)

# ── Toy data: 2 samples, 1 channel, 8×8 images, 3 classes ────────
X = rng.normal(size=(2, 1, 8, 8))
y = np.array([0, 2])

# ── Parameters ────────────────────────────────────────────────────
conv_p   = nn.make_conv_params(c_out=4, c_in=1, kH=3, kW=3, rng=rng)
dense_p  = nn.make_dense_params(d_in=4*3*3, d_out=3, rng=rng)

# ── Forward pass ──────────────────────────────────────────────────
Y_conv, conv_cache   = nn.conv2d_forward(X, conv_p)         # (2,4,6,6)
Y_pool, pool_cache   = nn.max_pool_forward(Y_conv, pool_size=2)   # (2,4,3,3)
Y_flat, flat_cache   = nn.flatten(Y_pool)                   # (2, 36)
logits, dense_cache  = nn.dense_forward(Y_flat, dense_p)    # (2, 3)

loss = nn.cross_entropy_loss(logits, y)
print(f"loss = {loss:.4f}")

# ── Backward pass ─────────────────────────────────────────────────
dlogits              = nn.cross_entropy_grad(logits, y)         # (2, 3)
dY_flat, dense_grads = nn.dense_backward(dlogits, dense_cache)  # (2, 36)
dY_pool              = nn.flatten_backward(dY_flat, flat_cache) # (2,4,3,3)
dY_conv              = nn.max_pool_backward(dY_pool, pool_cache)# (2,4,6,6)
dX, conv_grads       = nn.conv2d_backward(dY_conv, conv_cache)  # (2,1,8,8)

# ── SGD update ────────────────────────────────────────────────────
conv_p  = nn.sgd_step(conv_p,  conv_grads,  lr=0.01)
dense_p = nn.sgd_step(dense_p, dense_grads, lr=0.01)
```

### Data flow diagram

```
  X (2,1,8,8)
      │  conv2d_forward(stride=1, padding=0)
      ▼
  (2,4,6,6)    ← 4 filters, output H'=W'=(8-3)/1+1=6
      │  max_pool_forward(pool_size=2)
      ▼
  (2,4,3,3)    ← each 6×6 map halved to 3×3
      │  flatten
      ▼
  (2, 36)      ← 4 × 3 × 3 = 36 features
      │  dense_forward
      ▼
  (2, 3)       ← logits for 3 classes
      │  cross_entropy_loss
      ▼
  scalar loss
```

---

## 8. Quick Reference

### Functions

| Function | Signature | Input → Output |
|----------|-----------|----------------|
| `make_conv_params` | `(c_out, c_in, kH, kW, rng)` | → `{"W":(Co,Ci,kH,kW), "b":(Co,)}` |
| `conv2d_forward` | `(X, params, stride=1, padding=0)` | `(N,C,H,W)` → `(N,Co,H',W')` |
| `conv2d_backward` | `(dY, cache)` | `(N,Co,H',W')` → `(dX, {dW,db})` |
| `max_pool_forward` | `(X, pool_size=2, stride=None)` | `(N,C,H,W)` → `(N,C,H_out,W_out)` |
| `max_pool_backward` | `(dY, cache)` | → `dX` same shape as `X` |
| `flatten` | `(X)` | `(N,C,H,W)` → `(N, C·H·W)` |
| `flatten_backward` | `(dout, cache)` | → `(N,C,H,W)` |

### Pitfalls

| Mistake | Effect | Fix |
|---------|--------|-----|
| Forget `+=` in `dX_pad` accumulation | Incorrect backward for overlapping patches | Always use `+=` for `dX_pad` |
| Not restoring `dX` from `dX_pad` | Off-by-P index error | Slice `[:, :, P:P+H, P:P+W]` |
| Wrong argmax tie-breaking in pool | Different from forward → wrong gradient | Use `np.argmax` (first occurrence) consistently |
| Applying pooling to non-divisible size | Output size mismatch | Check `(H-k)//S + 1` before running |
