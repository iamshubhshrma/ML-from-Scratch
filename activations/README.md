# §1 · Activations & Losses

Every neural network needs two things that purely linear algebra cannot
provide: **non-linearity** (so layers don't collapse into one) and
**loss functions** (to define what "better" means).

This module contains all activation functions and loss functions, each
paired with its exact gradient used in the backward pass.

---

## Table of Contents

1. [Why Non-Linearity?](#1-why-non-linearity)
2. [Naming Convention](#2-naming-convention)
3. [Sigmoid](#3-sigmoid)
4. [Tanh](#4-tanh)
5. [ReLU](#5-relu)
6. [Softmax](#6-softmax)
7. [MSE Loss](#7-mse-loss)
8. [Cross-Entropy Loss](#8-cross-entropy-loss)
9. [The Combined Gradient Trick](#9-the-combined-gradient-trick)
10. [Quick Reference](#10-quick-reference)

---

## 1. Why Non-Linearity?

A composition of linear functions is still linear:


```math
W_2 \cdot (W_1 \cdot x + b_1) + b_2 = (W_2 W_1) \cdot x + (W_2 b_1 + b_2)
```


No matter how many layers you stack, without activation functions
the entire network collapses to a single matrix multiply.
Activations break this — they let networks approximate
**any continuous function** (Universal Approximation Theorem).

```
Without activations:           With activations:

  x                            x
  │  W₁                        │  W₁
  ▼                            ▼
 z₁ ────── z₁ = W₁x           z₁
  │  W₂                        │ ReLU
  ▼                            ▼
 z₂ ←─── W₂z₁ = W₂W₁x        a₁ = max(0, z₁)
                                │  W₂
 Equivalent to one layer!       ▼
                               z₂ = W₂·a₁    ← different function!
```

---

## 2. Naming Convention

```
foo(x)                → (out, cache)
foo_backward(dout, cache) → dx
```

The **cache** stores exactly what the backward needs — nothing more.

| Activation | Cache content | Why? |
|------------|---------------|------|
| `sigmoid` | `σ(x)` — the output | Derivative `σ(1-σ)` only needs `σ(x)` |
| `tanh_forward` | `tanh(x)` — the output | Derivative `1-tanh²` only needs `tanh(x)` |
| `relu` | `x` — the input | Needs original `x` to build the `x > 0` mask |

---

## 3. Sigmoid


```math
\sigma(x) = \frac{1}{1 + e^{-x}}
```


```
Output range: (0, 1) — interprets as probability

 1.0 ┤               ╭──────────
     │            ╭─╯
 0.5 ┤         ╭─╯
     │      ╭─╯
 0.0 ┤──────╯
     └───────────────────────────
        -4   -2    0    2    4
```

### Forward

```python
def sigmoid(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = 1.0 / (1.0 + np.exp(-x))
    return out, out        # cache = out (not x)
```

**Why cache the output, not the input?**
The backward needs `σ(x)(1-σ(x))` — both terms are functions of
`σ(x)`, not `x`. Storing `σ(x)` saves recomputation.

### Backward


```math
\frac{d\sigma}{dx} = \sigma(x)\bigl(1 - \sigma(x)\bigr)
```


*Derivation:*
Let $s = \sigma(x) = (1+e^{-x})^{-1}$.


```math
\frac{ds}{dx} = \frac{e^{-x}}{(1+e^{-x})^2} = \frac{1}{1+e^{-x}} \cdot \frac{e^{-x}}{1+e^{-x}} = s \cdot (1-s)
```


```python
def sigmoid_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    s = cache              # s = σ(x), retrieved from forward's cache
    return dout * s * (1.0 - s)    # chain rule: dL/dx = dL/dσ · dσ/dx
```

**Saturation problem:** When `|x|` is large, `σ(x) ≈ 0` or `≈ 1`,
so `σ(1-σ) ≈ 0` — gradient vanishes.  Prefer ReLU in hidden layers;
use sigmoid only for binary output heads.

---

## 4. Tanh


```math
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
```


```
Output range: (-1, 1) — zero-centred (better than sigmoid for hidden layers)

 1.0 ┤              ╭─────────
     │           ╭─╯
 0.0 ┤──────────╱────────────
     │       ╭─╯
-1.0 ┤───────╯
     └───────────────────────────
       -4   -2    0    2    4
```

### Forward

```python
def tanh_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = np.tanh(x)
    return out, out        # cache = tanh(x)
```

### Backward


```math
\frac{d\tanh}{dx} = 1 - \tanh^2(x)
```


*Derivation:* Using $\text{sech}^2(x) = 1 - \tanh^2(x)$ (standard identity).

```python
def tanh_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    return dout * (1.0 - cache ** 2)   # 1 - tanh²(x)
```

**vs Sigmoid:**
- tanh is zero-centred → gradients don't all have the same sign →
  faster convergence in practice.
- tanh still saturates at `|x| >> 0`, so vanishing gradients remain
  a concern in deep networks.
- In RNN cells, tanh is standard: it squashes the hidden state to `(-1,1)`,
  keeping magnitudes bounded across timesteps.

---

## 5. ReLU


```math
\text{ReLU}(x) = \max(0,\, x)
```


```
Output range: [0, ∞)

  ↑
4 ┤                  ╱
3 ┤               ╱
2 ┤            ╱
1 ┤         ╱
0 ┤─────────
  └──────────────────
  -4  -2   0   2   4
```

### Forward

```python
def relu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(0.0, x), x    # cache = x (need it to rebuild mask)
```

**Why cache `x`, not `out`?**
The backward needs the mask `(x > 0)`. We cannot reconstruct `x > 0`
from `max(0, x)` — we'd need to know if zero came from clipping or
from a true zero input. Storing `x` avoids this ambiguity.

### Backward


```math
\frac{d\,\text{ReLU}}{dx} = \begin{cases}1 & x > 0 \\ 0 & x \le 0\end{cases}
```


```python
def relu_backward(dout: np.ndarray, cache: np.ndarray) -> np.ndarray:
    return dout * (cache > 0)    # zero out gradients where x ≤ 0
```

`(cache > 0)` produces a boolean array; multiplying by it sets
gradients to zero for every negative pre-activation.

**Dead neurons:** If a neuron's pre-activation is always negative for
every sample in the batch, `relu_backward` always returns 0 — the
neuron stops learning. Solutions: use Leaky ReLU, careful initialisation,
or lower learning rate. For teaching purposes, standard ReLU is used here.

**Why ReLU dominates hidden layers:**
- Gradient is exactly 1 for positive inputs → no vanishing gradient.
- Computationally trivial: one comparison.
- Naturally sparse: roughly half of neurons are off at any time.

---

## 6. Softmax


```math
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
```


Turns a vector of raw scores (logits) into a probability distribution.
All outputs are positive and sum to 1.

### The Numerical Stability Problem

If `x = [1000, 1001, 1002]`, then `exp(1002)` overflows to `inf` on
both float32 and float64.

**Solution: subtract the row maximum before exponentiating.**


```math
\text{softmax}(x)_i = \frac{e^{x_i - \max_j x_j}}{\sum_j e^{x_j - \max_j x_j}}
```


This is mathematically identical (the `max` cancels in numerator and
denominator) but numerically safe: the largest exponent is always 0.

### Implementation

```python
def softmax(x: np.ndarray) -> np.ndarray:
    if x.ndim < 2:
        raise ValueError(f"softmax expects ≥ 2-D input, got {x.ndim}-D")

    shifted = x - x.max(axis=-1, keepdims=True)   # subtract row max
    #                      ↑ keepdims preserves shape for broadcasting
    e = np.exp(shifted)                            # now max exponent = 0
    return e / e.sum(axis=-1, keepdims=True)       # normalize each row
```

**Numerical demonstration:**

```
Unsafe:  exp([1000, 1001]) = [inf,  inf]   → nan/nan = nan  ✗
Safe:    exp([   0,    1]) = [1.0, 2.718]  → [0.269, 0.731] ✓
```

---

## 7. MSE Loss


```math
\mathcal{L}_\text{MSE} = \frac{1}{N} \sum_{n=1}^{N} (\hat{y}_n - y_n)^2
```


Used for regression tasks where targets are continuous values.

### Gradient


```math
\frac{\partial \mathcal{L}}{\partial \hat{y}} = \frac{2}{N}(\hat{y} - y)
```


```python
def mse_loss(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))

def mse_grad(y_hat, y):
    N = y_hat.shape[0]
    return (2.0 / N) * (y_hat - y)    # same shape as y_hat
```

The `2/N` factor is exact — the `2` comes from the chain rule on `(·)²`,
and `1/N` comes from the mean.

---

## 8. Cross-Entropy Loss

Used for classification. Measures how surprised the model is by the
true label under the predicted distribution.


```math
\mathcal{L}_\text{CE} = -\frac{1}{N} \sum_{n=1}^{N} \log \hat{y}_{n, y_n}
```


where $\hat{y} = \text{softmax}(\text{logits})$ and $y_n$ is the true
class index for sample $n$.

### Implementation

```python
def cross_entropy_loss(logits: np.ndarray, y: np.ndarray) -> float:
    probs = softmax(logits)         # (N, C) — convert logits to probs

    N = logits.shape[0]
    if y.ndim == 1:                 # integer labels
        correct = np.log(probs[np.arange(N), y.astype(int)] + 1e-12)
        #              ↑ picks the prob for the true class per sample
        return float(-correct.mean())

    # one-hot labels:
    return float(-(y * np.log(probs + 1e-12)).sum(axis=-1).mean())
```

`+ 1e-12` guards against `log(0)` when a predicted probability is
exactly zero (which can happen with poor initialisation).

### Intuition

```
True class = 2:   probs = [0.1,  0.2,  0.7]
                                       ↑ correct class
loss = -log(0.7) = 0.36    (low — model was fairly confident)

True class = 2:   probs = [0.4,  0.4,  0.2]
loss = -log(0.2) = 1.61    (high — model was wrong)
```

---

## 9. The Combined Gradient Trick

Computing the gradient of cross-entropy through softmax separately
requires the full $C \times C$ softmax Jacobian — expensive and
numerically messy.

The combined gradient of (softmax + cross-entropy) simplifies to:


```math
\frac{\partial \mathcal{L}}{\partial z_i} = \hat{y}_i - y_i
```


where $z$ are the logits and $y$ is the one-hot target.

**Derivation sketch:**

The cross-entropy loss is:

```math
\mathcal{L} = -\sum_k y_k \log \hat{y}_k
```

With $`\hat{y}_i = e^{z_i}/Z`$ (where $Z = \sum_j e^{z_j}$):


```math
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial z_i}
&= -\sum_k y_k \frac{\partial \log \hat{y}_k}{\partial z_i} \\
&= -\sum_k y_k \left(\delta_{ki} - \hat{y}_i\right) \\
&= \hat{y}_i \underbrace{\sum_k y_k}_{=1} - y_i \\
&= \hat{y}_i - y_i
\end{aligned}
```


This is the **cleanest gradient in deep learning** — just subtract
the one-hot target from the softmax output.

```python
def cross_entropy_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    probs = softmax(logits)             # ŷ
    N = logits.shape[0]
    if y.ndim == 1:                     # convert int labels to one-hot
        y_oh = np.zeros_like(probs)
        y_oh[np.arange(N), y.astype(int)] = 1.0
        y = y_oh
    return (probs - y) / N             # ŷ - y, normalised by batch size
```

The `/N` matches the `1/N` in the loss definition so that gradient
scale is consistent regardless of batch size.

---

## 10. Quick Reference

### Activations

| Function | Range | Best for | Saturation risk |
|----------|-------|----------|-----------------|
| `sigmoid` | (0, 1) | Binary output heads | Yes, both ends |
| `tanh_forward` | (-1, 1) | RNN hidden states | Yes, both ends |
| `relu` | [0, ∞) | Hidden layers (default) | No (positive side) |
| `softmax` | (0,1), sums to 1 | Multi-class output | — |

### Losses & Gradients

| Loss | Formula | Gradient | Use case |
|------|---------|----------|----------|
| `mse_loss` | $\frac{1}{N}\sum(\hat{y}-y)^2$ | $\frac{2}{N}(\hat{y}-y)$ | Regression |
| `cross_entropy_loss` | $`-\frac{1}{N}\sum\log\hat{y}_{y_n}`$ | $\hat{y}-y$ (combined) | Classification |

### Shape contract

```
sigmoid(x)          x: any shape         → same shape
tanh_forward(x)     x: any shape         → same shape
relu(x)             x: any shape         → same shape
softmax(x)          x: (N, C) or (N,T,C) → same shape, sums-to-1 on last axis
mse_loss(ŷ, y)      ŷ,y: (N, D)          → scalar float
cross_entropy_loss  logits: (N,C), y: (N,) or (N,C) → scalar float
cross_entropy_grad  same inputs          → (N, C)
```
