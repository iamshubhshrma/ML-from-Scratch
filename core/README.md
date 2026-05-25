# §0 · Core Utilities

Shared building blocks used by every architecture in nnscratch.
Nothing here is neural-network-specific — these are the foundational
plumbing that keeps every other module reproducible, testable, and
self-consistent.

---

## Table of Contents

1. [The Config Dataclass](#1-the-config-dataclass)
2. [RNG and Seeding](#2-rng-and-seeding)
3. [Weight Initialization](#3-weight-initialization)
4. [One-Hot Encoding](#4-one-hot-encoding)
5. [Numerical Gradient Checking](#5-numerical-gradient-checking)
6. [Quick Reference](#6-quick-reference)

---

## 1. The Config Dataclass

```python
@dataclass
class Config:
    lr: float = 1e-3        # learning rate
    clip_norm: float = 5.0  # gradient clip threshold (RNNs)
    eps: float = 1e-5       # numerical stability floor
```

**Why a dataclass instead of scattered constants?**

Every magic number that appears in more than one place is a bug waiting
to happen. `Config` centralises every default so a single change
propagates everywhere. The dataclass is also introspectable — you can
`print(Config())` and see every value at once.

**Usage pattern:**

```python
from core import Config

cfg = Config(lr=5e-4, clip_norm=1.0)   # override only what you need
# elsewhere in your training loop:
params = sgd_step(params, grads, lr=cfg.lr)
grads  = clip_grad(grads, max_norm=cfg.clip_norm)
```

---

## 2. RNG and Seeding

### The rule

> All randomness in nnscratch flows through `numpy.random.default_rng(seed)`.  
> **Never** call `np.random.normal(...)` directly.

```python
def seed_rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)
```

### Why this matters

NumPy's legacy `np.random.*` functions use a **global** random state.
Any call anywhere in the program can silently shift every subsequent
random number, making bugs non-reproducible.

`default_rng` creates an **independent** Generator object.
You thread it explicitly through every function that needs randomness:

```
rng = seed_rng(42)
    │
    ├──► init_weights(shape, rng)     ← consumes rng, advances its state
    ├──► make_dense_params(d_in, d_out, rng)
    └──► make_transformer_params(..., rng)
```

Because each `rng` call advances the state deterministically, the
same seed always produces the same weights, regardless of what other
code runs between calls.

### Reproducibility example

```python
rng_a = seed_rng(0)
rng_b = seed_rng(0)       # same seed → identical sequence

W_a = init_weights((3, 5), rng_a)
W_b = init_weights((3, 5), rng_b)

assert np.allclose(W_a, W_b)   # always True
```

---

## 3. Weight Initialization

```python
def init_weights(shape, rng, scale=0.01) -> np.ndarray:
    return rng.normal(0.0, scale, shape)

def init_zeros(shape) -> np.ndarray:
    return np.zeros(shape)
```

### Why not zeros for weights?

If all weights start at zero, every neuron in a layer computes the
exact same value — and receives the exact same gradient. The layer
never breaks its symmetry, and training stalls.

### Why small random values?

- **Small** (`scale=0.01`): keeps activations in the linear region
  of tanh / sigmoid at the start; prevents saturation.
- **Random**: breaks symmetry — every neuron starts from a different
  point and specialises during training.

```
scale = 0.01 → W values ≈ [-0.03, +0.03]

                     tanh curve
     1 ┤        ╭────────────
       │       ╱
     0 ┤──────╱────────────── x
       │     ╱
    -1 ┤────╯
          ↑
       Linear region near 0
       (gradient ≈ 1 here)
```

Biases (`b`) start at **zero** — that is safe because the weight
asymmetry already ensures different neurons.

---

## 4. One-Hot Encoding

```python
def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
```

Converts integer class labels into binary vectors for use in loss functions.

### Visual

```
indices = [2, 0, 1]    num_classes = 4

class:    0  1  2  3
         ─────────────
label 2: [0, 0, 1, 0]   ← 1 at position 2
label 0: [1, 0, 0, 0]   ← 1 at position 0
label 1: [0, 1, 0, 0]   ← 1 at position 1
```

### Implementation

```python
out = np.zeros((len(indices), num_classes))         # all zeros, shape (N, C)
out[np.arange(len(indices)), indices.astype(int)] = 1.0   # place the 1s
```

The second line uses NumPy's advanced indexing — `np.arange(N)` selects
each row, `indices` selects the column in that row.

---

## 5. Numerical Gradient Checking

This is the most important debugging tool in the library.

### The idea

For any function $f(x)$, the derivative at a point can be estimated
without any calculus using the **central finite difference**:


```math
\frac{df}{dx}\bigg|_{x_i} \approx \frac{f(x + h \cdot e_i) - f(x - h \cdot e_i)}{2h}
```


where $e_i$ is the unit vector in direction $i$ and $h$ is a tiny step
(default `1e-5`).

This estimate is accurate to $O(h^2)$ error — much better than the
one-sided version $\frac{f(x+h) - f(x)}{h}$ which has $O(h)$ error.

### Implementation walkthrough

```python
def numerical_gradient(loss_fn, x, h=1e-5):
    x = x.astype(np.float64)      # MUST use float64 — float32 loses precision
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])   # iterate every scalar element

    while not it.finished:
        idx = it.multi_index       # e.g. (2, 3) for a 2-D array
        orig = x[idx]

        x[idx] = orig + h          # nudge +h
        f_plus = float(loss_fn(x))

        x[idx] = orig - h          # nudge -h
        f_minus = float(loss_fn(x))

        grad[idx] = (f_plus - f_minus) / (2.0 * h)   # central difference
        x[idx] = orig              # restore
        it.iternext()

    return grad
```

`np.nditer` visits every scalar element regardless of array rank.
A (3, 5) weight matrix gets 15 separate perturbation calls.

### Relative error check

```python
def gradient_check(analytic, numeric, tol=1e-6):
    num = np.linalg.norm(analytic - numeric)
    den = np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12
    rel_err = num / den
    assert rel_err < tol
    return rel_err
```

**Why relative error, not absolute?**

If weights are tiny (e.g. `0.001`) the absolute error might be `1e-9`,
which sounds great. But if all gradients are `1e-7`, that `1e-9` error
is 1% of the gradient — actually terrible. Relative error normalises by
the scale of the gradients.

**Target:** `rel_err < 1e-6`

| rel_err | Diagnosis |
|---------|-----------|
| `< 1e-7` | Perfect |
| `1e-7 – 1e-5` | Acceptable (float64 rounding) |
| `1e-5 – 1e-3` | Something is probably wrong |
| `> 1e-3` | Bug in backward pass |

### Full gradient-check example

```python
import sys; sys.path.insert(0, "..")
from core import seed_rng, numerical_gradient, gradient_check

rng = seed_rng(0)
# Suppose we want to check dW for a dense layer
X  = rng.normal(size=(4, 3)).astype("float64")
W  = rng.normal(size=(3, 5)).astype("float64")
b  = np.zeros(5)

def loss_fn(W_flat):
    W_test = W_flat.reshape(3, 5)
    Z = X @ W_test + b
    return float(Z.sum())     # simplest possible loss

# Analytic gradient of sum(X @ W + b) w.r.t. W = X.T @ ones
analytic = X.T @ np.ones((4, 5))
numeric  = numerical_gradient(loss_fn, W.copy())
rel_err  = gradient_check(analytic, numeric)
print(f"rel_err = {rel_err:.2e}")   # ≈ 1e-11
```

---

## 6. Quick Reference

| Function | Signature | Returns |
|----------|-----------|---------|
| `seed_rng` | `(seed=0)` | `np.random.Generator` |
| `init_weights` | `(shape, rng, scale=0.01)` | `ndarray` of shape `shape` |
| `init_zeros` | `(shape)` | `ndarray` of zeros |
| `one_hot` | `(indices: (N,), num_classes: int)` | `(N, C)` float64 |
| `numerical_gradient` | `(loss_fn, x, h=1e-5)` | `ndarray` same shape as `x` |
| `gradient_check` | `(analytic, numeric, tol=1e-6)` | `float` rel_err |
| `Config` | dataclass | fields: `lr`, `clip_norm`, `eps` |

### Pitfalls

- **Use `float64` for gradient checks.** `float32` has only ~7 significant
  digits; the finite-difference estimate consumes 5 of them, leaving only 2
  for the gradient itself.
- **Do not mutate `x` outside `numerical_gradient`.** The function restores
  every element it perturbs, but if you pass a view of a larger array the
  restoration might touch the wrong memory.
- **h too small → underflow.** With `h = 1e-10` and `float64`, the
  subtraction `f(x+h) - f(x-h)` may produce zero due to cancellation.
  Stick with `h = 1e-5`.
