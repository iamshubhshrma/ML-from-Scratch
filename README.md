# nnscratch

Pure-NumPy implementations of four neural-network families — feed-forward
networks, CNNs, RNNs, and Transformers — written for readability, not speed.
Every function maps directly to a mathematical formula. No PyTorch, TensorFlow,
or JAX dependency.

```
NumPy ≥ 1.24    Python ≥ 3.10
```

---

## Subpackages

| Folder | Section | Contents |
|--------|---------|----------|
| [`core/`](core/README.md) | §0 | RNG seeding, weight init, one-hot, gradient checker, `Config` |
| [`activations/`](activations/README.md) | §1 | Sigmoid, tanh, ReLU, softmax, MSE, cross-entropy |
| [`mlp/`](mlp/README.md) | §2 | Dense layer, MLP forward/backward, SGD |
| [`cnn/`](cnn/README.md) | §3 | Conv2D, max pooling, flatten |
| [`rnn/`](rnn/README.md) | §4 | RNN cell, BPTT, gradient clipping |
| [`transformer/`](transformer/README.md) | §5 | Embeddings, attention, encoder/decoder |

Each folder has its own **README.md** with full derivations, ASCII diagrams,
and annotated code walkthroughs.

---

## Quickstart

```python
import sys; sys.path.insert(0, "/path/to/nnscratch")
import nnscratch as nn
import numpy as np

rng = nn.seed_rng(42)

# 3-layer MLP: 4 → 16 → 8 → 3-class
params = [
    nn.make_dense_params(4, 16, rng),
    nn.make_dense_params(16, 8, rng),
    nn.make_dense_params(8, 3, rng),
]
X = np.random.default_rng(1).normal(size=(32, 4))
y = np.random.default_rng(1).integers(0, 3, size=32)

for step in range(300):
    logits, caches = nn.mlp_forward(X, params)
    dlogits = nn.cross_entropy_grad(logits, y)
    _, grads = nn.mlp_backward(dlogits, caches)
    params = [nn.sgd_step(params[i], grads[i], lr=0.01) for i in range(3)]

loss = nn.cross_entropy_loss(nn.mlp_forward(X, params)[0], y)
print(f"Final loss: {loss:.4f}")
```

Run the self-test suite:

```bash
python nnscratch.py
```

---

## The Forward / Backward / Cache Contract

**Every architecture** in this library follows the same pattern:

```
  params (dict)              X (input array)
       │                          │
       └──────────┬───────────────┘
                  ▼
         *_forward(X, params)
                  │
          (out, cache)
                  │
       ┌──────────┴───────────┐
       │                      │
      out               cache (saved for backward)
       │
  loss_fn(out, y) → loss
  loss_grad(out, y) → dout
       │
       └──────────────────────┐
                              ▼
                    *_backward(dout, cache)
                              │
                     (dX, grads dict)
                              │
                              ▼
                  sgd_step(params, grads, lr)
                              │
                           params'
                    (repeat for N epochs)
```

**Gradient key convention:** param key `"W"` → grad key `"dW"`.

---

## Architecture Formulas at a Glance

### MLP — Dense Layer


```math
Z = X \cdot W + b
```



```math
\frac{\partial L}{\partial W} = X^\top \cdot \frac{\partial L}{\partial Z}, \qquad
  \frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z} \cdot W^\top
```


### CNN — 2D Convolution


```math
Y[n,o,i,j] = b_o + \sum_{c,u,v} X[n,\, c,\, iS+u,\, jS+v] \cdot W[o,c,u,v]
```



```math
H' = \left\lfloor \frac{H + 2P - k}{S} \right\rfloor + 1
```


### RNN — Recurrent Cell


```math
h_t = \tanh\!\left(x_t W_{xh} + h_{t-1} W_{hh} + b_h\right)
```



```math
\frac{\partial L}{\partial W_{xh}} = \sum_{t=1}^{T} \frac{\partial L}{\partial h_t}(1-h_t^2)\, x_t^\top \quad \leftarrow \text{accumulate, never overwrite}
```


### Transformer — Scaled Dot-Product Attention


```math
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
```



```math
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \quad
  PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
```



```math
\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta
```


---

## Gradient Checking

Verify any backward pass against the central finite difference:


```math
\frac{\partial f}{\partial x_i} \approx \frac{f(x + h\,e_i) - f(x - h\,e_i)}{2h}
```


```python
import nnscratch as nn
import numpy as np

rng = nn.seed_rng(0)
X = rng.normal(size=(4, 3)).astype(np.float64)
p = [nn.make_dense_params(3, 5, rng), nn.make_dense_params(5, 2, rng)]
y = np.array([0, 1, 0, 1])

def loss_fn(W_flat):
    p[0]["W"] = W_flat.reshape(3, 5)
    logits, _ = nn.mlp_forward(X, p)
    return nn.cross_entropy_loss(logits, y)

logits, caches = nn.mlp_forward(X, p)
_, grads = nn.mlp_backward(nn.cross_entropy_grad(logits, y), caches)

numeric = nn.numerical_gradient(loss_fn, p[0]["W"].copy())
rel_err = nn.gradient_check(grads[0]["dW"], numeric)
print(f"rel_err = {rel_err:.2e}")   # target: < 1e-6
```

**Tips:**
- Always use `float64` for gradient checks.
- Default step size `h = 1e-5` is optimal — smaller causes floating-point cancellation.
- A `rel_err > 1e-3` indicates a bug in the backward pass.

---

## Glossary

| Term | Definition |
|------|-----------|
| Forward pass | Computing outputs from inputs: `out, cache = fn(X, params)` |
| Backward pass | Computing gradients via chain rule: `dX, grads = fn_backward(dout, cache)` |
| Cache | Tensors saved in `*_forward` that `*_backward` needs — never recomputed |
| BPTT | Backpropagation Through Time — the RNN backward that accumulates shared-weight grads across timesteps |
| Logits | Raw pre-softmax output scores |
| `d_model` | Transformer hidden width |
| `d_k` | Per-head attention dimension = `d_model / num_heads` |
| Causal mask | Upper-triangular `-inf` mask; prevents decoder from attending to future tokens |
| Padding mask | `-inf` at `<pad>` positions; prevents attention to filler tokens |
| Gradient check | Relative error between analytic and finite-difference gradients — target `< 1e-6` |
| Channels-first | Tensor layout `(N, C, H, W)` — used throughout this library |
