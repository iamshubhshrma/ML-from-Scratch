# PROJECT.md — `nnscratch`

A from-scratch deep learning teaching package. Pure NumPy implementations of the four
architecture families — feed-forward neural networks, CNNs, RNNs, and encoder–decoder
Transformers — exposed as plain functions, plus a single comprehensive `README.md`
explaining the math, diagrams, and how each code snippet maps to the theory.

> **Rule:** No training-framework dependency (no PyTorch / TensorFlow / JAX). NumPy only. The point is pedagogy, not performance.

---

## 1. Overview

| Item | Value |
|------|-------|
| Name | `nnscratch` |
| What it is | An educational Python package implementing neural networks, CNNs, RNNs, and Transformers entirely from scratch as documented functions. |
| What it does | Provides forward + backward passes for each architecture, written for readability, with a `README.md` that derives every formula and links it to the code. |
| Who it is for | Learners, interviewees, and educators who want to understand *what the math actually does* rather than call a library. |
| Deliverables | Exactly two files: `nnscratch.py` (the package) and `README.md` (the explainer). |
| How it is run | `import nnscratch as nn` in a REPL/script, or read `README.md` top-to-bottom as a course. |
| Runtime | CPU, single process. NumPy vectorized. No GPU. |

> **Rule:** The two deliverables must stay in sync — every public function in `nnscratch.py` must have a matching subsection in `README.md`, and every formula in `README.md` must point to the function that implements it.

---

## 2. Goals and Non-Goals

### Goals
- Implement forward **and** backward passes for all four families using only NumPy.
- Express each concept as small, composable, named functions (functional style, not heavy OOP).
- Make gradients explicit and verifiable (every backward has a numerical-gradient check target).
- Ship a `README.md` that is self-contained: formulas, derivations, ASCII diagrams, and per-function explanations.
- Keep each function independently readable — a learner can study `conv2d_forward` without reading the whole file.

### Non-Goals
| Excluded | Reason |
|----------|--------|
| GPU / CUDA acceleration | Obscures the math; out of teaching scope. |
| Autograd / computational graph engine | We hand-derive backward passes on purpose; an autograd engine hides the lesson. |
| State-of-the-art accuracy or speed | Pedagogy over benchmarks; naive loops are kept where they clarify. |
| Pretrained weights / model zoo | Nothing to teach; adds bulk. |
| Data loaders, augmentation, distributed training | Orthogonal engineering concerns. |
| Tokenizer training (BPE/WordPiece) | Transformer section assumes integer token ids are given. |
| Packaging to PyPI, CLI, web UI | Two flat files is the entire surface area. |

---

## 3. Technology Decisions

| Layer | Choice | Reason |
|-------|--------|--------|
| Language | Python 3.10+ | Ubiquitous in ML education; type hints + structural pattern matching available. |
| Numerics | NumPy ≥ 1.24 | Vectorized array math without hiding the algorithm; closest "honest" layer to the math. |
| Style | Pure functions + small dataclasses for config | Functions map 1:1 to formulas; state passed explicitly so gradients are traceable. |
| Docs | Single `README.md`, GitHub-flavored Markdown + LaTeX math (`$...$`) | Renders math on GitHub; one file matches the "two files only" constraint. |
| Diagrams | ASCII art inside fenced code blocks | Version-controllable, no image assets, renders everywhere. |
| Random | `numpy.random.default_rng(seed)` | Reproducible inits and dropout masks. |

### Considered and rejected
| Option | Rejected because |
|--------|------------------|
| PyTorch/TensorFlow | Defeats the entire "from scratch" purpose. |
| Numba/Cython for conv | Adds a build step and hides the loop being taught. |
| Building a full `Tensor`+autograd class | Large, and the explicit backward derivations *are* the curriculum. |
| Jupyter notebook as deliverable | User asked for `.py` + `.md`; notebooks diff badly and mix output state. |
| Mermaid diagrams | Doesn't render in all Markdown viewers; ASCII is universal. |

---

## 4. Architecture

Single module, sectioned by architecture family. One file so it stays importable and copy-pasteable.

```
nnscratch.py
├── §0  Core utilities          random init, numerical gradient checker, one-hot, seeding
├── §1  Activations & losses    sigmoid, tanh, relu, softmax, mse, cross_entropy (+ grads)
├── §2  Neural Network (MLP)    dense_forward/backward, mlp_forward/backward, sgd_step
├── §3  CNN                     conv2d_forward/backward, max_pool_forward/backward, flatten
├── §4  RNN                     rnn_cell_forward/backward, rnn_forward/backward (BPTT)
└── §5  Transformer (enc-dec)   embedding, positional_encoding, scaled_dot_product_attention,
                                multi_head_attention, layer_norm, feed_forward,
                                encoder_layer, decoder_layer, transformer_forward
```

| Unit | Role (one line) |
|------|-----------------|
| **§0 Core utilities** | Shared helpers: weight inits, finite-difference gradient checker, one-hot encoding, RNG seeding. |
| **§1 Activations & losses** | Element-wise nonlinearities and loss functions, each paired with its derivative. |
| **§2 MLP** | A single dense layer (affine + activation) composed into a multi-layer perceptron with backprop. |
| **§3 CNN** | 2D convolution, max pooling, and flatten — forward and backward — for grid-structured input. |
| **§4 RNN** | A recurrent cell and the sequence loop, with backpropagation-through-time. |
| **§5 Transformer** | Embeddings, positional encoding, attention, and the full encoder–decoder stack forward pass. |

> **Rule:** No function in §3–§5 may import or call a deep-learning library. They compose only §0–§1 and NumPy.

> **Rule:** Every `*_forward` returns `(output, cache)`; every `*_backward` consumes that `cache`. This contract is uniform across all four families so learners see one pattern repeated.

---

## 5. Data

The package operates on plain NumPy arrays. There are no persisted schemas; the "data model" is the array-shape contract for each family. **Batch dimension is `N` and comes first.**

### 5.1 Shape contracts

| Family | Input shape | Output shape | Notes |
|--------|-------------|--------------|-------|
| MLP | `(N, D_in)` | `(N, D_out)` | `D` = feature dimension. |
| CNN conv | `(N, C_in, H, W)` | `(N, C_out, H', W')` | Channels-first. `H',W'` from §7.2. |
| CNN pool | `(N, C, H, W)` | `(N, C, H//k, W//k)` | `k` = pool size. |
| RNN | `(N, T, D_in)` | `h: (N, T, H_dim)` | `T` = timesteps, `H_dim` = hidden size. |
| Transformer | `src,tgt: (N, T_src), (N, T_tgt)` int32 token ids | `(N, T_tgt, V)` logits | `V` = vocab size. |

### 5.2 Parameter containers

Parameters are dicts of named arrays so they print readably and serialize trivially.

```python
# Dense layer params
{"W": ndarray(D_in, D_out), "b": ndarray(D_out,)}

# Conv layer params
{"W": ndarray(C_out, C_in, kH, kW), "b": ndarray(C_out,)}

# RNN cell params
{"Wxh": ndarray(D_in, H), "Whh": ndarray(H, H), "bh": ndarray(H,)}

# Multi-head attention params
{"Wq","Wk","Wv","Wo": each ndarray(d_model, d_model)}
```

### 5.3 Concrete examples (≥2 per entity)

```python
# MLP input — 2 samples, 3 features
X = np.array([[0.5, -1.0, 2.0],
              [1.5,  0.0, -0.5]])            # shape (2, 3)

# CNN input — 1 sample, 1 channel, 4x4 image  (second example: 2 samples, 3 channels)
img = np.arange(16).reshape(1, 1, 4, 4).astype(float)   # shape (1,1,4,4)
batch = np.random.default_rng(0).normal(size=(2,3,8,8))  # shape (2,3,8,8)

# RNN input — 2 sequences, 5 timesteps, 4 features  (second: 1 seq, 10 steps, 4 feats)
seq = np.zeros((2, 5, 4)); seq2 = np.zeros((1, 10, 4))

# Transformer ids — 2 sentences, src len 6 / tgt len 5  (second: batch of 1)
src = np.array([[5,7,2,9,1,0],[3,3,8,4,0,0]])   # 0 = <pad>
tgt = np.array([[1,5,7,2,0],[1,3,8,0,0]])        # 1 = <bos>
```

### 5.4 Ownership / mutability rules

| Data | Owner | How it may change |
|------|-------|-------------------|
| Input arrays `X`, `seq`, `src/tgt` | Caller | Read-only inside functions; never mutated in place. |
| Param dicts | Caller | Mutated only inside `*_step` optimizer functions, returned as new dicts. |
| `cache` tuples | Producing `*_forward` | Opaque to caller; consumed once by the matching `*_backward`. |

> **Rule:** Forward functions never mutate their inputs. Optimizer steps return new param dicts rather than editing in place, so a learner can diff before/after.

---

## 6. Flow

### 6.1 Generic train/inference lifecycle (all families)

```
            params (dict)            X (batch)
                |                        |
                v                        v
        +------------------------------------------+
        |  *_forward(X, params)  ->  (out, cache)  |
        +------------------------------------------+
                |                        |
            out v                  cache | (saved tensors for backward)
                v                        |
        +-------------------+            |
        | loss_fn(out, y)   |--> loss    |
        | loss_grad(out, y) |--> dout    |
        +-------------------+            |
                                  dout   v
        +------------------------------------------+
        | *_backward(dout, cache) -> grads (dict)  |
        +------------------------------------------+
                                         |
                                  grads  v
        +------------------------------------------+
        | sgd_step(params, grads, lr) -> params'   |
        +------------------------------------------+
                          |
                          v   (repeat for epochs)
```

### 6.2 Per-family forward composition

```
MLP:        X → dense → act → dense → act → ... → logits → softmax

CNN:        img → conv2d → relu → max_pool → ... → flatten → dense → logits

RNN:        x_1..x_T, h_0=0
            for t: h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)   (carry h across t)
            outputs = h_1..h_T

Transformer (encoder–decoder):
            ENCODER:  embed(src)+pos → [ MHA(self) → +&LN → FFN → +&LN ] ×L  → memory
            DECODER:  embed(tgt)+pos → [ masked MHA(self) → +&LN
                                         → MHA(cross: q=dec, k,v=memory) → +&LN
                                         → FFN → +&LN ] ×L
                      → linear → logits over V
```

### 6.3 Transformer attention masking states

| Mask | Where | Effect |
|------|-------|--------|
| Padding mask | encoder self-attn, decoder cross-attn | Zeroes attention to `<pad>` positions (set score `-inf` pre-softmax). |
| Causal (look-ahead) mask | decoder self-attn | Position `i` may attend only to `j ≤ i`; upper triangle set to `-inf`. |

---

## 7. Algorithms and Logic

All formulas below are stated here and re-derived in `README.md` next to their function.

### 7.1 Activations, losses, and their gradients

| Name | Forward | Derivative (used in backward) |
|------|---------|-------------------------------|
| Sigmoid | $\sigma(x)=\dfrac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ |
| Tanh | $\tanh(x)$ | $1-\tanh^2(x)$ |
| ReLU | $\max(0,x)$ | $\mathbb{1}[x>0]$ |
| Softmax | $\dfrac{e^{x_i}}{\sum_j e^{x_j}}$ | Jacobian folded into cross-entropy grad below |
| MSE | $\frac{1}{N}\sum (\hat y - y)^2$ | $\frac{2}{N}(\hat y - y)$ |
| Softmax + Cross-entropy | $-\sum_i y_i \log \hat y_i$ | $\hat y - y$ (clean combined gradient) |

> **Rule:** Softmax is computed with the max-subtraction trick `x - x.max(axis=-1, keepdims=True)` for numerical stability. Never exponentiate raw logits.

### 7.2 Dense (affine) layer

```
forward:   Z = X · W + b
backward:  dW = Xᵀ · dZ ;  db = sum(dZ, axis=0) ;  dX = dZ · Wᵀ
```
Complexity: `O(N · D_in · D_out)`.

### 7.3 2D convolution

Output spatial size:
```
H' = (H + 2P − kH) / S + 1
W' = (W + 2P − kW) / S + 1      (P = padding, S = stride)
```
Forward (cross-correlation, as in DL):
$$ Y[n,o,i,j] = b_o + \sum_{c}\sum_{u}\sum_{v} X[n,c,iS+u,jS+v]\,\cdot\,W[o,c,u,v] $$
Backward yields `dX`, `dW`, `db` via the transposed (flipped) correlation. Naive loop complexity `O(N·C_out·C_in·H'·W'·kH·kW)`.

> **Rule:** A naive nested-loop conv is the *teaching* implementation. An optional `im2col` vectorized variant may be added later (see Roadmap) but must produce identical outputs (checked against the loop).

### 7.4 Max pooling
```
forward:  Y[n,c,i,j] = max over the k×k window of X
backward: gradient routed only to the argmax position of each window (others 0)
```

### 7.5 RNN cell + BPTT
```
forward (per step):   h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)
backward (through time): accumulate dWhh, dWxh, dbh across t = T..1
                         dh_{t-1} += (dh_t * (1 - h_t²)) · Whhᵀ
```
> **Rule:** BPTT sums gradients of the *shared* weights over all timesteps; do not overwrite, accumulate. Gradient clipping (`clip_grad`, default norm 5.0) is provided because vanilla RNNs explode.

### 7.6 Scaled dot-product attention
$$ \text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V $$
where `M` is the additive mask (`0` or `-inf`). The `√d_k` factor keeps logits from saturating softmax. Complexity `O(T² · d_k)`.

### 7.7 Multi-head attention
```
split d_model into h heads of size d_k = d_model/h
per head: project Q,K,V → attention → concat heads → output projection Wo
```

### 7.8 Positional encoding (sinusoidal)
$$ PE_{(pos,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right),\quad
   PE_{(pos,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right) $$

### 7.9 Layer normalization
$$ \text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta $$
over the feature dimension, with learnable `γ, β` and `ε = 1e-5`.

---

## 8. Design System

Not applicable — this is a numerical library with no UI. The only "presentation" surface is `README.md`, governed by §12 documentation conventions (ASCII diagrams, LaTeX math, consistent function-doc layout).

---

## 9. Accessibility and Standards

| Concern | Rule |
|---------|------|
| Math rendering | Use `$...$` / `$$...$$`; also state each formula in words so it's readable when math doesn't render or via screen reader. |
| Diagrams | ASCII inside ``` fences; never an image-only diagram. |
| Code readability | PEP 8, type hints on every public function, ≤ 88 char lines. |
| Determinism | Every stochastic function accepts a `seed`/`rng` so examples are reproducible. |
| Numerical robustness | Stable softmax, `ε` in every divide-by-std/var, gradient clipping in RNN. |

---

## 10. Performance

Performance is explicitly *secondary* to clarity, but targets keep examples runnable on a laptop.

| Target | Value | Protecting rule |
|--------|-------|-----------------|
| MLP forward (N=256, 3 layers) | < 50 ms | Vectorized matmuls, no Python loops over samples. |
| Conv forward (naive, 2×3×32×32) | < 2 s | Acceptable for teaching; loop documented as the bottleneck. |
| RNN forward (N=32, T=50) | < 200 ms | Loop over `T` only, vectorized over `N` and features. |
| Transformer forward (N=8, T=32, L=2) | < 1 s | Batched einsum attention; `T²` memory noted in docs. |
| Gradient check tolerance | rel-err < 1e-6 | Finite-difference `h = 1e-5`, double precision. |

> **Rule:** Vectorize over the batch dimension everywhere. The only hand-written Python loops permitted are over timesteps (RNN), layers (Transformer), and conv spatial/kernel positions (teaching version).

---

## 11. What to Avoid

| Anti-pattern | Why harmful | Do instead |
|--------------|-------------|-----------|
| Exponentiating raw logits in softmax | Overflow → `nan` | Subtract row max first. |
| Looping over batch samples in Python | 10–100× slower, hides the vectorized math | Use NumPy broadcasting / matmul. |
| Overwriting shared-weight grads in BPTT | Silently wrong gradients | Accumulate with `+=` across timesteps. |
| Mutating input arrays in `*_forward` | Breaks caller assumptions, corrupts gradient checks | Treat inputs as read-only; copy if needed. |
| Hidden global state / module-level RNG | Non-reproducible, untestable | Pass `rng`/`seed` explicitly. |
| Mismatched forward/backward `cache` | Backward reads stale shapes → cryptic errors | Honor the `(out, cache)` contract uniformly. |
| Forgetting the causal mask in decoder self-attn | Information leak from future tokens; "too good" results | Apply look-ahead mask before softmax. |
| Big "do-everything" classes | Obscures which formula runs where | Keep one function per concept. |
| Undocumented function | Breaks the README↔code sync rule | Add a README subsection in the same PR. |

---

## 12. Documentation conventions (`README.md` contract)

Because the README is half the deliverable, its structure is specified, not freeform.

`README.md` outline:
```
1. What is this / install / quickstart
2. Mental model: forward/backward/cache contract (shared by all 4)
3. Neural Networks (MLP)
4. Convolutional Neural Networks
5. Recurrent Neural Networks
6. Transformers (encoder–decoder)
7. Gradient checking & how to verify correctness
8. Glossary
```
Each architecture section (3–6) MUST contain, in order:
1. **What & why** — one paragraph of intuition.
2. **Diagram** — ASCII block diagram of the forward flow.
3. **Formulas** — the math from §7, in words + LaTeX.
4. **Functionalities** — table mapping each function to what it does + its shapes.
5. **Code snippet walkthrough** — the actual function signature/body excerpt from `nnscratch.py`, annotated line-by-line, explaining how the snippet realizes the formula above it.

> **Rule:** Every code snippet shown in `README.md` must be copied verbatim from `nnscratch.py` (no drift). Every public function listed in §4 must appear in exactly one architecture section.

---

## 13. Testing

No external test framework required; tests are runnable as `python -m nnscratch --check` or inline `assert`s in a `if __name__ == "__main__":` block.

### Core
- [ ] `gradient_check` returns rel-error < 1e-6 for **every** `*_backward` against finite differences.
- [ ] Stable softmax handles logits of magnitude 1e3 without `nan`.
- [ ] All forward functions reject wrong-rank inputs with a clear `ValueError`.
- [ ] Forward functions do not mutate inputs (`np.shares_memory` / copy-and-compare check).

### MLP
- [ ] 2-layer MLP overfits 4 XOR points to ~0 loss within 2000 steps.
- [ ] `dense_backward` shapes match params exactly.

### CNN
- [ ] `conv2d_forward` output spatial size matches the `H'`,`W'` formula for several stride/pad combos.
- [ ] Naive conv equals `im2col` conv (if/when added) within 1e-10.
- [ ] `max_pool_backward` routes gradient only to argmax cells (sum of grad mask == N·C·H'·W').

### RNN
- [ ] `rnn_forward` reproduces a hand-computed `h_1` for a 1-step toy input.
- [ ] BPTT grads pass gradient check on a T=4 sequence.
- [ ] Gradient clipping caps global norm at the configured threshold.

### Transformer
- [ ] Causal mask makes attention weights strictly lower-triangular (upper == 0).
- [ ] Padding mask zeroes attention to `<pad>` columns.
- [ ] Attention weights sum to 1 across the key axis.
- [ ] `transformer_forward` output shape == `(N, T_tgt, V)`.
- [ ] Permuting unmasked input positions permutes outputs identically (permutation-equivariance sanity check, pre-positional-encoding).

### Docs
- [ ] Every public function in `nnscratch.py` has a matching README subsection (grep check).
- [ ] Every snippet block in README matches current source (string-membership check).

---

## 14. Compatibility

| Environment | Support |
|-------------|---------|
| Python | 3.10, 3.11, 3.12 |
| NumPy | ≥ 1.24 |
| OS | Linux, macOS, Windows (pure Python + NumPy) |
| Hardware | Any CPU; no GPU, no AVX requirement beyond NumPy's own |
| Markdown viewers | GitHub, VS Code preview (math via KaTeX); ASCII diagrams render everywhere |

---

## 15. Maintenance

| To change… | Do this |
|------------|---------|
| An activation/loss | Edit §1; add forward + derivative together; re-run gradient check. |
| A layer's math | Edit the `*_forward`, update the matching `*_backward`, then update its README formula + snippet in the same change. |
| Numerical stability | Adjust `ε` / clip constants in §0; document the new value in README §7. |
| Default hyperparams (lr, clip, ε) | Centralize in a `Config` dataclass in §0; never hardcode inline. |
| Add reproducibility | All randomness flows through `default_rng(seed)`; never call `np.random.*` directly. |

### Debugging
1. **`nan` in loss** → check softmax stability and learning rate; print intermediate `cache` norms.
2. **Gradient check fails** → isolate the single function; compare analytic vs numeric per-element; usual culprit is a missing transpose or un-accumulated BPTT grad.
3. **Shape error** → every function documents its shape contract (§5.1); print `.shape` at each stage of the forward composition (§6.2).
4. **Decoder "too accurate"** → causal mask likely not applied.

---

## 16. Extending

To add a **new layer/architecture** (e.g., LSTM, batch-norm, ViT patch embed):

1. Add `xxx_forward(inputs, params) -> (out, cache)` in the correct section of `nnscratch.py`.
2. Add `xxx_backward(dout, cache) -> grads` honoring the cache contract (§4 Rule).
3. Add a `make_xxx_params(..., rng)` initializer to §0 if it has weights.
4. Register it in the `__main__` gradient-check suite.
5. Add a README subsection following the 5-part template (§12): what/why → diagram → formulas → functionality table → annotated snippet.

Validation checklist before "done":
- [ ] `gradient_check` passes (< 1e-6).
- [ ] Forward does not mutate inputs.
- [ ] Shapes documented in §5.1-style table.
- [ ] README subsection added; grep sync test passes.
- [ ] Stable under extreme inputs (large logits, long sequences).

---

## 17. Roadmap

| Version | Headline change |
|---------|-----------------|
| v0.1 | MLP + activations/losses + gradient checker + README mental-model section. |
| v0.2 | CNN: naive conv2d, max pool, flatten, full backward. |
| v0.3 | RNN cell + BPTT + gradient clipping. |
| v0.4 | Transformer encoder–decoder forward (attention, MHA, LN, FFN, pos-enc, masks). |
| v0.5 | Transformer backward pass + end-to-end gradient check. |
| v0.6 | `im2col` vectorized conv (output-identical to naive) for speed lessons. |
| v0.7 | LSTM & GRU cells as RNN extensions. |
| v1.0 | Worked end-to-end mini-examples (XOR, tiny MNIST patch, char-RNN, toy copy-task seq2seq) embedded in README. |

### Known limitations (current scope)
- Transformer ships forward-first; backward lands in v0.5.
- Conv is `O(...·kH·kW)` naive loop — slow on large images by design.
- No batching across variable-length sequences beyond padding + masks.
- No learned positional embeddings (sinusoidal only initially).

---

## 18. Glossary

| Term | Meaning |
|------|---------|
| Forward pass | Computing outputs from inputs through the network. |
| Backward pass | Computing gradients of the loss w.r.t. parameters via the chain rule. |
| Cache | Tensors saved during forward and reused in backward; the contract linking the two. |
| BPTT | Backpropagation Through Time — unrolling an RNN over timesteps and summing shared-weight gradients. |
| Logits | Pre-softmax raw scores. |
| `d_model` | Transformer embedding/hidden width. |
| `d_k` | Per-head key/query dimension = `d_model / num_heads`. |
| Causal / look-ahead mask | Prevents a decoder position from attending to future positions. |
| Padding mask | Prevents attention to `<pad>` filler tokens. |
| im2col | Reshaping conv patches into columns to turn convolution into one big matmul. |
| Gradient check | Verifying analytic gradients against finite-difference numeric estimates. |
| `<bos>` / `<pad>` | Beginning-of-sequence / padding special tokens. |
| Channels-first | Tensor layout `(N, C, H, W)`. |

---

*Two files ship: `nnscratch.py` (this spec's §4–§7 in code) and `README.md` (this spec's §7 + §12 as prose). No implementation is included in this PROJECT.md — it is the specification only.*
