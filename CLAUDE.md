# CLAUDE.md — nnscratch

Pure-NumPy educational deep-learning library. No PyTorch/TensorFlow/JAX — ever.

## Project layout

```
core/
├── nnscratch.py          # top-level entry point; imports & re-exports everything
├── README.md             # main explainer (formulas, diagrams, quickstart)
├── PROJECT.md            # authoritative spec (read before making structural changes)
├── core/                 # §0 — RNG, weight init, one-hot, gradient checker, Config
├── activations/          # §1 — sigmoid, tanh, relu, softmax, MSE, cross-entropy
├── mlp/                  # §2 — dense layer, MLP forward/backward, SGD
├── cnn/                  # §3 — conv2d, max pool, flatten
├── rnn/                  # §4 — RNN cell, BPTT, gradient clipping
└── transformer/          # §5 — embeddings, attention, encoder/decoder
```

Each subfolder has `__init__.py` (implementation) and `README.md` (full derivation + diagrams).

## Running tests

```bash
python nnscratch.py          # runs the self-test suite (9 checks)
```

All 9 checks must pass. Target: `rel_err < 1e-6` for every gradient check (actual values are `~1e-9` to `~1e-11`).

## The forward/backward/cache contract

**Every** `*_forward` returns `(out, cache)`. **Every** `*_backward` accepts `(dout, cache)` and returns `(dX, grads_dict)`. This is uniform across all four families — never break it.

```python
out, cache = foo_forward(X, params)
dX, grads  = foo_backward(dout, cache)
params     = sgd_step(params, grads, lr=0.01)
```

Gradient key convention: param key `"W"` → grad key `"dW"`. `sgd_step` relies on this.

## Critical rules (from PROJECT.md §11)

- **Never** exponentiate raw logits — always subtract row max first (`x - x.max(axis=-1, keepdims=True)`).
- **Never** loop over batch samples in Python — vectorize over `N`.
- **BPTT shared-weight grads**: accumulate with `+=`, never overwrite `=`.
- **Never** mutate input arrays inside `*_forward`. Return new param dicts from optimizer.
- **All randomness** flows through `np.random.default_rng(seed)` — never `np.random.*` directly.
- **Decoder causal mask**: must be applied before softmax in self-attention; omitting it is the most common transformer bug.

## Shape contracts

| Family | Input | Output |
|--------|-------|--------|
| MLP | `(N, D_in)` | `(N, D_out)` |
| CNN conv | `(N, C_in, H, W)` — channels-first | `(N, C_out, H', W')` |
| CNN pool | `(N, C, H, W)` | `(N, C, H//k, W//k)` |
| RNN | `(N, T, D_in)` | `h: (N, T, H_dim)` |
| Transformer | `src/tgt: (N, T)` int token ids | `(N, T_tgt, V)` logits |

`H' = (H + 2P − kH) / S + 1` — conv output spatial size.

## Math rendering in READMEs

- **Display/block math**: use ` ```math\n...\n``` ` with a blank line before and after — always.
- **Inline math**: use `$formula$` with **no space** between `$` and the formula text.
- **Multi-line derivations**: wrap in `\begin{aligned}...\end{aligned}` with `&=` alignment and `\\` line breaks; bare newlines in a math block concatenate into one overflowing line.
- All LaTeX commands must be KaTeX-compatible (GitHub's renderer). Avoid `\eqref`, `\require`, `\bm`.

## Adding a new layer/architecture

1. Add `xxx_forward(X, params) -> (out, cache)` in the right subfolder's `__init__.py`.
2. Add `xxx_backward(dout, cache) -> (dX, grads)` matching the cache contract.
3. Add `make_xxx_params(..., rng)` if the layer has weights.
4. Register a gradient check in `nnscratch.py`'s `_run_checks()`.
5. Add a README section in the subfolder following: what/why → ASCII diagram → formulas → function table → annotated code snippet.
6. Export from `nnscratch.py`.

Checklist: gradient check passes (`< 1e-6`), inputs not mutated, shapes documented.

## Debugging guide

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `nan` in loss | Softmax overflow | Check max-subtraction; reduce lr |
| Gradient check fails | Missing transpose or un-accumulated BPTT | Compare analytic vs numeric per-element |
| Shape error | Contract violation | Print `.shape` at each forward stage |
| Decoder "too accurate" | Causal mask not applied | Apply look-ahead mask before softmax |
| RNN gradients exploding | No clipping | Use `clip_grad(grads, max_norm=5.0)` |
