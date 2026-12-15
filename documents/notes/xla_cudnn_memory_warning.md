# XLA / cuDNN Memory Warning Investigation (`RecurrentActorCritic`)

> **Hardware tested:** NVIDIA GeForce RTX 3070 Laptop GPU (8 GiB VRAM)  
> **Experiment config:** `f2_1v0_gru_short` (`T = 128`, `num_envs = 512`, `num_minibatches = 8`, `b = 128` sequences/minibatch)

---

## 1. Observed Symptom

When compiling `train_chunk` for the `1D-CNN + GRU` (`gru`) model, XLA prints warnings during startup compilation:

```text
W hlo_rematerialization.cc:3925] Can't reduce memory use below 5.61GiB by rematerialization; only reduced to 85.48GiB, down from 85.48GiB originally
W hlo_rematerialization.cc:3925] Can't reduce memory use below 5.51GiB by rematerialization; only reduced to 130.16GiB, down from 130.16GiB originally
W bfc_allocator.cc:504] Allocator (GPU_0_bfc) ran out of memory trying to allocate 85.50GiB ... The caller indicates that this is not a failure, but this may mean that there could be performance gains if more memory were available.
W bfc_allocator.cc:504] Allocator (GPU_0_bfc) ran out of memory trying to allocate 130.18GiB ...
```

*(At `num_envs = 1024`, the reported numbers double to `260.32 GiB`.)*

Despite the `85–260 GiB` numbers, training proceeds normally afterward.

---

## 2. Isolation Experiments & Measurements

Using `jax.jit(...).lower(...).compile().memory_analysis()` and targeted microbenchmarks:

### A. Isolating Which Stage Triggers the Warning
| Component Tested | XLA Warnings | Compiled `temp_size_GiB` |
| :--- | :--- | :--- |
| `rollout` only (`128` env steps × `512` envs) | **None** | `0.0205 GiB` |
| `ScannedRNN` (`value_and_grad`, `T=128, b=128`) | **None** | `0.1622 GiB` |
| `Encoder` (`value_and_grad`, `(128, 128, 909)`) | **`85.48 GiB` & `130.16 GiB`** | `0.8953 GiB` |
| Single minibatch `value_and_grad(loss_fn)` | `85.48 GiB` & `130.16 GiB` | `1.1116 GiB` |
| Full `train_chunk` (`updates_per_chunk = 1`) | `85.48 GiB` & `130.16 GiB` | `2.0350 GiB` |
| Full `train_chunk` (`updates_per_chunk = 50`) | `85.48 GiB` & `130.16 GiB` | `2.0342 GiB` |

**Finding:** `rollout`, `ScannedRNN` (GRU), and outer `train_chunk` loop length (`1` vs `50`) are **not** the source. The warning comes **solely from `Encoder`** ([src/models/rnn.py](../../src/models/rnn.py)), which flattens `(T, b, 90, 10)` into `(16384, 90, 10)` for two `nn.Conv(32, kernel_size=(5,), padding="VALID")` layers.

### B. Testing `nn.remat(Encoder)` and `nn.scan` Over `T`
| Variant | XLA Warnings | `temp_GiB` | 50 Grad Steps (`Encoder`) | Checkpoint Compatible? |
| :--- | :--- | :--- | :--- | :--- |
| **Current `Encoder`** (batched `(16384, 90, 10)`) | `85.48` / `130.16 GiB` | `0.8953 GiB` (`2.034 GiB` full) | **`1.618 s`** | **Yes** |
| **`nn.remat(Encoder)`** | `85.48` / `130.16 GiB` *(unchanged)* | `1.9750 GiB` *(full `train_chunk`)* | — | Yes |
| **`nn.scan` over `T`** (`(128, 90, 10)` × 128) | **None** | `0.8269 GiB` | `2.182 s` *(35% slower)* | No (changes param names) |

### C. Disabling XLA GPU Kernel Autotuning
Running the exact same `Encoder` benchmark with `XLA_FLAGS="--xla_gpu_autotune_level=0"`:

| Setting | XLA Warnings | `Encoder` `temp_GiB` | 50 Grad Steps (`Encoder`) |
| :--- | :--- | :--- | :--- |
| **Default (autotune ON)** | `85.48` / `130.16 GiB` | `0.8953 GiB` | **`1.618 s`** |
| **`--xla_gpu_autotune_level=0`** | **None** | `0.8953 GiB` *(identical)* | `3.154 s` *(~2× slower)* |

---

## 3. Root Cause & What Actually Happens

1. **Compile-time cuDNN/XLA autotuning:** Because `Encoder` passes a large flattened batch (`16,384` items) to `nn.Conv`, XLA's GPU autotuner probes candidate convolution/rematerialization plans that request huge temporary workspaces (`85–130 GiB`).
2. **Safe fallback:** When `bfc_allocator` reports that `85–130 GiB` is unavailable, XLA discards those candidates and selects a memory-safe tiled kernel + buffer schedule (`0.895 GiB` for `Encoder`, `2.034 GiB` for `train_chunk`).
3. **No data is dropped:** Every decision step (`T = 128`), environment (`num_envs`), and minibatch sequence (`b`) is computed identically.
4. **What is not measured here:** Whether a `130 GiB` workspace algorithm on >130 GB hardware would outperform `1.618 s` cannot be measured on an 8 GB GPU.

---

## 4. Conclusion & Recommendation

- **Keep the current `Encoder` and leave autotuning ON.**
- The warning is a harmless compile-time probe message; actual `train_chunk` temp VRAM is **`2.03 GiB`** (`num_envs = 512`).
- Disabling autotuning (`--xla_gpu_autotune_level=0`) hides the warning but makes `Encoder` **~2× slower** (`3.154 s` vs `1.618 s`), and scanning over `T` makes it **35% slower** (`2.182 s` vs `1.618 s`) while breaking existing checkpoint parameter names.
