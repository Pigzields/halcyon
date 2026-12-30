# Halcyon — `cuda-8gb-tuned` (Linux 8 GiB SM86 Patch Stack)

Personal fork of **[Skyrayss/halcyon](https://github.com/Skyrayss/halcyon)** (commit `1416947`, itself forked from **[simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)**) tuned for running **Qwen4-35B-A3B** + **DFlash2 (`DBlaze-FT`)** on an **8 GiB NVIDIA Ampere GPU (`sm_86`) + 32 GiB RAM** under Linux.

> **Status / Scope:** Tested on **Linux + CUDA 13.1 (`RTX 3070 Ti 8 GiB`, `sm_86`, Ryzen 5 5600X, 32 GiB RAM)**. Shared as-is for reproducibility and upstream cherry-picking — no prebuilt binaries and untested on Windows / Metal / ROCm. Original upstream docs remain intact: [`README_HALCYON_ZH.md`](README_HALCYON_ZH.md) (original Chinese README), [`HALCYON.md`](HALCYON.md), [`PATCHES.md`](PATCHES.md), and [`NOTICE`](NOTICE).

> **Credits:** Built on [Skyrayss/halcyon](https://github.com/Skyrayss/halcyon) (`1416947`), [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata), [appergb/Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo), and [Basalt](https://github.com/jesdga95/basalt), benchmarked with `Swift-Qwen4-35B-A3B-GSQ-RCO` (`Q4_K_S`, earlier `Q3_K`), `PQEP50-v3`, `Swift Uncensored`, and the `DBlaze-FT` DFlash2 speculative drafter.

> **AI transparency:** Full transparency: I didn't hand-write any of the C++/CUDA code myself — I directed the experiments, model picks, and testing while AI coding assistants (and the local Qwen4 model itself for reverse-engineering bottlenecks) wrote and ported all the patches and benchmark scripts. Everything here was compiled, unit-tested, and measured live on my RTX 3070 Ti.

---

## What's added on top of `Skyrayss/halcyon` (`1416947`)

1. **Custom SM80+ `IQ3_S` / `IQ4_XS` Tensor Core MoE prefill kernel (`moe_iq3s_tc.{cu,hpp}`):** Opt-in fused gate/up/SwiGLU/Q8_1 + down Tensor Core prefill kernel for routed experts, with one switch per format. Gate + up and down are taken by their own type; any other type (`Q3_K`, `Q4_K`) falls through to the stock path.
   - `STRATA_POLY_CUDA_MOE_IQ4XS_TC=1`: **`IQ4_XS` (ggml type 23)**. Prompt reading is **8-9% faster** on both 4-bit Swift models (see [benchmarks](#2-iq4_xs-kernel-on-vs-off)).
   - `STRATA_POLY_CUDA_MOE_IQ3S_TC=1`: **`IQ3_S` (ggml type 21)**, for example `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_S` (`91` `IQ3_S` expert tensors, `2,903 tok/s` cold prefill at 57K).
   - It runs the experts cached in VRAM and those streamed from RAM. `moe_iq3s_tc_test.cu` checks both formats against the reference kernels at 0 ULP.
2. **Non-finite (`NaN`) logit guard & `#879`/`#963` recovery (`nonfinite_error.hpp`, `sampler.hpp`, `draft_head_screen.cu`, `engine.cpp`, `main.cpp`):** Prevents silent uniform-ID `0..19` ASCII garbage degeneration (`PolyStrata #734` Mode B) by throwing `NonFiniteLogitsError`, dropping poisoned KV/prefix state, and letting `serve/server.py` transparently retry once on token 0 (or return HTTP `503` on double `NaN`). Also adds `#963`'s `v - m > -20.0f` fix in `likeliest_kernel` and `#1535`'s `isfinite` guards in Q8/Q4/NVFP4 KV store kernels (`kernels.cu`, `qwen4.cu`).
3. **Partial-cache MTP host-IO & swap-accounting ports (`#1510` + `#1511`):**
   - Non-blocking 3-buffer dual-window `AsyncRank` mailbox (`mtp_host_io_policy.hpp`) + pinned `card_moe` / `d_use_` staging + partial-cache greedy `card_picks` unlock.
   - Deferred accepted-only speculative window expert-pick tracking (`swap_accept_accounting.hpp`) so rejected draft tail tokens don't trigger wasted expert swaps, plus draft-layer prefill scale alignment in `shrink_cache()` / `grow_cache()`.
4. **Async mirror reclaim, clean shutdown & prefill/DF2 fixes (`#1512` + `#1527` + `#1553` + `#1498`):**
   - `#1512`: Non-blocking event-guarded `mirror_give_async()` + pooled retirement events (`mirror_swap_policy.hpp`, `0 B` extra RAM) eliminating synchronous `up_` stalls on mirror recycle (preserving Halcyon's `mirror_pin_of_` table).
   - `#1527`: `shutting_down_` teardown guard + `~AsyncRank()` worker join eliminating `SIGABRT` core dumps when stopping/switching models with a pending loan return.
   - `#1553` (Part 2): Coalesced vectorized `gdn_out_norm_vec_kernel` (`rows >= 256`, `STRATA_POLY_GDN_VEC_NORM=0` rollback) across Qwen4's GDN layers (`65.4K` cold `NIAH_MV` prefill `2,449 tok/s`, `4/4`).
   - `#1498` (Part 1): Removes dynamic `df2_ldg` hazards on `xq4`/`xd` in `dflash2_poly.cu`, fixes `poly_pdl_wait()` / `poly_pdl_trigger()` order, and adds the `"memory"` clobber in `poly_pdl.hpp`.
5. **Mirror spare slots (`build_mirror()`):** the spare slots added on top of the pinned experts are kept, within `STRATA_POLY_MIRROR_MAX_GIB`. They used to be reset, so the first request stalled while the mirror grew (about `2.8 s` -> `1.0 s`).
6. **Additional upstream cherry-picks & fixes:** `solo_df2_leviathan.hpp`, `demote_reclaim.hpp`, `#1526` `attend_batch` 16-byte alignment, and minor `conversations.hpp` / `terminal/serve/frontend.py` fixes.

---

## My current 3-model setup (8 GiB VRAM + 32 GiB RAM)

All three models share the same `strata-poly` binary and speculative drafter:

1. **`Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S`** — daily coding & general use (uses the `IQ4_XS` kernel).
2. **`Qwen4-35B-A3B-Coding-PQEP50-v3-Q4_K_M`** — fast coding (50%-pruned, 128 experts per layer; has no `IQ4_XS` experts, so the kernel is not used).
3. **`Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS`** — uncensored general use (uses the `IQ4_XS` kernel).

The two Swift models moved from 3-bit (`Q3_K`, `IQ3_S`) to 4-bit on 2026-12-30. They decode about 15% slower, because fewer experts fit in VRAM.

- **Shared speculative drafter:** `DBlaze-FT` (`DFlash2` Q4_0, 5 layers, block=8, `screen2` head) + Leviathan exact rejection sampling.

---

## Benchmarks (RTX 3070 Ti 8 GiB + Ryzen 5 5600X + 32 GiB RAM, `--kv nvfp4`)

*Decode speeds include DFlash2 (`DBlaze-FT`) speculative decoding with Leviathan exact rejection sampling.*

### 1. Current 4-bit setup: quality and speed

Five coding tasks with six unit tests each (30 points), thinking on, `temperature=0`, `--max-context 262144`. One run per model on the current build.

| Model | Score | Weighted Decode | 18.5K Cold Prefill | GPU Experts | Load |
|---|---:|---:|---:|---:|---:|
| **`Swift Q4_K_S`** | **`30/30`** | `135.2 tok/s` | `2,033 tok/s` | `2,135 / 10,240` (`20.8%`) | `29.6 s` |
| **`PQEP50-v3 Q4_K_M`** | **`30/30`** | `153.7 tok/s` | `2,724 tok/s` | `1,956 / 5,120` (`38.2%`) | `7.7 s` |
| **`Swift Uncensored UD-IQ4_XS`** | `25/30`\* | `132.3 tok/s` | `2,508 tok/s` | `2,048 / 10,240` (`20.0%`) | `26.3 s` |

*\*An earlier run scored `30/30`. All 5 points were lost on one task; over 8 repeats of that task it scored `47/48` with the kernel on and `42/48` with it off, so this is run-to-run variation and not the kernel.*

The same suite on the 3-bit files these replaced: `Swift Q3_K` `21/30` at `157.1 tok/s`, `Swift Uncensored IQ3_S` `27/30` at `157.0 tok/s` (one run each).

### 2. `IQ4_XS` kernel on vs off

Median cold prefill over long prompts (11-16K tokens). Decode speed is unchanged.

| Model | Off | On | Gain |
|---|---:|---:|---:|
| **`Swift Q4_K_S`** | `2,399 tok/s` | **`2,616 tok/s`** | `+9%` |
| **`Swift Uncensored UD-IQ4_XS`** | `2,369 tok/s` | **`2,555 tok/s`** | `+8%` |

> Sections 3-5 were measured on the earlier 3-bit Swift files and have not been rerun on the 4-bit ones.

### 3. Context scaling & needle-in-a-haystack (`Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K`)

| Context | Mode | Cold Prefill | Decode (Draft Acc) | Needle Recall | VRAM Free | RAM Avail |
|---:|---|---:|---:|---:|---:|---:|
| **17.5K** | Cold (`0` reused) | `2,151 tok/s` (`8.1 s`) | `201.6 tok/s` (`95.3%`)\* | — | — | — |
| **57.4K** | Cold (`0` reused) | `2,380 tok/s` (`24.1 s`) | `207.5 tok/s` (`89.4%`)\* | — | `1,013 MiB` | — |
| **131.5K** | Cold (`0` reused) | **`2,413 tok/s`** (`54.5 s`) | `117.9 tok/s` (`64.6%`)\* | **`3/3`** | `1,009 MiB` | `13.1 GiB` |
| **256.8K** | Cold (`0` reused) | **`2,320 tok/s`** (`110.7 s`) | `116.3 tok/s` (`65.0%`)\* | **`3/3`** | `1,009 MiB` | `11.8 GiB` |
| **257.3K** | Warm (`257,198` reused + `55` read) | `0.4 s` TTFT | `110.3 tok/s` (`67.2%`)\* | **`1/1`** | `1,011 MiB` | `13.2 GiB` |

*\*17.5K/57.4K tasks copied a Python class verbatim (higher DFlash2 acceptance); 131.5K/256.8K tasks generated prose summaries + needles (`~65%` acceptance). Doubling context from 131.5K → 256.8K stays nearly flat (`-1.4%` decode, `-3.9%` prefill) with `0` errors.*

### 4. Three-model shootout (9-prompt suite, 8 GiB VRAM, 3-bit Swift files)

| Model | Role | Load | GPU Experts | Weighted Decode | 57K Cold Prefill | Post VRAM Free |
|---|---|---:|---:|---:|---:|---:|
| **`Swift Q3_K`** (post `#1510`/`#1511`) | Daily coding / general | `18.7 s` | `2,899 / 10,240` (`28.3%`) | **`186.4 tok/s`** (`187.0` coding) | `2,380 tok/s` | `1,039 MiB` |
| **`PQEP50-v3`** (50% pruned) | Fast coding | `8.6 s` | `1,950 / 5,120` (`38.1%`) | **`190.4 tok/s`** (`298.8` JSON) | **`2,926 tok/s`** | `997 MiB` |
| **`Swift Uncensored`** | Uncensored general | `12.9 s` | `2,820 / 10,240` (`27.5%`) | `172.0 tok/s` | `2,903 tok/s` | `989 MiB` |

### 5. RULER-style long-context evaluation (`64K / 128K / 256K`, `Swift Q3_K`, `--kv nvfp4`)

*Cold full-context prompts (`0` prefix tokens reused), `temperature=0.0`, `enable_thinking=False`, 4 synthetic tasks × 3 tiers (`12` prompts, `54` scored sub-items). `0` false positives, `0` `nonfinite` retries, `0` errors; `min VRAM free = 1,013 MiB`, `min RAM avail = 10,491 MiB` (`10.2 GiB`).*

| Task | 64K Tier | 128K Tier | 256K Tier | Total |
|---|---:|---:|---:|---:|
| **`NIAH_MK_UUID`** (4 UUIDs / 32 pairs)\* | **`4/4`** (`64.7K`, `204.4 t/s`) | **`4/4`** (`130.5K`, `216.1 t/s`) | **`4/4`** (`254.9K`, `193.7 t/s`) | **`12/12` (`100%`)** |
| **`NIAH_MV`** (4 values, 24 distractors) | **`4/4`** (`54.5K`) | **`4/4`** (`130.1K`) | **`4/4`** (`255.2K`) | **`12/12` (`100%`)** |
| **`VT`** (5-hop chain, 3 distractor chains) | **`5/5`** (`66.1K`, `0 FP`) | **`5/5`** (`130.5K`, `0 FP`) | **`5/5`** (`255.6K`, `0 FP`) | **`15/15` (`100%`, `0 FP`)** |
| **`CWE`** (top-5 common words, `25×` vs `≤2×`) | **`5/5`** (`71.9K`) | **`5/5`** (`131.6K`) | **`5/5`** (`256.3K`) | **`15/15` (`100%`)** |
| **Tier Total / Avg Cold Prefill** | **`18/18`** (`2,278 tok/s`) | **`18/18`** (`2,286 tok/s`) | **`18/18`** (`2,230 tok/s`) | **`54/54` (`100%`)** |

*\*Initial `NIAH_MK_UUID` run (without `--- BEGIN/END TEXT ---` delimiters and with `max_tokens=256`, `est_ov=950`) hit `3/4` + first `24/36` exact chars of UUID #4 at `261.6K` (cut off by `max_tokens=256`) and echoed `[0000]` at `32.1K`/`119.4K` (raw initial total `45/54 = 83.3%`, `256K: 17/18 = 94.4%`). Rerunning those 3 prompts with 2-point token calibration, explicit `--- BEGIN/END TEXT ---` + `Question:`/`Answer:` framing, and `max_tokens=384` scored `12/12` (`finish=stop`, `0` errors).*

### 6. Why `--kv nvfp4` beats `--kv q8_0` on 8 GiB VRAM

- `nvfp4` KV uses `576 B/row` total (`288 K + 288 V`) vs `1,088 B/row` (`544 K + 544 V`) for `q8_0`.
- On an 8 GiB RTX 3070 Ti, `q8_0` cost **-107 resident GPU experts**, dropped free VRAM to `931 MiB`, used `+2.9 GiB` more host RAM, and ran **3.5%–6.7% slower**. Keeping `--kv nvfp4` with `#879`/`#963` + KV `isfinite` guards is strictly faster and keeps `>1 GiB` VRAM headroom.

---

## Building (Linux + CUDA 13.1, `sm_86`)

```bash
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DSTRATA_BUILD_TESTS=OFF
ninja -C build -j6 strata-poly
```

Standalone CPU unit tests for the ported policy headers (no GPU required):

```bash
g++ -std=c++20 -O2 -Iengine/src/poly engine/src/poly/mtp_host_io_policy_test.cpp -o /tmp/t1 && /tmp/t1
g++ -std=c++20 -O2 -Iengine/src/poly engine/src/poly/swap_accept_accounting_test.cpp -o /tmp/t2 && /tmp/t2
g++ -std=c++20 -O2 -Iengine/src/poly engine/src/poly/mirror_swap_policy_test.cpp -o /tmp/t3 && /tmp/t3
```

---

## Launch flags (8 GiB VRAM + 32 GiB RAM)

```bash
# The two *_TC switches only touch IQ3_S / IQ4_XS experts; other types use the stock kernels
# STRATA_POLY_MIRROR_MAX_GIB=15.5 is for 32 GiB of RAM: lower it if the system starts to swap
STRATA_POLY_WIDE_MMA=1 \
STRATA_POLY_OUTPUT_UVA=1 \
STRATA_POLY_CUDA_MOE_IQ3S_TC=1 \
STRATA_POLY_CUDA_MOE_IQ4XS_TC=1 \
STRATA_POLY_MIRROR=1 \
STRATA_POLY_MIRROR_MAX_GIB=15.5 \
STRATA_POLY_MIRROR_SPARE_GIB=2.0 \
STRATA_POLY_HYBRID_COLD_PCT=35 \
./build/strata-poly --serve \
  --model /path/to/Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --max-context 262144 \
  --expert-profile /path/to/expert-profile-swift-q4ks.prof \
  --draft-model /path/to/qwen4-dblaze-ft/model.safetensors \
  --draft-screen --leviathan \
  --dense-requant q5_k \
  --kv nvfp4 --kv-block-cache --kv-block-stage-above 0 \
  --prefill-prefetch --ple-direct \
  --threads 6 --vram-pool --vram-reserve-mib 1184 \
  --expert-swaps 64 --stage-ring 1 --stage-next 1 \
  --shared-prefix-mib 2048 --shared-prefix-dir /path/to/prefix-cache --radix-prefix \
  --conversation-cache-mib 4096 --conversation-cache-slots 12 \
  --checkpoint-dtype q8_0 --snap-dtype bf16 \
  --lock-experts --conversation-cache-min-tokens 1024
```
