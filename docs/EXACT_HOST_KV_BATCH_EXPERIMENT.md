# Experimental exact Q8 host KV with parallel requests (CUDA)

Previously, selecting a native batch unconditionally disabled the exact Qwen4 host block cache and left each sequence's full attention cache resident in VRAM. The new opt-in path keeps the original Q8_0 KV representation. Each sequence owns its pinned host mirror, device ring, and block-cache entries. Batched attention selects the buffers of the sequence being written, including during the MTP verify step. Sequence copies preserve the logical host history; a draft gap clears the corresponding host and wrapped device rows.

## Opt in

Use Qwen4, CUDA, the unstaged block cache, growing KV and eager execution. Example flags to add to an existing model launch:

```text
--max-context 65536 --prompt-batch 1024 --kv q8_0
--kv-block-cache 2048 --kv-block-stage-above 0 --no-graphs
--batch 2 --batch-mtp on
```

The log must explicitly say "experimental exact Q8 host KV with eager batch slots enabled" and "Qwen4 KV resident". CUDA Graphs, staged promotion/demotion, other exact KV formats and non-CUDA backends remain outside this experimental mode. Existing single-sequence behavior and other unsupported combinations retain their previous settings. Each extra sequence has its own pinned RAM mirror sized for the selected context; account for this, the recurrent state, QSA indices, device ring, experts and scratch space. This is not BasinKV, which uses a sparse working set with its own host and hot formats.

## Verification

`poly_regression_test --exact-hostkv-batch` compares logits for two independent synthetic Qwen4 sequences after wrapping the 128-row ring, copying the prompts, and eight interleaved decode steps, against the dense Q8 reference. `poly_regression_test --exact-hostkv-batch-mtp` includes an embedded MTP fixture with GDN, PLE and QSA, forced mixed keep lengths, a non-drafted step and resumed drafts; compares draft tokens and logits against the dense Q8 reference. Both pass with absolute logit error below 1e-3 and no nonfinite values, on Windows CUDA SM86. The full existing regression executable aborted before reaching the added checks on this fork; the two focused tests are not a claim that the entire suite passed.

On an RTX 3070 Ti 8 GB, Ryzen 7 5700G and 40 GB RAM, Qwen4-35B-A3B Unsloth Dynamic 3.5 IQ2_XXS, 64K configured context, MTP window 3, 1024 prefill, 6144 MiB RAM expert budget, 2048 block cache, 256 MiB reserve, direct PLE: two independent Python source-review prompts of 30,550 and 33,229 input tokens each generated 1024 output tokens and returned their own distinct marker. Group wall time 167.359s, prefill 340.7 and 583.7 tokens/s, per-request decode averages reported by the wrapper 53.2 and 14.9 tokens/s (not concurrent steady-state speeds: one included a simultaneous prefill and the last had a solo tail); free system RAM minimum 13.58 GiB, peak dedicated GPU memory 7940 MiB. The earlier whole-VRAM batch path returned HTTP 400 at these prompt lengths. No claim of coding benchmark accuracy or support for every combination of context and concurrency.

Four simultaneous requests also completed with the same exact-cache settings, input counts 7,884 / 8,432 / 7,425 / 8,316, each 1,024 output and its own marker without the other markers. Group wall 249.297s (~16.43 output tokens/s including all prefill and decode); wrapper per-request generation averages 7.9 / 25.5 / 7.5 / 15.6 tokens/s are affected by interleaving and not a synchronized steady-state decode rate. Minimum free RAM 12.18 GiB, peak VRAM 7508 MiB. The approximate BasinKV mode with the same 64K/1024 launch finished the short four-request workload in 200.921s, so exact is not necessarily faster. Long four-request workloads and 192K per-slot capacity are not validated.

A final full-suite rerun remained blocked by an early Windows process abort (exit -1073740791 / 0xC0000409) in the existing regression sequence, before the new cases, while both focused checks and real concurrent runs passed. This branch is experimental, not a merge-ready assertion about the whole engine.
