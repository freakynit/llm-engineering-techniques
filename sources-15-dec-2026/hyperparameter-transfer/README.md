# Hyperparameter Transfer Across Model Size (and the Post-Training Variant: TipSweep)

**Topic source:** [Soufiane Hayou on X, 13 Dec 2026](https://x.com/hayou_soufiane/status/2132186260923957456) (`@hayou_soufiane`, Johns Hopkins)
**Underlying paper:** *Precision-Aware Learning Rate Transfer Across Block Count in LLM Post-Training* — Nan Chen, Soledad Villar, Soufiane Hayou — [arXiv:2611.31166](https://arxiv.org/abs/2611.31166) (submitted 23 Nov 2026)
**Code:** <https://github.com/NanChanNN/TipSweep>

---

## 1. What the tweet claims

The tweet is a 6-post thread. The full text of the opening post (retrieved via the public fxtwitter mirror, since X articles/notes are login-gated):

> Hyperparameter transfer across model size (width and/or depth) saves a lot of tuning cost: tune the learning rate on a small model, then use it for larger models without extra tuning. This works well for pretraining (given the recipe, we can train models of different sizes), but it's not well suited to post-training, where the pretrained model is given and we don't necessarily have access to the pretraining recipe.
>
> With Nan Chen and Soledad Villar, we've been thinking about other scalable dimensions in post-training that could save significantly on tuning cost. This is the motivation behind TipSweep, a method for transferring the learning rate in post-training across the number of trainable layers in a transformer.
>
> Specifically, let k be the number of trainable layers (chosen by the user). TipSweep predicts how the optimal learning rate scales with k. These scaling laws depend on the precision, as shown below (the paper has a comprehensive theory explaining this dependence on precision).
>
> TipSweep is most efficient when you tune the learning rate by training only the last layer, then use the scaling laws to transfer it to full-depth training. TipSweep's scaling laws capture the optimal learning rate almost perfectly and lead to large savings in tuning cost. [1/6]

Follow-up posts in the thread add:

- **[2/6]** "It works very well across training paradigms (SFT/DPO/GRPO ...)"; results shown for SFT/DPO.
- **[3/6]** GRPO results.
- **[4/6]** "It works also with LoRA training with a small caveat: with LoRA, the precision of the LoRA weights doesn't matter, the optimal LR scales as `1/sqrt{k}` for both FP32 and BF16."
- **[5/6]** Efficiency comes from caching activations before the last layer and reusing them, or duplicating the last layer N times to tune in parallel.
- **[6/6]** Links to paper and official GitHub.

> **Claim-status note:** The tweet's "capture the optimal learning rate almost perfectly" is the author's framing. The paper itself is more careful: it reports *approximate* power laws and asks for qualitative agreement, explicitly warning that flat optima and run noise affect which grid point wins. "Almost perfectly" is not a claim the paper makes numerically.

---

## 2. Background: what "hyperparameter transfer across model size" means

This is the **μP / μTransfer** line of work, not a new idea in the tweet:

- **Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer** (Yang et al., NeurIPS 2021, [arXiv:2203.03466](https://arxiv.org/abs/2203.03466)) introduces the **Maximal Update Parametrization (μP)**. Many optimal hyperparameters (notably learning rate) stay stable as width changes, so you tune on a small proxy model and zero-shot transfer to the large model ("μTransfer").
  - Reported: transferring pretraining HPs from a **13M** model beats published BERT-large (350M) numbers at a tuning cost equivalent to pretraining BERT-large once; transferring from **40M** beats the published 6.7B GPT-3 numbers with tuning cost ~**7%** of total pretraining cost.
- **An Empirical Study of μP Learning Rate Transfer** (Lingle, [arXiv:2404.05728](https://arxiv.org/abs/2404.05728)) tests the claim empirically: over a dozen ablations up to **1.2B params / 33B tokens**, plus a large-scale run up to **10B params / 190B tokens**, it finds μTransfer yields near-optimal LRs "for most settings" and discusses failures/improvements.
- **Depth extensions** exist (Hayou et al., He et al., Noci et al., Bordelon et al., as cited in TipSweep §2), but all derive scaling rules from a *prescribed random initialization* for models trained **from scratch**.

**The gap the tweet is pointing at:** in post-training the checkpoint is fixed. You cannot change width, and you do not know the pretraining recipe/initialization that μP's rules assume. So μP's transfer axis (width) and its assumptions do not directly apply. TipSweep proposes a different scalable axis that leaves the architecture untouched: **the number of trainable transformer blocks, `k`**.

---

## 3. Mechanism: TipSweep

Setup: a pretrained transformer with `L` blocks. Choose `k₀` blocks (in all experiments typically `k₀ = 1`, i.e. the **last block only**) and freeze the rest. Sweep `R` learning rates on this cheap proxy. Let `η̂_{k₀}` be the best rate (lowest final EMA-smoothed training loss, or a task validation metric). Then predict the optimal rate for training `k` blocks:

```
η̂_k ≈ (k₀ / k) · η̂_{k₀}          # FP32 master-weight updates
η̂_k ≈ sqrt(k₀ / k) · η̂_{k₀}      # direct BF16 updates, no FP32 master copy
```

The full-depth run is the special case `k = L`. The **precision dependence is the core finding**: the exponent is −1 with FP32 master weights and −1/2 with direct BF16 updates.

**Why precision changes the exponent (paper's theory):** the analysis is built around **update rounding**. With an FP32 master copy, small updates accumulate exactly and the effective update size per block scales linearly with `k`, giving `k⁻¹`. When updates are applied directly to BF16 weights, updates below half a representable grid step get rounded away; this rounding changes how the effective update scales with the number of blocks, yielding `k⁻¹/²`. The paper derives "stable loss-reduction" scaling rules under assumptions it says are supported by profiling experiments. FP16 direct updates follow the same `k⁻¹/²` rule as BF16 (with 3 extra mantissa bits, saturation occurs at smaller LRs).

**Feature caching (the efficiency trick):**
- Run blocks `1 … L−k₀` once in inference mode, cache the output of block `L−k₀` to disk ("cache build").
- Each proxy trial then only does forward/backward through the last `k₀` blocks + LM head ("cached proxy trial").
-Per-token FLOPs: full-depth run `(3L + 2γ)c`; cache build `(L−k₀)c`; cached proxy trial `(3k₀ + 2γ)c`; uncached proxy `(L + 2k₀ + 2γ)c`.
- Without caching a proxy trial saves **less than 3×**, because the frozen prefix still runs every trial. With caching the total cost (cache build + R trials + one final full-depth run) is compared against R full-depth runs.
- **Cache-free variant:** keep the frozen-prefix features in GPU memory for the current batch and run all R copies of the last blocks in parallel, one pass over the data.

---

## 4. Reported results (from the paper)

### 4.1 Scaling-law fits

Main SFT/DPO experiments: **Llama-3.2-1B** (L=16) SFT on Tülu 3; **DeepSeek-Coder-6.7B-Base** (L=32) SFT on Magicoder-OSS-Instruct; **Llama-3.2-1B-Instruct** (L=16) DPO on UltraFeedback (`β=0.1`); **OLMo-2-1124-7B-SFT** (L=32) DPO on its official preference mixture (length-normalized DPO, `β=5.0`).

Fitted slopes of `log₂ η̂_k` vs `log₂ k` (Figure 4 of the paper):

| Setting | FP32 fitted exponent | BF16 fitted exponent |
|---|---|---|
| Llama-3.2-1B, SFT | −0.90 | −0.50 |
| DeepSeek-Coder-6.7B, SFT | −0.81 | −0.50 |
| Llama-3.2-1B, DPO | −1.00 | −0.50 |
| OLMo-2-7B, DPO | −1.04 | −0.51 |

So empirically: ~`k⁻¹` (FP32) and ~`k⁻¹/²` (BF16), across model families and both SFT and DPO.

**RLVR / GRPO:** Llama-3.1-8B (L=32) on GSM8K, GRPO with token-level DAPO loss, format bonus, 100 optimizer steps, 128 problems × 16 completions per step. Fitted exponents **−0.80 (FP32)** and **−0.57 (BF16)**. The paper notes the FP32 near-optimal plateaus are broader (so grid selection is noisier, e.g. at k=16), which flattens the fit. Both precisions reach comparable peak rewards at their respective optimal rates.

### 4.2 Cost / prototypes (6.7B model)

- **FLOPs:** on Llama-2-7B, a **16-trial** LR sweep with the last-block proxy reduces total FLOPs by **~8×** vs 16 full-depth trials, *including* cache construction and the final full-depth run. The analytical ratios in the paper grow with sweep size: ~8.0× at R=16, ~11.8× at R=32, ~15.7× at R=64 (≈0.7× at R=1, i.e. caching only pays off for real sweeps).
- **Two-stage prototype (consumer GPU):** caches prefix features to disk; fits a **6.7B** model LR search on a **single ~16 GiB consumer GPU**; cache is 336.8 GiB on disk for their dataset. Lets you run search trials on cheap GPUs and reserve high-end GPUs for the final run.
- **Cache-free prototype (H200):** peak memory grows **1.51 GiB per additional trial in BF16** and **3.02 GiB in FP32**. Fits **40 trials** at per-GPU batch 64 in BF16 (88.6 GiB peak), up to 35 trials in FP32. Search cost: ~30 min fixed prefix pass + ~3 min per extra candidate; 20 candidates costs no more than one full-depth run. Speed-up vs full-depth sweep: **~3× at R=5, ~10× at R=20** (both precisions). A **five-candidate search takes about half the GPU hours of one full-depth run**.
- **Checkpoint quality (DeepSeek-Coder-6.7B SFT):** final checkpoints trained at the *transferred* rates are "competitive" with Magicoder-DS on HumanEval/HumanEval+ pass@1 under both FP32 and BF16 (Table 1 in the paper). Caveat stated by authors: their recipe differs from Magicoder-DS in epochs/optimizer/batch size, so this does **not** isolate the LR choice. Full-parameter training (embeddings + LM head also trained at the same transferred rate) outperformed block-only training at the same rate.

### 4.3 LoRA

- LoRA (rank 128, `Init[A]`: random A, B=0) with **FP32 adapter weights** scales approximately as **`k⁻¹/²`**, not `k⁻¹`. BF16 adapters decrease at a similar or slightly slower pace. The authors hypothesize this is because LoRA changes each weight matrix through a *product* of two trainable factors rather than a direct update, and leave the analysis to future work.
- With **`Init[B]`** (random B, A=0), the optimal LR found by LoRA on the **last block** equals the optimal LR for full finetuning of that block — i.e. LoRA-on-the-last-block can be used as a proxy for full-FT LR search even though the `k`-scaling under `Init[A]` differs.

---

## 5. Caveats and limitations (paper's own, plus reading notes)

1. **Only the learning rate is studied.** Weight decay, batch size, warmup, schedule shape, β for DPO, etc. are not shown to transfer along `k`.
2. **The two prototypes require a fixed offline dataset.** For on-policy RLVR/OPD, each trial generates its own completions, so frozen-prefix features cannot be cached once and shared across trials. Each proxy trial must recompute the prefix, so the FLOP reduction is **less than 3×** vs a full-depth trial (the scaling *law* still holds; the *caching savings* mostly do not).
3. **Theory relies on assumptions** supported by profiling. The rules are approximate, not exact constants; the paper assesses qualitative agreement rather than exact numerical match.
4. **Scale range is 1B–7B for SFT/DPO, plus an 8B RLVR run.** No evidence at 70B+, and no evidence across every optimizer/schedule. (The blog summary [kenashe.ai](https://kenashe.ai/blog/2026-11-24-tipsweep-finding-your-post-training-learning-rate-on-one-block-instead-of-the) makes the same point.)
5. **You must know your precision regime.** Applying the FP32 `k⁻¹` rule in a direct-BF16 setup transfers the wrong rate "with confidence." This is the main practical footgun.
6. **"Feature caching" is not free**: disk cache can be hundreds of GiB; the cache-free variant trades disk for GPU memory that grows linearly with the number of trials.
7. **Tweet vs paper:** the tweet says the method is "most efficient when you tune the LR by training only the last layer." The paper's efficiency claims are for offline SFT/DPO; for on-policy RLVR the search is cheap in absolute terms but the caching speed-up largely disappears.

---

## 6. Verified vs unverified

| Claim | Status |
|---|---|
| μP/μTransfer tunes on a small model and zero-shot transfers HPs (incl. LR) to larger models | **Verified** — [Tensor Programs V](https://arxiv.org/abs/2203.03466); empirical support in [2404.05728](https://arxiv.org/abs/2404.05728) |
| μP is not directly applicable to post-training of a fixed checkpoint | **Verified as the paper's stated motivation** (width is fixed; pretraining recipe unavailable). Reasonable, but it is a framing claim, not a theorem. |
| TipSweep tunes the last `k₀` blocks and predicts `η̂_k` from `k` | **Verified** — paper §3.1, Eq. for `η̂_k` |
| Optimal LR scales ~`k⁻¹` (FP32) and ~`k⁻¹/²` (BF16) | **Verified within the tested settings** — SFT/DPO fits −0.81…−1.04 and −0.50…−0.51; RLVR −0.80/−0.57; 1B–8B models |
| "Almost perfectly" captures the optimal LR | **Unverified / overstated** — paper reports approximate fits and flat-optimum noise; no exact-match claim |
| Five-candidate search ≈ half the GPU hours of one full-depth run; 20 candidates ≈10× cheaper | **Verified in the paper's prototypes** (6.7B, H200, specific batch sizes/dataset) |
| Works with LoRA, with `1/sqrt{k}` for both precisions | **Partially verified** — `Init[A]` FP32 adapter weights scale as `k⁻¹/²`; BF16 is "similar or slightly slower"; the blanket "for both FP32 and BF16" is the tweet's simplification |
| Saves tuning cost at 70B / arbitrary optimizers / on-policy RL | **Unverified** — outside the paper's experiments; on-policy caching savings are explicitly limited |

---

## 7. Catalog relevance

| Catalog category | Fit | Why |
|---|---|---|
| **`training-optimization`** | **Primary** | Learning-rate selection, scaling laws, optimizer/precision interaction, and update-rounding dynamics are core optimization concerns. |
| **`quantization-low-precision`** | **Strong secondary** | The central result is that FP32-master vs direct-BF16/FP16 updates produce *different* LR scaling exponents; update rounding is the explanatory mechanism. |
| **`distributed-training`** | Secondary | The prototypes are about GPU memory, feature caching, and GPU-hour/FLOP cost of sweeps; relevant to budgeting post-training infrastructure. |
| **`evaluation-benchmarking`** | Weak secondary | Uses HumanEval/HumanEval+ and task validation metrics to sanity-check transferred rates; not a benchmarking technique. |
| `rl-distillation-agents` | Context only | RLVR/GRPO is one validation setting, but the technique is an LR-transfer method, not an RL algorithm. |
| `architecture-moe`, `attention-sequence`, `kv-cache-long-context`, `inference-serving-kernels`, `data-curation` | Not applicable | No architectural, attention, KV-cache, serving-kernel, or data-curation contribution. |

**One-line planner takeaway:** if the catalog needs a technique for "choose the post-training LR without a full-depth grid search," TipSweep fits under `training-optimization` with a `quantization-low-precision` caveat (the rule depends on whether you keep FP32 master weights), and it should be paired with the μP entry for pretraining-from-scratch HP transfer.
