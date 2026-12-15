# π²-Flow: stabilizing 1–2 step flow-map distillation

**Status:** verified paper (arXiv preprint, not peer reviewed)
**Topic date:** 2026-12-12 (tweets) / 2026-12-09 (paper)
**Primary sources:** [arXiv:2612.15428](https://arxiv.org/abs/2612.15428) · [project page](https://enkeejunior1.github.io/pi2-flow/) · [tweet thread](https://x.com/hagsaeng_bag/status/2131796229969293494)

---

## 1. What the tweet says, and what is actually verified

The thread by **Yong-Hyun Park (@hagsaeng_bag)**, first author of the paper, opens with:

> "Recently, π-Flow-based methods (PDD, SMD, PTD) have achieved strong 4-step image & video generation, but mostly stop at 4 steps. In π²-Flow, we analyze when it fails and how to make 1–2 step distillation stable."

A quote tweet by **Jiatao Gu (@thoma_gu)**, co-author, summarizes the recipe as: train a 4-step model by gradually increasing jump length, then distill its fixed trajectories into 1–2 steps, "no DMD is needed."

**Verified:**
- The paper exists: *π²-Flow: Analyzing and Improving π-Flow*, arXiv:2612.15428v1 [cs.CV], submitted **9 Dec 2026**.
- Authors: **Yong-Hyun Park** (University of Pennsylvania / Roblox), **Guande He** (Roblox), **Jiatao Gu** (University of Pennsylvania), **Xun Huang** (Roblox). The work was done during an internship at Roblox.
- The core claim is exactly as tweeted: π-Flow is strong at 4 NFE but degrades badly at 1–2 NFE, and the paper attributes this to **state-dependent teacher reliability**. The fix is a two-stage progressive distillation with a jump-length curriculum and a fixed trajectory set.
- The paper evaluates **PDD** and **SMD** as π-Flow-based baselines. **PTD is named in the tweet but does not appear in the paper's experiments or related-work text.** The paper's baseline set is π-Flow, SMD, PDD, DMD2, TwinFlow, rCM, and AnyFlow.

**Not verified / not claimed by the paper:**
- No official code release was found for π²-Flow at the time of writing. The project page hosts results and videos, not a repository. The original π-Flow code is at [github.com/Lakonik/piFlow](https://github.com/Lakonik/piFlow).
- The tweet's "1–2 step" framing is accurate for Qwen-Image (4/2/1 NFE) and Wan2.1 (4/2 NFE). It is not a universal claim across all model families.
- The 1-NFE Qwen-Image results are **not uniformly better** than baselines (see §4).

---

## 2. Background: what π-Flow does and why long jumps break it

### 2.1 π-Flow in one paragraph

π-Flow ([arXiv:2510.14974](https://arxiv.org/abs/2510.14974), ICLR 2026) is a few-step distillation method for diffusion/flow models. Instead of distilling a velocity-predicting teacher into a shortcut model (the usual format mismatch), it changes the student's output layer to predict a **policy** π at a timestep. The policy produces flow velocities over future substeps without extra network evaluations. Training is **on-policy imitation distillation**: the student rolls out its own policy from a source state `x_s` to a state `x̂_t`, then the teacher's velocity is queried at `x̂_t`, and the student is trained with a standard ℓ2 flow-matching loss. This avoids Jacobian-vector products (JVPs), which are expensive and unstable on large image/video backbones, and it preserves sample diversity better than mode-seeking DMD.

### 2.2 The failure mode: state-dependent teacher reliability

The π²-Flow paper's central analysis:

1. π-Flow is a DAgger-style on-policy method. DAgger assumes the expert can supervise **any** state the student visits.
2. A diffusion teacher does **not** satisfy that assumption. It is reliable near its own ODE trajectories and becomes unreliable out of distribution (OOD).
3. The student reaches `x̂_t` by integrating its policy over `[t, s]`. Any policy error accumulates over the interval, so the longer the jump, the farther `x̂_t` drifts from the teacher's trajectory.
4. At 1–2 NFE, each step must cover a very long jump. The query lands in the OOD region, the teacher's velocity is a bad target, and training degrades.

The paper calls this **state-dependent teacher reliability**. It supports the claim with a "teacher continuation" experiment: start from pure noise, let the student take one jump to `t`, then let the guided teacher finish generation from `x̂_t`. For an initialized student, continuation quality drops sharply as jump length grows and breaks down at long jumps (Figure 2 of the paper). This is a mechanistic explanation for why PDD/SMD-style π-Flow methods cluster around 4 steps: they inherit the same on-policy teacher query, and at 1–2 NFE the query is simply too far away. It is an analysis of the **family**, not a proof that every named method (including PTD) fails for exactly the same reason.

---

## 3. Method

### Stage 1 — learn a strong 4-NFE policy with safe queries

Three components:

**(a) Jump-length curriculum.** Within each of the four segments, standard π-Flow samples a jump length uniformly up to the full segment `Δ_max`. π²-Flow instead bounds the maximum jump at training step `iter` by training progress:

```
|s - t| ~ Uniform(0, (iter / total_iter) * Δ_max)
```

Early on, the student only takes short jumps, keeping `x̂_t` near the teacher's trajectories. The range expands to full-segment jumps only after short jumps are learned.

**(b) Δσ action weighting.** Long jumps appear later and are sampled less often. The loss weights each query by the teacher's step size `Δσ_k = σ_k − σ_{k+1}`, which grows toward the clean end under the shifted noise schedule. This is equivalent to matching the teacher's one-step **displacement** (action) rather than raw velocity. The final segment is exempted because `Δσ_k` becomes too large near `t = 0`; there, query levels are sampled uniformly with unit weights.

**(c) Guided initialization (KD).** The teacher uses classifier-free guidance (`w = 9`), while the student starts from the unguided base model. Absorbing the guidance alone takes about 256 updates, so the guided teacher is first distilled into the student with a plain KD loss before Stage 1. This decouples "learn the guidance" from "learn the flow map."

### Stage 2 — distill the frozen 4-NFE model into 1–2 NFE

Instead of asking the velocity teacher to supervise after an even longer jump, Stage 2 freezes the Stage-1 4-NFE model and makes the 1–2 NFE student imitate its **trajectories**.

- The frozen 4-NFE model is rolled out from noise in four steps to produce an expert trajectory with target policy `π^T`.
- The student matches displacements over action intervals:

```
L = E[ Σ || Δσ (π^S − π^T) ||² ]
```

- For the discrete-velocity (DV) policy (PDD-style), the sum matches per-interval actions across the remaining grid steps; for SMD, it matches accumulated displacement at student step boundaries.
- For 1 NFE, the same objective distills the full 4-NFE trajectory into a single student step from initial noise.

**Fixed trajectory set.** Sampling fresh prompt–noise pairs at every update makes the Stage-2 loss plateau early. π²-Flow precomputes trajectories for a **fixed set of 64 prompt–noise pairs** (256 on Wan2.1-14B) and takes full-batch updates. The loss then decreases steadily; on unseen prompts, 2-NFE VBench rises from 83.51 to 84.56, at a moderate cost in diversity. The paper notes this is a deliberate fit to a compact set of expert trajectories, not an approximation of the average velocity field over all possible trajectories.

### Two policy parameterizations

| Modality | Backbone | Policy | Why |
|---|---|---|---|
| Text-to-image | Qwen-Image 20B | SMD | Lightweight residual proxy during on-policy training, discarded at inference; one constant velocity per step |
| Text-to-video | Wan2.1-T2V 1.3B / 14B | PDD discrete-velocity (DV) policy | Predicts velocities on a discretized time grid and interpolates linearly across each step |

---

## 4. Reported results

All numbers below are from the paper/project page. They are **vendor/academic self-reported**, not independently reproduced.

### 4.1 Wan2.1 text-to-video (VBench Total, 5-seed mean)

| Model | Method | Type | 4 NFE | 2 NFE |
|---|---|---|---|---|
| Wan2.1-1.3B | UniPC teacher | ODE | 81.87 (50×2 NFE) | — |
| | PDD† | flow map | 84.08 | 83.54 |
| | SMD* | flow map | 84.52 | — |
| | rCM* | DMD | 84.13 | 84.10 |
| | AnyFlow* | DMD | 84.89 | 83.98 |
| | **π²-Flow** | flow map | **85.22** | **84.56** |
| Wan2.1-14B | PDD† | flow map | 84.32 | 83.59 |
| | SMD* | flow map | 84.64 | — |
| | rCM* | DMD | 84.87 | 84.67 |
| | AnyFlow* | DMD | **85.30** | **85.01** |
| | **π²-Flow** | flow map | 84.84 | 84.39 |

Reading this honestly:
- At **1.3B**, π²-Flow has the highest VBench Total at both 4 and 2 NFE.
- At **14B**, it beats the other π-Flow-based methods and is close to rCM, but **AnyFlow (DMD) still has a higher Total at both 4 and 2 NFE**. π²-Flow does report the highest **Quality** subscore and dynamic degree at both budgets.
- The abstract's phrase "closes the quality gap with DMD" is accurate as "narrows", not "beats everywhere."

### 4.2 Qwen-Image text-to-image

| Method | NFE | OneIG ↑ | DPG ↑ | GenEval ↑ | HPS ↑ | Pick ↑ | Diversity ↑ |
|---|---|---|---|---|---|---|---|
| DMD2* | 4 | 0.503 | 88.07 | 0.864 | 32.05 | 22.91 | 0.120 |
| π-Flow* | 4 | 0.513 | 88.04 | 0.863 | 30.72 | 22.63 | 0.185 |
| SMD* | 4 | 0.520 | 88.52 | 0.869 | 31.42 | 22.81 | 0.136 |
| PDD† | 4 | 0.495 | 88.10 | 0.862 | 31.32 | 22.73 | 0.168 |
| **π²-Flow** | 4 | **0.527** | **88.69** | 0.862 | **32.46** | **22.94** | 0.135 |
| TwinFlow* | 2 | 0.476 | 86.93 | 0.822 | 30.30 | 22.34 | 0.132 |
| PDD† | 2 | 0.471 | 87.58 | 0.861 | 29.74 | 22.44 | 0.168 |
| SMD† | 2 | 0.492 | 87.68 | 0.854 | 30.63 | 22.66 | 0.126 |
| **π²-Flow** | 2 | **0.504** | **88.64** | **0.867** | **31.74** | **22.90** | 0.141 |
| TwinFlow* | 1 | **0.465** | 86.76 | 0.830 | 29.45 | 22.24 | 0.122 |
| SMD† | 1 | 0.423 | 87.46 | 0.832 | 29.61 | 22.32 | 0.139 |
| **π²-Flow** | 1 | 0.407 | **87.57** | **0.868** | **29.83** | **22.44** | **0.146** |

Key caveats visible in the table:
- At **1 NFE**, π²-Flow has the **lowest OneIG** (0.407 vs TwinFlow's 0.465 and SMD's 0.423). It leads on DPG, GenEval, HPS, PickScore, and diversity, but "1 NFE works" is benchmark-dependent.
- The project page's summary ("ranks first on four of the five quality benchmarks at 1 NFE") is consistent with this table, but the OneIG miss matters for overall quality claims.
- SMD at 2 NFE is marked † (reproduction), while SMD at 4 NFE is marked * (official checkpoint). The paper explains that SMD only released a 4-NFE checkpoint, so 1/2-NFE SMD was trained with the official recipe for 2,000 updates. Comparisons at 2/1 NFE are therefore against the authors' reproductions, not official checkpoints.

### 4.3 Ablations (Wan2.1-1.3B)

**Stage 1, 4 NFE VBench Total:**

| Variant | VBench |
|---|---|
| Full Stage 1 | **85.22** |
| − KD (guided initialization) | 84.23 |
| − curriculum and Δσ weighting | 84.51 |
| − both (plain π-Flow, uniform queries) | 83.00 |

**Stage 2, 2 NFE VBench Total:**

| Variant | VBench |
|---|---|
| Stage 2, fixed 64-trajectory set (ours) | **84.56** |
| Stage 2, fresh prompt–noise pairs | 83.51 |
| Direct π-Flow from the 4-NFE model | 83.17 |
| Direct π-Flow with the Stage-1 recipe | 82.40 |

The curriculum and Δσ weighting help **only together**; each alone scores below uniform `t` sampling (Appendix D.3). Off-policy sources (noised data instead of student rollouts) also lower VBench, which is why training is on-policy from update 1.

---

## 5. Compute, hardware, and reproducibility

From Appendix A.3 and Table 6:

- **The Wan2.1 training runs use NVIDIA B200 GPUs.** The paper's compute table covers the Wan runs; it does not state the Qwen-Image hardware in the same table.
- Wan2.1-1.3B: one node, **8× B200**. Three stages total **62.2 GPU-hours**, about **7.8 wall-clock hours**.
- Wan2.1-14B: four nodes, **32× B200**. Three stages total **954.1 GPU-hours**, about **29.8 wall-clock hours**.
- GPU-hours exclude model loading, checkpointing, and the one-time 4-NFE rollouts used to build the Stage-2 fixed set.
- Networks run in **BF16**; policy integration and losses are computed in **FP32**.
- AdamW without weight decay, constant LR, gradient clipping at 100. Global batch size 64 (256 for Wan2.1-14B Stages 1–2).
- Stage 1: 256 updates, LR 1e-5. Stage 2: 512 full-batch updates, LR 2e-6.
- Qwen-Image: KD on 8,192 teacher-generated images for 512 updates; Stage 1 for 1,000 updates on the categorized 120K prompts at 1024×1024 (curriculum/weighting over the first 512); Stage 2 for 512 full-batch updates, LR 2e-5.

**Reproducibility caveats:**
- No official π²-Flow code was found. The method builds on the public SMD implementation for Qwen-Image and on PDD's DV policy for Wan; the paper says it keeps SMD's policy, loss, time grid, and optimizer and adds the three π²-Flow components.
- PDD reproduction scores below the published PDD numbers; the paper reports reproductions to share prompts, seeds, and evaluation pipeline across rows. This is methodologically reasonable, but it means the headline comparisons are not all against the strongest published checkpoints.
- VBench and OneIG numbers are sensitive to prompts, seeds, and evaluation code; no third-party rerun was found.

---

## 6. Caveats and open questions

1. **Preprint, not peer reviewed.** Submitted 9 Dec 2026; no venue listed.
2. **Semantic quality still lags DMD.** On Wan2.1, especially 14B, VBench Semantic scores are below DMD-based baselines even when Total/Quality are high. The authors list this as a limitation.
3. **Stage 2 trades diversity for quality.** The fixed 64-trajectory set raises 2-NFE VBench but lowers V-JEPA 2 / VideoMAE V2 diversity versus the 4-NFE model and versus fresh-pair training. The paper is explicit about this.
4. **1 NFE is mixed.** Qwen-Image 1-NFE OneIG is below TwinFlow and SMD; other metrics are strong. Do not read "stable at 1–2 steps" as "state of the art at 1 step on every metric."
5. **The analysis is about the π-Flow family.** PDD and SMD are tested; PTD is only mentioned in the tweet. Whether every π-Flow variant fails for exactly the same reason is plausible but not proven here.
6. **Only image/video diffusion.** Nothing here is evidence about LLM distillation, MoE training, or serving. The "distillation" vocabulary overlaps with LLM distillation, but the mechanism (flow-map ODE trajectory imitation) is different.
7. **Teacher reliability is diagnosed, not measured as a formal bound.** The teacher-continuation experiment is qualitative/empirical; there is no theorem guaranteeing the ID region or a universal safe jump length.

---

## 7. Catalog relevance

| Catalog category | Fit | Why |
|---|---|---|
| `training-optimization` | **Primary** | The contribution is a distillation objective/recipe: curriculum, action weighting, guided initialization, progressive trajectory distillation. This is training-time optimization of a generative student. |
| `inference-serving-kernels` | **Primary/secondary** | The entire point is reducing NFE at inference (4 → 2 → 1). The method changes the deployed sampler/step budget, not the serving kernel itself. |
| `evaluation-benchmarking` | **Secondary** | Heavy use of VBench, OneIG, DPG, GenEval, HPS, PickScore, and diversity metrics; useful as an example of multi-axis evaluation (quality vs diversity vs NFE). |
| `data-curation` | Weak / no | The fixed 64-trajectory set is a training-data design choice, but not corpus curation in the catalog sense. |
| `rl-distillation-agents` | No (surface overlap only) | Catalog scope is RL/reward/teacher distillation for LLM agents. This is flow-map distillation for diffusion image/video models. Do not file it there just because the word "distillation" appears. |
| `architecture-moe`, `attention-sequence`, `kv-cache-long-context`, `quantization-low-precision`, `distributed-training` | No | Not the subject. Multi-node B200 training is incidental; no MoE, attention, KV-cache, or quantization technique is proposed. |

**Suggested catalog placement if this becomes a technique row:** primary `training-optimization`; secondary `inference-serving-kernels`; optional tertiary `evaluation-benchmarking`. Relationship candidates: `alternative_to` DMD/DMD2-style distillation; `requires` a pretrained flow/diffusion teacher; `benefits_from` PDD/SMD policy parameterizations; `conflicts_with` none established (missing edge ≠ incompatible).

---

## 8. Sources

1. Yong-Hyun Park, Guande He, Jiatao Gu, Xun Huang. *π²-Flow: Analyzing and Improving π-Flow.* arXiv:2612.15428v1, 9 Dec 2026. https://arxiv.org/abs/2612.15428 · HTML: https://arxiv.org/html/2612.15428v1 · PDF: https://arxiv.org/pdf/2612.15428
2. Project page (results tables, ablations, videos). https://enkeejunior1.github.io/pi2-flow/
3. Yong-Hyun Park (@hagsaeng_bag), X thread, 12 Dec 2026. https://x.com/hagsaeng_bag/status/2131796229969293494
4. Jiatao Gu (@thoma_gu), quote tweet, 12 Dec 2026. https://x.com/thoma_gu/status/2131842223436116090
5. Hansheng Chen et al. *pi-Flow: Policy-Based Few-Step Generation via Imitation Distillation.* arXiv:2510.14974, ICLR 2026. https://arxiv.org/abs/2510.14974 · Code: https://github.com/Lakonik/piFlow
6. N. Shaul, C. Liu, A. Vahdat, J. Berner. *Parallel decoding distillation for fast image and video generation* (PDD). arXiv:2607.26004. Cited as the DV-policy baseline in the π²-Flow paper.
7. SMD baseline paper (cited as [44] in π²-Flow). The paper builds on the public SMD implementation for Qwen-Image.
8. Secondary summary: Alcybr, "π²-Flow narrows the visual-quality deficit in few-step image generation," 10 Dec 2026. https://alcybr.com/blog/2-flow-narrows-the-visual-quality-deficit-in-few-step-image-generation

---

*Compiled 2026-12-15. All benchmark numbers are as reported by the paper/project page; no independent reproduction was performed.*
