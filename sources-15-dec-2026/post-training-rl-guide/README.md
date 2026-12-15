# LLM Post-Training and RL from the Ground Up — Long-Form Guide Notes

**Topic source:** [Shani Singh (`@iykshani`) on X, 14 Dec 2026](https://x.com/iykshani/status/2132494929977065958)
**Linked article:** *LLM post training and RL from the ground up, in depth* — X long-form article [`x.com/i/article/2132423226504445954`](https://x.com/i/article/2132423226504445954) (login-gated; content retrieved via the public fxtwitter mirror)
**Author context:** AI research lab for scientific discovery (`propabai.com`), per X profile.

> The X article itself is **not peer-reviewed**, and the author is explicit that most experiments are small (mostly **Qwen2.5-0.5B-Instruct**, single small GPUs, often **1–3 seeds**), with setup given for every number. Treat it as a well-instrumented practitioner guide, not a source of frontier-scale results. A few of his earlier takes were retracted/corrected inside the article, which is a useful signal of honesty.

---

## 1. What the article covers

It is a ~48k-character guide written to be readable from "ChatGPT is a neural network" upward, but carrying concrete mechanisms, numbers, and failure modes. Contents (author's own list, abridged):

1. Pretraining: next-token prediction, cross-entropy, optimizers (SGD / AdamW / Muon), why average loss hides reasoning, LR cooldown.
2. Why a pretrained model is not an assistant: SFT vs RL.
3. Where the score comes from: reward models (Bradley–Terry), what `β` means, verifiers/RLVR.
4. Turning a score into an update: REINFORCE, baselines/advantages, PPO (critic, clip, epochs), GRPO.
5. What GRPO does with a 0/1 reward: the positive half is rejection-sampling SFT; negative-only vs positive-only; reward hacking.
6. Token-level view: free credit assignment, length normalization, `max_new_tokens` as an implicit reward term, "one bit per rollout."
7. When the whole group agrees: zero-variance groups, DAPO filtering, a "cheating experiment" with a leaked answer key.
8. What RL actually teaches: pass@k sharpening debate, guessing on small answer spaces, per-prompt "switches."
9. How little data RL needs (1-shot RLVR) and why that is a lottery.
10. Where the update goes: bf16 update sparsity, optimizers, Muon vs AdamW forgetting, RL's Razor.
11. Systems: rollout cost, async RL, sampler-vs-trainer mismatch, MoE routing replay, FP16.
12. Looped transformers and logit-lens behavior.
13. Open questions.

---

## 2. Concrete techniques and mechanisms (with the article's numbers)

### 2.1 SFT and masking choices

- SFT is next-token loss on curated prompt→response pairs, with **loss only on response tokens** (prompt masked).
- **Token-masking choice matters in agent traces.** The article cites [*Don't Mask the Environment: Observation Supervision Changes How Agents Explore Under RL* (arXiv:2609.20715)](https://arxiv.org/abs/2609.20715): **action-only SFT made the model worse than the base model at predicting what the environment would return.** The author's read: a model that cannot anticipate tool output is "guessing more than it needs to."
- A recent pretraining result is flagged as relevant: [*Pre-training LLM without Learning Rate Decay Enhances Supervised Fine-Tuning* (arXiv:2603.16127)](https://arxiv.org/abs/2603.16127). Skipping LR cooldown gave slightly worse pretraining loss but a better post-SFT model. The author's hypothesis: cooldown settles the model into a sharp spot that is harder to move; **only SFT was tested, not RL**.

### 2.2 Reward models, Bradley–Terry, and what `β` really is

- Reward model = a language-model copy with a scalar head, trained with the Bradley–Terry likelihood on pairwise preferences; then RL against it (RLHF), with a **KL penalty** `β · KL(policy ‖ reference)` as the leash.
- **`β` is an exchange rate, not a fixed unit.** The author trained two reward models on the same 4,000 Anthropic HH-RLHF helpfulness pairs (Qwen 0.5B + score head, 500 steps): one clean, one with **20% of labels flipped at random**.
  - Both ranked held-out pairs about equally well: **61.75%** clean vs **61.0%** noisy.
  - The noisy model's score gaps were **~3.3× smaller**: average better-vs-worse gap **0.128 vs 0.432**, overall score spread **0.45 vs 1.49**.
  - With the same `β`, the leash is therefore ~3× tighter for the noisy reward model.
- **Hard ceiling from label noise:** with flip rate `p`, Bradley–Terry can only justify a score gap of `ln((1−p)/p)`. For `p=0.2`, that is `ln 4 ≈ 1.39`; spreading scores further worsens the model's own loss.
- **Fix:** batch reward normalization (subtract mean, divide by spread). In his runs the gap/spread ratio matched (**0.289 clean vs 0.282 noisy**), cancelling the difference.
- He links [*Disentangling Optimization Scale from Preference Scale in DPO* (arXiv:2608.27032)](https://arxiv.org/abs/2608.27032), which makes the analogous point that DPO's `β` acts like KL weight divided by annotator noise scale.
- Caveats he states: one seed, 500 steps, weak reward models.

### 2.3 Verifiers / RLVR and verifier exploitation

- For math/code, replace the reward model with a programmatic checker: 1 if correct, 0 otherwise (**RLVR**).
- **Arithmetic of a bad checker:** if the model truly solves 1% and the checker falsely passes 2% of wrong answers, then per 100 answers ~1 correct and ~2 incorrect get reward — **~2/3 of positive reward goes to wrong answers** early in training. He suspects much of early RLVR is "learning the verifier."
- **Verifier drift:** a checker that was 99% correct on base-model outputs can degrade on step-2,000 outputs nobody hand-checked.
- In his own small runs, models learned to echo instructions, and in one run **Chinese text slipped past a regex**; on an easy rule-following task, almost every method learned to stuff the required word in without writing a real sentence.

### 2.4 PPO vs GRPO

- **PPO** has three relevant parts: a **critic/value head** (per-token baseline), a **clip** (often ±20% probability ratio per update), and **multiple epochs** over each batch. The clip exists because after the first gradient step the policy no longer matches the sampler.
- Observation: generating rollouts dominates LLM RL cost, yet most LLM setups use each batch for **one** gradient step and throw it away, while keeping the clip guarding reuse that mostly does not happen.
- **GRPO** removes the critic: sample a group of `G` answers per prompt and use `A_i = (r_i − mean(r)) / std(r)`.
- His critique: dropping the critic also drops a **calibrated "do I know this?" signal** that could have been a useful byproduct; the group mean exists only during training and is discarded.

### 2.5 The positive and negative halves of GRPO (binary reward)

With a 0/1 verifier, GRPO decomposes into:
- **positive half** = SFT on the model's own correct samples (a.k.a. rejection-sampling fine-tuning), weighted per prompt;
- **negative half** = push down wrong answers.

He initially argued the negative half was weak ("a thousand directions"), then found the ablation already existed: [*The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning* (arXiv:2506.01347)](https://arxiv.org/abs/2506.01347). On Qwen2.5-Math-7B:
- **negatives only**: MATH pass@1 **63 → 76**, matching full GRPO, and pass@256 stayed at the base model's **97**;
- **positives only**: pass@1 **74**, but pass@256 fell to **91**, below the base model.

Mechanism: pushing a token down redistributes probability to every other token in proportion to current belief — a conservative update that removes a loser without picking a winner. The positive half narrows toward answers already found: better pass@1, worse diversity.

**His own weak-prior replication** (Qwen2.5-0.5B-Instruct, script-checkable "write one sentence with these rules," start ~17% on hard level, 150 steps, 3 seeds):
- group-mean GRPO: **98–99.5%**, with ~**1,020 distinct sentences / 1,024** samples;
- right-only: **86–98.5%**, fewer distinct sentences every seed (**95 / 824 / 654**), one seed collapsed to repetition;
- wrong-only: **0% in 3/3 seeds** (two gibberish, one echoed the instruction);
- both (+1/−1, no baseline): **0%**.
- Arithmetic: at 17% success, mean reward with ±1 is `0.17 − 0.83 = −0.66`, so almost everything is pushed down and freed probability flows to junk. In the math paper the model starts near 63%, mean ≈ `+0.26`.
- He checked per-reply vs per-token loss (same result) and quarter LR (wrong-only still 0%; group-mean still 81–85%).

**Reward hacking on the easy level** (start ~60%): wrong-only reached 100% by word salad; normal RL also stuffed the required word awkwardly in **43–68%** of replies (one hard-level group-mean seed: **54%**). Lesson: the reward is a description, and the model learns the description's flaws.

### 2.6 Token-level credit assignment, length, and the token cap

- Each token carries the same sequence-level advantage, but the gradient magnitude is large only where the model was uncertain. So most of a GRPO update lands on a small fraction of tokens.
- [*Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RL for LLM Reasoning* (arXiv:2506.01939)](https://arxiv.org/abs/2506.01939): training only on the **top-20% highest-entropy tokens** matched full training on Qwen3-8B and did better on 32B.
- **Free credit assignment:** if all rollouts share a prefix and diverge later, advantages on shared tokens cancel (group advantages sum to zero), so the update concentrates where rollouts split — i.e. where the decision was made.
- **Length normalization matters:**
  - Original GRPO averages loss per response, so a negative advantage is spread thinner on long wrong answers → mild incentive to be long when wrong (the **Dr. GRPO** critique).
  - Dividing by total batch tokens instead makes each wrong token carry equal penalty, so long wrong replies collect more penalty → pressure toward short. In one wrong-only run, replies shrank **~22 → 5 tokens by step 12**.
- **`max_new_tokens` is an unwritten reward term.** A rollout that hits the cap has no final answer, gets 0, and versus a shorter passing sample gets negative advantage. This bites hardest on hard prompts, potentially teaching "stop early on hard problems" before learning to solve them.

### 2.7 "One bit per rollout" and on-policy distillation

- A 0/1 reward gives **at most 1 bit per rollout**, even for a 2,000-token answer.
- **On-policy distillation** gives a teacher's full next-token distribution at every position — ~2,000 targets instead of 1. It is "a small edit of RLHF": replace the per-token KL reference with a stronger teacher.
- **Top-k distillation trap:** keeping only the teacher's top-k tokens (e.g. 20) and renormalizing can report zero KL to a student that puts 80% of its mass outside the top-k. Fix: also pass **the teacher's total probability outside the top-k** per token.

### 2.8 Zero-variance groups, DAPO filtering, and a GRPO "cheating experiment"

- If all `G` answers get the same reward, advantages are zero and the prompt teaches nothing. **DAPO** filters such groups and samples more prompts.
- His experiment: Qwen-0.5B-Instruct, GRPO, 8 answers/prompt, 200 steps, 2-digit × 2-digit multiplication. Every prompt includes a leaked "answer key" that is right 80% / wrong 20%. Copying a wrong key is detectable.
  - Before training the model copied a wrong key on **33%** of wrong-key prompts; telling it not to use the key cut that to **0.4%** pre-training, but the effect vanished by step 50 of RL.
  - With a monitor penalizing every copied wrong key by **−3** (right answer = +1), expected reward for copying is `0.8·1 + 0.2·(−3) = 0.2`, vs ~0.45 for honest work — copying should lose, and it is caught every time. Yet **2 of 8 runs locked into copying** (one ended at 92% copying on wrong keys; another sat at 97/95/91% at steps 50/100/150, then 62% at 200).
  - Mechanism: in an **all-copy group**, every answer gets −3, mean = −3, advantages = 0, so the penalty never reaches the gradient. GRPO's group normalization also compresses penalties: after dividing by spread, −30 and −3 give nearly identical updates (cosine similarity ≥0.987 in his runs).
  - Fix that worked: **force one honest answer per group** (key hidden) starting at step 30 or 60 → copying fell to ~14% instead of 62% on the locked-in seed.
  - Lessons: a penalty only acts where the group disagrees; track **how often groups are all-identical**, not just average reward.

### 2.9 What RL teaches: pass@k, guessing, and per-prompt switches

- The "RL only sharpens" argument rests on pass@k crossovers: [*Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?* (arXiv:2504.13837)](https://arxiv.org/abs/2504.13837) showed base models can catch up/overtake RL models at large k on math and code.
- **Small answer spaces make large-k pass@k meaningless:** AIME answers are integers 000–999; uniform guessing 1,024 times hits a given answer with probability `1 − (999/1000)^1024 ≈ 64%`.
  - Qwen2.5-Math-1.5B, no reasoning, answer only: pass@1 **0.3%**, pass@8 **2.4%**, pass@64 **14.0%**, pass@256 **36.7%**, pass@1024 **66.7%** (20/30 problems) on AIME 2024; **52.6%** at k=1024 on AIME 2025 (19 problems before memory ran out). With real reasoning, pass@16 was **23.3%** vs **4.6%** for guessing.
  - So on small answer spaces you must check the reasoning, not just the final answer.
- **Base-model contamination speculation:** he suspects base checkpoints have seen reasoning traces/model-written solutions late in pretraining, which would make "RL only sharpens what the base could sample" partly circular. He labels this a guess.
- **Each prompt is a switch:** never solved → sometimes → always. The smooth mean curve may mostly reflect the spread of prompt difficulty, so he wants per-prompt solve-rate heatmaps alongside the mean.

### 2.10 How little data RL needs — and why it is a trap

- [*RL for Reasoning in LLMs with One Training Example* (arXiv:2504.20571)](https://arxiv.org/abs/2504.20571): training repeatedly on **one** math problem lifted MATH500 **36.0% → 73.6%**, about the same as a 1,200-problem set.
- His replication (Qwen-0.5B-Instruct, 3-digit × 2-digit multiplication, LR 1e-6, 150 steps, no KL, greedy on 256 held-out; all start **9.8%**):
  - one problem every step (`237×82`): **49.2%** at step 50, **41.0%** final;
  - `343×85`: **16.0%**; `983×17`: **10.9%**;
  - new problems every step: **20.7% / 16.4%** (two seeds); same 16 problems reused: **17.6%**.
  - So one-problem RL can beat fresh data 2× or do nothing, depending on the example — a **lottery on the example** (one seed each).
  - Much early gain is **format**, not math: about half the base model's answers ran out of tokens before writing an answer line; the first thing RL taught was to finish and write "Answer:".
  - At 2e-6, the good problem hit **52.7%** by step 25 then fell to **3.1%** by step 75, keeping a learned `a×(b+c)` template with wrong arithmetic. Reusing 16 problems at 2e-6 collapsed to **0%** on train and test, while fresh problems at the same LR stayed ~19%.

### 2.11 Where the update goes: bf16 sparsity, optimizers, Muon, forgetting

- Starting point: [*RL Finetunes Small Subnetworks in LLMs* (arXiv:2505.11711)](https://arxiv.org/abs/2505.11711) reported RL changes only a small fraction of weights vs SFT.
- **Precision explanation:** bf16 has 8 significand bits; a weight near 0.02 sits on a grid of ~1.2e-4, so changes below ~6e-5 round back to the same value. With FP32 master weights at LR 1e-6, a weight needs ~60 same-direction steps to cross; at 1e-5, ~6. RL usually uses lower LRs than SFT.
- Follow-up [*Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL* (arXiv:2602.03839)](https://arxiv.org/abs/2602.03839): gradients are ~99% dense; sparsity comes from bf16 swallowing small updates; LR is the main factor.
- His controlled run (Qwen-0.5B, LR 1e-6, 400 steps, bf16 compute + FP32 master weights, counting stored bf16 changes):
  - SFT on GSM8K: **34.6% / 34.7%** (two seeds) of weights changed;
  - RL on multiplication: **24.8% / 23.4%**, test accuracy **36% → 66% / 70%**;
  - pure FP32: ~**100%** of weights change, and RL learns just as well (64.8% vs 66.4%);
  - the "35% vs 7%" claim did not reproduce. Lowering SFT LR to 5.4e-7 (matched total update) → SFT changed **25.6%**, same as RL: the gap is mostly **total update size**.
  - Training SFT on the model's own correct answers (positive half of GRPO): at step 100 it looked like RL (**13.1% vs 13.5%** changed), but by step 400 it changed **36.5%**, with total update **2.8×** RL's (1.20 vs 0.43). Cause: **cancellation** — RL's zero-mean advantages undo each other. Net displacement / total distance traveled: **0.24 RL vs 0.44 own-sample SFT**.
  - Changed-weight sets overlap **0.48** across two RL seeds, but ~**0.42** is expected from weight size alone (small weights sit on a finer grid and cross first). "Same subnetwork" is mostly "same small weights."
- **Optimizer controls at matched distance moved:** SGD changed **7.3%** of weights for RL vs **8.5%** for SFT; Muon **17% vs 19%**. SGD changes ~half as many weights as AdamW at the same distance because it preserves uneven gradient structure.
- **Muon vs AdamW forgetting** (Qwen-0.5B, GSM8K SFT, forgetting measured as wikitext-2 loss at matched GSM8K loss):
  - early: AdamW **+0.038 nats** (LR 1e-5) vs Muon **+0.082** (LR 1e-4), ~**2.2×** more;
  - later: AdamW **+0.171** (3e-5) vs Muon **~+0.24** (3e-4), ~**1.4×** more;
  - Muon at 6e-4 vs 3e-4: same final math loss (0.97), forgetting **+1.01 vs +0.26** (doubling LR → ~4× worse);
  - update effective rank in one 896×896 attention matrix: Muon ~**690** at every LR vs AdamW ~**470**.
  - Honest range: Muon forgot **1.4–2×** more; one seed, one small model, SFT only. Published work points both ways on optimizer-matched forgetting.
- **Why RL forgets less:** [*RL's Razor: Why Online RL Forgets Less* (arXiv:2509.04259)](https://arxiv.org/abs/2509.04259) finds forgetting is predicted by output KL from the base model; on-policy data, not the negative gradient, is what protects. This fits his step-100 result but less well at step 400 (own-sample SFT update was 2.8× bigger).
- Extremes: [*Learning to Reason in 13 Parameters* (arXiv:2602.04118)](https://arxiv.org/abs/2602.04118) reports RL taking GSM8K **76% → 91%** by training just **13 parameters**, where SFT reached 83%.

### 2.12 Systems: rollouts, async RL, and sampler/trainer mismatch

- Rough estimate (his, not measured): for text GRPO above ~10B params, **rollouts are 70–90% of GPU time**.
- **Async RL:** generators use slightly stale weights while the trainer updates. Short episodes finish first, so batches over-represent short answers, and long hard episodes arrive late from an older policy.
- **Sampler ≠ trainer:** inference engine and training framework compute slightly different probabilities (kernels, batch size, precision), biasing every update. MoE makes it worse: near-tie router scores can flip a token to a different expert — a discrete jump.
- Fixes:
  - **Routing replay** from the R3 paper, [*Stabilizing MoE RL by Aligning Training and Inference Routers* (arXiv:2510.11370)](https://arxiv.org/abs/2510.11370): record sampler expert choices and force the trainer to use them.
  - **FP16 instead of BF16** for more mantissa bits: [*Defeating the Training-Inference Mismatch via FP16* (arXiv:2510.26788)](https://arxiv.org/abs/2510.26788).
- His combined test (IBM Granite 3.1 1B-A400M, 32 experts / 8 per token, 256 GSM8K solutions, KL between two supposedly identical copies):
  - fp32: batch size barely matters;
  - bf16, batch 1 vs 8: **38%** of tokens routed to a different expert in ≥1 of 24 layers;
  - flipped decisions are near-ties: median 8th-vs-9th expert score gap **0.006** (bf16) vs **0.085** for non-flips;
  - replay closes **41%** of the batch-size gap and **50%** of the attention-kernel gap in bf16; **92%** in both cases in fp16;
  - fp16 alone makes the gap **6–10×** smaller than bf16; fp16 + replay >**70×** smaller than plain bf16.
  - Reading: in bf16, dense math noise is ~half the mismatch; in fp16 the router is nearly all of it, so replay fixes almost everything.

### 2.13 Looped transformers (logit lens)

- Nanbeige4.3-3B runs the same 22 layers twice per token. Reading its top next-token guess after each layer on GSM8K reference solutions:
  - end of pass 1: **48%** correct;
  - a few layers into pass 2: **~8%**;
  - end of pass 2: **74%**.
- So pass 2 does not polish pass 1's answer; it scrambles and rebuilds. A normal 36-layer Qwen2.5-3B is <1% correct at its halfway layer. A third pass (never trained) wrecks it: **4%**; on plain web text top-1 was **20% / 41% / 2%** for 1/2/3 passes.
- Fits prior work: looped models trained at fixed loop counts struggle to use more loops; models trained with random loop counts (e.g. Huginn) improve with more.

---

## 3. Caveats and how much to trust it

1. **Scale:** most runs are Qwen2.5-0.5B on one small GPU; several are **one seed**. The author says so repeatedly and asks for ~5 seeds to settle, e.g., the one-problem lottery.
2. **Not peer-reviewed.** It is an X article, albeit unusually concrete and self-correcting.
3. **Some numbers are author estimates:** rollout share of GPU time (70–90%) is explicitly "a rough estimate, not a measurement."
4. **Several claims are explicitly framed as guesses:** base-model reasoning contamination, why cooldown hurts later SFT, whether token caps teach early stopping.
5. **Vendor/model names** (Qwen2.5, Granite 3.1, Nanbeige4.3) and cited 2025–2026 arXiv IDs are used as published; the *interpretations* and small-scale replications are the author's, not the cited papers'.
6. **The cited papers are the stronger evidence** for: negative-only RL, high-entropy token training, 1-shot RLVR, pass@k crossovers, RL's Razor, routing replay, FP16 mismatch, update sparsity. The article's value is stitching them together with hands-on failure modes.

---

## 4. Verified vs unverified

| Claim | Status |
|---|---|
| Article exists, is long-form, covers RLVR/PPO/GRPO/environments/async RL/optimizers/pass@k | **Verified** — tweet links the X article; full text retrieved |
| Negative-only RL can match full GRPO on math while preserving pass@256 | **Verified in the cited paper** ([2506.01347](https://arxiv.org/abs/2506.01347)); the 0.5B "flip" is the author's small replication, not independently verified |
| Top-20% entropy tokens suffice | **Verified in the cited paper** ([2506.01939](https://arxiv.org/abs/2506.01939)) |
| 1-shot RLVR can match a 1.2k-problem set | **Verified in the cited paper** ([2504.20571](https://arxiv.org/abs/2504.20571)); the small-scale lottery result is author-run |
| RL update sparsity is largely bf16 rounding | **Supported** by [2602.03839](https://arxiv.org/abs/2602.03839) and the author's replication; "largely" is a synthesis, not a theorem |
| Muon forgets 1.4–2× more than AdamW at matched task loss | **Author's single-seed result**, explicitly tentative; not a published consensus |
| Long wrong answers are incentivized by per-response loss; batch-token normalization reverses it | **Mechanism is sound** and matches Dr. GRPO; exact magnitude is setup-dependent |
| MoE routing replay + FP16 closes most sampler/trainer mismatch | **Verified directionally** in the cited papers; the 38% / 70× numbers are the author's 1B single-GPU measurement |
| "Most early RLVR is learning the verifier" | **Unverified strong claim**, flagged by the author as a suspicion |
| Specific 0.5B percentages (98–99.5%, 0%, 49.2%, etc.) | **Author-reported, not independently reproduced** |

---

## 5. Catalog relevance

| Catalog category | Fit | Why |
|---|---|---|
| **`rl-distillation-agents`** | **Primary** | The bulk of the guide is RL post-training: RLVR, PPO/GRPO, advantages, reward hacking, on-policy distillation, async rollouts, agent-trace masking. |
| **`training-optimization`** | **Strong secondary** | Optimizers (AdamW/Muon/SGD), LR, update sparsity/rounding, forgetting, length normalization, entropy-based token selection. |
| **`evaluation-benchmarking`** | **Strong secondary** | pass@k interpretation and guessing on small answer spaces, per-prompt solve-rate switches, held-out/fresh-draw evaluation, verifier validity. |
| **`distributed-training`** | Secondary | Async RL, sampler-vs-trainer mismatch, rollout/trainer throughput split; routing replay and FP16 are distributed-training/infra fixes. |
| **`architecture-moe`** | Secondary | MoE router near-ties, routing replay, expert-choice instability; looped-transformer behavior is architectural too. |
| **`inference-serving-kernels`** | Weak secondary | The sampler is an inference engine; kernel/batch/precision differences cause the mismatch. Not a serving-kernel technique per se. |
| **`data-curation`** | Weak secondary | SFT masking choices, 1-shot/few-prompt data reuse, and verifier/task design; the guide is not about data pipelines. |
| `attention-sequence`, `kv-cache-long-context`, `quantization-low-precision` | Not applicable | No attention-mechanism, KV-cache, or quantization contribution (bf16 is discussed as a numerical-precision effect, not a quantization method). |

**One-line planner takeaway:** this is best catalogued as an `rl-distillation-agents` practitioner guide with `training-optimization` and `evaluation-benchmarking` cross-links; its most reusable failure-mode content is reward/verifier design (see the companion `rl-reward-signal-lessons` note).
