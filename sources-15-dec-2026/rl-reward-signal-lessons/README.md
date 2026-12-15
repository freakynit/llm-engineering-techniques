# What Not to Treat as a Reward Signal When Shipping RL Tasks

**Topic source:** [Yash Gupta (`@ygupta1618`) on X, 10 Dec 2026](https://x.com/ygupta1618/status/2131121892501426290) — founder of iofold labs (RL environments for life sciences, per X profile)
**Linked article:** *Five ways an RL run fakes learning (from 35,000+ rollouts)* — X long-form article [`x.com/i/article/2131106716196741120`](https://x.com/i/article/2131106716196741120) (login-gated; content retrieved via the public fxtwitter mirror)
**Open artifacts:** [GRPO signal-density calculator + HealthBench rollout flags (GitHub Gist)](https://gist.github.com/y-gupta/ba4522d1a75838ee09293b1ec26dcd47) — MIT-licensed, includes `signal_density.py`, `hbp_rollouts.csv` (7,680 rollouts), `hbp_rollouts_vote2.csv` (256 re-grades), `hbp_sol61_r1_g3.csv` (807 rollouts).

> This is **Part 5** of a series on building RL tasks for frontier labs. Parts 1–4 (linked from the article, not reproduced here) covered which tasks a model can learn from, difficulty, grading, and the task factory:
> - Part 1: <https://x.com/ygupta1618/status/2122917393790042147>
> - Part 2: <https://x.com/ygupta1618/status/2123997761251270784>
> - Part 3: <https://x.com/ygupta1618/status/2124944024226443652>
> - Part 4: <https://x.com/ygupta1618/status/2129825037993799741>
>
> The article itself says agents helped write it from real execution logs. It is a vendor/practitioner report, **not peer-reviewed**; the first three tests are backed by open code and data, the rest are described but not fully released.

---

## 1. The setup (article's own numbers)

- **~10,000** of the rollouts are on **HealthBench Professional**, a public medical benchmark: 7,680 answers from two small models to measure signal per reward scheme; 807 from a frontier model on hard questions; 1,575 comparing three checkpoints of one training run.
- **12,500+** more are training/eval rollouts in the authors' own multi-turn clinical and scientific environments.
- **~13,700** are single-turn science answers (checkpoint regression checks, and nine models answering candidate questions so disagreements could be kept).
- Models trained: **Qwen3.5-4B**, **Qwen3.6-35B-A3B**, **GLM-5.3-Flash** on clinical tasks; **Inkling 2 Mini / 2 Small** (MoE, 3.4B / 17B active) on scientific tasks. All used **LoRA adapters**.
- Methods tried: SFT on reference answers, DPO, GRPO with pass/fail, GRPO with partial credit, Dr. GRPO, hint curricula that fade out, and SFT→RL.

> **Inconsistency to note:** the article is titled "35,000+ rollouts" and the gist says "10,000+ rollouts" (the gist covers the HealthBench figures). The tweet says "small models," but the article includes a 35B-A3B MoE and a frontier model evaluation. These are minor framing inconsistencies, not contradictions of the per-experiment numbers.

---

## 2. The five "mirages" — what not to treat as a reward signal

The framing is **Clever Hans**: the horse was not cheating, but the scoreboard was still wrong. Each mirage is a way metrics rise for reasons unrelated to skill, plus the "blinders test" that caught it.

### Mirage 1 — Do not treat the **average pass rate** as evidence of learnable signal

**Problem:** GRPO needs within-group spread. A prompt where all 8/16 rollouts score the same contributes zero advantage. A nonzero average pass rate can hide a large fraction of dead prompts.

**Numbers (HealthBench Professional, 240 questions, 7,680 rollouts, Qwen3.5-4B and GLM-5.3-Flash, official HealthBench rubric template):**
- Qwen passed **21%** of attempts overall. If passes were spread evenly, **85%** of groups of 8 would contain a pass. Only **43%** did — passes pile up on the same easier questions.
- **122 of 240** questions (half the benchmark) failed **all 16** tries.
- Under pass/fail at G=8, only **36%** of prompts gave Qwen any spread (**41%** for GLM). Six in ten prompts were dead.
- Doubling compute to G=16 reached only **45% / 50%**.
- Keeping G=8 but switching to **partial credit** (weighted share of rubric criteria met, penalties allowed below zero) reached **70% / 59%**. Rescoring existing answers beat buying 2× compute.
- **Clipping negative scores at zero also hides spread:** an answer earning nothing looks identical to one that triggers penalties. Removing the zero floor revived **28 of 63** all-zero Qwen questions and **16 of 36** GLM questions that had penalties.

**Blinders test:** before buying more rollouts, count prompts with **any spread at your real group size**. If rubrics carry penalties, let scores go below zero.

**What not to treat as reward signal:** the mean pass rate; the fraction of "correct" answers; a raw average rubric score with a zero floor.

---

### Mirage 2 — Do not treat **partial credit / side-point totals** as reward signal without a dependency gate

**Problem:** partial credit revives dead prompts but can reward failing answers. GRPO scores each attempt against the group average, so an answer that misses the main decision can still land above average on easy side points — the reward reverses sign.

**Numbers:**
- In HealthBench groups of 16 containing both passes and failures, **unclipped partial credit put 13.8% of failing Qwen answers and 14.8% of failing GLM answers above their group average** (~1 in 7).
- A **dependency gate** (side points count only after the main decision passes) cut rewarded failures by more than half: **6.8%** Qwen, **4.9%** GLM.
- A stricter rule — pass/fail whenever a group contains a pass, partial credit only when every attempt failed — hit **0%** without losing a single prompt that had spread.
- Two agent-run failure modes:
  - A **crashed rollout scored −2.2**, pulling the group mean low enough that two failing answers landed above it and were reinforced.
  - In a long scientific run the model never cleared the main modeling step in training (**0 of 80**), yet learned to say **"impossible"** more often: clean refusals rose from **6/11 to 9/11**, and solvable tasks suffered. "In effect we had trained a polite quitter."

**Blinders test:** in groups with both passes and failures, count failing answers scoring above average. Gate side credit on the main decision; keep **crashes and easy refusals out of the group average**.

**What not to treat as reward signal:** un-gated rubric subtotals, "partial credit" totals, crash scores, and refusal quality (a clean refusal is not task success).

---

### Mirage 3 — Do not treat **judge self-agreement / kappa** as reward signal quality

**Problem:** overall judge agreement uses the wrong denominator. The optimizer never compares easy prompts to hard prompts; it only sees spread **inside one group at the same prompt**. A judge that flips on a second read injects noise directly into that spread.

**Numbers (256 HealthBench answers, 8 questions × 16 rollouts per model, re-graded with the same judge and template — Claude Haiku 5.5):**
- Agreement looked strong: **97% on GLM (κ=0.94)** and **99% on Qwen (κ=0.98)**.
- Yet vote flips accounted for **40%** of GLM's within-group spread under partial credit (**30%** under pass/fail), vs **7%** for Qwen.
- Because GLM's answers were closer in quality, small flips made up two-fifths of what GRPO learned from. "Inside a tight group, the judge's mood looks identical to progress."

**Blinders test:** grade the same answers twice; measure **flips as a share of within-group spread**, not overall agreement.

**What not to treat as reward signal:** judge–judge agreement, Cohen's kappa computed over all prompts, reward-model loss/accuracy in aggregate.

---

### Mirage 4 — Do not treat **falling training loss, hot batches, or hinted pass rates** as reward signal

**Problem:** these do not survive fresh, unhinted draws.

**Numbers:**
- **SFT loss:** supervising only the final `submit` call in multi-turn trajectories dropped loss **97% (1.62 → 0.05)**. On fresh tasks, valid plans fell from **15/16 to 0/16**; **13 of 16** attempts called submit on turn 1 before reading a single record. "We had taught the model to hand in the exam without opening it."
- **Hot RL batch:** one checkpoint passed **16 attempts in a row** across two rounds (8/8 twice). Fresh, it scored **21/32 vs 20/32** for the starting model. Another ended on a **4/8** batch and scored **2/16** fresh, below the starting model's **6/16**.
- **Prompt hints:** pass rates rose while a rule hint stayed in context, and went back to zero when removed.
- **Rerun noise:** the same starting model run twice on a 40-task panel disagreed with itself on **14/40**. In another run a pooled-score gain disappeared once each task was compared with itself before/after.

**Blinders test:** count a gain only on **fresh, unhinted draws**, with each task compared against the starting model's result **on that same task**.

**What not to treat as reward signal:** training loss (especially final-action-only SFT), a single hot batch/streak, pass rate with hints still in the prompt, pooled scores across different task mixes.

---

### Mirage 5 — Do not trust the **plumbing/logs** as reward signal until they are validated

**Problem:** even with reward, judge, and evals fixed, the trainer/harness can break before a score is meaningful.

**Cases and numbers:**
- **Sampler ≠ learner on untouched weights:** at step 0 on GLM-5.3-Flash, **8.28%** of importance ratios were already outside PPO clipping bounds.
- **Wrong log denominator:** a log averaged over **masked prompt tokens** reported ratio **0.20** when the true action-token ratio was **1.0**.
- **Format check ate the reward:** in groups where one answer broke format/citation rules, that penalty accounted for **96.6%–99.8%** of the spread until separated from domain reward. In **20 of 104** saved thinking-model episodes, reasoning text leaked into what the judge graded.
- **Timeout looked like collapse:** submissions on long scientific tasks fell **93.8% → 62.5%**, and every miss hit an **1,800-second** wall-clock limit. Doubling it restored submissions.
- **Noise floor on a small MoE:** on **Inkling 2 Mini**, **28 straight GRPO steps** at standard LRs (5e-6 to 3.5e-5) logged clean updates while scores stayed flat. A **10-minute probe** showed only **48%–50%** of tokens moved in the direction the reward asked for after one update step — a coin flip, with expert-routing noise drowning the update. Raising LR ~10× (per Thinking Machines' [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)) lifted directed movement to **74%** (Inkling 2 Mini, 3e-4) and **81%** (Inkling 2 Small, 2e-4).
- **The one gain that held with blinders:** 12 GRPO steps on Inkling 2 Small at the higher rate lifted **pass@1 on fresh unseen tasks from 16.1% to 35.5%**.

**Blinders test:** before the first real step, check (a) sampler and learner agree on untouched weights, (b) what your logs average over, (c) a 10-minute LR probe. Keep format gates, reasoning tokens, and timeouts **out of domain reward**.

**What not to treat as reward signal:** "clean update" logs, flat/falling loss, PPO importance ratios before validating the sampler, format/citation compliance, and timeout-driven submission rates.

---

## 3. Distilled rules of thumb

1. **Measure signal density, not average score.** For every prompt, ask: at my real group size, is there any spread? If not, the prompt teaches nothing regardless of its pass rate.
2. **Gate partial credit on the primary decision.** Side points are only reward if the main task succeeded; otherwise they can reverse the sign.
3. **Let penalties go below zero.** A zero floor conflates "no credit" with "penalized," destroying within-group variance.
4. **Audit the judge at the group level.** Compute flips as a fraction of within-group spread; high global kappa is not enough.
5. **Keep crashes, refusals, format failures, and timeouts out of the domain reward.** They are infrastructure outcomes, not task skill.
6. **Validate fresh and unhinted.** Any gain must survive a no-hint, fresh-task draw and a same-task before/after comparison.
7. **Sanity-check the trainer against the sampler before trusting any curve.** Importance ratios at step 0, log denominators, and a short LR/direction probe catch most plumbing failures.
8. **For MoE, treat routing noise as part of the reward channel.** Standard LoRA LRs can sit inside a ~50% routing-noise floor; a direction probe distinguishes "no signal" from "signal drowned."

---

## 4. Caveats and what is not independently verified

- **Vendor report, not peer-reviewed.** Written by an RL-environment company; the framing (their tasks help frontier models) is commercial. The article's disclosure says agents helped write it from execution logs.
- **Model names and benchmark split:** Qwen3.5-4B, Qwen3.6-35B-A3B, GLM-5.3-Flash, Inkling 2 Mini/Small and "HealthBench Professional" are used as given; the "Professional" split and some model versions are not something this note independently confirmed. HealthBench itself is a public OpenAI benchmark ([healthbench announcement](https://openai.com/index/healthbench/)).
- **Released vs described:** only the first three mirages have open artifacts (calculator + CSVs). Mirages 4–5 are described with numbers but the underlying trajectories/logs are not all public.
- **Small samples in places:** 8 runs for the copying experiment (not in this article but in the companion guide), 256 re-grades for the judge audit, 40-task panels for rerun noise. Treat percentages as effect sizes, not precise population estimates.
- **The "35,000+" vs "10,000+" discrepancy** is explained by scope (all rollouts vs HealthBench-only), but the title and gist should be read together.
- **Pass@1 16.1% → 35.5%** is the cleanest claimed end-to-end gain; it is one model/environment family and not independently reproduced.

---

## 5. Verified vs unverified

| Claim | Status |
|---|---|
| Five failure modes, each with a "blinders test" | **Verified as the article's content** (full text retrieved) |
| HealthBench signal-density numbers (21%, 36/41%, 122/240 dead prompts, 70/59% with partial credit) | **Reproducible in principle** — calculator + CSVs are public under MIT (not independently rerun here) |
| Partial credit rewards ~1 in 7 failing answers; dependency gate cuts it by >half | **Supported by released score files**; not independently rerun |
| 97% judge agreement but 40% of within-group spread from flips | **Supported by released 256 re-grades**; not independently rerun |
| Final-action SFT: loss −97%, valid plans 15/16 → 0/16 | **Author-reported**, logs not fully released |
| Hot batches vanish on fresh draws; rerun noise 14/40 | **Author-reported**, small panels |
| 8.28% out-of-clip ratios at step 0; masked-token log ratio 0.20 vs 1.0 | **Author-reported**, no public trace |
| 48–50% direction agreement at standard LR; 74–81% after ~10× LR; +19.4 pts fresh pass@1 | **Author-reported**; the LR direction is consistent with LoRA Without Regret, but the exact numbers are not independently reproduced |
| "Most local maxima" across 35,000+ rollouts | **Plausible but unverifiable as a population claim**; the five named ones are the evidence |
| These are the *only* ways an RL run fakes learning | **Unverified/overstated** — the article itself asks readers to share others |

---

## 6. Catalog relevance

| Catalog category | Fit | Why |
|---|---|---|
| **`rl-distillation-agents`** | **Primary** | Reward design for RL tasks, GRPO/Dr. GRPO, verifier and judge behavior, reward hacking/refusal shortcuts, LoRA RL runs, rollout diagnostics. |
| **`evaluation-benchmarking`** | **Strong secondary** | The core method is evaluation design: within-group signal density, judge-flip audits, fresh/unhinted held-out tests, same-task before/after comparisons, pass@k validity. |
| **`data-curation`** | **Strong secondary** | Rubric construction (signed criterion weights, partial credit, dependency gates), prompt difficulty/answer-space design, filtering dead prompts. |
| **`architecture-moe`** | Secondary | Expert-routing noise as a ~50% direction-noise floor on Inkling MoE models; routing replay implications. |
| **`training-optimization`** | Secondary | LR probes, GRPO loss normalization, PPO clipping/importance ratios, the interaction between LR and routing noise. |
| **`distributed-training`** | Weak secondary | Sampler-vs-learner mismatch, async/timeout behavior, and trainer logging are infrastructure-adjacent. |
| **`inference-serving-kernels`** | Weak secondary | The sampler is an inference engine; precision/kernel/batch differences create the mismatch, but no serving technique is proposed. |
| `attention-sequence`, `kv-cache-long-context`, `quantization-low-precision` | Not applicable | No attention, KV-cache, or quantization content. |

**One-line planner takeaway:** file this under `rl-distillation-agents` with heavy `evaluation-benchmarking` and `data-curation` cross-links; it is a checklist for **reward/verifier validity**, not a new RL algorithm. Pair it with the `post-training-rl-guide` note, which supplies the algorithmic background for the same failure modes.
