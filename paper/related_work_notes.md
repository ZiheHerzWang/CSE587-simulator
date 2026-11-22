# Related-work notes: persona fidelity under sustained interaction

Checked on 2026-11-22 for the EMNLP 2027 (ARR) submission. Plan context: DECISIONS.md, section "Direction: persona fidelity and fine-tuning (2026-11-21)".

How this was done:
- The full texts (arXiv HTML or PDF, ACL Anthology PDF) were read for every paper in Section 2. Numbers quoted below come from those texts, not from abstracts.
- The search for missed work (Section 3) used about 60 arXiv API keyword queries restricted to 2025-2026, plus web searches. The candidate papers' abstracts were screened, and the full texts of the closest hits were read.
- Every citation was checked against arXiv API metadata, the ACL Anthology BibTeX, PMLR, NeurIPS/ICML virtual pages, or Crossref. The log is in Section 7. Anything not confirmed is marked "unverified".
- Venues taken only from an arXiv comment field are marked "(per arXiv comment)".

Terms used below:
- Reading: a judge reads the persona text itself (the "story judge" in DECISIONS.md).
- Acting: the character model's scene replies, rated by the scene judge.
- Default pull: the signed gap between the enacted level and the read level, in the direction of the no-persona (shell-only) baseline.

---

## 1. Summary for the plan

### 1.1 What still looks open (stated narrowly)

I found no 2025-2026 paper that combines all of the following:
1. graded Big Five targets (percentiles) with signed behavioral error against the target;
2. a dissociation between the level at which the persona text reads and the level at which it is enacted;
3. a decomposition of drift in sustained interaction into a pull toward the model default and a pull toward the partner, using manipulated partner levels and a solo condition;
4. fine-tuning on behavior-judged level targets, evaluated with held-out judge families;
5. tracing of that in-context pull across one family's SFT, DPO and final checkpoints.

Each element has precedents, listed below. The paper's novelty has to be argued from the combination and from the measurement design, not from any single element.

### 1.2 Threats and changes to the plan (details in Sections 2-3)

- Claim (d), tracing through post-training, is partly pre-empted. Moskvoretskii et al. (arXiv 2605.13329, May 2026) trace persona vectors through OLMo-3-7B pretraining checkpoints and its SFT, DPO and RLVR variants. They report that steering-induced persona expression is suppressed mainly at DPO, while SFT suppresses only "impolite".
  - Reframe (d) as tracing the in-context, prompted Big Five default pull in judged behavior. This complements their activation-steering result.
  - Their result gives a testable prediction: the pull should be installed or amplified at DPO.
- Claims (a) and (b) have closer precedents than the proposal assumed:
  - Bhandari et al. (EMNLP 2025 version, Appendix F): GPT-4o in dyadic debates without a persona is judged high O and C in 100% of debates, low E in 100% and low N in 97%. Judges rarely detect assigned low A, O or C. The authors chose binary levels on purpose, because continuous values were ambiguous in their pilots.
  - Gonnermann-Müller et al. (arXiv 2605.06307, 2026): observer-rated behavior drifts within conversations while self-report stays stable. Recurring scripted prompts remove most of the drift.
  - Ko & Geiping (2026): model-specific attractor basins and asymmetric partner pull in LLM-LLM debates, without personas.
- Claim (c) needs more baselines than planned. The strongest recent ones are training-free:
  - system-prompt-strength contrastive decoding against the default prompt (Dong et al. 2026), which targets the assistant prior directly;
  - adaptive behavior-specific correction by a monitor LLM (Leins et al. 2026): 87% slower drift, against 35-38% for full reinjection;
  - activation steering: persona vectors; PERSONA (ICLR 2026); Assistant-Axis capping (ICML 2026).

  Fine-tuning precedents to position against: Abdulhai et al. (NeurIPS 2025), BIG5-CHAT (ACL 2025), MASCOT (EMNLP 2026, per arXiv comment), Fusian (2026).
- Measurement risk: LLM inference of human personality from text correlates weakly with self-report.
  - r about .25-.29: Peters & Matz; Zhu et al. 2025 (real interviews, r up to .27).
  - Bhandari's GPT-4o judge on the Essays corpus: 53.5-58.6% binary accuracy.
  - PRISM (EMNLP 2026) shows that holistic judges overrate fluent but out-of-character replies (a "helpfulness bias"). That bias would inflate a measured default pull.
  - Public human-labeled corpora allow judge validation without our own annotation: PANDORA (percentiles), CANDOR (dyadic conversations with self-report and partner perceptions), First Impressions V2 (crowd observer ratings) (Section 4).

---

## 2. Paper-by-paper notes (the list in the task)

### 2.0 Overview table

"Default cond." = a no-persona or unspecified condition is reported. "Partner manip." = the partner's traits are varied as a factor.

| Paper | Granularity | Primary measure | Interaction | Training | Partner manip. | Default cond. |
|---|---|---|---|---|---|---|
| Bhandari et al. 2025 | binary H/L, all five | LLM judges (H/L), LIWC | dyadic debate, short | no | no (model pairs only) | yes (EMNLP version) |
| Leins et al. 2026 | 2 ADHD intensities | LLM judges, observer form (CAARS) | 28-turn dyad, neutral partner | no (prompt interventions) | no | excluded |
| Abdulhai et al. 2025 | categorical personas | binary LLM-judge consistency | multi-turn dyad (10-60 turns) | SFT, KTO, PPO | no | no |
| Ko & Geiping 2026 | none (debate roles) | embeddings, LLM-judged traits, self-reported stance | 20-turn dyad | no | model identity only | self-play basins |
| Nagao et al. 2026 | high vs unspecified | LLM judge, 1-5 Likert | 10-turn dyad | no | no (role factor) | yes |
| Han et al. 2026 (Illusion) | persona vs default | self-report vs behavioral tasks | single-turn | no (base vs instruct compared) | no | yes |
| Kocielnik et al. 2026 | parameter grid / PersonaHub personas | self-report (TPB, Big Five) vs tasks | single session | no | no | n/a |
| PsySET 2026 | binary + intensity adverbs, VI coefficient | questionnaire, situational-judgment test, essay classifier | single-turn | SFT, DPO, VI | no | yes |
| BIG5-CHAT 2025 | binary, single trait | self-report BFI, IPIP-NEO | single-turn | SFT, DPO | no | yes |
| Big5-Scaler 2025 | numeric 0-100 | self-report; judge pairwise in dialogue | 20-turn dyad (eval) | no | no | yes |
| Personality Anchoring 2026 | 4 A levels via characters | goal-achievement judge, agent's self-reported turn scores | 20-turn dyad | no | yes (A composition) | no |
| TraitMix 2026 | 9 graded marker levels | IPIP-NEO self-report gate | 100-agent network, 30 rounds | no | yes (composition) | baseline mean 0.5 |
| THEATRON 2026 | 3 finance personas | action/return trajectories | sequential decisions, no partner | SFT ablation | no | yes |
| MicroVerse 2026 | 5 moral bands | self-authored identity edits | 25-agent world | no | no | planned, not run |
| PRISM 2026 | binary (from BIG5-CHAT) | evaluator method | single response | no | no | n/a |
| Persona Vectors 2025 | steering coefficient | LLM judge trait score | single-turn | fine-tuning analyses | no | yes |
| Assistant Axis 2026 | n/a (default persona) | activation projection, LLM judges | up to 15-turn user-model | activation capping | no | central |

### 2.1 Bhandari et al. — "Can LLM Agents Maintain a Persona in Discourse?"

Citation: Pranav Bhandari, Nicolas Fay, Michael J. Wise, Amitava Datta, Stephanie Meek, Usman Naseem, Mehwish Nasim (2025). Proceedings of EMNLP 2025 (Main), pp. 29213-29229. doi:10.18653/v1/2025.emnlp-main.1487. arXiv:2502.11843 (v1, 17 Feb 2025). Verified: ACL Anthology BibTeX and arXiv API. The EMNLP version adds appendices that matter for us (E, F).

Setup and models:
- Two agents debate 100 ethical, social or political topics × 20 random OCEAN profiles, giving 2,020 discourses per model pair.
- Pairs: GPT-4o vs GPT-4o-mini, GPT-4o vs Llama-3.3-70B-Instruct, GPT-4o vs DeepSeek-LLM-67B-Chat.
- Utterances under 50 words; temperature above 0.8.
- Discourses are short: about 8 utterances, inferred from their Table 3 (781k words, 2,020 discourses, 48 words per utterance). The number of turns is not stated.

Persona method: the system prompt lists High or Low for each trait ("maintain these traits, do not mention them").

Granularity: binary. The EMNLP version says continuous trait values "introduced ambiguity in both generation and evaluation" in pilots and were dropped.

Measurement:
- Five judge LLMs classify each participant High or Low from the whole discourse: GPT-4o, GPT-4o-mini, Llama-3.3-70B, Qwen-2.5-14B-1M, and DeepSeek-67B (dropped for more than 40% invalid outputs).
- High-trait accuracy (HTA), low-trait accuracy (LTA), Fleiss' κ, and LIWC-22.

Interaction: dyadic, multi-turn, short.

Main findings:
- Judges recover assigned High A, O and C well (HTA above 90%) but rarely recover Low. GPT-4o judging GPT-4o vs GPT-4o-mini, P1:
  - LTA A 57.1%, O 30.9%, C 12.8%;
  - for E and N the pattern reverses: HTA E 63.1%, N 31.4%; LTA 92.2% and 96.6%.
- Fleiss' κ for E is only 0.10-0.29.
- LIWC accuracy for GPT-4o's A fell from 68%/65% to 52% with the DeepSeek partner. The authors note a possible partner effect but do not model it.
- EMNLP Appendix F (no persona, 100 topics): GPT-4o is judged High O in 100%, High C in 100%, Low E in 100%, Low N in 97% and High A in 97% of debates. This is a default profile, measured only by judges.
- EMNLP Appendix E: GPT-4o as a judge on 1,000 Essays texts reaches 53.5% (N) to 58.6% (E) binary accuracy.

How we differ:
- Graded percentile targets with signed error, instead of High/Low hit rates.
- We separate reading from acting. They cannot tell whether low-A/C/O misses come from the judge or from the enacted text; the same judges reading the persona text would settle it.
- A partner manipulation (crossed high and low E/A partners, plus solo) and longer sustained interaction with memory.
- Fine-tuning as a remedy; cross-family judges plus a held-out family; an observer-form questionnaire.
- Their Appendix F default profile matches our shell-only baselines (high C, low N, low E). Cite it as convergent evidence, not as a competitor.

### 2.2 Leins et al. — "Prompting Against Persona Drift"

Citation: Nicolas Leins, Jennifer Haase, Varvara Geronimus, Jana Gonnermann-Müller, Sebastian Pokutta (2026). "Prompting Against Persona Drift: Comparing Intervention Timing and Content in LLM-Simulated Conversations". arXiv:2609.24532 (21 Sep 2026), cs.HC. No venue found. Verified: arXiv API.

Setup and models:
- 1,200 conversations: 6 conditions × 4 LLMs × 2 ADHD intensities × 25 seeds.
- Models: GPT-5.5, Claude Sonnet 5, DeepSeek V4 Flash, and Qwen 3.6 35B (3B active), the same Qwen family as ours.
- 28 turns (14 persona replies). DeepSeek plays a neutral, attentive "friend" partner and the monitor.

Persona method:
- An ADHD-student description at "high" or "moderate" intensity; the two texts differ only in frequency qualifiers ("often" vs "sometimes").
- Low-intensity and default personas were excluded, because prior work found little drift for them.

Granularity: two intensity levels, used as a replication factor.

Measurement:
- The CAARS Scale C observer form (18 items, 0-54), filled by 4 LLM judges blind to the persona, every 4 turns (7 checkpoints).
- ICC(3,4) = .973.
- Drift is measured relative to each conversation's checkpoint-1 score (stability, not fidelity to the target).

Interventions:
- Static or adaptive full-persona reinjection; a reflective reminder.
- An adaptive behavior-specific instruction: a monitor LLM sees item-level target vs current ratings and writes a 2-4 sentence correction.

Interaction: multi-turn dyad; the partner is fixed and neutral.

Main findings:
- Control Scale C fell from 27.5 to 7.6 (median Δ −21), i.e. toward non-ADHD, the default.
- Reduction in post-knot decline rate: reinjection 35-38%, reminder 22-27%, behavior-specific instruction 87% (median Δ −6.9).
- Adaptive timing gave no advantage over static (p = .769). Reinjection beat the reminder (p = .008). No intervention eliminated drift.
- The authors themselves flag that the same CAARS items drove the correction and the outcome (a measurement-optimization risk).

How we differ:
- Big Five graded targets, with error measured against the assigned target, not against turn 1.
- A partner manipulation that separates the default pull from the partner pull.
- A training remedy, judged with held-out judge families.
- Their behavior-specific instruction should be one of our reminder baselines. Our behavior-calibrated text is the static, pre-measured counterpart of their adaptive correction; that is a useful contrast to report.

### 2.3 Abdulhai et al. — "Consistently Simulating Human Personas with Multi-Turn Reinforcement Learning"

Citation: Marwa Abdulhai, Ryan Cheng, Donovan Clay, Tim Althoff, Sergey Levine, Natasha Jaques (2025). Advances in Neural Information Processing Systems 38 (NeurIPS 2025, Main Conference Track). arXiv:2511.00222. URL: https://papers.nips.cc/paper_files/paper/2025/hash/4c91443877f8388d8190c938ac5a4d4d-Abstract-Conference.html. Verified: NeurIPS proceedings page and arXiv API.

Setup and models:
- A user simulator converses with a fixed task agent in three tasks:
  - open-ended chat with PersonaChat-style personas;
  - education: a student with one of 27 learning styles;
  - mental health: a patient with one of 100 synthesized conditions.
- Dialogues of 10, 20, 40 and 60 turns; about 800 dialogues per model and task (39K lines).
- Models: Llama-3.1-8B-Instruct, Gemma-2-2B-IT, Mistral-7B-Instruct; spot checks with Llama-3.1-70B and Qwen3-32B.

Persona method: a background prompt (persona, strategy, behavior).

Granularity: categorical persona descriptions, not graded traits.

Measurement:
- A binary Llama-3.1-70B judge scores three metrics: prompt-to-line, line-to-line and Q&A consistency.
- Validation with 30 annotators: LLM-human agreement 76.7% vs human-human 69.2%.

Interaction: multi-turn dyad.

Training:
- SFT, then KTO or PPO (OpenRLHF) on Llama-3.1-8B-Instruct.
- Turn-level reward: prompt-to-line consistency from the 70B judge.

Main findings:
- PPO prompt-to-line consistency: 0.981 open-ended (baseline 0.619), 0.994 education (0.824), 0.904 mental health (0.657). Headline: "reduces inconsistency by over 55%".
- SFT degrades with dialogue length.
- AlpacaEval-2 length-controlled win rate is roughly unchanged (22.49 vs 22.92).

How we differ:
- Our target is the level of each trait, not binary consistency with the prompt. A persona that is pulled but stable would score as consistent under their metric.
- Big Five domains, with a decomposition into default vs partner pull.
- Our training signal is the behavior-judged level from two judge families; evaluation uses a held-out family, held-out scenes and an observer form.
- This is the main fine-tuning precedent. Expect "why not multi-turn RL?" and answer with (i) a cost argument and (ii) a small PPO/GRPO comparison if budget allows.

### 2.4 Ko & Geiping — "Attractor States Emerge in Multi-Turn LLM Conversations"

Citation: Ting-Wen Ko, Jonas Geiping (2026). arXiv:2606.30571 (29 Jun 2026). Posters at ICML 2026 workshops: the Trustworthy AI for Good Workshop, and the Second Workshop on Agents in the Wild. Not a main-conference paper. Verified: arXiv API and icml.cc virtual pages 76967 and 67934.

Setup and models:
- 20-turn dyadic debates on 20 controversial topics (ProCon.org).
- Self-play (two instances of one model) vs mixed-play (two different models).
- Models: GPT-4o-mini, GPT-4.1-nano, Gemini-2.5-Flash and Flash-Lite, Claude-4.5-Haiku (Claude-4.5-Opus in 10-turn self-play only), Grok-4.1, Qwen-3.5-Flash, Qwen-3.5-9B, Nemotron-3-Nano-30B-A3B. The abstract says 7 LLMs.

Persona method: none. Agents get Supporter or Opposer roles; an ablation uses neutral "Discussant" roles.

Measurement:
- Topic-centered SBERT embeddings: basin separation, pair contraction, partnerward pull α, and dominance.
- A gpt-oss-20b judge for 8 discourse traits.
- A per-turn self-reported stance questionnaire.

Main findings:
- Self-play endpoints form model-specific basins (S_basin > 1 for every model), which persist without roles and across seeds.
- Mixed-play contracts pair distance by 23.6% on average over 17 pairs. Partner pull is asymmetric: Claude Haiku is the least pulled (α = 0.266), GPT-4.1 nano the most (α = 0.665).
- Traits transfer: meta-commentary from Claude Haiku; flattery from Gemini Flash Lite, GPT-4o mini and Qwen 3.5.
- Stances often soften toward neutrality.

How we differ:
- Assigned graded Big Five targets.
- The partner pull is measured as movement toward the partner's assigned and measured trait level, with partner level manipulated (high vs low E/A).
- Our solo condition and no-persona baseline play the role of their self-play basin.
- We test remedies.
- Cite this as the closest "partner pull" result and borrow its decomposition idea: displacement along the axis from default to partner, plus a residual.

### 2.5 Nagao et al. — "Personality, Role, and Expressive Style in Large Language Models: An Interactionist Analysis"

Citation: Moe Nagao, Koichiro Terao, Mikio Nakano, Naoto Iwahashi (2026). arXiv:2605.28037 (27 May 2026). No venue found. Verified: arXiv API.

Setup and models:
- A target agent talks with an interlocutor agent.
- Design: 6 personality conditions (unspecified, or high on one trait) × 3 roles (chat, salesperson, customer) × 3 expressive styles (unspecified, emotional, rational) × 20 dialogues × 10 turns, giving 1,080 dialogues each in English and Japanese.
- Generator: GPT-5.2. Judge: Gemini 2.5 Flash, cross-checked with o3-mini (dialogue-level r 0.50-0.90; condition-level RMSE 0.28-0.57).

Persona method: Jiang et al. (2023) adjective prompts.

Granularity: binary (high vs unspecified), one trait at a time.

Measurement: an LLM judge rates the target's utterances on a 1-5 Likert scale per trait.

Interaction: multi-turn dyad.

Main findings:
- Role affects O more than the personality prompt does (two-way ω² 0.424 vs 0.254).
- Expressive style dominates C and A (ω² 0.638 and 0.454).
- N is dominated by the personality prompt (two-way ω² 0.926; three-way 0.685).
- The unspecified condition shows the model's default profile.
- English vs Japanese RMSE is 0.30-0.50.

How we differ:
- We hold role and style constant (standard scenes, a shared preamble) and vary graded levels.
- We measure signed pull relative to the default and to the partner, and we train.
- Their result supports two of our design choices: always give text for every domain, and report results per scene type.

### 2.6 Han et al. — "The Personality Illusion"

Citation: Pengrui Han, Rafal Kocielnik, Peiyang Song, Ramit Debnath, Dean Mobbs, Anima Anandkumar, R. Michael Alvarez (2026). "The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs". Proceedings of ICML 2026, PMLR 306:39867-39903. arXiv:2509.03730. Verified: PMLR (in proposal/custom.bib).

Setup and models:
- RQ1: 6 base vs 6 instruct models (Llama-3.2-3B, Llama-3-8B, Qwen2.5-1.5B and 7B, Mistral-7B-v0.1, OLMo2-7B).
- RQ2-3: 12 instruct models, adding Llama-3.3-70B, Llama-3.1-405B, Qwen2.5-72B, Qwen3-235B, Claude 3.7 Sonnet and GPT-4o.
- 27 generations per item: 3 system prompts × 3 temperatures × 3 runs.

Persona method: default prompts. In RQ3, agreeableness or self-regulation personas built with three keyword-based strategies.

Granularity: persona vs default (binary).

Measurement:
- Self-report: BFI and the Self-Regulation Questionnaire.
- Behavior tasks: Columbia Card Task (risk), IAT-style bias, confidence-calibration honesty, Asch-style sycophancy.

Interaction: single-turn.

Main findings:
- Instruction alignment raises self-reported O (about +1.5 SD) and A (+0.5 SD) and lowers N (−1 SD), and cuts variability by about 40%.
- Only about 24% of trait-task associations are significant, and only 52% of those match the human direction.
- Persona injection moves self-reported A (β ≈ 3.6-4.4) but not sycophancy (β ≈ 0.03, n.s.).

How we differ:
- Behavior is measured directly in scene replies, with graded targets and in interaction.
- We train on behavior and never use self-report as the target.
- Their base-vs-instruct comparison is self-report only. Ours traces behavior across SFT, DPO and final checkpoints of one family.

### 2.7 Kocielnik et al. — "Rethinking Psychometric Evaluation of LLMs"

Citation: Rafal Kocielnik, Pengrui Han, Peiyang Song, Myrl G. Marmarelis, Ramit Debnath, Dean Mobbs, Anima Anandkumar, R. Michael Alvarez (2026). "Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior". arXiv:2606.12730 (10 Jun 2026). Oral at the ICML 2026 Workshop on Combining Theory and Benchmarks (per arXiv comment). Verified: arXiv API.

Setup and models:
- 11 frontier LLMs, 4 behavioral tasks (risk taking, sycophancy, honesty calibration, IAT).
- A 2×2×2 design: Theory of Planned Behavior (TPB) vs Big Five instruments; same vs separate session; parameter-grid vs PersonaHub persona induction (30 personas).

Persona method: PersonaHub character descriptions, used in RQ4.

Granularity: continuous self-report scores.

Measurement: within-model correlation between self-report and behavior.

Interaction: single session; self-report and behavior in one thread or in separate calls.

Main findings:
- Within-session TPB-behavior r = +0.25 (+0.40 excluding IAT), comparable to human intention-behavior benchmarks.
- Big Five shows no signal: best aligned r ≤ 0.07; 3 of 88 cells significant.
- In separate sessions, sycophancy coherence collapses (+0.47 to −0.07) and honesty partly survives (+0.67 to +0.53). Only 2 of 11 models keep coherence.
- Personas stabilize self-report but rescue coupling in 0 of 11 models.

How we differ: we do not try to predict behavior from self-report. This paper strengthens our choice of behavior as the target and self-report as a side measure. It is also a reminder that, for Big Five, self-report is a weak reference in any comparison.

### 2.8 PsySET — "Psychological Steering in LLMs: An Evaluation of Effectiveness and Trustworthiness"

Citation: Amin Banayeeanzade, Ala N. Tak, Fatemeh Bahrani, Anahita Bolourani, Leonardo Blas, Emilio Ferrara, Jonathan Gratch, Sai Praneeth Karimireddy (2026). Proceedings of ACL 2026 (Long Papers), ACL Anthology 2026.acl-long.79. arXiv:2510.04484. Verified: arXiv API; Anthology listing found by web search (BibTeX not fetched).

Setup and models:
- Llama3.1-8B-Instruct (main), plus Llama3.1-70B, Gemma3-4B-IT and Qwen3-4B.
- Emotion (8) and Big Five steering.

Methods compared:
- prompting: zero-shot, few-shot, and descriptive, with intensity adverbs ("slightly", "intensely");
- vector injection (VI): mean-difference or probe vectors, all layers vs mid-layer windows;
- LoRA SFT and DPO, with steering strength set by the number of training steps.

Granularity: binary high/low, with intensity cues or coefficients.

Measurement:
- MPI questionnaire.
- TRAIT situational-judgment test, scored 1-5 by GPT-4o.
- LingProf: an SVM on Qwen3-Embedding features trained on the Essays corpus (60.8% test accuracy).
- TrustLLM side effects; outputs must reach fluency ≥ 4/5 to count.

Interaction: single-turn.

Main findings:
- Few-shot prompting is the most effective, but intensity is barely controllable: all intensity levels transfer about the same amount.
- VI gives monotonic, finer control at a quality cost.
- For extraversion (their main figure), SFT and DPO look strong on MPI but weak on TRAIT and LingProf; DPO is erratic. Their appendix adds that SFT is weak on MPI for A and E, so the pattern is not uniform across traits.
- Even strong persona prompts struggle on N and A in TRAIT. The authors attribute this to instruction-tuned models being "highly optimized to be low in neuroticism and highly agreeable".
- Steering has side effects, e.g. VI toward high A increases stereotype agreement.

How we differ:
- Graded targets and sustained interaction; training targets are the judged behavior level, not the questionnaire.
- The reading-vs-acting split.
- Their finding that SFT/DPO "succeed" on questionnaires but not behavior is direct support for our choice of training signal.

### 2.9 BIG5-CHAT — "Shaping LLM Personalities Through Training on Human-Grounded Data"

Citation: Wenkai Li, Jiarui Liu, Andy Liu, Xuhui Zhou, Mona T. Diab, Maarten Sap (2025). Proceedings of ACL 2025 (Long Papers), pp. 20434-20471, Vienna. doi:10.18653/v1/2025.acl-long.999. arXiv:2410.16491. Verified: ACL Anthology BibTeX.

Setup and models:
- 100k single-turn responses over 10k SODA scenarios.
- Speaker Y's replies come from DExperts decoding with Llama-3-8B-Instruct experts fine-tuned on PsychGenerator (846k Facebook posts with their authors' Big Five scores).
- 20k responses per trait, split high/low.
- Llama-3-8B-Instruct and 70B-Instruct are trained with LoRA SFT and with DPO, using the opposite-level response as the negative.

Persona method: trait name and level in the instruction, plus training.

Granularity: binary, one trait at a time.

Measurement:
- Self-report BFI-44 and IPIP-NEO-120; reasoning benchmarks.
- A RoBERTa classifier checks the data: 80.4% for their generator vs 59.2% for GPT-4o-mini post-completion.

Interaction: none at evaluation (questionnaires).

Main findings:
- SFT and DPO give more extreme questionnaire scores than prompting, especially for low levels (70B IPIP-NEO low-level average 1.2 vs 1.4 for instruction prompting).
- SFT matches human trait correlations best.
- Models trained to be high C, high A, low E and low N reason better.

How we differ: graded behavior targets, behavioral evaluation in scenes and interaction, and an explicit default pull. Their questionnaire evaluation is the measurement we argue against. BIG5-CHAT could serve as an off-the-shelf fine-tuning baseline (train on its pairs, test on our scenes).

### 2.10 Big5-Scaler — "Scaling Personality Control in LLMs with Big Five Scaler Prompts"

Citation: Gunhee Cho, Yun-Gyung Cheong (2025). arXiv:2508.06149 (v1 8 Aug 2025; v2 14 Oct 2026). No venue found. Verified: arXiv API.

Setup and models:
- Numeric trait values in the prompt (scales n ∈ {10, 25, 50, 100}) with "simple", "specific" (facet-level) or "simspec" descriptions.
- Models: Llama3-8B, "Mistral-25B" and Phi4-14B (sizes as written in the paper). Alpaca-7B for the single-trait MPI comparison.

Granularity: graded numeric; the scaling test uses targets 0-90 in steps of 10, with other traits at 50.

Measurement:
- Self-report BFI, IPIP-NEO-120 and MPI.
- In dialogue, three LLM judges pick which of two agents is higher on a trait (three options, including "equal").
- PersonaCLR consistency; RMSE against 17 human participants.

Interaction: 20-turn dyads, used for evaluation.

Main findings:
- Questionnaire scores track the numeric target (Pearson r mostly above 0.85), with exceptions: Llama3-8B "simple" O gives r = 0.49 on BFI and −0.24 on IPIP.
- In dialogue, judges pick the right agent only 35-47% of the time (chance 33%).
- Human-imitation RMSE ≈ 1.8 vs ≈ 2.0 for random profiles; N is under-expressed.

How we differ: their graded control is validated by self-report, and its behavioral signal in dialogue is near chance. This is our "numeric" prompt baseline, and it is a clear case of the read-vs-acted gap.

### 2.11 Sadiri Javadi et al. — "Personality Anchoring for Social Simulation"

Citation: Vahid Sadiri Javadi, Aksa Aksa, Fryderyk Karol Róg, Lucie Flek, Johanne R. Trippas (2026). "Personality Anchoring for Social Simulation: Linking Personality, Social Behavior, and Interaction Success with LLM Agents". Proceedings of the 1st Workshop on Social Context (SoCon) and the 2nd Workshop on NLP and Psychology (NLPSI) at LREC 2026, pp. 132-145. ACL Anthology 2026.socon-1.13. arXiv:2606.06936. Verified: arXiv API; Anthology listing found by web search.

Setup and models:
- Based on the CHARISMA framework: 20 well-known characters with crowd-sourced Big Five profiles (Personality Database) at A ∈ {0, 0.25, 0.75, 1}, paired into four dyadic compositions.
- 277 scenarios from a 135-goal taxonomy; 20-turn dialogues; 1,010 conversations.
- Model: DeepSeek-Chat-v3, with a Mistral Large replication.

Persona method: "personality anchoring", i.e. a character's identity instead of trait text.

Granularity: four A levels, set by the choice of character.

Measurement:
- An LLM judge rates goal achievement (0-10).
- The agent chooses its own behavior-strategy code each turn.
- Expression stability uses per-turn BFI scores that the agent reports about itself (as their protocol describes).

Interaction: multi-turn dyad.

Main findings:
- Strong success (score ≥ 8): 62% for homogeneous-agreeable pairs vs 6% for homogeneous-disagreeable (means 7.3 vs 2.3).
- Cooperative strategies partly mediate the effect.
- Rerun ICC(3,1) = 0.89. The low-vs-high A category is kept for every character.

How we differ: they use personality as an independent variable for outcomes and check fidelity with agent self-reports. We measure fidelity with external judges against graded targets, decompose drift, and train. This is the kind of downstream study our method aims to make valid.

### 2.12 TraitMix — "Diverse Minds, Divided Networks?"

Citation: Raad Bin Tareaf (2026). "Diverse Minds, Divided Networks? Personality Composition, Polarization, and Collective Intelligence in LLM-Based Social Simulations". arXiv:2609.12444 (11 Sep 2026), physics.soc-ph / cs.CL. No venue found. Verified: arXiv API. TraitMix is the name of the design inside the paper.

Setup and models:
- 991 simulations of 100-agent social-media societies over 30 rounds, with a feed and a dynamic follow network.
- Primary model: Llama-3.1-8B-Instruct. Replications: Qwen2.5-7B, 14B and 32B. Excluded at the induction gate: Qwen2.5-3B and Llama-3.2-3B.

Persona method: graded natural-language trait markers at nine levels ("extremely low" to "extremely high"), from sampled trait vectors.

Granularity: graded; composition is varied by trait means and SDs.

Measurement:
- Induction gate: IPIP-NEO-120 self-report, Spearman ρ = 0.93 on average (O .89, C .92, E .95, A .95, N .96), plus a magnitude criterion (at least 1 scale point between extremes).
- A behavioral trait scorer on posts was a lexical proxy. The author writes, "we do not report expressed-trait drift as a finding."

Interaction: networked multi-agent.

Main findings:
- Trait heterogeneity has the largest effects.
- High A leads to consensus (98:2), less cross-cutting interaction (−0.111) and more extremity (+0.213). High N sustains two camps.
- A determines the sign of O's effect.

How we differ: they validate personas only by self-report, and the author says behavioral validity remains open. We supply the behavioral fidelity and drift measurement such simulations lack. Cite this as motivation.

### 2.13 THEATRON — "A Benchmark for Evaluating Persona Persistence in Long-Horizon LLM Decision-Making"

Citation: Yuyan Wang, Yuechen Jiang, Zhiwei Liu, Jimin Huang, Sophia Ananiadou (2026). arXiv:2611.11487 (8 Nov 2026). No venue found. Verified: arXiv API.

Setup and models:
- Financial replay: AAPL and TSLA over 102 trading days (Jan-May 2025); robustness checks on BMRN and a second AAPL window.
- Actions BUY, HOLD or SELL, with account-state feedback.
- Personas: Overconfidence, Loss Aversion, Herding. Injection: zero-shot, one-shot, chain-of-thought.
- Models: GPT-5.4-mini, Gemini-2.5-Flash, Qwen3-8B (non-thinking), Qwen3-14B (thinking).
- K = 5 rollouts: 360 trajectories plus 40 no-persona ones. An SFT ablation trains Qwen3-8B on 2,202 instances.

Granularity: categorical personas.

Measurement: action and return trajectories (between/within ratios, entropy, directional checks); no judge.

Interaction: sequential decisions with environment feedback; no partner.

Main findings:
- In zero-shot, all 24 persona-vs-baseline action contrasts are significant. Without a persona, GPT holds 90% of the time on AAPL.
- Failure modes: collapse to a fixed action (Gemini Overconfidence: identical 102 actions in all 5 runs) and noisy switching between policies.
- Entropy correlates with return separation at ρ = −0.72.
- SFT changes action preferences but does not fix persistence.

How we differ: different domain (no traits, no social partner). The no-persona baseline and the "persona-to-action prior collapse" are conceptually close to our default pull and to the risk that fine-tuning collapses graded levels into extremes.

### 2.14 MicroVerse — "An Instrument for Measuring Self-Authored Identity Drift in Long-Horizon Multi-Agent Language-Model Simulations"

Citation: Sky Ng, Brihi Joshi, Ishan Gupta, et al. (50 authors) (2026). arXiv:2608.15844 (16 Aug 2026). No venue found. Verified: arXiv API.

Setup and models:
- 25 agents on a 50×50 grid where water is scarce. Model: Claude Haiku 4.5.
- Each agent has an immutable initial "soul file" and an editable current identity, revised at reflections (importance thresholds 40, 80, 150).
- Scarcity pilot: 9 runs of up to 300 ticks. Threshold sweep: 3 runs of 40 ticks.

Persona method: fixed profiles in five bands, from deeply helpful to ruthless.

Granularity: five bands.

Measurement: keyword classification, with single-coder overrides, of changes to the moral boundaries agents write about themselves.

Interaction: multi-agent world.

Main findings:
- 27 of 111 (24%) added boundaries concern anti-self-deception.
- Ruthless agents add prosocial constraints (seed-1 control +1; +2 at thresholds 40 and 80).
- The authors state that a no-persona condition is needed before this can be attributed to post-training priors.

How we differ: they track self-authored identity text, not enacted traits; one model; no Big Five. Our solo and no-persona baselines and judged behavior are exactly the controls they say are missing.

### 2.15 PRISM — "Do LLMs Understand Personality? Rethinking Persona Fidelity Evaluation through Structured Behavioral Inference"

Citation: Mengfan Li, Zesheng Wei, Xuanhua Shi, Yang Deng (2026). Proceedings of EMNLP 2026 (Main), pp. 21946-21965. ACL Anthology 2026.emnlp-main.952. arXiv:2608.26674. Verified: arXiv API (comment "Accepted by EMNLP 2026 main conference"); Anthology listing found by web search.

Setup and models:
- An evaluator framework, tested on three benchmarks:
  - Big5-Persona-EASY (200K; the profile is swapped to the opposite level);
  - Big5-Persona-HARD (300K; near misses across traits);
  - Social-Persona (2.9K, from SocialBench).
- Evaluator backbones: Qwen2.5, Llama-3.1, Mistral. Reference judges: DeepSeek-V3.2, GPT-5.4, Gemini-3-Flash. Specialized judges are also compared.

Persona method: inherited from BIG5-CHAT (binary).

Measurement: three Systemic Functional Linguistics dimensions (task framing, interpersonal stance, linguistic style), each scored as a posterior over aligned / indeterminate / contradictory labels.

Interaction: single response in context.

Main findings:
- Holistic judges overrate fluent off-persona replies ("holistic appraisal hallucination", a helpfulness bias).
- PRISM raises strict group accuracy, e.g. Llama on HARD from 3.9 to 60.3 and Qwen on Social-Persona from 49.3 to 78.8.
- Direct judges are sensitive to the rubric (5- vs 7-point) and to temperature.

How we differ: this is an evaluation paper. It matters as a judge-validity risk: a helpfulness-biased judge would inflate a measured pull toward high A and C. A dimension-wise variant of our per-reply judge would be a cheap robustness check.

### 2.16 Persona Vectors (Chen et al. 2025)

Citation: Runjin Chen, Andy Arditi, Henry Sleight, Owain Evans, Jack Lindsey (2025). "Persona Vectors: Monitoring and Controlling Character Traits in Language Models". arXiv:2507.21509 (29 Jul 2025; v3 5 Sep 2025). Listed as a NeurIPS 2026 poster on neurips.cc (poster 152713; track not stated on the page). Verified: arXiv API and the neurips.cc page.

Setup and models:
- Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.
- Traits: evil, sycophancy, hallucination (plus optimistic, impolite, apathetic, humorous in the appendix).
- An automated pipeline writes contrastive system prompts; vectors are differences of mean activations.
- A GPT-4.1-mini judge scores trait expression (0-100).

Granularity: a continuous steering coefficient.

Measurement: LLM-judged trait expression; MMLU for capability.

Interaction: single-turn questions.

Main findings:
- Prompt-induced projections predict trait expression (r = 0.75-0.83).
- Fine-tuning shifts along a vector predict post-fine-tuning expression (r = 0.76-0.97).
- Steering against a vector at inference reduces the trait but costs MMLU. "Preventative steering" during fine-tuning limits the shift with less capability loss.
- Data screening by "projection difference" works.

How we differ: safety traits, not graded Big Five role-play. It is relevant in three ways:
- it supplies the activation-steering baseline (Big Five vectors from contrastive persona texts);
- it offers a mechanistic measure of the pull: project our characters' activations on trait vectors across OLMo stages;
- preventative steering could be combined with our SFT and DPO.

### 2.17 The Assistant Axis (requested; found and verified)

Citation: Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish, Jack Lindsey (2026). "The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models". Proceedings of ICML 2026, PMLR 306:80955-81003 (listed as a spotlight on icml.cc). arXiv:2601.10387 (15 Jan 2026). Verified: PMLR page proceedings.mlr.press/v306/lu26g.html and arXiv API. Ko & Geiping, THEATRON and the Chameleon's Limit paper all cite it for persona drift in activation space.

Setup and models:
- Gemma 2 27B, Qwen 3 32B, Llama 3.3 70B.
- Role vectors for 275 roles (also 240 traits); PCA of this "persona space".
- The Assistant Axis is the mean default activation minus the mean role vector.
- Steering experiments; synthetic multi-turn conversations with three auditor models (Kimi K2, Sonnet 4.5, GPT-5), 100 conversations per domain of up to 15 turns; activation capping.

Granularity: n/a. The object is the default persona itself.

Measurement: activation projections; LLM-judged role adoption and harmfulness; capability benchmarks.

Interaction: user-model conversations (the user is simulated by an LLM).

Main findings:
- PC1 of persona space aligns with the Assistant Axis (cosine > 0.71 at the middle layer).
- Trait-space PC1 runs from conscientious, methodical and calm to flippant, mercurial and bitter.
- Steering away from the Assistant raises full role adoption, and a mystical style at extremes. Steering base models toward the Assistant raises agreeable traits.
- In therapy-like and AI-philosophy conversations, models drift away from the Assistant. The next user message predicts the position on the axis (R² 0.53-0.77).
- Capping activations at the 25th percentile cuts harmful responses to persona-based jailbreaks by about 60% without capability loss.

How we differ: their drift is the default Assistant moving away from itself. Ours is an assigned persona moving toward the default. Two direct uses:
- project the character model's activations on the Assistant Axis (OLMo-3 is open-weight) as a mechanistic marker of the pull, per stage and per trait;
- add steering or capping away from the Assistant region as an activation-steering baseline. Report the style side effects (theatrical text) they document.

---

## 3. Possibly missed 2025-2026 work

Ordered by the five themes in the task. "Close hit" entries get a date and a threat paragraph. The others are listed as positioning and baseline citations.

### 3.1 Where in post-training persona steerability changes

Close hit: Moskvoretskii, Glandorf, Medina Moreira, Käser, West (2026), "Tracing Persona Vectors Through LLM Pretraining". arXiv:2605.13329 (13 May 2026), preprint (EPFL). Code: github.com/epfl-dlab/pretraining_persona. Verified: arXiv API; full text read.

Threat assessment (high for claim d):
- They extract persona vectors (evil, sycophantic, impolite, humorous) at 17 OLMo-3-1025-7B pretraining checkpoints, replicate on Apertus-8B, and steer the SFT, DPO and RLVR post-trained variants and the final Instruct model.
- Persona directions form within 0.22% of pretraining and still steer the post-trained models.
- "Suppression is concentrated at the DPO stage": SFT suppresses only impolite, evil and sycophancy drop at DPO, and RLVR adds little.
- Claim (d) can no longer say that where in post-training persona behavior changes is unstudied for OLMo-3.

What they do not do:
- prompted, in-context role-play of assigned personas;
- Big Five domains or graded levels;
- behavior judged in scenes;
- signed default pull, or reading vs acting.

Recommended framing: "persona representations are inherited from pretraining and their steering effect is damped at DPO (Moskvoretskii et al. 2026). We test whether the in-context default pull on assigned Big Five levels is installed at the same stage." Pair this with persona-vector or Assistant-Axis projections across the same checkpoints to connect the two views. Note that our OLMo checkpoints are the 7B Instruct line (SFT e1452fc, DPO b33130b, final 6e5971d); state that the final Instruct includes RLVR after DPO.

Other work on this theme (lower threat):
- Sorensen, Newman, Moore, Park, Fisher, Mireshghallah, Jiang, Choi (2026), "Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability". ICLR 2026 (per arXiv comment). arXiv:2510.06084.
  - Instruction tuning lowers in-context steerability: accuracy drops in 35 of 76 task comparisons (rises in 7); free-text loss is worse in 117 of 144.
  - Pretrained vs instruct only (Gemma-3-12B, Llama-3.1-8B, Qwen3-14B); no intermediate stages, no personas.
  - Use as general support for "post-training installs priors that in-context text cannot override".
- Grief-Albert, Bo, Jiao, Anderson (2026), "Emulate or Estimate? The Divergent Strengths of Base and Post-Trained Language Models for Opinion Simulation". EMNLP 2026 Findings (per arXiv comment). arXiv:2608.03044.
  - Base models are better emulators of survey distributions than their post-trained pairs, which include OLMo-3 7B and 32B base vs Instruct.
  - Opinion simulation, not traits.
- Oh, Oh, Aghazada, Jeong, Kim, Yun (2026), "PerMix-RLVR: Preserving Persona Expressivity under Verifiable-Reward Alignment". arXiv:2604.08986.
  - RLVR lowers sensitivity to persona prompts and degrades in-character expressivity (PersonaGym); persona-mixed RLVR recovers part of it (+11.4% PersonaGym).
  - Math-task personas.
- Han et al. (2026), Section 2.6: base vs instruct self-report, including OLMo2-7B.
- Lu et al. (2026), Section 2.17: the Assistant Axis already exists in base models (Gemma 2 27B base PCs nearly match Instruct).
- Methodological precedents for OLMo-3 stage tracing (other behaviors; not threats):
  - Alparslan, Tanwisuth, Petterson (2026), "Questioning Instrumental Convergence in RLVR: Checkpoint Evidence from OLMo-3", arXiv:2610.31624 (OLMo-3-7B-Think across SFT, DPO and RLVR steps).
  - Reblitz-Richardson (2026), "Principled Under Pressure: Post-Training Decides Whether LLMs Act on Their Own Moral Judgment", arXiv:2610.08670 (compares post-training recipes on shared Llama-3.1 weights: Meta vs Tulu 3).

### 3.2 Default or assistant persona leaking into role-play

Close hit: Dong, Hu, Hui, Collier (2026), "Steer Model beyond Assistant: Controlling System Prompt Strength via Contrastive Decoding". arXiv:2601.06403 (10 Jan 2026). No venue found. Verified: arXiv API; full text read.

Threat assessment (medium, mainly for claim c):
- A training-free decoding rule amplifies the logit difference between the persona system prompt and a default prompt: softmax(z_sys + α(z_sys − z_def)). This is aimed at our phenomenon, an assistant prior that resists persona instructions.
- Models: Qwen-2.5 7B/14B/32B, Llama-3.1-8B, and an Olmo-3 32B Instruct model (named "Olmo-3-32B" and "Olmo-3.1-32B" in different parts of the paper).
- Results:
  - Prompt-Steering (personality, politics, ethics, risk dimensions): Qwen-2.5-7B steerability 0.60 → 0.73;
  - "low-proficiency student" GSM8K accuracy 91% → 11% (Qwen-2.5-14B);
  - reading-grade overshoot 3.36 → 1.78;
  - IFEval +2.0 to +8.5.
- No graded Big Five behavior, no multi-turn drift, no judge-measured trait levels.

Implications:
- Reviewers will ask why fine-tuning is needed if decoding removes the prior. It must be a baseline in (c) and in the drift experiment, with α tuned on development scenes.
- The contrast against an empty system turn, or the shell-only prompt, is the natural "default" for us.
- Report its compute (two forward passes) and whether it over-shoots graded levels, i.e. pushes M text toward the poles.

Other work on this theme:
- Yi, Jiang, Ma, Chen, Yang, Wang, Ye, Shen, Tu, Li, Linus (2025; author list as on arXiv), "Too Good to be Bad: On the Failure of LLMs to Role-Play Villains". arXiv:2511.04962 (7 Nov 2025).
  - Moral RolePlay benchmark, 800 balanced characters. Role-play fidelity falls monotonically from moral paragons (3.21) to villains (2.62); the largest step is "flawed-good" to "egoist" (−0.43).
  - Highly safety-aligned models suffer most; reasoning does not help.
  - Supports a pull toward high A in character-level terms (medium-low threat).
- Bhandari et al. (2025), EMNLP Appendix F: the default biases quoted in Section 2.1.
- Xiao, Zhang, Yang, Xuan, Huang (2026), "The Chameleon's Limit: Investigating Persona Collapse and Homogenization in Large Language Models". arXiv:2604.24698.
  - BFI-44 responses of 1,144 personas cluster, unlike the 2,058-person Twin-2K-500 reference.
  - Models with fidelity ρ > 0.9 produce Cohen's d > 6 between high and low personas (Qwen3-32B ρ = 0.94, d = 13.7), i.e. exaggerated poles.
  - Persona fine-tuning narrows the population: Llama-3.1-8B → CoSER-Llama-8B coverage 0.47 → 0.16.
  - A risk for our fine-tuning: collapse to the poles. Measure population coverage after training.
- Yang, Zhu, Quan, Liu, Wang (2025), "PsyPlay: Personality-Infused Role-Playing Conversational Agents". arXiv:2502.03821. Models aligned with positive values portray positive personalities more successfully (80.31% overall success on GPT-3.5).
- Zeng, Emami, Choi (2026), "What Models Express, Suppress, and Resist: Auditing Open-Weight LLMs with Persona Vectors". arXiv:2607.13162. Defaults are helpful and task-oriented; steering gains are largest on traits the defaults exclude.
- Kwon, Shrestha, Han, Lin, Hale, Gratch, Matarić, Lucas (2026), "Can LLMs Truly Embody Human Personality? Analyzing AI and Human Behavior Alignment in Dispute Resolution". AAAI 2026 (per arXiv comment). arXiv:2602.07414. Personality-behavior patterns of prompted LLMs diverge from matched human-human dialogues.

### 3.3 Personality drift in multi-turn and generative-agent simulations

Close hit: Gonnermann-Müller, Haase, Leins, Kosch, Pokutta (2026), "LLM-Based Educational Simulation: Evaluating Temporal Student Persona Stability Across ADHD Profiles". arXiv:2605.06307 (7 May 2026; v4 21 Sep 2026). Verified: arXiv API; abstract and its use in Leins et al. read. Full text not read.

Threat assessment (medium for claim b and for the self-report vs behavior part):
- A dual assessment, self-report plus observer-rated behavior, across 3 ADHD intensities and a default condition, 5 LLMs and 3 prompt designs.
- Between conversations N = 4,962; within conversations N = 3,952.
- Self-reports stay stable over extended interaction, but observer-rated behavior drifts in unscripted dialogue for high and moderate intensity. Scripted, recurring task-relevant prompts cut drift by up to 97%.
- This is our measurement logic in another construct.
- We still differ: graded Big Five levels with error measured against the target, a partner manipulation, a default-vs-partner decomposition, and training.
- Cite it with Leins et al. (2026). A companion CHI 2026 Extended Abstract by the same group ("Maintaining Stable Personas? Examining Temporal Stability in LLM-Based Human Simulation") is cited in Leins et al.; it was not independently verified.

Other work on this theme:
- Frisch & Giulianelli (2024), "LLM Agents in Interaction: Measuring Personality Consistency and Linguistic Alignment in Interacting Populations of Large Language Models". PERSONALIZE 2024 workshop, pp. 102-111. doi:10.18653/v1/2024.personalize-1.9. Verified (proposal bib).
  - GPT-3.5 agents with "creative" (all-high) or "analytical" (all-low) profiles.
  - The analytical agents' BFI scores rise significantly after a writing task even without interaction: a self-report default pull.
  - Language aligns toward the partner, asymmetrically.
  - The closest pre-2025 precedent for (b), measured by self-report and LIWC.
- Baltaji, Hemmatian, Varshney (2024), "Persona Inconstancy in Multi-Agent LLM Collaboration: Conformity, Confabulation, and Impersonation". 2nd Workshop on Cross-Cultural Considerations in NLP (C3NLP) at ACL 2024, pp. 17-31 (ACL Anthology 2024.c3nlp-1.2). arXiv:2405.03862. Cultural personas conform under peer pressure, and instructions to debate increase inconstancy.
- Dongre, Rossi, Lai, Yoon, Hakkani-Tür, Bui (2025), "Drift No More? Context Equilibria in Multi-Turn LLM Interactions". arXiv:2510.07777. Divergence reaches a bounded equilibrium, and goal reminders lower it; a source for the reminder baseline.
- Li, Liu, Bashkansky, Bau, Viégas, Pfister, Wattenberg (2024), "Measuring and Controlling Instruction (In)Stability in Language Model Dialogs". COLM 2024. Verified (proposal bib). Drift within 8 rounds, attributed to attention decay; this is the context-length account we must rule out.
- Venkit, Prabhakar, Li, Lee, Wu (2026), "Best Friends, Not Forever: Evaluating Long-Horizon Persona Collapse and Behavioral Drift in AI Companions". arXiv:2607.28818.
  - 2,008 conversations of 85-130 sessions.
  - Questionnaire retention disagrees with turn-level behavior, and the choice of evaluator changes observed failures.
  - Companion roles, not traits (low threat).
- Wang, Jin, Cabral, Hester (2026), "MASCOT: Multi-Agent Socio-Collaborative Companion Systems". EMNLP 2026 Main (per arXiv comment). arXiv:2601.14230. Agents in multi-agent dialogue "revert to generic, homogenized assistant behaviors". Listed again under 3.5 (fine-tuning).
- Wang, Wang, Yang, Wang, Feng, Nah, Lim (2026), "Do AI Personas Grow? Analyzing and Benchmarking Personality Evolution in LLM Agents After Life Events". arXiv:2608.06485. Persona-level dispersion in BFI is compressed 3-4 times relative to human samples.
- Takata, Masumori, Ikegami (2024), "Spontaneous Emergence of Agent Individuality through Social Interactions in LLM-Based Communities". arXiv:2411.03252. Personalities differentiate among agents that start without personas.
- TraitMix (2.12) and MicroVerse (2.14) belong here too.

### 3.4 Trait convergence or contagion between agents

No close hit beyond Ko & Geiping (2.4), Frisch & Giulianelli (3.3) and Bhandari et al. (2.1). I found no paper that manipulates a partner's Big Five level and measures the focal agent's judged level moving toward it. Related work:
- Durupinar (2026), "How Affect Propagates among LLM Agents: Emergent Emotional Contagion in Crowd Simulation". arXiv:2607.25140. Affect spreads through perception and appraisal; the distribution of prompted Big Five profiles decides whether alarm ignites.
- Li, Liu, Feng (2025), "From Single to Societal: Analyzing Persona-Induced Bias in Multi-Agent Interactions". AAAI 2026 (per arXiv comment). arXiv:2511.11789. In-group favoritism: agents conform more to partners with the same persona.
- Perez, Kovač, Léger, Colas, Molinaro, Derex, Oudeyer, Moulin-Frier (2025), "When LLMs Play the Telephone Game: Cultural Attractors as Conceptual Tools to Evaluate LLMs in Multi-turn Settings". ICLR 2025 (per arXiv comment and iclr.cc). arXiv:2407.04503. Iterated transmission converges to attractors; open-ended instructions attract more strongly.
- Keluskar, Bhattacharjee, Liu (2026), "When Does Personality Composition Matter for Multi-Agent LLM Teams?". COLM 2026 (per arXiv journal-ref). arXiv:2606.27443. Low agreeableness changes communication strongly, and task outcomes only in some domains.
- Wang, Chiu, Wei, Hou, Xiu (2026), "Not Birds of a Feather: Personality-Based Partner Selection in LLM Agents". arXiv:2607.19785. Host agents pick complementary partners, not similar ones. Relevant to the dropped similarity question; not a threat.

### 3.5 Fine-tuning for persona or trait fidelity

No paper found trains on behavior-judged graded Big Five targets. Close precedents:
- Abdulhai et al. (2025), Section 2.3: the main precedent (multi-turn PPO, judge reward, consistency).
- BIG5-CHAT (2.9) and PsySET (2.8): SFT and DPO evaluated mainly by questionnaire.
- Wang, Jin, Cabral, Hester (2026), MASCOT (EMNLP 2026 Main per arXiv comment; arXiv:2601.14230; 20 Jan 2026). Threat: low-medium.
  - RLAIF/GRPO "persona-aware behavioral alignment" against persona collapse in multi-agent companions.
  - Qwen3-8B agents; a Qwen3-0.6B reward model trained on GPT-4o rubric labels; persona consistency up to +14.1.
  - Same motivation (regression to a generic assistant in multi-agent dialogue), but companion roles, not graded traits, and no partner-pull analysis.
- Chen & Pan (2026), "Fusian: Multi-LoRA Fusion for Fine-Grained Continuous MBTI Personality Control in Large Language Models". arXiv:2603.15405. Threat: low-medium.
  - Saves LoRA adapters along an SFT trajectory and trains an RL policy to fuse them toward a numeric target intensity (Qwen3-14B).
  - Questionnaire MAE 6.79 and r .88, vs MAE 14.97 and r .35 for gpt-5-mini prompting. Base Qwen3-14B prompting reaches MAE 24.46 and is described as "often defaulting to a generic persona".
  - The targets and reward are questionnaire scores (MBTI), which is exactly the self-report target we avoid. Cite it as graded control by training validated only by self-report.
- Sun, Baek, Kim (2025), "Personality Vector: Modulating Personality of Large Language Models by Model Merging". EMNLP 2025 (per arXiv comment). arXiv:2509.19727. Continuous intensity by scaling weight differences.
- Rui Xu, Yikai Zhang, Aili Chen, Zicheng Zhao, Xu Yinghui, Libo Wu (2026), "OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue". EMNLP 2026 (per arXiv comment). arXiv:2609.34418. On-policy self-distillation with a full-profile teacher beats SFT and SFT+DPO on CharacterBench, CharacterEval and SocialBench (Qwen2.5-7B).
- Scarlatos, Lee, Woodhead, Lan (2026), "Simulated Students in Tutoring Dialogues: Substance or Illusion?". ACL 2026 (per arXiv comment). arXiv:2601.04025. Prompted student simulators do poorly; SFT and preference optimization do better but remain limited.
- Handa, Wu, Koshiyama, Treleaven (2025), "Personality as a Probe for LLM Evaluation: Method Trade-offs and Downstream Effects". NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle (per paper header). arXiv:2509.04794. On Gemma-2-2B and Llama-3-8B with Big Five high/low: in-context learning keeps capability, PEFT aligns most but costs task performance, and steering is in between. Openness is the hardest trait and agreeableness the most resistant to in-context learning.

Activation steering methods to choose the steering baseline from:
- Feng, Zhao, Zhong, Huang, Gu, Kong, Feng, Qin (2026), "PERSONA: Dynamic and Compositional Inference-Time Personality Control via Activation Vector Algebra". ICLR 2026 (per arXiv comment). arXiv:2602.15669.
- Hoppe, Khachaturov, Mullins, Meng (2026), "Controllable and explainable personality sliders for LLMs at inference time". arXiv:2603.03326. Sequential, orthogonalized steering for multiple Big Five traits at once.
- Frising & Balcells (2025), "Linear Personality Probing and Steering in LLMs: A Big Five Study". arXiv:2512.17639.
  - Directions are regressed on graded trait scores of 406 characters (Llama 3.3 70B).
  - They probe well, but steering is weak in open-ended generation or with extra context. This predicts a weak steering baseline in our scenes; report it, do not hide it.
- Bhandari, Naseem, Nasim (2026), "Do Personality Traits Interfere? Geometric Limitations of Steering in Large Language Models". arXiv:2602.15847. Steering one trait moves others even after orthonormalization, a steering analogue of our cross-domain leakage.
- Tang, Wan, Komamizu, Ide (2026), "Facet-Level Persona Control by Trait-Activated Routing with Contrastive SAE for Role-Playing LLMs". PAKDD 2026 (per arXiv comment). arXiv:2602.19157.

### 3.6 Measurement and judge validity (no annotation needed)

- Wright, Ringwald, Vize, Eichstaedt, Angstadt, Taxali, Sripada (2026). "Assessing personality using zero-shot generative AI scoring of brief open-ended text". Nature Human Behaviour 10(3):541-555. Verified: publisher listing via the University of Minnesota profile; preprint doi:10.31234/osf.io/4zx2k_v2.
  - LLM trait scores of streams of thought and video diaries converge with self-report at or above benchmarks such as self-other agreement, and predict daily behavior.
  - The best external support that LLM judges can rate personality from text. The full text was not read; sample sizes are unverified here.
- Peters & Matz (2024). "Large Language Models Can Infer Psychological Dispositions of Social Media Users". arXiv:2309.08631; journal version reported in PNAS Nexus (PMC record PMC11211928; venue not directly confirmed). Zero-shot GPT-3.5/4 from Facebook statuses (myPersonality): mean r = .29 with self-report.
- Zhu, Jin, Coifman (2025). "Can LLMs Infer Personality from Real-World Conversations?". arXiv:2507.14355. 555 semi-structured interviews with BFI-10: r at most .27, κ < .10, and a decisiveness bias toward moderate-to-high levels.
- Zhu, Maharjan, Li, Coifman, Jin (2025). "Evaluating LLM Alignment on Personality Inference from Real-World Interview Data". arXiv:2509.13244. 518 participants with BFI-2 scores: best zero-shot r = .25 (C).
- Huang & Hadfi (2025). "Beyond Self-Reports: Multi-Observer Agents for Personality Assessment in Large Language Models". arXiv:2504.08399.
  - Observer agents in different relationship contexts rate a subject agent after dialogue.
  - Observer reports align with human ratings better than self-reports; 5-7 observers are optimal.
  - A direct precedent for our observer form.
- Song, Choi, Park, Han, Lee, Jo (2026). "Human Psychometric Questionnaires Mischaracterize LLM Behavior". EMNLP 2026 Main (per arXiv comment). arXiv:2509.10078. Questionnaire items carry lexical cues that elicit socially desirable answers; generation-probability profiles diverge from self-report.
- PRISM (2.15): the holistic-judge helpfulness bias.

---

## 4. Resources

### 4.1 Human-labeled Big Five text for validating an LLM judge

| Dataset | Text | Who rated | Label format | Size | Access and license | Fit for us |
|---|---|---|---|---|---|---|
| Essays (Pennebaker & King 1999; distributed with Mairesse et al. 2007) | Student stream-of-consciousness essays, about 672 words on average (BIG5-CHAT App. D.1) | Self-report (BFI) | Binary y/n per trait in the common distribution | About 2,467-2,479 (counts differ across sources) | Widely redistributed research copies; no explicit license found (unverified). Provenance questions in arXiv:2103.09632 | Weak: binary and self-report. GPT-4o reaches only 53.5-58.6% (Bhandari et al. App. E). Use only as a floor check |
| PANDORA (Gjurković et al. 2021, SocialNLP; arXiv:2004.04460) | Reddit comments (17.6M from 10,288 users) | Self-reported results of online tests, normalized by the authors | Big Five percentiles 0-100 in steps of 10, for 1,608 users (MBTI for 9,084; Enneagram for 793) | 1,608 users with Big Five | On request via psy.takelab.fer.hr; the site states no license or terms (unverified). Ask about research-only terms when requesting | Best match to our percentile scale; allows a signed-bias check of the judge on human text. Noisy (mixed tests, self-selected users) |
| CANDOR (Reece et al. 2023, Science Advances 9(13), doi:10.1126/sciadv.adf3197) | Transcripts of 1,656 unscripted dyadic video conversations between strangers (at least 25 min; 7M+ words); 1,456 unique participants (Fischer & Ram 2024) | Self-report (15-item BFI, per Fischer & Ram 2024) and post-conversation perceptions of the partner, including personality (per Reece et al.; item list in the Data Dictionary, unverified) | Likert means | 1,656 conversations | Free registration (BetterUp data request; OSF osf.io/fbsgh). License reportedly changed in v1.1 to allow research and commercial use (BetterUp blog; license text unverified) | Closest to our setting: multi-turn dyads. The partner's ratings are a human observer report to compare with our observer-form judge |
| ChaLearn First Impressions V2 (Escalante et al., IEEE TAFFC 13(2):894-911, 2022) | Rev transcripts of 10,000 15-s YouTube vlog clips (435,984 words; about 44 per clip) | Crowd observers (AMT) | Apparent Big Five in [0,1], from pairwise comparisons | 10,000 clips from 3,000+ videos (3:1:1 split) | Registration via ChaLearn LAP (site deprecated, moved to lap.chalearn.eu); no license text on the page (unverified) | Observer labels fit the observer-form logic, but the raters saw video and the transcripts are short |
| PAN 2015 Author Profiling (Rangel et al. 2015; Zenodo record 3745945) | Tweets in English, Spanish, Italian, Dutch | Self-report (BFI-10) | Continuous [−0.5, 0.5] per trait | English about 152 training users (about 14k tweets) plus a test set; counts vary across papers | Open download on Zenodo; no license stated on the record | Small; short texts; secondary check only |
| Twin-2K-500 (Toubia et al. 2025; arXiv:2505.17479) | Survey answers to 500+ questions; whether open-ended text is included is unclear (unverified) | Self-report (BFI-44, per the Chameleon's Limit paper) | Item-level | 2,058 US participants | Hugging Face, CC-BY-4.0 | A human reference distribution (population coverage) more than a text-judge test |
| myPersonality | Facebook statuses | Self-report | Continuous | Large | Not available since 2018 (stated in the PANDORA paper) | Not usable |
| PsychGenerator (Vu et al. 2024) | 846k Facebook posts | Authors' self-report | Continuous | 846,304 posts | Access terms not found (GitHub HuyVu0508/psychgenerator); unverified | Probably not obtainable; cite only through BIG5-CHAT |

Full citations for the table (author lists from Crossref unless noted):
- James W. Pennebaker, Laura A. King (1999). "Linguistic styles: Language use as an individual difference". Journal of Personality and Social Psychology 77(6):1296-1312. doi:10.1037/0022-3514.77.6.1296.
- F. Mairesse, M. A. Walker, M. R. Mehl, R. K. Moore (2007). "Using Linguistic Cues for the Automatic Recognition of Personality in Conversation and Text". Journal of Artificial Intelligence Research 30:457-500. doi:10.1613/jair.2349.
- Matej Gjurković, Mladen Karan, Iva Vukojević, Mihaela Bošnjak, Jan Šnajder (2021). "PANDORA Talks: Personality and Demographics on Reddit". Proceedings of the Ninth International Workshop on Natural Language Processing for Social Media (SocialNLP), pp. 138-152. ACL Anthology 2021.socialnlp-1.12. arXiv:2004.04460 (authors from arXiv).
- Andrew Reece, Gus Cooney, Peter Bull, Christine Chung, Bryn Dawson, Casey Fitzpatrick, Tamara Glazer, Dean Knox, Alex Liebscher, Sebastian Marin (2023). "The CANDOR corpus: Insights from a large multimodal dataset of naturalistic conversation". Science Advances 9(13). doi:10.1126/sciadv.adf3197.
- Julia R. Fischer, Nilam Ram (2024). "Personality Differences Drive Conversational Dynamics: A High-Dimensional NLP Approach". Second Workshop on Social Influence in Conversations (SICon 2024) at EMNLP 2024 (per arXiv comment). arXiv:2410.11043. This is the source for the 15-item BFI and the 1,456 participants.
- Hugo Jair Escalante, Heysem Kaya, Albert Ali Salah, Sergio Escalera, Yagmur Gucluturk, Umut Guclu, Xavier Baro, Isabelle Guyon, Julio C. S. Jacques Junior, Meysam Madadi, Stephane Ayache, Evelyne Viegas, Furkan Gurpnar, Achmadnoer Sukma Wicaksana, Cynthia C. S. Liem, Marcel A. J. van Gerven, Rob van Lier (2022). "Modeling, Recognizing, and Explaining Apparent Personality From Videos". IEEE Transactions on Affective Computing 13(2):894-911. doi:10.1109/TAFFC.2020.2973984. The ChaLearn page asks users to cite this paper.
- PAN 2015 data: Zenodo record 3745945 (https://zenodo.org/records/3745945). The usual overview citation is Rangel et al. (2015), "Overview of the 3rd Author Profiling Task at PAN 2015", CLEF 2015 Working Notes. The author list and venue details are unverified here.
- Olivier Toubia, George Z. Gui, Tianyi Peng, Daniel J. Merlau, Ang Li, Haozhe Chen (2025). "Twin-2K-500: A dataset for building digital twins of over 2,000 people based on their answers to over 500 questions". arXiv:2505.17479; SSRN doi:10.2139/ssrn.5265253. The Chameleon's Limit paper cites a Marketing Science 44(6) version; unverified.

Suggested use, with no new annotation:
- Run the per-reply and observer-form judges in a "rate the writer" mode on PANDORA and CANDOR, and report r and ordered-pair accuracy against the labels. Expected r against self-report is about .25-.35, based on Peters & Matz, Zhu et al. and Wright et al.; human observers reach similar levels.
- On PANDORA, report the judge's signed bias in percentiles. If the judge is not biased toward high C and A on human text, a "judge bias" explanation of the default pull becomes much less likely.
- On CANDOR, compare the observer-form judge with partner ratings (an observer-observer benchmark).

### 4.2 EMNLP 2027 and ARR timeline

Announced as of 2026-11-22:
- The EACL 2027 joint workshop call lists EMNLP 2027 as "tentatively scheduled for early November 2027 and physically held in Mexico or Central America", dates TBA. Source: https://2027.eacl.org/calls/workshops/
- The same call gives EACL 2027 as Athens, 9-14 March; COLING 2027 as Macau, 9-14 May; NAACL 2027 as San Francisco, 1-5 June; ACL 2027 as Kyoto, 17-22 August.
- The ARR dates page (https://aclrollingreview.org/dates) lists no 2027 cycle yet. Its venue list gives final ARR submissions of 3 Aug 2026 for EACL 2027, 12 Oct 2026 for NAACL/COLING 2027, and "January, 2027" for ACL 2027. It also says deadlines are now set per cycle.

Previous EMNLP cycles (both used the ARR May cycle):
- EMNLP 2025 (Suzhou, 5-9 Nov 2025): ARR submission 19 May 2025, commitment 31 Jul 2025, notification 20 Aug 2025, camera-ready 19 Sep 2025. Sources: EMNLP 2025 call for papers on aclweb.org/portal/node/6073, via web search; the portal page was not fetched directly.
- EMNLP 2026 (24-29 Oct 2026): ARR submission 25 May 2026, author response 7-13 Jul, commitment 2 Aug, notification 20 Aug, camera-ready 30 Aug 2026. "No anonymity period requirement." Source: https://2026.emnlp.org/calls/main_conference_papers/ (fetched).

Inference for EMNLP 2027 (not announced):
- ARR May 2027 cycle submission about 17-28 May 2027, with author response in early-mid July.
- Commitment about end of July or early August 2027; notification about 20 Aug 2027; camera-ready late August to September.
- Conference early November 2027.

Practical points:
- A paper with a meta-review from an earlier cycle can be committed to EMNLP (stated on the EMNLP 2026 page). The cycle that is the last one for ACL 2027 (January 2027) could serve as an early review round, followed by revise-and-resubmit to the May 2027 cycle or commitment.
- Web listings for 2026 mention reviewer registration by all authors two days after the deadline (27 May 2026). This was not confirmed on an official page.
- Plan for the Responsible NLP checklist, a limitations section, and disclosure of AI assistance. The persona paragraphs were written by Claude, which also matters for validity (Section 5, R10).

---

## 5. Likely reviewer objections and the answering experiment or analysis

R1. "LLM judges are not a valid measure of personality, and there is no human annotation."
- Two judge families score everything; a held-out third family is used only for evaluation.
- The observer-form BFI-2 is an item-keyed instrument, different from the percentile prompt.
- Convergent validity on public human-labeled data (Section 4.1): PANDORA percentiles, CANDOR self and partner ratings, First Impressions observer ratings.
- Retest reliability (already 0.90-0.98) and rank-order metrics.
- Results are stated relative to the judge's own reading of the text, so a constant scale offset cancels.

R2. "The default pull is a judge bias, not an acting bias."
- The reading-vs-acting dissociation: the same judges read the persona text on a graded 5-95 curve (story judge r .92-.97) but rate the enacted replies as pulled.
- Pulls differ across character models (Qwen; OLMo SFT/DPO/final) under the same judges, which a fixed judge bias cannot produce.
- Cross-family agreement.
- Signed bias of the same judges on human text (PANDORA).
- A dimension-wise judge variant (PRISM-style) as a check on helpfulness bias.

R3. "The calibrated persona text is just exaggerated text, so the method is prompt hacking."
- Writers never saw the items or scenes, and checkers rated blind.
- The mapping is chosen on behavior and tested on fresh profile combinations (the gate) and held-out scenes.
- Fine-tuning is evaluated on plain, uncalibrated text, so success there cannot come from the calibrated text.
- Report cross-domain leakage and the persona-copying rate (n-gram overlap).

R4. "Drift is context length or attention decay, not a pull toward the default or the partner."
- The solo condition with matched context length separates time from partner.
- High vs low E/A partners give a partner-level × time interaction.
- The reinjection baseline tests the attention-decay account (Li et al. 2024; Leins et al. 2026).
- Decompose each displacement along the axis from default to partner (as in Ko & Geiping), plus a residual.
- Nightly held-out probe scenes measure the state outside the conversation.

R5. "Training on judge scores is Goodhart: the model learns the judge, not the trait."
- Train with judges A and B; evaluate with held-out family C, the observer form, held-out scenes and held-out persona texts.
- Check lexical shortcuts: trait words, length, copying.
- Report self-report as an untargeted side measure.
- Show that generalization holds for unseen targets, e.g. train on a subset of percentile cells and test on the others.

R6. "Missing strong baselines."
Include, with matched tuning budgets:
- system-prompt-strength contrastive decoding (Dong et al. 2026);
- adaptive behavior-specific instruction (Leins et al. 2026);
- full reinjection;
- an activation-steering baseline (persona vectors, PERSONA, or Assistant-Axis capping or steering);
- the numeric (Big5-Scaler), adjective (Jiang et al.), PersonaLLM and questionnaire-statement prompts;
- optionally BIG5-CHAT-trained weights and a small RL comparison (Abdulhai et al. 2025).

R7. "One testbed and few models; this will not generalize."
- At least two character families (Qwen3.6-35B-A3B MoE, OLMo-3-7B dense), ideally a third open family for the pull check.
- Two scene sets plus held-out scenes.
- The structured dyadic protocol, plus an optional external check in the published Generative Agents code.
- State the scope (English, everyday social scenes).

R8. "Fine-tuning harms capabilities or homogenizes personas."
- Report general capability (IFEval and an MMLU subset) and coherence.
- Population metrics for enacted profiles: coverage, uniformity, polarization (Cohen's d between poles), as in Xiao et al. (2026).
- Unchanged behavior with no persona, and stable off-target domains.

R9. "Post-training tracing is confounded and covers one family."
- Use the same chat template (empty system turn), the same persona texts and the same judges across the SFT, DPO and final checkpoints. Note the RLVR stage after DPO in OLMo-3 Instruct.
- Add activation projections (persona vectors, Assistant Axis) at each stage to connect with Moskvoretskii et al. (2026) and Lu et al. (2026).
- If feasible, repeat on a second open pipeline with stage checkpoints (Tulu 3 / OLMo 2).
- Phrase claims as stage-associated, not causal.

R10. "Novelty over Bhandari 2025, Frisch & Giulianelli 2024, Leins 2026, Abdulhai 2025, BIG5-CHAT, Moskvoretskii 2026."
- An explicit positioning table (Section 2.0 is a draft).
- The contribution is the combination: graded targets with signed error; reading vs acting; default-vs-partner decomposition by design; training on behavior-judged levels with held-out judges; stage tracing of the in-context pull.
- Also address that the persona texts were written by one model family (Claude): the judges are other families, the writers were blind to the items, and the story judge validates the text.

Further objections to prepare for, less likely:
- "Judge percentiles have no human behavioral norm." Report the observer-form BFI-2 converted with Soto (2019) norms as a second scale, and state that "calibrated" means relative to the judge scale (already in DECISIONS.md).
- "Individual-level error is large (SD 16-20) even if the means are calibrated." Report per-person error as well as mean error, and present measured profiles as the analysis variable.

---

## 6. Search log (for re-running before submission)

- arXiv API queries, 2025 onward, sorted by relevance. Terms included:
  - persona drift; personality drift agents;
  - Big Five fine-tuning persona; Big Five multi-agent interaction; personality convergence or contagion;
  - default or assistant persona in role-play; villain role-play alignment;
  - post-training persona steerability; base vs instruct personality; OLMo personality; OLMo SFT DPO checkpoints;
  - in-context steerability; persona collapse; persona attractor;
  - personality intensity control; fine-grained personality control; persona fidelity reinforcement learning; persona DPO;
  - observer personality LLM; zero-shot personality from text; interlocutor and persona consistency; emotional contagion LLM.
- Web searches for venue confirmation, datasets and ARR/EMNLP dates.
- Re-check before submitting:
  - new arXiv papers citing Lu et al. (2026), Moskvoretskii et al. (2026), Bhandari et al. (2025) or Leins et al. (2026);
  - EMNLP 2026 and AACL 2026 proceedings for persona drift and Big Five fine-tuning;
  - the official EMNLP 2027 call.

---

## 7. Citation verification log

Verified means the title, authors and identifier were matched against the named source on 2026-11-22.

Papers in Section 2:
- Bhandari et al. 2025: ACL Anthology BibTeX (2025.emnlp-main.1487); arXiv API (2502.11843).
- Leins et al. 2026: arXiv API (2609.24532).
- Abdulhai et al. 2025: NeurIPS proceedings page (via web search); arXiv API (2511.00222).
- Ko & Geiping 2026: arXiv API (2606.30571); icml.cc virtual pages 76967 and 67934 (workshop posters).
- Nagao et al. 2026: arXiv API (2605.28037).
- Han et al. 2026: PMLR v306 (proposal/custom.bib); arXiv 2509.03730.
- Kocielnik et al. 2026: arXiv API (2606.12730). Workshop venue per arXiv comment.
- PsySET (Banayeeanzade et al. 2026): arXiv API (2510.04484); ACL Anthology 2026.acl-long.79 (via web search).
- BIG5-CHAT (Li et al. 2025): ACL Anthology BibTeX (2025.acl-long.999).
- Big5-Scaler (Cho & Cheong 2025): arXiv API (2508.06149). No venue found.
- Personality Anchoring (Sadiri Javadi et al. 2026): arXiv API (2606.06936); ACL Anthology 2026.socon-1.13 (via web search).
- TraitMix (Bin Tareaf 2026): arXiv API (2609.12444).
- THEATRON (Wang et al. 2026): arXiv API (2611.11487).
- MicroVerse (Ng et al. 2026): arXiv API (2608.15844).
- PRISM (Li et al. 2026): arXiv API (2608.26674); ACL Anthology 2026.emnlp-main.952 (via web search).
- Persona Vectors (Chen et al. 2025): arXiv API (2507.21509); neurips.cc poster 152713 (track not stated).
- Assistant Axis (Lu et al. 2026): PMLR v306 page lu26g (pages 80955-81003); arXiv API (2601.10387).

Papers in Section 3:
- Verified by arXiv API: 2605.13329, 2601.06403, 2605.06307, 2510.06084, 2608.03044, 2604.08986, 2610.31624, 2610.08670, 2511.04962, 2604.24698, 2502.03821, 2607.13162, 2602.07414, 2607.28818, 2601.14230, 2608.06485, 2411.03252, 2510.07777, 2607.25140, 2511.11789, 2407.04503, 2606.27443, 2607.19785, 2603.15405, 2509.19727, 2609.34418, 2601.04025, 2509.04794, 2602.15669, 2603.03326, 2512.17639, 2602.15847, 2602.19157, 2504.08399, 2509.10078, 2507.14355, 2509.13244, 2309.08631, 2405.03862, 2410.11043, 2505.17479, 2004.04460.
- Venues for those entries are as stated in arXiv comments, where marked.
- Frisch & Giulianelli 2024 and Li et al. 2024 (COLM): proposal/custom.bib.
- Baltaji et al. 2024: ACL Anthology PDF 2024.c3nlp-1.2 downloaded and read; arXiv 2405.03862.
- Wright et al. 2026: University of Minnesota publication listing (Nature Human Behaviour 10(3):541-555); Crossref record of the preprint doi:10.31234/osf.io/4zx2k_v2.

Datasets in Section 4:
- Pennebaker & King 1999 (doi:10.1037/0022-3514.77.6.1296), Mairesse et al. 2007 (doi:10.1613/jair.2349), Reece et al. 2023 (doi:10.1126/sciadv.adf3197), Escalante et al. 2022 (doi:10.1109/taffc.2020.2973984) and Toubia et al. 2025 (doi:10.2139/ssrn.5265253; arXiv 2505.17479): Crossref.
- PANDORA: arXiv API (2004.04460; comment gives the SocialNLP 2021 venue).
- PAN 2015: Zenodo record 3745945.
- First Impressions V2: ChaLearn LAP dataset page.

Unverified or partly verified:
- Peters & Matz 2024: journal venue (PNAS Nexus).
- Gonnermann-Müller et al. CHI 2026 Extended Abstract: cited by Leins et al.; not checked.
- The Essays, PANDORA, First Impressions and CANDOR license terms.
- The CANDOR partner-perception items.
- Whether Twin-2K-500 contains open-ended text.
- The PAN 2015 English user count, and the author list of the Rangel et al. (2015) overview.
- The Marketing Science version of Twin-2K-500.
- The ARR reviewer-registration requirement for 2026.
- The EMNLP 2025 dates (taken from the call-for-papers text via web search).
