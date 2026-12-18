# Interpretability pilot: where the persona level is lost between reading and acting

Status: design, 2026-11-26. Owner: Zihe. It is separate from the teammate's work: bigfive_pilot/ (prompt calibration, A), bigfive_pilot/train/ (fine-tuning, B) and drift_pilot/ (interaction).

## Why

The Big Five pilot (DECISIONS.md, stage 2) found that a judge reading a persona's trait text places it at the intended level (story judge, r 0.92-0.97). The character model acting the same text is pulled toward its own default:
- Qwen3.6 as character, no trait text: C is judged 91 and E is low.
- OLMo 3 7B, single replies: low-C targets are acted +54, low A +50, low O +46, and high N is acted −48 (DECISIONS.md, fine-tuning first run).

So the model reads the level correctly but does not act it. Nobody has explained this at the level of the model's internal states. This pilot asks:
1. When OLMo acts a persona, does its residual stream still carry the level the text reads at?
2. If it does, where is the level lost on the way to the reply?
3. Can an activation intervention at that point move the behavior to the target?

The analogy is truthfulness work: models encode whether an answer is true while saying something false (Orgad et al., ICLR 2025). Inference-time intervention along a probed direction recovers part of it (Li et al., NeurIPS 2023). Both citations are from memory and must be checked before they are cited.

## Hypotheses (stated before any run)

- H1, knows but does not act: at the decision point (the last prompt token before the reply), a probe calibrated in the reading context reads the acting-context state near the read level, while the behavior is pulled.
- H2, lost in the acting context: at the decision point the state is already shifted toward the default, about as far as the behavior is.
- H3, default direction: the signed pull of a reply (acted − read) grows with the projection of its decision-point state on a default direction (no trait text minus trait text, as the Assistant Axis of Lu et al., ICML 2026, is built). H3 can hold together with H1 or H2.
- Prior, my guess: H1 at middle layers, fading toward the last layers, about 60%.

## Goals, non-goals, anti-goals

- Goals:
  - an initial result for the CSE587 final report (due 2026-12-13), with experiments frozen by 2026-12-07;
  - a design that extends to a conference paper: replication on Qwen3.6, OLMo's SFT/DPO/final checkpoints, the drift protocol.
- Non-goals: training weights (B), writing new persona text (A), human coding, the 4-person simulation.
- Anti-goals, results that would mislead even if the code works:
  - a probe that only recognizes which paragraph is present, or how long it is, reported as "the model knows the level";
  - steering judged by the same judge that tuned it;
  - looking at the test split before every choice is frozen.

## Constraints

- **Character model**: OLMo 3 7B Instruct, allenai/Olmo-3-7B-Instruct at revision 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc. The user's own copy is at /work/nvme/bbmr/zwang60/models/olmo3-7b-instruct. It runs with an empty system turn, as calib.SYSTEM sets for OLMo.
- **Prompts and settings match calib.py**, so results compare with A and B:
  - character prompt: prompts.persona + prompts.scene_prompt, rendered by calib.chats;
  - character sampling: calib.SAMPLING (temperature 0.7, top-p 0.8, top-k 20), 200 new tokens;
  - judges: greedy, 40 new tokens, prompts.reply_judge_prompt and prompts.story_judge_prompt, parsed by prompts.parse_judge.
- **Judges**:
  - Qwen3.6-35B-A3B rev 995ad96, the user's verified copy at /scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model. It makes every label and every tuning decision.
    - The copy stays on /scratch. It loaded in 8.5 minutes in the user's IST574 job; DECISIONS.md once saw 1,941 s from the HDD tier.
    - Batch GPU partitions wait days, so judge jobs run on the 1-hour interactive partitions and resume.
    - Copy it to /work/nvme (67 GB of about 284 GB free) only if a load takes more than 15 minutes.
  - Gemma 4 31B-it rev 842da3794eaa0b77d5f08bae87a17459d91ff475 does the final evaluation only. It is downloaded before step 4.
- **Model files**: the OLMo copy needs tokenizer.json, whose download failed on a brotli decoding error. Without it, transformers would rebuild the tokenizer from tokenizer_config.json (GPT2Tokenizer) and could split text differently from A and B. A check that the tokenizer loads from tokenizer.json comes before the first GPU job.
- **Environment**: /work/nvme/bbmr/zwang60/envs/vllm (vLLM 0.32.0, transformers 5.19.0, torch 2.13.0), plus matplotlib and pytest, which the user installs.
- **Code reuse**: import bigfive_pilot/prompts.py and the data files unchanged. No teammate file is edited. Paths live in interp_pilot/config.py.
- **Running**: Claude writes code and runs CPU tests and dry runs on the login node. The user runs every install, download and sbatch job. Interactive GPU partitions allow 1 hour per job, so every GPU step resumes from its output files.
- **Storage**:
  - the shared file system has about 284 GB free;
  - the user's home is at 95% of its quota, so every cache (HF, uv, pip, torch, vLLM) goes to /work/nvme/bbmr/zwang60;
  - activations are capped at about 10 GB.

## Data

| Split | Profiles | Scenes | Samples | Used for |
|---|---|---|---|---|
| probe-train | T0201-T0800 of bigfive_pilot/train/profiles_train.json (600 profiles, text versions A and C only) | 8 per profile from scenes_train.json, balanced over aims | 4 | fitting probes and directions |
| probe-val | bigfive_pilot/profiles_pull.json (176 profiles, v1 versions A and B; B wording is never in probe-train) | the 16 standard scenes (scenes.json) | 1 | choosing the layer band, the ridge penalty and the steering strength |
| test | bigfive_pilot/profiles_gate.json (40 profiles; cells mix versions A-D) | the 5 held-out scenes h01-h05 (scenes_heldout.json) | 3 | final numbers, looked at once |
| default | the 4 shells with no trait text | the scenes of each split | as in the split | the default direction and the baseline pull |

- probe-train starts at T0201, so it avoids B's first best-of-n run (T0001-T0200). B's GRPO trains on all of profiles_train.json, so a later probe of B's checkpoints (the extension) has to count that overlap.
- Four samples per prompt: the DP state is fixed before sampling, so it can only explain variation between prompts. Analyses that tie DP states to behavior use the prompt mean of a_d.
- Test wording: per domain, 13-26 of the 40 gate cells use probe-train wording (A or C). Claims about representations (A1-A3) use held-out wording only, i.e. probe-val version B and test versions B and D. Behavior results (A4) cover all 40 profiles and report seen and held-out wording separately.
- No reply from the teammate's runs is reused. This pilot generates its own, so it stays independent of B.

Labels per (profile, scene, sample):
- read level t_d, for all five domains: the story-judge reading of the profile's cell, from bigfive_pilot/train/targets.json (the mean of Qwen and Gemma over stages 2 and 3);
- acted level a_d: the Qwen reply judge on that reply, for the scene's aimed domains only. Other domains mostly come back as the no-evidence 50.

## Contexts and positions

- Acting context: the chat-rendered scene prompt. It has three positions:
  - P_end(d): the last token of domain d's paragraph, found from the tokenizer's offset mapping;
  - DP: the last prompt token, where generation starts;
  - R: the mean over the reply's tokens, run teacher-forced on the generated reply.
- Reading context: prompts.story_judge_prompt(trait text), rendered the same way, with positions P_end(d) and DP.
- Layers:
  - DP and R: the residual stream after the embeddings and after each of the 32 blocks;
  - P_end: every second layer, to fit the storage cap.

## Analyses

- **A0, does OLMo read?**
  - OLMo plays the story judge on the trait texts of probe-train and probe-val. The test split stays untouched until the end.
  - Omitted domains (probe-val has 160 cells with no text) have no read level and drop out of every per-domain analysis.
  - **Result (2026-11-27, job 24638438): FAIL.**
    - All 760 ratings parsed. Pooled r: O .57, C .73, E .88, A .83, N .61.
    - The misreading leans toward the model's default persona, the same direction as the acting pull: low O +45, low C +40, low A +37, high N −27.
    - E is compressed symmetrically instead (+18 low, −18 high).
    - OLMo does not separate the four low-O steps: L4 to L1 all read about 58.
    - Ratings are coarse: 15 distinct values, mostly multiples of 10.
    - As pre-registered, A1-A3 continue, and the report states that OLMo misreads the levels too. For O, C, N, and A's low end, the verdicts below are read as "the pull starts at reading" unless the probes show the level is encoded internally. E, and A's mid and high bands, are the clean test of "reads but does not act".
  - Gate (my default): r ≥ 0.80 per domain against t_d.
  - If the gate fails, the reading-vs-acting premise does not hold for OLMo. A1-A3 still run, and the report says that OLMo misreads the levels too. There is no Qwen3.6 fallback before 12-07: hooked generation in transformers runs about 20 times slower on its hybrid MoE, and Qwen would also be judging its own replies. Qwen is part of the conference extension.
- **A1, probes.**
  - Ridge regression per layer and domain, from the state to t_d. Fit on probe-train; report r on probe-val's version-B profiles, whose wording the probes never saw.
  - Controls:
    - a length-only baseline: regression on each paragraph's token count, because step Hk text is parts 1..k, so length gives away the step's distance from M;
    - a shuffled-label probe.
  - **Probe vs verbal reading** (added 2026-11-27, user approved, after the A0 result). This asks whether OLMo encodes more than it says.
    - For each domain, take the r of the reading-context probe against t_d and set it beside the r of OLMo's own story-judge rating (A0).
    - Both are computed on the same cells: probe-val profiles with version-B wording, which the probes never saw.
    - Uncertainty: a bootstrap over profiles, 1,000 resamples, seed 0.
    - "Encodes more than it says" (my defaults): probe r − verbal r ≥ 0.15, with the 95% CI of the difference above 0.
    - No GPU cost: it uses the reading-context activations A2 needs anyway.
- **A2, read vs act (the core test).**
  - The probe is fit on reading-context DP states (story-judge prompts, target t_d) and applied frozen to acting-context DP states.
  - **Bias is measured against the same probe, not against t_d.** For a cell, Δ = mean acting-DP readout − mean held-out reading-DP readout. Ridge shrinkage toward the training mean is the same in both terms, so it cancels.
  - **Transfer controls:**
    1. At P_end, where both contexts hold identical paragraph tokens, transfer must hold: r ≥ 0.80 and |mean Δ| ≤ 5 (my defaults). If it fails, A2 is reported as "no valid transfer", and only A1, A3 and A4 carry results.
    2. The band pattern at DP separates the two explanations:
       - **format compression** pulls readouts toward the probe's intercept on both sides: low cells up, high cells down;
       - **a default shift** moves readouts toward the default level: low C up while high C stays put, because the default C is about 91.
       - The unpulled bands are the control: high C, high A, low N, and mid cells.
  - **Layers**: the verdict layer band is fixed on probe-val as the layers whose held-out reading-context r is at least 0.80. The verdict is the pattern over that band, computed on test cells with held-out wording. All layers are shown as curves.
  - **Decision rule** (my defaults), in the pulled bands (low C, A, O; high N):
    - H1: mean Δ ≤ 10 points and at most a third of the acted bias, with no compression in the control bands;
    - H2: mean Δ at least half the acted bias, with no compression in the control bands;
    - otherwise: mixed, or a transfer failure, reported as such.
  - **Second view, inside the acting context**: does the DP projection predict prompt-mean a_d once t_d is held fixed (partial correlation across prompts of one cell)?
- **A3, default direction.**
  - d_def(layer) = mean DP state with no trait text − mean DP state with trait text, in the acting context. Also a per-domain-pole version.
  - Regress the signed pull a_d − t_d on the projection onto d_def, controlling for t_d and the domain. Report per layer.
- **A4, intervention.** At one layer L:
  - Rule: v = α·(t_d − â_d(h_DP))·ŵ_d is computed once, at DP. The same v is then added at layer L at DP and at every generated token, with no recomputation.
    - ŵ_d is the unit direction of the reading-context probe;
    - â_d is an acting probe's readout: ridge from acting-context DP states to prompt-mean a_d, fit on probe-train.
    - Why once: the acting probe is fit on DP states only, so its readout on reply tokens would be off-distribution, and recomputing would feed the reply's own tokens back into the push.
    - The correction is proportional to the predicted gap between the target and what the model is about to act. A prompt predicted to land on target gets no push.
  - The direction stays ŵ_d whatever A2 finds, so A4 is built and run in parallel with A2. Only L and α wait for probe-val.
  - **One domain is steered at a time.** The test runs every steered domain on all 5 held-out scenes:
    - the scene aimed at d gives the effect;
    - the four scenes aimed at other domains e give the side effect, read on e.
    - Probe-val's two-domain scenes report the unsteered aim as a side effect too.
    - Steering all five domains at once is an extension.
  - Baselines:
    - no intervention (B0, plain text);
    - mean-difference steering: mean DP of high-read minus low-read profiles, the persona-vector style, with a constant α per pole;
    - default subtraction: h ← h − β·proj on d_def.
  - Tuning: L, α and β are chosen on probe-val with Qwen, then frozen. Each arm is evaluated once on test, by Gemma first and Qwen second.
  - Side effects:
    - change on the other domains against the unsteered reply;
    - the reply's perplexity under the unsteered model;
    - length;
    - the trait-word rate (bigfive_pilot/lint.py BANNED_RE);
    - the 4-gram copy rate against the persona text.
- **Initial-result bar (my defaults):**
  - A0 passes;
  - A2 gives a clear H1, H2 or mixed verdict;
  - A4 lowers mean |a − t| in the pulled bands on test, judged by Gemma, by at least 10 points against B0, with the off-domain change at most 5 points.

## Approaches considered

- **Probing plus steering** (chosen). It is cheap: forward passes and one hooked generation per arm. It answers the three questions in order, and each answer stands on its own if a later step fails.
- **Activation patching from the reading context into the acting context.** It is the stronger causal test of where the level is lost, but a cell-matched patching grid costs much more. It is left as the conference extension.
- **Sparse-autoencoder features** (Tang et al., PAKDD 2026). There is no known SAE for OLMo 3 7B, and training one is out of scope.

## Outputs

interp_pilot/results/ is gitignored. It holds the generation and judge records (jsonl, calib's record shape, resumable), the activations (one .npy per split, position and layer group, fp16), the probe fits, and report.txt.

Figures:
- layer curves: the transferred readout against read and acted levels;
- the d_def projection against the signed pull;
- the intervention table: arm × domain × band, by Gemma and by Qwen.

## Compute (estimates)

| Step | GPU hours |
|---|---|
| Generation and Qwen labels (about 23,000 replies; probe-train has 4 samples per prompt) | 4-6 |
| Activations | about 2 |
| Steering sweeps on probe-val | 6-10 |
| Test: 4 arms × 5 domains × 40 profiles × 5 scenes × 3 samples, plus Gemma judging | 4-6 |
| Total | 16-24 |

All of it runs on the bbmr-delta-gpu account.

## Left to the builder

- The ridge penalty grid.
- How scenes are balanced over aims in probe-train.
- Batch sizes.
- The P_end layer subset.
- File layout inside results/.
- CPU tests on a tiny random OLMo-3-config model for the hook and the position code.

## Amendments 2026-11-27 (user review of plan 2)

These are user requirements. They override the sections above where they differ. PLAN2.md gives the implementation.

1. **Token check.** Before extraction, a 512-sample check compares vLLM's original token ids and states with the re-tokenized stored text (tokval). Extraction runs only after the check passes, or after the user accepts a measured difference.
2. **Positions.** P_end(d) = the last token that overlaps the paragraph's span. DP = the last prompt token ("\n" after `<|im_start|>assistant`) and holds no reply token. R = the mean over the reply's content tokens DP+1 … DP+L, without the stop token. Each definition has an off-by-one test.
3. **Selection.** Standardization, λ (nested grouped CV, grouped by the target domain's paragraph text) and every layer choice, **including the A2 layer band**, use probe-train only. This replaces "fixed on probe-val" in A2. There is no dimensionality reduction. Probe-val is a preview only.
4. **Controls and baselines.** Mean prediction, TF-IDF + ridge, length, an input-embedding probe, and a group-level shuffled-label control task (Hewitt & Liang 2019), scored on E1 (seen text, new profile; selectivity), E2 (unseen cell) and E3 (unseen wording).
5. **Leakage.** An audit counts distinct texts per split and domain. It stops if a B/D cell shares a word 8-gram with an A/C cell (0 found on 2026-11-27). Within one version, paragraphs share phrases, so grouped CV inside probe-train measures "new step, related wording". Independent wording exists only between A/C and B/D.
6. **Metrics.** Pearson, Spearman and MAE per domain, never pooled; cluster-bootstrap CIs over cells; cell-level r with n_cells.
7. **Targets.**
   - Probes predict t_d (story reading) or a_d (Qwen-judged behavior).
   - v_d is OLMo's verbal reading of the text, not self-report.
   - Proposed and not yet approved: Qwen-only story readings (same-rater bias), and in-character IPIP-50 self-report.
8. **Interpretation.** Plan 2 reports decodability only. Use and causation belong to plan 3: steering, plus amnesic removal (Elazar et al. 2021) if approved.
9. **Freeze.** Before any test-split computation, the probes, layers, metrics, statistical tests and decision rules are frozen in a hashed `frozen_protocol.json`. Nothing changes after test results are seen.
10. **Provenance.** Each run has its own directory, keyed by the hash of the full configuration. Resume stops on any mismatch. Manifests are write-once, and per-row token ids and positions are stored.
