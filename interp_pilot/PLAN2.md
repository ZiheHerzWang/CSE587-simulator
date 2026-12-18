# Interpretability pilot, plan 2 (v2): token check, activations, probes, controls, A1-A3

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**
- First, verify that teacher-forcing plan 1's replies from their text reproduces the original token ids and hidden states.
- Then extract OLMo's residual-stream states for every plan-1 prompt, with full provenance.
- Fit probes with controls and baselines, and report decodability for A1, the A2 validation preview and A3.
- No causal claim is made in this plan (amendment 8).

**Architecture:**
- `tokval.py` (GPU, small): regenerates a seeded sample of probe-train replies with ids saved, then compares those ids, and the resulting states, with re-tokenized text.
- `positions.py`: P_end, DP and R indices.
- `provenance.py`: run config, hashes, write-once manifests.
- `acts.py` (GPU): the extraction.
- `audit.py` (CPU): text identity and leakage.
- `labels.py`: label tables.
- `probes.py` (GPU if present): probes, controls and baselines.
- `report_a123.py` (CPU): metrics and verdicts.

**Tech Stack:**
- /work/nvme/bbmr/zwang60/envs/vllm (vLLM 0.32.0, torch 2.13, transformers 5.19, numpy), plus scikit-learn for TF-IDF, which the user installs;
- a tiny random `Olmo3ForCausalLM` for CPU tests of the model path.

**Spec:** interp_pilot/DESIGN.md, including "Amendments 2026-11-27 (user review of plan 2)".

**References:**
- Hewitt & Liang (2019), Designing and Interpreting Probes with Control Tasks: control tasks and selectivity.
- Elazar et al. (2021), Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals. Decodability does not show use, and removal tests belong to plan 3.

## Global Constraints

- The research-integrity rules in ~/.claude/CLAUDE.md apply in full:
  - missing data, an unknown sample identity, an unexpected count or a configuration mismatch stops the step;
  - an unfinished extraction reports INCOMPLETE;
  - a failed computation reports FAILED;
  - manifests are write-once;
  - nothing is silently skipped.
- Plan 1's records are read-only inputs: a0_story_olmo.jsonl (760), scenes_olmo.jsonl (24,672) and reply_qwen.jsonl (24,672). They are never regenerated or overwritten. The tokval replies are new samples, used only to validate the tokenization procedure and never as data.
- No test-split prompt (profiles_gate.json, held-out scenes h01-h05) is tokenized, forwarded or scored in this plan.
- **Probe-val is a preview only.** No standardization statistic, λ, layer, threshold or other choice uses probe-val or test information. Every choice is made inside probe-train.
- **Interpretation**: high probe accuracy shows only that the level is linearly decodable. "OLMo understands", "uses" or "causes" claims are out of scope here (amendment 8).
- **No GPU job is submitted** until the user approves this plan. The user submits every job.

## Amendments: what each user point changes, why, and the cost

| # | Implementation | Why it is needed | Cost (estimates) |
|---|---|---|---|
| 1 | **Token check before extraction (Task 1).**<br>1. A seeded sample of 512 probe-train prompts (seed 0), stratified by aimed domain, is regenerated with vLLM under the same model path, revision, tokenizer files, chat template, `calib.SYSTEM`, `calib.SAMPLING` and 200 tokens. Saved per sample: `prompt_token_ids`, output `token_ids`, `finish_reason`, the raw text and calib's stored form, which is `text.strip()`.<br>2. Checks: (a) our prompt ids (`calib.chats` + `add_special_tokens=False`) equal vLLM's `prompt_token_ids`; (b) the re-tokenized stored text equals the original content ids, i.e. without the stop token; (c) HF forwards of prompt + original ids against prompt + re-tokenized ids: DP states equal, and per-layer cosine and relative L2 of R.<br>3. Also, on all 24,672 plan-1 replies (CPU): `decode(encode(text)) == text`, and the count of replies whose first or last character is whitespace, which `strip()` may have removed. | Plan 1 stored text only, and calib strips leading and trailing whitespace. Re-tokenization can therefore differ at boundaries or at merges. That has to be measured, not assumed. | GPU, one job: vLLM load 3.5 min + 512 replies + HF load and 1,024 forwards ≈ 15 min on 1 A100 (≈ 0.25 GPU-h, billed ×2 on interactive). CPU: seconds. |
| 2 | **Positions defined and tested (Task 2).**<br>- P_end(d) = the last token whose character span overlaps the paragraph's span. A token that also covers separator characters (e.g. ".\n\n") is flagged per row and counted.<br>- DP = `len(prompt_ids) − 1`, the "\n" after `<|im_start|>assistant`.<br>- R = the mean over positions DP+1 … DP+L, the L content tokens of the reply, without the stop token, which the stored text does not contain. R excludes DP.<br>- Off-by-one checks:<br>  · `ids[DP−2..DP]` decode to `<|im_start|>`, `assistant`, `\n`;<br>  · DP's state from a prompt-only forward equals its state from prompt + reply, which proves no reply token reaches DP;<br>  · a batched, right-padded forward equals single-sequence forwards;<br>  · `decode(ids[DP+1 : DP+1+L]) == reply`;<br>  · every sequence is shorter than 4,096 tokens, the sliding window;<br>  · 20 random rows of the index list the token strings around DP and P_end for manual audit. | A wrong index silently shifts every analysis. Causal masking is what guarantees DP has no reply information, and the test checks it numerically. | CPU only. |
| 3 | **Grouped CV inside probe-train (Task 6).**<br>- Group unit = the target domain's paragraph text (its (step, version) cell). Every row with that text, across profiles, scenes and samples, falls in one fold.<br>- The fitting rules:<br>  · standardization statistics come from the training fold only;<br>  · no dimensionality reduction (ridge on all 4,096 dimensions);<br>  · λ is chosen by an inner grouped 4-fold, and the reported CV r comes from an outer grouped 5-fold (nested);<br>  · layers (the best layer for probe-vs-verbal, and the A2 layer band) are chosen from probe-train outer-CV r, not from probe-val.<br>- **Measured caveat**: within probe-train, paragraphs of one version share phrases (nested parts, and 8-gram links across steps). All 11 A-domain training texts form one connected family. Unseen cells in grouped CV are therefore "new step, related wording". Fully independent wording exists only between versions A/C and B/D, which share no 8-gram (Task 4 audit). | Selection on probe-val or test would inflate the reported numbers. Grouping keeps repeated texts out of the scoring fold. The caveat bounds what the CV r can show. | Ridge through one SVD per fold and layer: about 33 layers × 25 folds per probe, on GPU ≈ 5-10 min per probe family; total probes job ≈ 30-45 min on 1 A100. |
| 4 | **Controls and baselines (Task 6).**<br>Every one of them is scored on the same evaluation sets as the probes.<br>- **mean prediction** (probe-train mean; MAE only, since r is undefined);<br>- **TF-IDF + ridge** on the domain's paragraph text (word uni- and bigrams, vocabulary and idf from probe-train);<br>- **length-only** (paragraph token counts);<br>- **input-embedding probe** (the mean of OLMo's layer-0 token embeddings over the paragraph's tokens; context-free lexical semantics);<br>- **group-level shuffled-label control task**, following Hewitt & Liang: each training cell gets another cell's level, consistently across its rows, over 20 permutations (seeds 0-19).<br>Two evaluation populations within probe-train:<br>- **E1, seen text, new profile** (profile-grouped CV). Here the control can memorize text identity. Selectivity = r(real) − mean r(control), as in Hewitt & Liang.<br>- **E2, unseen cell** (cell-grouped CV). The control's distribution is reported; under leave-cell-out folds its chance level is not 0 (corrected 2026-11-28, user decision), so E2 is read against that distribution.<br>Plus **E3, unseen wording**: probe-val version B (preview) and, in plan 3, test B/D. | With about 11-19 training texts per domain, a probe can succeed by recognizing texts. These separate a level representation from text memorization, and from what surface features already give. | CPU for mean, length and TF-IDF (seconds). Embeddings: one 0.8 GB tensor read from safetensors, minutes on CPU. Controls: 20× extra ridge solves reusing the SVDs ≈ +10 min GPU. |
| 5 | **Text identity and leakage audit (Task 4).**<br>Per domain, for every split (probe-train, probe-val A, probe-val B, test, counted without loading test states):<br>- the number of distinct paragraph texts, distinct full trait texts (profiles) and distinct scenes, plus the number of rows and replies;<br>- the max word-8-gram overlap and the 5-gram Jaccard between every B/D cell and every A/C cell, and between the scene files;<br>- identical text across splits is labeled "seen" and never counted as held out.<br>**STOP** if any B/D cell shares an 8-gram with an A/C cell. Measured on 2026-11-27: 0 such cells, max Jaccard 0.02. | Leakage through repeated or near-repeated text would make "unseen wording" results meaningless. Counts of independent texts, not replies, set the real sample size. | CPU, seconds. |
| 6 | **Metrics per domain (Task 7).**<br>- Pearson r, Spearman ρ and MAE per domain, never pooled over domains.<br>- 95% CIs from a cluster bootstrap that resamples cells, then profiles within a cell; 1,000 resamples, seed 0.<br>- Also a cell-level r on cell means, with n_cells printed (probe-val B has 9 cells per domain).<br>- Acting rows are first averaged over samples within a prompt. | Rows that share a text are not independent, so row-level n overstates precision. | CPU, minutes. |
| 7 | **Targets and scales.**<br>- t_d: the story-judge reading of the cell (Qwen + Gemma mean, 0-100 percentile, JUDGE_ASK wording). This is what the reading probes and `acting_dp_read` predict.<br>- a_d: the Qwen reply judge on OLMo's replies, the behavioral level. This is what `acting_dp_act` predicts.<br>- v_d: OLMo's verbal rating of the text (A0). **This is not self-report**: OLMo rates a description; it does not answer about itself.<br>- Comparisons use r against the same t_d on the same cells. Signed biases are compared only for the same rater pair.<br>**Proposed, not yet approved** (both need the user's approval):<br>- (i) Qwen-only story readings of the 760 texts, so that acting bias (Qwen on behavior − Qwen on text) is same-rater. Cost: 1 job, about 15 min, mostly Qwen load.<br>- (ii) In-character IPIP-50 self-report (public domain, on disk) as true self-reported personality. Cost: 1 job, about 15 min. | Without one target per measure and one rater per bias, "probe vs verbal vs behavior" mixes scales and raters. | As stated in (i) and (ii); 0 if neither is approved. |
| 8 | **Decodability only.** Every report section is headed "decodability, not use or causation". Causal tests are in plan 3: steering (A4), plus amnesic removal of the probed direction (Elazar et al.) **if the user approves adding it**. | A decodable level can be unused, as in amnesic probing. | none |
| 9 | **Freeze before test (plan 3).**<br>- `frozen_protocol.json` holds the probe weight hashes, layers, λ, metrics, bootstrap spec and decision rules.<br>- It is written and hashed before any test-split extraction.<br>- Test scripts verify the hash and refuse to run on a mismatch.<br>- Test results go to new files. | It prevents tuning on test. | none |
| 10 | **Provenance (Task 3).**<br>- A run directory `results/acts/run_<config hash>/`.<br>- `config.json` holds the model path, revision, sha256 of the 3 shards and the tokenizer files, the chat-template hash, torch/transformers versions, GPU name, code hashes, input record hashes, the row-order hash, position definitions, layers, dtype and batch/padding.<br>- Per-row token ids (npz) and positions (index jsonl).<br>- Resume recomputes the config and **stops on any difference**. A finished run's `manifest.json` is write-once. Another config means another run directory, never a mix. | Mixed versions of internal states would be undetectable afterwards. | Shard hashing ≈ 1-2 min per job start. Token ids ≈ 80 MB. |

The total GPU estimate for plan 2 is about 1.5-2.5 GPU-hours, billed ×2 on interactive partitions: tokval about 0.25, acts about 0.5-1 (1-2 jobs), probes about 0.75.

## User decisions of 2026-11-28 (binding for this plan)

- **Token check.** The criteria above are approved. On top of them, report the relative L2 error of the hidden states (DP and R, per layer: mean, 95th percentile, max), and check whether the differences change probe predictions. Cosine alone never establishes equivalence.
  - Probe-effect check (Task 6b): apply every reported probe that reads R or DP to both versions of the 512 tokval samples, and report |Δ readout| in percentile points per probe, layer and domain (mean, 95th percentile, max).
  - Its pass rule needs the user's approval before it runs. Proposed: 95th percentile |Δ| ≤ 1 point at every reported layer.
  - A failed check stops the affected analyses and is reported. No threshold is lowered and no workaround is introduced.
- **R probes**: `acting_r_read` (R → t) and `acting_r_act` (R → a) are part of A1, which DESIGN lists with R as a probed position. They are the probes that the reply re-tokenization can affect.
- **Added (approved): Qwen-only story readings.**
  - Qwen reads every trait text with the story-judge prompt: `run.py qstory` → results/a0_story_qwen.jsonl, 760 calls, greedy.
  - The result is a per-profile t^Q_d, so that text and behavior are rated by the same model.
- **Added (approved): OLMo IPIP-50 self-report in character.**
  - `run.py ipip` → results/ipip_olmo.jsonl.
  - One administration per persona profile, as calib does: 600 + 176 + 4 = 780.
  - calib's prompt, item order (seeded by job id `<pid>/ipip50_0`), sampling and parsing.
  - The score is the domain mean converted to a percentile with the IPIP-50 norms in data/ipip50.json (ages 20-30).
  - A record that fails all 3 attempts is reported FAILED.
- **Four constructs, kept apart in every table:**

  | Construct | Symbol | Source | Scale |
  |---|---|---|---|
  | Target personality | t_d | story reading of the cell (Qwen + Gemma, targets.json); t^Q_d is Qwen's own reading of the profile's text | judge percentile |
  | Internal representation | probe readout | ridge from OLMo states, trained on t_d (or a_d for the acting probes) | t_d's scale |
  | Self-reported personality | s_d | OLMo's in-character IPIP-50 | percentile against human norms |
  | Behavioral personality | a_d | Qwen reply judge on OLMo's replies | judge percentile |
  | (Verbal reading, not self-report) | v_d | OLMo's rating of the description (A0) | judge percentile |

  - Correlations compare the constructs on the same cells.
  - Signed biases are compared only between measures from the same rater and instrument, e.g. a_d − t^Q_d (both Qwen with JUDGE_ASK).
  - s_d is on a different instrument, so it enters correlations only, never bias comparisons.
- **Isolation.** Every inferential statistic counts distinct texts, not replies: cluster bootstrap over cells, cell-level r, and n_cells and n_texts printed next to every result. No two replies that share a persona text count as independent persona texts.
- Any other change (method, model, data filtering, parameters, computational shortcut) needs the user's approval first.

## User decisions of 2026-11-28 (2): P_end boundary merge (binding)

- **P_end definition unchanged** (option a): the last token overlapping the paragraph's span. No data is deleted.
- **Analyses:**
  - Primary: P_end analyses use all rows.
  - Sensitivity: the same analyses on non-merged rows only (P_end token does not extend past the paragraph).
- **Saved per paragraph and sequence** in tokens.jsonl:
  - the paragraph's actual order among the written paragraphs (1 to k ≤ 5);
  - the P_end token id, token text, position and boundary-merge flag;
  - the word-end token id, text and position.
- **Position-stratified reporting.**
  - Probe performance for each of the five domains is reported separately by paragraph order (1-5), for the P_end probes and the DP probes.
  - Boundary merging coincides with being the last paragraph, so a merged-vs-non-merged difference is not attributed to tokenization alone.
- **Word-end states (second sensitivity analysis), the same rule for every paragraph:**
  - the word-end token is the token holding the paragraph's last alphanumeric character;
  - its states are stored at the P_end layers, as acting_pend_word / reading_pend_word [760, 5, 17, 4096];
  - extra storage about 1.1 GB, with no extra forward pass;
  - a `reading_pend_word` probe family (17 units) is added, with transfer to acting_pend_word.
  - The extraction position is never changed for merged rows only.
- **Two sensitivity analyses on non-merged tokens, reported separately and never mixed (user, 2026-11-28 (3)):**
  - **S1A**: the primary P_end probe (`reading_pend`, trained on all training rows), with metrics computed on non-merged evaluation rows only.
  - **S1B**: a P_end probe refit on non-merged training rows only (`reading_pend_s1b`, 17 units), with metrics on non-merged evaluation rows only. It is cheap (training rows ≤ 600 per fit), so it is done.
  - The merge flag that defines both is the P_end token's, in each row's own context.
- **Identical protocol for the P_end and word-end probes**: the same splits, cell-grouped and profile-grouped CV folds (seed 0), ridge model, λ grid, nested-CV procedure, layer-selection rule (the best layer by probe-train E2 r over P_end layers 0, 2, ..., 32), metrics and cluster-bootstrap CIs. Every layer and λ choice stays train-only.
- **Subgroup reporting.**
  - Every result split by paragraph order and domain prints its number of rows and of independent persona texts (cells).
  - A subgroup with fewer than 5 cells or fewer than 30 rows is labelled "small: descriptive only" (my default threshold), and no conclusion is drawn from it.
  - Plan 2 never computes or looks at test-split results; test evaluation waits for the plan-3 freeze.
- **Unchanged**: the Qwen story-reading and OLMo IPIP-50 jobs.
- The unit count becomes 33 × 5 + 17 (P_end) + 17 (word-end) + 17 (S1B) + 4 baselines = 220.
- **P_end vs word-end comparison (user, 2026-11-28 (4)).**
  - Primary sensitivity comparison: at one fixed layer, the P_end probe's best layer by probe-train E2 r. Both extraction positions are evaluated at that layer.
  - Secondary, labelled separately: each position at its own probe-train best layer, read from the existing 17-layer results. No new probe training.
  - All layer and λ choices stay train-only.
- **The small-sample threshold is a reporting label only.** Passing it does not mean a subgroup result is statistically reliable.
- **Plan 2's design is frozen as of 2026-11-28 (4).** No further analysis branches are added.
- **No post-hoc swap.** Which analysis is primary is fixed here. A sensitivity result that looks better on probe-val or test never replaces the primary analysis. The plan-3 frozen protocol records primary = all-row P_end.
- Splits and the training scheme are unchanged.
- **Order of work:** the independent review → fixes, together with this section → the full test suite → then the user submits tokval, acts and probes.

## User decisions on the review findings, 2026-11-28 (D1-D7, binding)

- **D1, A3 direction.**
  - d_def is estimated from matched (shell × scene) differences: for each probe-train acting row, the default-split row with the same shell and the same training scene, default minus persona, averaged.
  - Train-only: probe-train rows and default rows on training scenes only. No probe-val or test row, and no label, enters the direction.
  - The report prints the number of matched pairs and of unmatched rows on either side.
  - The projection-pull association is then computed after demeaning the projection, a − t and t within scene, on the same probe-train rows. It is labelled "within-group descriptive (in-sample; uses the analysed rows' own scene means)", never as out-of-sample prediction.
  - This replaces the unmatched d_def.
- **D2, A2 verdict.**
  - (a) Compression: the control band is compressed when its Δ moves more than 5 points toward the middle of the scale. For a high control band, Δ_control < −5; for a low control band, Δ_control > +5.
  - (b) H1: |Δ| ≤ 10, in absolute value (DESIGN's first wording).
  - (c) If |acted bias| < 10 in the pulled band, the outcome is "pull magnitude insufficient (|acted bias| < 10); compression and H1/H2 not applicable". This is not a claim that there is no pull.
  - (d) P_end transfer is judged layer by layer (r ≥ 0.80 and |mean Δ| ≤ 5 at every band layer with a P_end state); signed deltas are never averaged across layers. The primary conclusion keeps the approved train-only layer selection.
  - (e) O: mid cells are reported descriptively, and compression is "undeterminable". E: no pulled band is defined, so "not applicable".
  - H2 stays: the sign-aligned Δ ≥ |acted bias| / 2. When both the H1 and the H2 criteria hold (possible if 10 ≤ |acted| < 20), the outcome is "mixed (both criteria met)".
  - 5 and 10 points are pre-set operational thresholds, not statistical significance criteria.
- **D3, Task 6b rule.**
  - At each reported layer (every train-selected best layer, every A2 band layer and every P_end fixed layer), the maximum absolute readout difference over all 512 tokval samples must be ≤ 1 point.
  - Also reported: the number of token-mismatched samples and their own readout differences, so identical samples cannot hide an outlier.
  - The tokval gate itself is unchanged.
- **D4, small label.**
  - Acting context: fewer than 30 independent profiles, or fewer than 5 cells.
  - Reading context: fewer than 30 rows (one row per profile) or 5 cells, unchanged.
  - The report prints rows, independent profiles and cells.
  - The labels are descriptive only: no rows are removed, and passing does not guarantee reliability.
- **D5, shared E1 decompositions.**
  - Shared only where the feature matrix, rows, preprocessing and CV folds are identical across domains: the E1 (profile-grouped) nested CV, and the final full fit, of reading_dp, acting_dp_read and acting_r_read.
  - Equivalence to the per-domain computation is tested on CV predictions, ridge coefficients, chosen λ, metrics and layer choice.
  - No reduction in CV folds, control tasks, λ grid or units.
- **D6, precision.** Every ridge operation (standardization, Gram or covariance, eigendecomposition, solve, prediction) runs in float64. The model and the stored states stay bf16/fp16.
- **D7, model identity and a top-20 diagnostic.**
  - Tokval records and compares, for vLLM and transformers: checkpoint path, revision, weight hashes, tokenizer, chat template, model config, inference dtype and quantization. A mismatch fails the gate, under the integrity rules.
  - It also reports, as a diagnostic with no threshold, the share of vLLM-sampled reply tokens that are in the transformers model's top 20 at that position.
- **Other decisions.**
  - E2 control: the report gives the control distribution. Under leave-cell-out folds its chance level is not 0, so the earlier wording "about 0, checked" is withdrawn.
  - Word-end transfer, reading to acting, is reported as the approved sensitivity counterpart of the P_end transfer: r and mean Δ per band layer, with no verdict.
  - Batched-vs-single self-check (acts start). Per layer, it records cosine, relative L2 and maximum absolute error for DP and R, and keeps those states for a later probe-readout check. The 5e-2 stop threshold is an extra safeguard; it replaces no approved criterion.
  - Every limitation already disclosed stays in the report:
    - the position-merge confound;
    - few independent cells;
    - E2 measures related wording only;
    - the length baseline cannot predict direction, and the acting probes have no text baseline;
    - E2's non-zero chance level.
- **Jobs**: tokval, acts and probes wait for the independent read-only audit, then for stage-by-stage approval (tokval → acts → probes), each gated on a full integrity check of its real outputs. No test-split result is computed or viewed.

## User decision 2026-11-28 (3): IPIP-50 retries (A, then B; binding)

- Why: the first IPIP run (job 24731188) gave a complete answer for 709/780 profiles within the 3 attempts; 71 had none. Failed answers mostly skipped one or two of the 50 items (136 of 213 failed attempts missed one item); they were rarely cut off by the token limit. The failure rate was 7-10% in every split and every target band. This decision was made after seeing that completion rate.
- **A.** IPIP only: up to 6 attempts per profile (`config.ATTEMPTS = {"ipip": 6}`); every other phase keeps calib's 3.
  - The 709 valid profiles are skipped; the 71 continue at attempt 4.
  - Each attempt is the full 50 items with the profile's own prompt, item order, sampling and validity rule. The first valid answer is kept, and that profile's retries stop.
  - Attempts are counted from the records on disk, so an interrupted run resumes the count.
  - Code: `run.cap`, `run.attempt_cap` (scopes `calib.MAX_ATTEMPTS` to the phase; bigfive_pilot/calib.py is unchanged), `run.status`, `run.n_pending`.
- **B** (authorized in advance, if any profile has no complete answer after the 6th attempt):
  - Statistics that use IPIP use only the profiles with a complete answer; paired comparisons are aligned by profile ID. Every other analysis keeps the planned sample. 50-item scoring is unchanged.
  - `labels.ipip_summary`, `labels.self_report` (stops while any profile still has an attempt due), and the report's Constructs section give: complete within attempts 1-3, added in attempts 4-6, still missing, the n of each IPIP statistic, and the timing of this decision.
- Relay: the ipip stage is complete only when each of the 780 profiles has a complete answer or has used all 6 attempts (`relay_check.phase_state(..., exhausted_ok=True)`); only then does audit start. The order is unchanged.
- Provenance: results/ipip_decision_2026-11-28.json (written once) holds the state at the decision: sha256 of results/ipip_olmo.jsonl, 985 records, 709 valid, and the 71 profile ids. versions_ipip.json records `max_attempts` for each run. The code change also changes the relay fingerprint, so the relay needs `--refreeze` before it resumes; the old fingerprint file (1375f54d3212c28f) is kept.

## User decision 2026-11-29: tokval, acts and probes move to gpuH200x8-interactive (binding)

- Why: after ipip (725/780 complete; 55 left out of IPIP statistics under B) and audit (pass) finished on 2026-11-28 21:00, tokval waited about 23 h for gpuA100x8-interactive. The user's IST574 jobs kept occupying that partition (one job per user per interactive partition). The user had no job on the H200 partition.
- Change: only the `#SBATCH --partition` line of tokval.slurm, acts.slurm and probes.slurm. GPU count, time, memory, model, precision and batch size are unchanged. qstory and ipip keep gpuA40x4-interactive.
- One GPU type for all three: acts records the GPU name and refuses a resume on another type, and tokval checks the same forward path. So the partition is not mixed or switched again without a new decision. H200 also has much more float64 throughput than A100 for the D6 ridge fits.
- Nothing that was computed is affected: tokval, acts and probes had produced no outputs. The relay was stopped by hand while it waited (logged in relay/events.tsv); it needs `--refreeze`, because the job scripts are part of the fingerprint.
- Unverified until the first job: the H200 nodes' NVIDIA driver must support this environment's CUDA 13.0 build (torch 2.13.0+cu130). If it does not, the first tokval job fails at start-up and the relay stops.
- Cost: H200 GPU-hours are billed at about 2-3 times the A100 rate on this account (job billing units).

### How D1-D7 are implemented (2026-11-28; code locations)

- **D1** `report_a123.matched_pairs`, `matched_direction`, `demean_within`; used in the A3 section of `report_a123.main`.
  - The default split has exactly one acting row per (shell, scene) (664 rows = 4 shells × 166 scenes), so each probe-train row has one partner. Measured on the real plan rows: 4,800 matched pairs, 0 probe-train rows without a partner, 64 default rows unused (scenes outside the shells' training rows).
  - d_def = mean over the 4,800 pairs of (default DP − persona DP), per layer, in float64.
- **D2** `report_a123.a2_verdict`. Order of the rules: transfer, pull magnitude (|acted| < 10), control band present, compression (> 5 toward the middle), then H1 (|Δ| ≤ 10) / H2 (s·Δ ≥ |acted|/2) / both → "mixed (both criteria met)". E: "not applicable"; O: "undeterminable". The report prints the rules with the formulas. The per-cell DP Δ is still the mean over band layers, as DESIGN A2 defines it; only the P_end transfer check is per layer.
- **D3** `report_a123.tokval_effect`; Task 6b section. Reported layers per domain = every probe's best layer ∪ every A2 band layer ∪ the P_end fixed layer, applied to all five DP/R probes. P_end probes are not applied to tokval samples: their states are prompt positions, which the tokval gate requires to be identical. The report stops if tokval/states.npz differs from the file the probes were fitted with, or if metrics.jsonl and states.npz list different samples.
- **D4** `report_a123.small_label(n_rows, n_cells, n_profiles, context)`. Acting context everywhere acting rows are summarized: the by-order acting families, the same-rater bias, and the A2 DP Δ and acted-bias bands.
- **D5** `probes.SHARED`, `probes.run_units_shared`; tests `test_shared_e1_matches_per_domain` (predictions, coefficients, λ, metrics and layer choice).
- **D6** `probes._t` (float64 for every ridge operation); test `test_ridge_is_float64`.
- **D7** `tokval.identity_mismatches` (path, revision, file hashes, tokenizer directory, dtype, quantization; the file hashes cover config.json, tokenizer.json and chat_template.jinja), the gate criterion "model identity", `tokval.top_k_hits` (diagnostic, no threshold). The vLLM side is read from `llm.model_config` into results/tokval/gen_meta.json.
- **Self-check** `acts.self_check(..., out=)` saves per-layer cosine, relative L2 and max |diff| (self_check_<job>.json) and the states (self_check_<job>.npz) for every acts job; the files are in the manifest. The report applies the five DP/R probes to both versions at the reported layers (diagnostic, no threshold). The 5e-2 rationale is in the docstring: bf16 unit roundoff 2^-8 ≈ 3.9e-3; batch-dependent kernels move 32-layer states by about 1e-3 to 1e-2; padding or mask errors by 0.1 to 1. The margin on the real GPU is measured, not assumed.
- **Word-end transfer** and the **Limitations** list are in the A2 section and at the end of the report.

## User decision 2026-12-01: probes go ahead without the GPT/Codex audit (binding)

- The user waived the independent GPT/Codex code audit before probes because the GPT quota is used up ("不用gpt审核了，gpt额度用完了").
- State when decided: qstory, ipip (725/780 complete, 55 under B), audit (pass), tokval (PASS, job 24783014) and acts (142/142, run_2f164ce8b7ad, job 24816422, self-check max_rel 0.017 against the 5e-2 tolerance) were recorded complete under fingerprint 8bc3020b25e13a8b. The relay stopped at the probes gate on 2026-12-01 04:48. A fast check the same day found code and inputs unchanged against that fingerprint.
- Unchanged: probes run only when the user starts the relay with `--resume-probes 8bc3020b25e13a8b`. The relay still checks code, inputs and model files against the frozen fingerprint before every submit, and checks the probes and report outputs. No code, configuration or method change.
- Record: probes.py and report_a123.py had no independent external audit. Their checks are the unit tests and the relay's output checks.

## Fix 2026-12-03: report_a123.py import order (user-approved)

- Probes completed 2026-12-02 10:08 (220/220, run_17adcbc59b40, verified). The relay then ran report_a123.py as its own process. It stopped at line 18: `ModuleNotFoundError: No module named 'prompts'` (relay/logs/report_20261202-100852.log). No report was written.
- Cause: report_a123.py imported `prompts` without first importing `splits`, which puts bigfive_pilot on sys.path. The unit tests passed only because conftest.py adds that path.
- Fix: one line, `import splits` before `import prompts`. No method, number or threshold changed. New test `test_entrypoints.py` imports every script the relay runs in a fresh process: report_a123 failed before the fix and passes after it.
- report_a123.py is part of the frozen fingerprint, so the relay needs `--refreeze` before it resumes. Completed stages, probes included, are re-checked and kept; only the report runs.

## Review Focus

- vLLM prompt ids and our prompt ids differ, for example by a BOS token or a template change. Tokval must stop (Task 1 `test_prompt_ids_must_match`).
- A row whose DP state differs between a batched and a single forward points to a padding bug (Task 2 `test_batched_equals_single`).
- A resumed extraction under a changed tokenizer file, code or input hash must stop (Task 3 `test_resume_refuses_config_change`).
- A B/D cell that shares an 8-gram with an A/C cell must stop the audit (Task 4 `test_overlap_stops`).
- Shell-only rows (16 B_*n* in probe-val, 4 D-*) carry no t_d. They enter only d_def, never a probe fit or score (Task 5 `test_shell_only_rows_have_no_targets`).

---

### Task 1: Token-reconstruction check (GPU, small)

**Files:** Create `interp_pilot/tokval.py`, `interp_pilot/tokval.slurm`; Test `interp_pilot/test_tokval.py`

**Interfaces:**
- Produces:
  - `results/tokval/samples.jsonl`: prompt id, `prompt_token_ids`, `token_ids`, `finish_reason`, `raw_text`, `stored_text`;
  - `results/tokval/report.txt`;
  - `compare_ids(ours, theirs) -> dict`, giving the exact flag, edit distance and the first differing position;
  - `gate(results) -> "PASS" | "FAIL"`.
- Gate (my defaults, which need user approval):
  - prompt ids identical for 512/512, else FAIL;
  - reply content ids identical for at least 99% of the samples;
  - for every sample, R cosine ≥ 0.999 at every layer;
  - DP states identical, max abs difference 0 in bf16 for the same prompt ids.
  - FAIL means STOP: report to the user, with the choices "regenerate all replies with ids saved (new samples)" and "accept, with the measured difference disclosed".
- [ ] Step 1: Write the tests, CPU only:
  - `test_compare_ids` on hand-made id lists;
  - `test_prompt_ids_must_match`: one mismatch makes `gate` FAIL;
  - `test_gate_thresholds`: 98% exact gives FAIL, 99% gives PASS.
- [ ] Step 2: Run them; they fail. Step 3: Implement `tokval.py`:
  - generate phase: vLLM with `calib.load_vllm`'s settings, keeping `RequestOutput` ids;
  - compare phase: HF bf16 forward on GPU;
  - plus the CPU round-trip check on all plan-1 replies.
  Also `tokval.slurm`: gpuA100x8-interactive, 1 GPU, 00:58:00.
- [ ] Step 4: Run the tests; they pass. Run `tokval.py --dry-run`: it prints the 512 chosen prompt ids by aim, and the round-trip result on the 24,672 replies (CPU).

### Task 2: Positions

**Files:** Create `interp_pilot/positions.py`; Test `interp_pilot/test_positions.py`

**Interfaces:**
- Produces:
  - `paragraph_spans(profile, paragraphs, text) -> dict[str, tuple[int, int]]`: exits if a paragraph occurs 0 or ≥ 2 times;
  - `positions(tok, text, spans, reply=None) -> dict`, with keys `ids`, `dp`, `pend` {d: idx}, `pend_merged` {d: bool}, `reply` (start, end) or None.
- [ ] Step 1: Write the tests, using the real OLMo tokenizer on probe-val scene and story prompts:
  - `test_dp_is_last_prompt_token`
  - `test_pend_covers_paragraph_end` (the token at `pend[d]` contains the span's last char; the next token starts at or after the span end)
  - `test_paragraph_found_once`
  - `test_reply_range` (`decode(ids[s:e]) == reply`)
  - `test_length_under_window`, over every plan-1 prompt + reply
  - With the tiny random model: `test_dp_no_reply_leak` (prompt-only DP equals prompt + reply DP) and `test_batched_equals_single`.
- [ ] Step 2: Run them; they fail. Step 3: Implement with `return_offsets_mapping=True, add_special_tokens=False`. Step 4: Run them; they pass.

### Task 3: Provenance and extraction (GPU)

**Files:** Create `interp_pilot/provenance.py`, `interp_pilot/acts.py`, `interp_pilot/acts.slurm`; Test `interp_pilot/test_acts.py`

**Interfaces:**
- `provenance.run_config(**fields) -> dict` and `config_hash(cfg) -> str`;
- `provenance.begin(run_dir, cfg)`: writes `config.json` the first time; exits if it exists and differs;
- `provenance.finish(run_dir, manifest)`: write-once.
- acts.py writes into `results/acts/run_<hash>/`:
  - `acting_dp.npy` [8280, 33, 4096] and `acting_r.npy` [8280, 33, 4096];
  - `acting_pend.npy` [760, 5, 17, 4096];
  - `reading_dp.npy` [760, 33, 4096] and `reading_pend.npy` [760, 5, 17, 4096];
  - `tokens.npz`;
  - `index_acting.jsonl` and `index_profiles.jsonl`;
  - `progress.jsonl`.
  - P_end layers: 0, 2, ..., 32. An omitted domain's slot is all zeros and is marked in the index. The last line is `[status] acts: <done>/<total> chunks COMPLETE|INCOMPLETE`.
- [ ] Step 1: Write the tests, CPU, with the tiny model:
  - `test_dp_matches_direct_forward`
  - `test_r_is_mean_over_samples`
  - `test_resume_redoes_unfinished_chunk`
  - `test_resume_refuses_config_change`: change a tokenizer-file hash or a code hash, and the run exits
  - `test_manifest_write_once`
- [ ] Step 2: Run them; they fail. Step 3: Implement, including acts.slurm (gpuA100x8-interactive, 1 GPU, 96G, 00:58:00). acts.py refuses to start unless results/tokval/report.txt says PASS, or the user has recorded an accept decision in DESIGN.md. Step 4: Run the tests; they pass. `acts.py --dry-run` prints the rows, the sizes (about 5.7 GB plus 80 MB of tokens) and the config hash.

### Task 4: Text identity and leakage audit (CPU)

**Files:** Create `interp_pilot/audit.py`; Test `interp_pilot/test_audit.py`

**Interfaces:** `audit() -> dict` and results/audit.txt (the amendment-5 table). It exits when a B/D cell shares an 8-gram with an A/C cell, or a scene text repeats across scene files.
- [ ] Step 1: Write the tests:
  - `test_overlap_stops`: a synthetic B text that contains an A sentence makes it exit;
  - `test_counts_real`: the per-domain training text counts are O 19, C 15, E 15, A 11, N 15; probe-val B has 9 cells per domain.
- [ ] Step 2: Run them; they fail. Step 3: Implement. Step 4: Run them; they pass.

### Task 5: Label tables

**Files:** Create `interp_pilot/labels.py`; Test `interp_pilot/test_labels.py`

**Interfaces:**
- `acting_table()` returns, in index order: `t`, `a` (prompt mean), `n`, `cell`, `held_out`.
- `reading_table()` returns: `t`, `v` (OLMo verbal), `cell`, `held_out`.
- Both exit on a missing rating or label.
- [ ] Tests:
  - `test_missing_rating_stops`
  - `test_shell_only_rows_have_no_targets`
  - `test_counts` (8,280 / 760; 4 samples per probe-train prompt)
- RED, then implement, then GREEN.

### Task 6: Probes, controls, baselines

**Files:** Create `interp_pilot/probes.py`, `interp_pilot/probes.slurm`; Test `interp_pilot/test_probes.py`

**Interfaces:**
- `ridge_svd(X, y, lams)`;
- `nested_grouped_cv(X, y, groups, lams, outer=5, inner=4, seed=0) -> (best_lam, outer_r, preds)`;
- `control_labels(cells, levels, seed) -> y_control`, the group-level permutation;
- `tfidf_baseline(texts_train, y, texts_eval)` with sklearn;
- `embedding_features(token_ids, spans, embed)`.
- Outputs in results/probes/run_<acts hash>/:
  - readouts for E1, E2 and E3 per probe, layer and domain;
  - `directions_reading_dp.npy` (raw-space unit vectors, for plan 3);
  - `fits.json` (λ, CV r, chosen layers, all chosen inside probe-train);
  - the control null distributions.
- [ ] Tests:
  - `test_ridge_recovers_linear_signal`
  - `test_groups_never_split` (no group id in two folds)
  - `test_standardization_uses_train_fold_only`
  - `test_control_constant_within_cell`
  - `test_layer_choice_ignores_probe_val`: changing probe-val rows does not change the chosen layers
- RED, then implement, then GREEN. probes.slurm: same partition, 1 GPU, 00:58:00.

### Task 7: Report (CPU)

**Files:** Create `interp_pilot/report_a123.py`; Test `interp_pilot/test_report.py`

**Interfaces:** results/report_a123.txt and figures. Every section is headed "decodability only". Contents:
- **A1**: per domain and layer, Pearson, Spearman and MAE with cluster-bootstrap CIs on E1, E2 and E3 (probe-val B), the cell-level r with n_cells, every control and baseline, and selectivity (E1).
- **Probe vs verbal**: at the layer chosen by probe-train outer-CV r, on probe-val B cells, the difference in r with a cluster-bootstrap CI. Verdict: "encodes more than it says" if the difference is ≥ 0.15 and the CI lies above 0. It is labelled a preview, because the test confirmation is in plan 3.
- **A2 validation preview** on probe-val:
  - the transfer at P_end;
  - the layer band chosen from probe-train;
  - Δ against acted bias per band;
  - `a2_verdict`.
- **A3**: the d_def projection against the signed pull, per domain and layer, on probe-train rows; coefficient and partial r with CIs.
- [ ] Tests:
  - `test_a2_verdict_rules`
  - `test_cluster_bootstrap_resamples_cells`
  - `test_report_stops_on_incomplete`
  - `test_no_pooled_domain_metric` (the report holds no cross-domain pooled r)
- RED, then implement, then GREEN.

## Hand-off after approval and implementation

Install first: `uv pip install --python /work/nvme/bbmr/zwang60/envs/vllm/bin/python scikit-learn`. Then the jobs, in order, each resubmitted until it reports COMPLETE or PASS. Since 2026-11-28 each stage also needs the user's approval after the independent audit and a full integrity check of the previous stage's real outputs:
1. `tokval.slurm`. **Stop and decide** if FAIL.
2. `acts.slurm`.
3. `probes.slurm`.
4. `python audit.py`, then `python report_a123.py`, and paste both reports back.

Relay (2026-11-28): `run_plan2_all.sh` runs qstory → ipip → audit → tokval → acts, pauses before probes until `--resume-probes <fingerprint>` is given after the independent audit and the user's approval, then probes → report. Checks: `relay_check.py`; tests: `test_relay.py`, `test_relay_check.py`.
