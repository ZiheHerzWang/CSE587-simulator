# Big Five persona calibration pilot

Team decision, 2026-10-22: the study uses the Big Five (SPEC D7 (a)); the MBTI pilot stays as the methods pilot. This pilot builds the persona text for the five domains and calibrates it so that what a character does and says follows its target percentile on each domain, **without the pull toward the model's own default** (SPEC 16.2). In the MBTI pilot that pull was large: P-written personas were judged 0.25 too far toward J, F-written ones 0.20 toward T, and with no persona the model was judged J 0.70 and T 0.67. In Big Five terms we expect high Agreeableness, high Conscientiousness and low Neuroticism. Extraversion and Openness are measured too, not assumed: with no MBTI text, the scene judge put the model at E 0.37 (more introverted).

Reuses `mbti_pilot/run_pilot.py` for the model loading, the batched run loop, the record format and resuming after a timeout.

## What "calibrated" means

- **Reference: human norms, not the scale midpoint.** People also rate themselves above the midpoint on Agreeableness and Conscientiousness. A persona at the 50th percentile should score at the norm mean, not at 3.0 on a 1-5 scale. Self-report domain means are converted to percentiles with published adult norms (the source is recorded with the item file). The scene judge rates on a percentile scale anchored to "American adults in their twenties".
- **Three properties per domain:**
  1. **Default point.** The middle text (M) lands at about the 50th percentile.
  2. **Symmetry.** The low side moves as far from M as the high side does.
  3. **Calibration curve.** Measured percentile ≈ target percentile across the range, so the mean signed error is near 0 on both sides.
- **Correct the input, not the output.** The fix is in the persona text and the text that every prompt shares. Rescaling measured scores afterwards would hide the bias while the characters in the simulation still act agreeable and tidy.
- **Behavior is primary.** The simulation runs on behavior, and self-reports follow persona prompts more easily than behavior does (Han et al. 2025; Ai et al. 2024). So the mapping is chosen on the scene judge, and self-report is a second check.

## Levers tested

1. **A full text scale per domain, including the middle.** Nine steps: L4 L3 L2 L1 M H1 H2 H3 H4. Each pole is written as four nested parts, so level k = parts 1..k, as in `mbti_pilot/paragraphs.json`: L1 is a one-sentence hint, L4 holds even when the opposite is easier. M is one paragraph of a person who goes either way depending on the situation. Each step comes in two versions (A, B), so the effect of the level can be separated from the wording.
2. **Never leave a domain unwritten in deployment.** An omitted domain shows the model's default, not the human median. The pilot keeps an `omit` cell only to measure that default.
3. **A shared, pole-neutral preamble (pilot factor: on / off).** One short paragraph for every persona: the character is a person, not an assistant, and their own habits show in what they do and say in whichever direction those go. It must name no pole and pass the lint. It is kept only if it moves the default point toward 50 without flattening the curves.
4. **A per-pole mapping from target percentile to text step,** read from the measured curves. The two sides of a domain may need different steps for the same distance from 50.
5. **Stronger text where a pole falls short.** If L4 does not reach the low targets (expected for low A, low C, high N), a new text version for that pole is written and only those cells are measured again. Frozen text is never edited; a change is a new version (SPEC D8).

Not in this pilot:
- Adjective-plus-qualifier text (Serapio-García et al.'s nine-level shaping), a possible comparison arm later.
- Activation steering and fine-tuning, which change the object of study (SPEC 16.3).

## Text rules (SPEC 9.6, D8, D9)

- Shell-neutral: concrete habits, no trait words, no new people, places, clubs or past events.
- Every sentence passes an item-echo lint against the BFI-2 and IPIP items: it fails if it holds every content word of an item, or a distinctive item word (talkative, quiet, worries, forgiving, organized, ...).
- Written by Claude subagents, one writer and one adversarial checker per domain (as for `paragraphs.json`). Record the writer model, date, prompt hash and a hash per paragraph.

## Instruments

- **Self-report, primary: BFI-2** (Soto & John 2017).
  - Format: 60 items, 12 per domain, half reverse-keyed, so agreeing with everything cannot raise a score. Every scale point is labeled (1 disagree strongly ... 5 agree strongly).
  - Administration: order shuffled per administration, two administrations, scored with the official key.
  - Source and licence: items and key from the authors' official source. Free for non-commercial research; check the terms before committing the item text.
- **Self-report, leakage check: IPIP 50-item Big-Five Factor Markers** (Goldberg 1992). Public domain and never shown to the text writers, so r(BFI-2) − r(IPIP) measures how much self-report rides on wording shared with the items (D9). One administration.
- **Scenes: 21 = 16 in `scenes.json` + 5 held-out in `scenes_heldout.json`.**
  - Everyday roommate situations, each aimed at one or two domains and open to both poles. All five SPEC 12 scenes are kept (package, music at 11:40 pm, dinner invitation, utility bill, cancelled plans); eleven more come from the MBTI dose pilot or are new, so that every domain has at least three.
  - The paragraph checkers listed which scenes their text mirrors and replaced six near-restatements in the text. Text and scenes still share kinds of situations.
  - Held-out: one per domain, written by an agent that never saw the paragraphs. They share kinds of situations with the text (a stranger starting a conversation, an unclear message, a deadline), but were not tuned to it.
  - No scene presupposes trait behavior (s10 was reworded for this).
  - The reply is two to four sentences in the first person.
- **Judges:** greedy decoding, no persona, 0-100 percentile per domain.
  - The **scene judge** reads all 21 replies, and separately the 5 held-out replies only.
  - The **story judge** reads the persona text itself; this is the ceiling the scene judge is compared with.
  - Two judge models: Qwen3.6 (same family as the characters) and a different family (SPEC D4: Gemma 4 31B-it). Their difference is reported as a self-preference check.
  - No human coding (team decision, 2026-10-28); a judge-filled observer-report questionnaire is the planned cross-check of the percentile judges.

## Design

- **Cells:** per domain, independently, 10 cells (`omit`, L4..L1, M, H1..H4) × 16 profiles. Pole and mid cells are split 8 / 8 between versions A and B. This gives 160 profiles, with cells shuffled per domain by a seeded generator, as in `mbti_pilot/make_dose_profiles.py`.
- **Order and shells:** domain order is shuffled per profile, and shells are balanced.
- **Preamble factor:** × on / off = 320 profiles, plus 32 shell-only baselines (8 per shell, half with the preamble).
- **Why independent cells:** they also give the cross-domain effects. For example, does low-A text lower judged C or E (a halo effect)? This is discriminant validity, not only convergent validity.
- **Calls, at about 2.5 times the MBTI dose job:**
  - per profile: 2 BFI-2 + 1 IPIP + 21 scenes, giving 8,448 character calls;
  - per judge model: 352 × 2 scene-judge calls + 320 story-judge calls.
- **Run** (`calib.py`, `calib.slurm`):
  - One batch job on 4 × A100 (half the interactive rate): Qwen characters, then the Qwen judge, then the Gemma judge, each in its own process.
  - Finished calls are skipped on resubmission.
  - `profiles.json` comes from `make_profiles.py`; `analyze.py` writes the report; `test_calib.py` runs without a GPU.
- **Sampling:** SPEC D6 (c): temperature 0.7, top_p 0.8, top_k 20, presence_penalty 0. The calibration uses exactly the model, revision, prompt and sampling of deployment (D10 (iii)).

## Analysis

Per domain and measure (BFI-2 percentile, IPIP percentile, scene judge, story judge), for each preamble condition:

- the mean per cell with a 95% CI (the curve), the `omit` and M points, and the asymmetry (M − L4) vs (H4 − M);
- each measured domain regressed on all five domains' cells (cross-domain effects);
- the leakage gap r(BFI-2) − r(IPIP).

The mapping assigns each cell its measured scene-judge percentile; a target percentile then takes the nearest cell on its side. With 9 steps, two people with similar targets get identical text less often than with SPEC 6.3's 3 levels (the 6.1 caveat).

## Gate (validation, after the mapping is frozen)

40 fresh profiles are sampled as in SPEC 6.1 and mapped to text. Per domain:

- D10: r ≥ 0.70 and ≥ 90% ordered comparisons on BFI-2, and scene-judge r ≥ 0.50, reported against the story-judge ceiling;
- **bias: mean signed error (measured − target percentile) within ±10 points (default),** separately for targets below 35 and above 65, on BFI-2 and on the scene judge.

## Stages

0. Instruments: BFI-2 and IPIP items and keys from the official sources, norms, the 16 scenes, the judge prompt.
1. Text: 5 domains × (2 poles × 4 parts + M) × 2 versions, plus the preamble, with the lint.
2. Calibration run (this design), then the curves and the mapping.
3. New text for poles that fall short; those cells only are measured again.
4. Validation gate on 40 fresh profiles.
5. In the simulation: `duo_town` with sampled personas and per-domain behavior markers (time in shared space, talk and texts started, plan kept or changed), compared with the same targets.

## Open decisions

- **Different-family judge:** download Gemma 4 31B-it (about 62 GB in BF16) or another D4 option. Recommended: with a Qwen-only judge, "the character failed to act low-A" cannot be told apart from "the judge shares the model's view of what is normal", and that is the very bias this pilot measures.
- **BFI-2 item text in the repository:** allowed for non-commercial research. Keep it in a gitignored file if the repository may become public.
- **Compute:** account `bbmr-delta-gpu`; env `/scratch/bbmr/kseo1/envs/qwen36` (torch 2.9.0, transformers 5.19.0, as in the pilot); Qwen weights read from `/scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model`.
