# Steering test: is the persona level still usable when OLMo starts to reply?

Written 2026-12-15, before any run. It replaces A2's question, which plan 2 could not answer: the reading probes did not transfer to the acting prompt. The user asked to try it before the report is due (12-18). It is not the A4 method comparison of DESIGN.md: no probe, no tuning, no test split.

## Question
Behaviour hardly follows the assigned level (gain .05-.21). Is the level gone from the state before the reply, or is it there but too weak?

## Method
- d = state at the last prompt token with trait text, minus the state without trait text (same background and scene; stored by acts.py).
- An arm adds (dose - 1) * d after block L, at the last prompt token and at every generated token.
- Data: probe-val, 160 personas with trait text x 16 scenes, one reply per prompt. Reply judge: Qwen3.6, as in plan 1.

| Arm | Layer | Dose | Role |
|---|---|---|---|
| base | - | 1 | unchanged model, same code path |
| L20_x2 | 20 | 2 | **primary**: doubles the persona's effect on the state |
| L20_x3 | 20 | 3 | dose response |
| L20_x0 | 20 | 0 | removes the persona's effect at this layer |
| L16_x2, L24_x2 | 16, 24 | 2 | other layers |
| L20_swap | 20 | 2 | control: adds the d of a persona with very different targets (same background) |

Layer 20 was chosen from probe-train results only: it is inside layers 18-23, where the default direction went with the pull in all five traits (A3).

## Measure
Gain = slope of the judged level on the target, one value per persona and trait; primary = mean over the five traits. Intervals: paired bootstrap over personas (2,000, seed 0).

## Decision rule (fixed)
1. Text check first. If more than 10 percentage points more replies than in base are broken (under 8 words, over 140 words, or repetitive) in L20_x2 or L20_swap: **not interpretable**.
2. **Follows**: L20_x2 - base and L20_x2 - L20_swap both have intervals above 0. The level is in the state and behaviour follows it; it is too weak.
3. **Does not follow**: the interval of L20_x2 - base ends below +.05.
4. Otherwise **undecided**.

The other arms are descriptive. Whatever the outcome, it is reported with this rule.

## Limits
One model, one judge (the judge that labels plan 1), probe-val only. d also holds the general effect of having trait text; the swap arm controls for that.

## Execution notes (no result had been seen; design and rule above unchanged)
- 12-15: job 25375403 was cancelled by the system after 37 s; nothing ran.
- 12-16: job 25385230 ran out of GPU memory in the first batch (128 replies at a time on 40 GB); no reply was written. Batch size is now 32.
- 12-16: generation may run as one-GPU jobs (steer_small.slurm), because four GPUs on one node waited too long. Same four shards, same code.
- 12-16 23:20, user decision: no other machine. "如果明天晚上还没有排到，那就直接不写了": if the generation jobs (25417268, 25417269) have not both started by Thursday 12-17 evening (read as 21:00), the steering test is left out of the paper. The paper then keeps A2 as an open question and its Limitations sentence "we ran no intervention on the states" stays true.
- 12-17: job 25417268 (A100) finished shards 0 and 1 (4,480 valid replies each). Job 25417269 (A40) ended with a segmentation fault at 2,720/4,480 of shard 2, during the third 5-minute traceback printout (calib.py faulthandler.dump_traceback_later); the 2,720 saved replies are valid. Shards 2 and 3 are resumed as separate one-GPU jobs with the same code.
- 12-17 10:40: the remaining part of shard 2 moved from the A40 queue (job 25428909, cancelled before it started) to an H200 (job 25429803); shard 3 stays queued on an A100 (job 25428908). Only the GPU type differs.
- 12-17 13:10, user approved: the 5-minute traceback printout in bigfive_pilot/calib.py (lines 161 and 182) is commented out. A CPU repro segfaulted with it and ran clean without it. It only printed diagnostics; replies are unaffected. test_steer.py and test_run.py pass (28/28).
