# Decisions

## Direction: persona fidelity and fine-tuning (2026-11-21; instructor feedback, user decision)

- The instructor's feedback on the proposal: its central question was human social behavior (who pairs with whom), not LLMs. Part 1 was also mostly done, which left too little work for two people. Studying how to make LLM agents carry their assigned personalities, and comparing methods for it, is in scope. The roommate simulation stays as the testbed. The similarity-attraction hypotheses (H1-H4), the rent notice and couple formation are dropped as research questions.
- The question changes to three parts:
  1. Does an assigned Big Five level (a percentile, not just high vs low) show in behavior?
  2. Does it hold during sustained interaction with other agents? If it drifts, toward the model's default or toward the partner?
  3. Which method keeps it there?
- The proposed method: fine-tune the character model so that plain persona text is acted at its written level, which removes the default pull at its source. The behavior-calibrated text (stages 2-4) becomes the strong prompt-level baseline. The training signal is the judged behavior, never questionnaire items: self-report missed by up to 25 points in the gate, and the Personality Illusion paper shows that persona prompts move self-report, not behavior.
- First steps, in order:
  1. Check that a dense training model shows the default pull.
  2. Build a per-reply judge as the training signal.
  3. Run a duo_town drift pilot.
  4. Then best-of-n SFT and DPO.
- Training model: OLMo 3 7B Instruct (allenai/Olmo-3-7B-Instruct, revision 6e5971d). It is dense and ungated, and its family differs from both judges. Its SFT (e1452fc) and DPO (b33130b) checkpoints are public too, so the pull can be traced through post-training. All three are pinned in calib.py and stored under /work/nvme/bbmr/kseo1/models.
- OLMo 3's chat template writes its own system turn when none is given ("You are a helpful function-calling AI assistant. ..."). OLMo characters get an empty system turn instead (calib.SYSTEM). That is as close as the template allows to Qwen's prompts, which have no system turn.
- Default-pull check (make_profiles_pull.py, pull_compare.py): the 176 no-preamble stage 2 profiles, played by each OLMo stage, then judged by Qwen and Gemma. Qwen's stage 2 run is the reference: at M, C text read at 38 is acted 33 points higher, and E text read at 46 is acted 18 lower.
- Per-reply judge (prompts.reply_judge_prompt, kind judge_reply, reply_judge.py): one scene reply rated alone, with the scene judge's ask. It is checked on copies of the gate, the gate retest and stage 3 replies (results/reply_*.jsonl), so the original results and their versions files stay untouched. The checks:
  - aggregated over a person's scenes, does it agree with the scene judge?
  - do the two judges agree on single replies?
  - how much do two samples of the same persona and scene differ? That spread is what a best-of-n pick has to choose from.

### Build-out with agents (2026-11-22; the user leads; Claude coordinates subagents)

- duo_town is not used for the new question. It was built for the relationship question, it holds about 13 conversation calls in 4 days, and its persona carries romance, giving-style and MBTI text. The interaction experiment is drift_pilot/, a structured dyadic protocol:
  - each day: 4 seeded conversations of at most 12 lines;
  - a daily memory note carried forward;
  - night probes that never enter memory;
  - crossed partners (E/A high, E/A low) and a solo condition.
- Night probes are 9 scenes that do not name the roommate: s03 s05 s07 s13 h01-h05. After days with one partner, roommate scenes measure the relationship rather than the trait. A held-out-only night judge is kept as a check. Caveat: O, C and A have only one aimed probe each.
- Partner personas are measured before use, with Qwen as the character model:
  - candidates: 7, from select_partners.py with O/C/N text equal within a matched pair;
  - measurement: judge_all, both judges, 4 shells each.
- With identical O text, the high-E/A partner was judged 31-44 points more open than the low one. So equal text does not give equal measured behavior.
- The rule's pick (PH3-PL2) had a weak E contrast (low partner E 52). The coordinator forced PH3-PL4 instead (partners.json, "forced"):
  - E: 93 vs 9;
  - A: 73 vs 19;
  - measured O/C/N gap: O 10, C 5, N 14.
  An OLMo drift run needs its own partner measurement.
- Seeds are drawn stratified, 4 per primary aim per run, and both partner conditions of a focal and seed share them. The baseline for "change from day 0" is the mean of the focal's three conditions' day 0.
- Situation pools:
  - written: 40 seeds (drift_pilot/situations.json), 150 training situations (bigfive_pilot/scenes_train.json), 20 solo moments (drift_pilot/solo.json);
  - checked: check_situations.py, IDF-weighted overlap at 0.18, calibrated between distinct scenes and paraphrases;
  - reviewed by an adversarial checker (situations_review.md). It replaced 8 seeds and 26 training items: c12 ~ h02, t050 ~ s13 and t059 ~ s02 were paraphrases, and three training items shared a seed's core.
- The first training run had frozen its scene copy before that review. select.py drops items on scenes whose text changed (stale_scenes; 766 items on 26 scenes in that run).
- Baseline methods (methods.py, methods.md, profiles_methods.json, 240 profiles):
  - numeric, Big5-Scaler;
  - adjective markers, Serapio-Garcia et al., matching the released prompts character for character;
  - PersonaLLM;
  - BFI-2 statements, filled in at run time only;
  - calibrated;
  - none.

  The prompts.traits() hook reads "trait_text".
- Fine-tuning pipeline (bigfive_pilot/train/, env /work/nvme/bbmr/kseo1/envs/train):
  - data: best-of-8 per (profile, training scene), rated by the reply judge (both judges);
  - SFT on the best reply, kept when on target or better than the item's average;
  - DPO on best vs worst, with margin >= 15 and both judges agreeing;
  - the target is the story-judge reading of the profile's cell.
- Versions B and D are held out of training, so evaluation can tell text the model saw from text it never saw (train/eval_split.py).
- First run: 200 profiles x 24 scenes x 8. Before selection, the reply judges showed the OLMo pull at single-reply level:
  - low targets acted higher: C +54, A +50, O +46;
  - high N acted lower: -48;
  - the pick lowered the mean error from 29.9 to 20.4.

  Kept: 4,020 SFT examples and 2,054 DPO pairs.
- calib.py changes:
  - character_model() plays fine-tuned checkpoints olmo3-7b-pf-<stage>-<tag>;
  - load_records drops a cut-off last line;
  - calib.slurm groups runs by character model, so each model loads once per job.

### Online GRPO and the cold start (2026-11-22; GRPO run 11-23 to 11-25)

- The first SFT on best-of-8 picks had no effect on the pull set: even the best pick is still pulled (a C-low pick is still +39). DPO at lr 5e-6 stayed at chance; a rerun at 5e-5 is the baseline.
- train/grpo.py: online GRPO on one gpuA100x8-interactive node.
  - The Qwen reply judge is the only reward. It runs as a vLLM server (TP4) on 4 GPUs. Gemma is held out and audited on the saved rollouts (grpo.py audit).
  - The policy is OLMo 3 7B with LoRA on the other 4 GPUs, with HF generate.
  - Reward: minus the MAE to the targets.json target over the aimed domains, minus penalties: a trait word costs 25, a copied 4-gram 50, a judge-label echo 50, a reply under 8 words 50 (an empty reply would read as a free 50).
  - Advantages are batch-scaled and group-centred. lr 2e-5, beta 0.04, 16 prompts x 8 per step. --base starts from any OLMo checkpoint, e.g. the SFT model.
- Cold start: bon.py --amplify K generates with a cell K steps further from M (capped, held-out versions never used) and trains on the plain cell's prompt and target. RL mostly reweights what the policy already samples (Yue et al. 2025), so the comparison is SFT only vs GRPO only vs SFT then GRPO.
- train/awr.py: offline advantage-weighted SFT on the first run's samples, positive advantages only. Its weighted data sits where best-of-8 sat (C-low +37.7), so it is expected to be as null as the first SFT.
- Judge progress by fidelity/mae and pull/* (signed error per domain and band), not by the reward: about 20% of base replies trip the word penalty.

- First GRPO run (g1, defaults lr 2e-5 and beta 0.04) stayed flat and was cancelled. g2 used lr 1e-4 and beta 0.01, ran 240 steps from the DPO model and was merged on 11-25 as olmo3-7b-pf-grpo-dpo1-g2. Training fidelity/mae moved only from 22.1 to 21.1.
- Methods set, calibrated arm, mean of Qwen and Gemma: |err| 17.5 against DPO's 15.4, at the same r (.62 vs .60).
  - The low-target bias is gone (+13.1 to -1.4), but the high-target bias doubled (-11.1 to -18.9).
  - The no-trait-text arm moved the same way (bias above 65: -14.8 to -18.0).
  - So GRPO shifted the model's default down rather than following the targets. This is a negative result for RL here, in line with RL reweighting within the base model's support.

### Evaluation-only third judge (2026-11-22; run 11-23)

- DPO at lr 5e-5 raised fidelity on the methods set with calibrated text (r .18 to .60). But its pairs were picked with the Qwen and Gemma reply judges, the same two that measure the gain. A judge of a third family, never used to pick, weight or reward training data, checks whether the model learned their taste.
- Choice: openai/gpt-oss-120b, revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a. It is Apache-2.0, not gated, and the strongest of the three candidates (gpt-oss-20b and microsoft/phi-4 were the fallbacks).
  - Stored at /work/nvme/bbmr/kseo1/models/gpt-oss-120b, 61 GiB: the 15 safetensors shards, config and tokenizer; original/ and metal/ (130 GB) are left out.
  - File sizes and sha256 match the Hub. /work/nvme/bbmr held 598 of 1,000 GB before the download.
- vLLM 0.32 support on Ampere, read from the installed source (not yet run on a GPU):
  - GptOssForCausalLM is registered, and MXFP4 needs SM80.
  - MoE: the OAI Triton kernels need SM90+, FlashInfer and CUTLASS SM90/SM100, so Marlin is selected. It covers MXFP4 weights with bias and SwiGLU-OAI from SM75, and the MoE extension has sm_80 and sm_86 code.
  - Attention sinks: FA2 and FlashInfer have none on SM80/86, so TRITON_ATTN, which supports them, is selected.
- calib.py: `--judge gptoss`. EVAL_JUDGES is kept out of JUDGES, which train/ (common.JUDGES) and drift_pilot read, so none of them can pick it; a test checks that no file there names it.
- Prompt: the harmony chat template at reasoning effort low, the lowest it knows. The template's date is fixed at 2026-11-22, so a resumed run renders the same prompts. Decoding is greedy, as for the other judges.
- Parsing: completions are decoded with their special tokens, and only the final-channel message is parsed. A completion without one is invalid and asked again, like any reply that does not parse; this happens, for example, when the reasoning runs past its 4,096 extra tokens. The record keeps the whole completion as raw.
- Checks: judge3_report.py compares the third judge with Qwen and with Gemma on files both rated (r and mean signed difference, per profile and domain), and each judge with the targets on the gate and the methods set. methods_report.py --judges gptoss shows the methods table by the third judge alone, apart from the two judges that picked the pairs.

### Drift ablations, OLMo in the protocol and night-note styles (2026-11-23 to 11-30)

All runs use the pilot protocol: 20 focal characters, partner_high, partner_low and solo, 2 seeds, 5 days. Each run set has its own folder under drift_pilot/results/, and each folder's drift_report.txt has the tables.

- Partners for OLMo were measured with each OLMo model (results/partner_candidates_olmo3*.jsonl). The overnight automatic pick searched only near the smallest O/C/N gap and found E/A contrasts of 9-16. It was overridden.
  - Both OLMo files take PH3/PL4, the same partner text as Qwen's runs. PH3/PL4 also has the largest E+A contrast with each model.
  - Measured E/A contrast of that pair: Qwen 84/54, OLMo+DPO 69/44, base OLMo 44/20.
  - Base OLMo cannot play a low-A partner: all four low candidates measure A 63-81 against a target of 20. After DPO they measure 39-43.
  - Partner contrast is reported as a covariate of each character model.
- --no-memory (results/nomem): no drift and no partner pull on the probes. Probe prompts are persona, notes and scene, so the notes are the only way a day reaches the probes.
- --persona-last (results/plast): the in-conversation partner pull falls (day judge, E pull on day 1: -9.6 to -1.4), and the probe pull at day 5 falls (-11.0 to -3.6). The solo drift stays: E -14 and C +12 at day 5.
- Base OLMo (results/olmo3): a large default pull that holds from day 0 to day 5 (A +35, C +23, N -22) and no partner pull. OLMo+DPO (results/olmo3_dpo): the day-0 error is less than half that (A +15, C +9, N -9, E ~0) and does not decay over 5 days. A small pull appears by day 5 (A +5).
- Night-note styles (--notes; SETS flags notes-facts, notes-persona). free stays byte-identical to the pilot.
  - facts (results/nfacts) records events and decisions with no self-description. Solo drift mostly disappears (E at day 5: -9.1 to -3.7; A: -6.1 to +0.1). The notes keep more of the day: situation coverage in partner runs goes from 0.36 to 0.75 (content-word overlap, model-free). The partner pull stays (probe E pull -14), because the events themselves encode the roles ("Claire insisted…, I swept the debris").
  - persona (results/npersona) has the note told from the persona's view. It does not help (partner_high E -16).
- Reading: there are two channels. (1) In conversation, the focal yields to a dominant partner, which shows on the day judge from day 1. persona-last reduces it. (2) Self-description accumulates in the notes. Facts-only notes reduce it. The combination is running as results/nfacts_plast (notes-facts,persona-last).

### Iterative DPO, ten-day runs and the memory-onset drop (2026-11-30 to 12-15)

- DPO round 2 (on-policy: best-of-8 from the round-1 model on a new scene draw, 2,607 pairs, 2 epochs from round 1). On the methods set (calibrated arm, Qwen + Gemma) r .60 to .70, |err| 15.4 to 14.7, bias below 35 +13.1 to +2.6. gpt-oss alone: r .47 to .59. The none arm stays at +38. Round 2's held-out DPO eval loss (0.69, chance level, against round 1's 0.56) did not predict this, so eval loss is not used to choose models.
- Qwen combo (facts notes, persona last, results/nfacts_plast): the probe partner pull is gone (E -11.0 to 0.0). A shift common to all conditions remains (C about +10, E about -10, solo too), as with persona-last alone.
- drift.py:
  - --days 10 with draw_long, which reuses the situation pools once per 5-day block;
  - --memory-k K (bounded memory: the latest note plus the K-1 earlier notes sharing the most content words with the scene);
  - --focal-file;
  - --persona-both (the persona at the start and again just before the task).
  Default protocol strings are unchanged, so old run folders still replay.
- Recovery DPO (train/recover.py, train.slurm steps rgen and rmix). Harvest runs used 40 training personas, partner pair PH1/PL3 (partners_harvest_olmo3_dpo.json, not the evaluation's PH3/PL4), and free and combo formats. From them: focal turns and solo prompts of days 2-5 (6,000 contexts), 6 samples each, 2,793 pairs, plus 1,396 replayed round-1 pairs, 1 epoch from round 1 (olmo3-7b-pf-dpo-rec1). Methods set: r .67, |err| 14.6; gpt-oss .53.
- Ten-day runs (combo protocol; 20 focal x 3 conditions x 2 seeds). Probe r on nights 0 / 1 / 10:
  - round 1: .55 / .46 / .42;
  - round 2: .67 / .57 / .57;
  - rec1: .64 / .55 / .53.
  Bounded memory (k = 3) changes little. Bootstrap over focal personas:
  - round 2 > round 1 on every night (night 10 +.15 [.03, .27]);
  - rec1 = round 2 on every night (night 10 -.03 [-.09, .03]), and the size of the drop is the same;
  - so recovery DPO adds nothing beyond one more DPO round.
- The drop happens at memory onset (night 0 to 1) and then stays flat. Diagnosis (offline analysis of the logs; the scripts are kept with the course report, outside this repository):
  - it compresses the slope of behavior on target (.69 to .57) while the spread of behavior stays the same;
  - the solo condition drops as much as the partner conditions;
  - it shows in every judge, the held-out probes and the reply judge;
  - judge-free: persona-specific wording halves (.141 to .087);
  - it does not correlate with note, prompt or reply length (|r| <= .16).
- Memory swap (drift_pilot/swap.py; results/long_r2_combo_swap, results/pilot_swap). Round 2, night 10: own notes .55, a one-line neutral note .63, same-length neutral filler .61, a near persona's notes .55, the opposite persona's notes .53, persona repeated before and after the notes .61.
  - So a third of the drop comes from the presence of a note block, and half from real event text, whoever wrote it.
  - Qwen is hurt only by the opposite persona's notes (.58 vs .67 on night 5).
  - Persona repetition recovers about half under Qwen + Gemma, less under gpt-oss (+.01 to +.07).
- gpt-oss on the drift runs (bigfive_pilot/drift_judge3.py, outside drift_pilot/ and train/) confirms the step and plateau (round 2: .52 / .43 / .42; round 1: .45 / .34 / .28) and that Qwen does not drift (.60 / .61 / .62).
- Note-context DPO "m3" (recover.py build --probe-scenes scenes_train.json): training scenes asked as night probes with the harvest runs' own notes, 4,800 contexts, 2,645 pairs, from round 2 with round 2's recipe. Its matched control is a third DPO round (r3, paused). A ten-day run with --persona-both is also queued. Relays: gpuA100x8-interactive plus gpuH200x8-interactive (added 12-14; the A100x8 queue waited 5-10 h per job), with a fallback that leaves H200 out after a failure there.

## Big Five (bigfive_pilot/, 2026-10-22; team decision)

- D7 decided: Big Five (SPEC D7 (a)). The MBTI pilot stays as the methods pilot; its harness is reused.
- Persona calibration targets human-norm percentiles, not the scale midpoint (people also rate themselves above the midpoint on A and C), and is done on the input text and shared preamble, never by rescaling measured scores.
- Every domain always gets text in deployment, including a middle paragraph; an omitted domain shows the model's default (MBTI pilot: J 0.70, T 0.67 with no persona), not the human median.
- The mapping from target percentile to text step is chosen on the scene judge (behavior), with BFI-2 as the second check, because the simulation runs on behavior.
- Instruments (bigfive_pilot/data/, sources in SOURCES.md): BFI-2 items and key from the official Colby form, cross-checked against the item list, the SPSS syntax and the paper's appendix. They are copyright John & Soto (personal and research use; public posting not stated), so bfi2.json is gitignored. IPIP-50 Big-Five Factor Markers are public domain.
- Norms: BFI-2 from Soto (2019) Suppl. Table S2, US ages 18-25, n = 3,055 (no published norms for exactly 20-30). IPIP-50 computed from the Open-Source Psychometrics BIG5 data, ages 20-30, n = 7,900, the only IPIP-50 set with age.
- Paragraphs: one Claude (Opus 5.5) writer and one adversarial checker per domain (writing_brief.md, checker_brief.md).
  - Writers never saw the items.
  - Each checker first rated its 18 texts blind on all five domains. The ladder rose step by step in both versions of every domain; M was 50-55 except C (42-45, tilted low on purpose by its writer, then made neutral). No off-domain rating moved more than 15 points from 50.
  - The blind check is weak, because the nested parts make the length give away the step and checker and writer are the same family. The scene judge is the real test.
  - paragraphs_v1 = checker revisions plus three item-echo fixes (paragraphs_v1/LINT.md); drafts are kept unchanged.
- Scene s10 reworded: the original ("the weekend's dishes are still in the sink") presupposed low C and contradicted high-C text.
- Smoke test (job 23113501, 2 profiles, 4 x A40):
  - All questionnaire, scene and Qwen-judge replies parsed, and behavior followed the persona.
  - Too slow: 48 character calls took about 20 minutes and 6 judge calls about 16 minutes, because transformers fell back to the reference Gated DeltaNet kernels. flash-linear-attention 0.6.0 (with fla-core, einops; torch and transformers unchanged) was installed into envs/qwen36.
  - Gemma was still loading at the time limit.
- Smoke test 2 (job 23146261, 1 profile):
  - flash-linear-attention was active (its fallback warnings gone), but the run was no faster: 24 calls took about 30 minutes, about 3.6 s per decode step against about 0.2 s in mbti_pilot on the same A40 partition.
  - sacct shows our processes nearly idle on CPU (3.5-5.5 min of CPU in 55 min, against 51 in mbti_pilot's job), so the job waits on something rather than computing.
  - calib.py now prints per-batch timings, dumps Python stacks every 5 minutes, and stops after 3 batches below 10 generated tokens/s, so a slow full run does not spend its 16 hours.
  - Triton, inductor and torch caches are moved off the home NFS, as mbti_pilot's job set them.
  - Diagnostic smoke tests run on A40 and A100 interactive.
- Likely cause: our Python env sits on Lustre (/scratch), while mbti_pilot's torch came from the home NFS. With CUDA's lazy module loading, each new kernel shape pages code in from the multi-GB CUDA libraries there; mbti_pilot's own GPU diagnostic once caught python in cl_sync_io_wait with the GPUs at 0%. The transformers path now sets CUDA_MODULE_LOADING=EAGER.
- vLLM (SPEC D5 (c)) is the default engine from now on:
  - Env: vLLM 0.32.0 (torch 2.13.0 cu13, transformers 5.19.0), installed with uv at /work/nvme/bbmr/kseo1/envs/vllm. The GPU nodes' driver (595.71) supports CUDA 13.
  - Settings: tensor parallel over the job's GPUs, generation_config="vllm" so the checkpoint's sampling defaults never fill unset fields, language_model_only.
  - Prompts are rendered with the same chat-template call as the transformers path.
  - calib.py re-executes itself with the env matching --engine, so job scripts queued earlier with the transformers env still work.
- A40 diagnostic (job 23159628):
  - Loading Qwen from the HDD tier took 1,941 s (4-6 min on other days).
  - The first batch ran at 1.95 s/step and the second at 0.14 s/step, mbti_pilot's speed. Compute is fine; Lustre I/O stalls loading and first-use kernels.
  - Qwen was copied to /work/nvme/bbmr/kseo1/models/qwen36-35b-a3b; all 40 file sizes match mbti_pilot's installation.json.
- The first vLLM env was built on the system miniforge Python 3.12. Its sqlite3 needs a newer libstdc++ than the GPU nodes have, so it failed on import. It was rebuilt on a uv-managed standalone CPython 3.12.15 (/work/nvme/bbmr/kseo1/uv-python).
- First vLLM run (job 23159629, A100):
  - Weights loaded in 346 s from the flash tier and torch.compile took 40 s; its cache is kept under /work/nvme/bbmr/kseo1/cache/vllm.
  - CUDA graph capture then failed in vLLM's custom all-reduce ("custom_all_reduce.cuh:164 invalid argument", a CUDA IPC failure), so disable_custom_all_reduce=True falls back to NCCL.
- Next vLLM runs (jobs 23160416 and 23161083):
  - Both failed at warm-up: FlashInfer's top-k/top-p sampler is JIT-compiled there and found no ninja, since the env is never activated. VLLM_USE_FLASHINFER_SAMPLER=0 switches to vLLM's PyTorch sampler.
  - The env's bin is now on PATH and FlashInfer's cache is on the flash tier, in case another kernel builds.
  - calib.slurm had always passed --batch 16; it now passes a batch only when BATCH is set, so vLLM gets 512.
  - The rerun (job 23163661, A40) finished the Qwen judge calls.
- Scene prompt: added "Describe only what you do and say, as it happens; do not explain your reasons or describe what kind of person you are". In the smoke test, replies restated or explained the persona; the verbatim 4-gram copy rate was 4.8%, and the paraphrased self-description was the larger part. The first smoke results are kept in results/smoke.jsonl and are not mixed with later runs.

### Stage 2 calibration run (2026-10-24)

Jobs 23167122 (characters) and 23168119 (judges), A40 interactive. The 16 h batch job was still queued for the next day, and the whole run needed about 1 h of GPU time. The report is in results/calib_report.txt.

**Run quality**
- 8,448 character calls in 20 min. Every scene and IPIP reply parsed, and 702 of 704 BFI-2 administrations did; two failed all three attempts with a skipped or repeated item.
- Every judge reply parsed.

**Default pull** (shell-only baselines, no trait text):
- BFI-2: C 94, A 96, N 21, E 81, O 66.
- Scene judge: C 91, A 64-74, O 63-73, E 48-55, N 35-38.
- An omitted domain shows the same pull, e.g. omitted C is judged 76-79.

**Self-report**
- It follows the text closely (r 0.84-0.93) but jumps in steps. For C, E and A, L1 already sits near the floor and H1 near the ceiling (C: L1 1, M 39, H1 95).
- Leakage gap r(BFI-2) − r(IPIP) is 0.00-0.06, so self-report does not ride on item wording.

**Scene judge** (judge_all, both judges agree closely; values are the pooled means):
- **A** is close to the targets: 5, 6, 10, 25, 41, 70, 80, 81, 86.
- **C** is pulled up. M lands at 71, while the story judge reads the same M text at 33-42. L1-L4 floor at 20-35, and H1 is already at 87.
- **E** is pulled toward introversion: M at 29 (story judge 45-47), H1 at 49 and H4 at 79.
- **N:** M at 39. L1-L4 sit at 19-25 (Gemma judges them lower than Qwen), and the steps jump from H1 (48) to H2 (79).
- **O** is compressed to 22-68. The judges read A as O: A's written step correlates 0.55-0.63 with judged O, about as much as O's own step does (0.50-0.60).
- **The pull lives in the acting step.** The story judge, reading the text directly, puts every domain on a graded 5-95 curve (r 0.92-0.97).

**Other findings**
- Preamble: paired effects are within ±5 points on M except N (+3 to +8), and the sign varies across domains. It does not meet DESIGN.md's bar of moving the default point toward 50, so **it is dropped**; stage 3 runs without it.
- Persona copying: the 4-gram share is 8.7%, above SPEC 16.3's 5% band; the 5-gram share is 3.8%. Not yet examined.

### Stage 3 (2026-10-24)

Target ranges that no cell reaches within 8 points (pooled scene judge):
- O: below 15 and above 75;
- C: 45-60 and below 10;
- E: about 40 and above 90;
- A: 55-60;
- N: 60-70 and below 10.

New text is in paragraphs_v2/; v1 is not edited (SPEC D8). Writers and checkers follow writing_brief_v2.md and checker_brief_v2.md.
- **Lean paragraphs M- and M+** for every domain, versions A and B, built on the v1 middle paragraph with frequency tilts. They are new steps between L1 and M and between M and H1, so M stays neutral.
- **Stronger pole versions C and D** for low C, low N, high E and both O poles. They are four nested parts as before, but every part shows the tendency in what the person does or says in the moment, since private habits did not survive the acting step. The O text is kept apart from Agreeableness.
- Each text is written as an honest description of the person; the mapping, not exaggerated text, absorbs the pull.

Writing and checking:
- Writers (Opus 5.5) never saw the items, the scenes or the results files. The lead linted their drafts (no problems) and built the blind files with scratchpad/make_blind_v2.py.
- Blind lean ladders (checker ratings, versions A / B):
  - every domain rose L1 < M- < M < M+ < H1, except O version A, where the draft M+ (70) passed H1 (68);
  - M- fell at 30-36 and M+ at 64-70.
- The strong versions reached the v1 step 4 anchors within 1-4 points:
  - C low: 4-5;
  - N low: 9 (v1 6-7);
  - E high: 95;
  - O high: 88-89 (v1 91-92);
  - O low: 12-13 (v1 9).
  The checkers did not push them further, since the brief asks for visibility, not extremity.
- The checkers changed text after unblinding. None of these changes were re-rated blind; the run measures them:
  - O: M+ A sentence 3 ("most nights" became "most weeks").
  - Scene mirrors replaced:
    - C low C part 2 (trash, s10);
    - N low C part 2 (cancelled plans, s05);
    - E high C part 4 (s05);
    - O D part 3 (s16).
  - Every held-out mirror removed:
    - E lean A sentence 1 (h03);
    - N lean A sentence 1 (h05);
    - N low C part 3 (h05, h03);
    - O C and D parts (h01, h03).

    For the lean paragraphs this overrides the rule that they keep the v1 middle paragraph's situations.
  - The lead replaced C low C part 3's first sentence. An announced catch-up day would be acted as a plan, which reads as high C.
- **Held-out contamination in frozen v1 text** (found by the stage 3 checkers):
  - E version A part 2 and mid A restate h03 (a stranger in a slow line);
  - N version A carries h05's work message;
  - O version B's documentary loosely mirrors h01;
  - A's text mirrors s08 and s09 loosely.

  Held-out results for those domains are to be reported by version.

Measurement:
- profiles_s3.json (make_profiles_s3.py) gives 16 profiles to every new cell, with v1 cells filling the other domains.
- calib.py --profiles profiles_s3.json writes results/calib_s3.jsonl.
- The mapping is then read from stage 2 and stage 3 together.

**Stage 3 results** (jobs 23170815 and 23170816, 2026-10-25; reports in results/calib_s3_report.txt and results/mapping_report.txt):
- All 3,840 character calls and all judge calls parsed. Self-report followed the new text, with BFI-2 r 0.86-0.90.
- **Cross-domain leakage decides the analysis.**
  - O's low version D made characters act by-the-book. Judged C rose by about 20 points: profiles with v1 C L1 were judged C 85-95 next to low-O D and about 20 next to high-O C.
  - Raw cell means in stage 3 therefore drifted from stage 2. For example, v1 C L1 went from 37 to 69, because 4 of its 7 profiles drew low-O D.
  - The story judge shows no such leak, so it comes from the acting step.
- **mapping.py now fits an additive model** instead of using raw means. Each judged domain is regressed by least squares on every domain's (step, version) cells plus the judge model. A cell's level is its own-domain prediction with the other domains at their average v1 cell. Off-domain effects are reported per cell.
- **O version D is excluded.** Its off-domain effects on C run 15-30 points, opposite to O. O version C is kept: its leak into A (−10 to −15 on the low side) is about the size of v1's.
- Leaks that remain:
  - A's low text lowers judged O (L4: −41), the stage 2 confound;
  - low C and low N text raises judged C or N by 10-18;
  - high E version C/D raises judged O by about 15.
- Levels in average v1 context:
  - The lean paragraphs move behavior less than they read (the acting compresses them), but they fill the middle: C M- 60 between L1 44 and M 74; A M- 42 and M+ 57 around M 52; E M- 24 and M+ 32 around M 33; N M+ 45.
  - The strong pole versions extend the top ends: E H4* 84 (v1 80) and O H4* (C) 81 (v1 72).
  - They do not move the low floors: C L4* 26, N L4* 18 and O L4* 19 all match v1. Judges rarely go below 15 for a clearly low C, N or O character.
- **Nearest-cell error over targets 5-95:** largest O 14, C 15, E 11, A 10, N 15; mean |error| 2.8-5.0, against 4.5-7.3 after stage 2. What remains:
  - the extreme targets (5-10 and 90-95);
  - N 55-65, which falls between M+ 45 and H2/H3 76.

### Stage 4 validation gate (2026-10-28)

Job 23293136 (A40 interactive, 22 min). The report is in results/gate_report.txt.
- Profiles: 40 fresh ones from SPEC 6.1, 10 draws of a similar and a dissimilar pair (make_profiles_gate.py, seed 5875). Each target takes the nearest mapping.json cell and a random version of it.
- Scoring: gate.py. The scene judge is the mean of the two judge models.
- All replies parsed.

**Scene judge (behavior, the primary measure):**
- r is 0.70-0.85 (bar 0.50) and ordered pairs 74-83%.
- Mean signed error (measured − target):

  | Domain | Targets below 35 | Targets above 65 |
  |---|---|---|
  | O | **+10.8** | +6.2 |
  | C | +2.6 | +3.8 |
  | E | +7.8 | +1.3 |
  | A | −9.2 | +3.7 |
  | N | +2.3 | +5.6 |

- C, E, A and N pass. O fails by 0.8 points on the low side: Qwen judge +15.8, Gemma +5.8, held-out +25. The low end of O is still acted too open.
- The mapping expected errors within ±2.3. Fresh combinations moved them by up to 9 points (A low −7, O low +9), which is the cross-domain leakage.
- Individual-level error stays large (mean |error| 13-19), so the mapping is accurate on average, not per person.

**BFI-2 (self-report) fails in every domain:**
- r is 0.74-0.88, but ordered pairs are 79-86% (bar 90%).
- The biases are large: C −21 / −25, E +21 / +21, A −14 / +21, O −15 / +13. N (−9 / +7) is the only domain within ±10.
- This follows from choosing the text on behavior. For example, an average-E target gets H1 text because the acting pulls E down, and the self-report follows the written H1 instead. The story judge shows the same split (C −13 / −32).
- So with persona text alone, behavior or self-report can be calibrated, not both. A persona validated by questionnaire would be miscalibrated in behavior, and the reverse. This is the result to report. The DESIGN gate's BFI-2 criteria cannot be met by a behavior-chosen mapping.

**Observer-form cross-check** (2026-10-28; jobs 23295695 Qwen and 23295696 Gemma; judge phase only, over the gate, stage 3 and stage 2 replies):
- Each judge fills the BFI-2 in observer wording ("This person is someone who...") from all 21 replies of one character. It answers X for an item the replies give no evidence on (user's proposal).
- A domain is scored only when at least 4 items are rated with both keying directions, so skipped items cannot undo the keying balance. Scores are converted to percentiles with the self-report norms, an approximation.
- 1,100 of 1,104 forms parsed; 4 failed all three attempts.
- X was used where scenes say little:
  - O: Creative Imagination 31%, Aesthetic Sensitivity 18%;
  - N: Depression 20%;
  - A: Trust 11%;
  - everything else 1-8%.

  A domain was scored on 91-99% of forms.
- Gate (40 profiles, both judges pooled): r with the target is 0.70-0.84, against 0.70-0.85 for the percentile scene judge, so the rank-order result does not depend on the scoring method.
- Absolute levels spread further: biases of −21 / +19 for A and −19 / +4 for C. So "calibrated" is relative to the scene-judge scale, and the bias size depends on the instrument while the ranking does not. Results are in results/gate_report.txt.

**Test-retest of the gate** (2026-10-28; job 23297341, the same 40 profiles and text with sampling seed 1; retest.py, results/retest_report.txt):
- No scene reply repeated, so the seed changed every sample. Measurement is reliable: retest r is 0.90-0.98 for the scene judge, 0.89-0.98 for the observer form and 0.95-1.00 for the BFI-2.
- The person-level error (measured − target, SD 16-20 for the scene judge) is **77-93% stable across runs**. Run-to-run noise is only 4-8 points SD, so averaging runs or observing longer will not remove it. The persona's own text combination produces it.
- **Shell** explains little of it. On stages 2 and 3 the shell offsets are within ±3 except O: Claire +7, Ethan −5.
- **The additive leakage model** predicts the error at only r 0.27-0.54, so most of it comes from combinations the additive model does not capture.
- **Joint five-domain mapping** from that model is therefore not pursued.
- Because a persona's behavior is this repeatable, a study persona can be measured before it is used. The options:
  - choose among a few candidate text combinations by measured behavior, then evaluate on other scenes or another seed so the selection does not fit the judge;
  - use the measured profile as the personality variable in the analysis.

**No human coding** (team decision, 2026-10-28). Validity rests on the two judge families, the held-out scenes and a judge-filled observer-report questionnaire, which is planned.

**Status:** the behavior mapping is accepted for the simulation, with O's low end flagged. Options for O:
- weight the Gemma judge;
- write a stronger low-O text that does not leak into C or A;
- accept a +10 bias at the low end.

## MBTI persona pilot (mbti_pilot/, 2026-10-09)

- Run before M1 at the team's request; kept in `mbti_pilot/`, outside the M1 layout, because it tests MBTI, not the Big Five design.
- Model: Qwen3.6-35B-A3B (already on disk, revision 995ad96) instead of the README default 27B; run with transformers, since the system vLLM 0.13 is too old for Qwen3.6.
- Targets: 16 types x 2; each dimension's lean drawn uniform on [0.55, 0.95] (seed 587), so no target sits at the 0.5 boundary; shells assigned so each shell gets each letter equally often.
- Stories: written by Claude (Opus 5.5) from the targets before the OEJTS items were opened; blinding is partial because the item list was already known from pretraining.
- OEJTS scoring key: the official 1.2 PDF returns 404; item signs follow the item text, and each scale's constant then gives exactly 8..40 with cutoff 24 (Q9 "chaotic/organized" counts against P).
- Only the 32 OEJTS 1.2 items are used; the online test's 28 rotating part-2 items are research items with no scoring key.
- A 0-1 value of exactly 0.5 counts as no letter (wrong); the official rule gives I/S/F/J at a tie. They differ only at a raw score of exactly 24.
- Scene 6 ("how things have been going since you moved") added to the five README 12 scenes, because none of those five probes N vs S.
- Judge: the same model, greedy, with no persona; a same-model judge may share the model's own stereotypes and overstate agreement.
- Sampling: temperature 0.8 (README 9.1) with the checkpoint's top_p 0.95 and top_k 20; outputs are not bit-reproducible after a resume, since batch composition changes.
- Story judge (added while job 22783779 ran): the same judge also reads each story directly, so a low scene-judge score can be split into "acting failed" vs "judge cannot read type".

## Writing-strength pilot (mbti_pilot/run_dose.py, 2026-10-09)

- Persona text for this pilot is composed from nested paragraphs (paragraphs.json): per pole, two versions, level k = first k parts. Written by Claude subagents (one writer, one adversarial checker per dimension); 7 sentences were reworded by hand to pass the item-echo lint.
- Item-echo lint: a sentence fails if it contains every content word of any OEJTS statement. Some flags were coincidental word overlaps; all were reworded so the lint stays strict.
- Questionnaire v2: each item shows "1 = X | 5 = Y" and the two statements swap sides at random per item and administration (seeded by job id); scoring undoes the swap. Sampling is unchanged from v1 (0.8 / 0.95 / 20) so the format effect is not mixed with a sampling change.
- Six new scenes (two each for J/P, T/F, N/S); the judge reads all twelve. The v1 stories get only the six new scenes; their first six replies are reused from results/raw.jsonl.
- Dose design: 160 personas; per dimension, independently, 32 omit it (level 0) and 16 get each pole x level 1-4 (8 per version); shells 40 each; paragraph order shuffled per persona. Questionnaire twice per dose persona (three times for the v1 stories, for comparison with v1).
- "Lowest level" = the lowest level from which that level and every stronger level clear 0.9 on the point estimate. With 16 per cell, 15/16 has a Wilson lower bound of about 0.72, so treat the threshold as approximate.
- Run on 4 GPUs with batch 16 (more memory per card than the 2-GPU job that ran out of memory at batch 16).
- Length control (added before the dose job was submitted): 32 more personas with every dimension at level 2, each followed by one of four personality-neutral filler paragraphs about the apartment and neighborhood (112-118 tokens each; the mean level 2 to level 4 gap is 110). The filler is identical for everyone, so it can only change length, not favor a pole. Separates "more tokens" from "stronger content" in the level effect.

## Duo pilot (duo_pilot/, 2026-10-10)

- A two-person, two-day pilot outside the M1 layout, like mbti_pilot: Ethan-Claire and Owen-Megan, 3 seeds each, plus one day-1 control per pair without persona text or speech instruction (C37).
- The simulation may run before the probes, at the user's request; the C35 order (probes first, revise prompts if A or C fails) is then applied before any later run.
- Prompt order: body words and last meal, then time, place and who is around (C22); yesterday's reflection ends the shared header instead of following the current conversation, so every prompt kind has one header.
- The current conversation is shown as a block with the character's own private reactions inline before each of their lines, and is left out of the history, so nothing appears twice; the other person's reactions are never shown (C22).
- Brought pantry food (noodles, toast, pasta with jar sauce) takes its listed ticks including eating; home meals are eaten in the kitchen/living room (C02 is ambiguous on the +1 eating tick).
- "Cook together" is dropped as a joint activity; cooking for both (including Owen's pasta with jar sauce) covers shared home cooking.
- Cook-for-both by text is offered only for dishes with 2+ prep ticks, so a text answer can arrive before the food is ready; if the invitee is not home and free when it is, the cook eats and keeps the second serving (logged shared_meal_missed).
- Order-for-both accepted after the food has arrived: the shared meal starts at the next tick.
- A planned meal at home: the food choice is that tick's one action prompt (C19), so such a plan is missed only when the two are not both home and free; other plans start the shared activity and ping both, and leaving it that tick logs plan_missed (the simplest version the code review accepted).
- When one person leaves a shared meal, the other finishes their food alone; other shared activities end for both.
- Invitation times between half hours round up to the next half hour; a plan accepted at or after its time starts at the next tick; one that would start after 23:00 is logged missed.
- A text thread gets one reply per tick and ends when a reply says CONTINUE: no; a text to someone asleep is shown at 09:00, and an invitation in it stays answerable only if its time has not passed.
- A SAY given with an action that takes the speaker away is a parting line the other hears ("X, as they left"), with no conversation or rating.
- Offered food tastes as it did to the giver when its quality is known (a cooked leftover, a delivered dish); offered brought food uses the bought-food row (C18).
- Shopping together gives each person their own groceries.
- An item given away by this tick's ALSO and then chosen as the main action logs blocked (C01) and leaves the current activity unchanged.
- Every result folder records the code hashes, sampling, and the model revision read from the download metadata (config.json.metadata; 995ad96).
- Persona strength for the duo is level 4 for every written pole (world.LEVEL): in the dose pilot's scene judge, E and P first reach 0.9 at level 4 (E 0.81→0.94, P 0.81→1.00 from level 3), I and J already at level 1; one level for everyone keeps persona length equal across characters (a filler of equal length did not help, so the gain is content, not tokens).

## Duo pilot v2 (duo_v2/, 2026-10-10; user decision: follow Generative Agents for events, schedules, memory and time)

- v2 is a separate folder, so v1's queued jobs keep replaying their logs against unchanged code.
- One step is 10 game seconds (the town's sec_per_step); game time is not tied to wall time. v1's per-tick body rates apply per step times 10/1800; mood relaxes by 1 - 0.9^(1/180) per step.
- Four days, Sat-Tue: day 3 is Labor Day; day 4 work as in README 5.2 (Ethan works from home Tuesday, Megan remote, Claire at school 6:45-16:00); Owen's first shift is assumed to be Tuesday until his M0 rota exists; whoever is at work at 12:00 eats lunch there.
- Wake time is the character's WAKE at bedtime, clamped to 6:00-11:00 and to 45 minutes (30 at home) before an early first fixed item; sleep quality loses 4 per hour under 7.5 hours of sleep.
- Conversation length is the sum of the characters' PAUSE (clamped 0-60 s) and TAKES (clamped to 0.5-2x words at 170 per minute, the LDC telephone-corpus mean of about 173); the conversation is generated whole, as in the town, and both are busy talking for its length; the line cap is 30.
- A pause of 3 s or more is shown to the listener; 10 s or more as a long pause.
- Text replies: written when read, sent REPLY_IN minutes later (0-240); ACCEPT counts on arrival; an empty text is no reply.
- The town's daily plan and hourly schedule are one call (TODAY plus timed menu activities); unknown activities become "other"; the program fits items around fixed and agreed ones.
- Plan items for free time, unpacking, naps, exercise and shopping start without a call when no need is extreme and mood is not bad; other items prompt with the item shown; plan length sets only free time, unpacking and nap lengths.
- A deviation or a missed item triggers a plan revision at most once an hour (the town revises after every reaction).
- The town's decomposition applies to activities of 1-3 hours, as narration only.
- Reactions are folded into the decision prompt ("continue" first) instead of the town's yes/no decide_to_talk call.
- Prompt triggers: presence changes at most every 10 minutes, a text that starts a thread or carries an invitation, an idle character after 10 minutes, unmet needs every hour (counted from any prompt that showed them, busy or not), at most one decision per step plus one after moving within the apartment; v1's hourly rule is dropped.
- Memory importance comes from the character's model for every node, with the town's event or chat anchors and the persona first; plan nodes are 5 (town); an unparsable rating falls back to 3.
- Retrieval uses the paper's formula, not the released code (whose recency is inverted and weights are 0.5/3/2), with README 8's 12 memories, 6 newest observations and at most 3 reflections; measurement calls retrieve read-only.
- One memory node per conversation (one's own view, own reactions inline), as the town keeps one chat node per conversation; long memories are shown with their middle cut at 600 characters.
- Embeddings: bge-m3 rev 5617a9f dense CLS vectors, fp16 on GPU 0, rounded to 4 decimals and logged with the model calls, so live runs and replays use identical vectors.
- Reflection fires when importance since the last one reaches 150 (paper): 3 questions, then up to 5 insights per question, each citing its evidence; insights with no valid citation are dropped.
- The nightly call replaces v1's reflection: up to 3 thoughts, ABOUT the roommate, STATUS (the town's "currently", shown next morning), WAKE.
- Events: the pre-move-in chat and move-in facts are fixed-text seed memories at arrival (no model rewrite); no inner-voice input; object state stays program-owned (user, 2026-10-10).
- The persona states each character's work week (README 5.2), since day 4 is a work day.
- Review fixes (2026-10-10): a 'now' plan agreed in a talk, or due during a talk or call, starts when the talk or call ends; food or a delivery ready during a talk is shared anyway, and the talk goes on.
- A work block broken for something else (a meal, a talk) resumes by itself when that activity ends; an agreed plan that cannot start is marked missed in both plans.
- Decomposition steps are the actor's own words, so only the actor sees them; the other sees the activity.
- Texts keep one open thread between the two (a phone keeps one chat): a decision MESSAGE joins it, and replies in it do not prompt a decision; it closes at CONTINUE: no or 30 lines. v1's 'one reply per tick' and 'shown at 09:00' do not apply (texts to a sleeper are shown at waking).
- Cook-for-both by text: with REPLY_IN up to 240 minutes, an answer can now arrive after the food is ready; it is then too late (the cook eats; reply_too_late).
- Plan items: moving within the apartment defers judging the item to the decision after the move; any food action keeps an item to eat; am/pm times are read; an overlapping item starts after everything before it; a reply with no schedule lines is asked again.
- The latest wake before an early fixed item can be under 6:00 (Owen's Tuesday shift: 5:45); the obligation wins over the 6:00 floor.
- Sleep (user, 2026-10-10; replaces 23:30 bedtime, WAKE clamps and the 1-hour nap cap): a program sleep pressure (+1 per hour awake, -2 per hour asleep) plus a daily rhythm (3 x cos, sleepiest at 04:00) gives felt sleepiness, shown as a bit sleepy / sleepy / very sleepy (12 / 15 / 17).
- Sleep is offered in one's own room when a bit sleepy or tired, and at least 3 hours after the last sleep; from 20:00 to 06:00 it is the night's sleep, otherwise a nap (on its own until the pressure is gone, at most 2 hours, or an alarm the character writes).
- Night sleep lasts the person's need (one draw in 7-8 h per person and run) unless the alarm chosen in the nightly call rings first; the nightly call shows the next day's fixed and agreed items and the time they would wake on their own.
- Woken before the need is met: -10 morning energy per missing hour, and the sleep-quality term counts from the need. An obligation that starts while the person is asleep is missed (the nightly call says so).
- Safety limits: at sleepiness 20 a person at home falls asleep; anyone still up at 06:00 without having slept goes to bed; after the last day the run ends when both have gone to bed, at the latest 06:00 the next morning.
- Menu order (user, 2026-10-10): options within each action and the ALSO list are shuffled per decision with a seeded generator ('continue' stays first); v1 chose the first-listed free-time option 80% of the time (164 of 206).
- Repeats (user report on v1 ethan_claire_s2, 2026-10-10): an invitation by text and a MESSAGE to the same person are sent as one text; a text repeating (>= 0.9 similar) one the same person sent the roommate in the last 12 h is dropped and logged; a timed invitation identical to one still pending or accepted is not sent again, and the inviter is reminded.
- Giving style (user, 2026-10-10): two persona paragraphs per person, one pole of each axis drawn per person and run (seeded): generosity (shares readily / keeps track of what is theirs) and scorekeeping (owes and expects favors back, stops asking after repeated no's / does not keep score). Written by Claude, frozen in world.GIVING; after Clark & Mills and Perugini et al. 2003. Controls have none; the probes use none, so their prompts are unchanged.
- No program 'between you two' ledger in prompts (user, 2026-10-10): what was offered, accepted or declined reaches a character only through memory retrieval, as in the town.

## Couple pilot (duo_couple/, 2026-10-10; user: test life after getting together now, in parallel with v2)

- A copy of duo_v2, so the running v2 jobs replay unchanged; Sat Oct 3 - Mon Oct 5, both at home at 9:00, a couple since Sep 21 (shared program-written history, same facts for both).
- Relationship line in every prompt: caring about the other and having one's own needs and limits, not always putting the other first (user's point; also counters default agreeableness).
- Couple acts: bring up / apologize (need SAY; talk or text), affection (together only), end (one person), get back together (invitation, both); each logged with mood, energy, hunger, sleepiness and the other's mood.
- Nightly survey adds relationship satisfaction and annoyance (1-7, labelled). 2 pairs x 2 seeds, no probes or controls, A40 interactive.
- The rent-doubling idea (no couple by day 48) is set aside for now (user, 2026-10-10).
- Couple-pilot review (user, 2026-10-11; both engines): choosing the activity one is already doing goes on with it (Owen chose 'cook chili' six times in two hours, each restart re-sent the invitation); after a talk only an idle person is asked what next (half the talks had started within 5 minutes of the last); the same item is offered again only after 2 hours (32 offers in one run). Stub runs: back-to-back talks 32 -> 13, restarts 55 -> 34, offers 97 -> 74.
- Couple round 2 (user, 2026-10-11): couple activities (cuddle and watch, dates at the three places, an evening in one's room) and small acts (something sweet, a note, a cup of tea); romance paragraphs rewritten for the couple stage from each person's existing traits (no gender rules); partner speech with room for affection and edge; 'Lately with X' = up to 3 facts from the last 24 h (declined or unanswered invitation, missed agreed plan, left a shared activity, text back after 1 h+, noise at night). No drawn conflict style (user did not pick it). Round 1 kept in results_r1/ with its code.
- Invitation cooldown (user, 2026-10-11; both engines): an invitation is off the menu while the same one is unanswered, for an hour after it was made, and for two hours after it was accepted. Couple round 1: 61 of 133 invitations repeated one from the last 3 hours (27 after a no, 15 after a yes, 14 while unanswered).
- Couple round 2, closeness (user: 'they talk like they barely know each other'; round 1: thanks in 18% of lines, pet names in 0%): each person gets 'How the two of you are together' (pet names, teasing, asking straight out without polite thank-yous, two recent close moments in shared places), the same facts from each side; speech adds 'now that you know each other well'.
- Full meal (user review, 2026-10-11; both engines): a meal with satiety 60 leaves hunger at 10 at most, however hungry one was before (v1 Claire: 100 - 60 = 40 after a whole pizza, 'a little hungry', ordered pad thai half an hour later; 18% of meals were followed by another within an hour in v1 and in couple round 1). Light meals and snacks unchanged.
- Thought copying: 19% of v1 thoughts repeated or nearly repeated an earlier one (v1 listed all of today's thoughts in every prompt); 2% in couple round 1 with v2's retrieval, same model, thinking off. No change.

## Duo town (duo_town/, 2026-10-11; user: "characters decide for themselves, like the town")

- Changes the README core rule for the duo pilots: the program no longer offers a menu of actions or owns objects. It keeps the clock, places, same-space perception, the body as feelings, and measurements; characters write free-form schedule lines (place, what, type) and react to what they perceive. The four-person engine (M1) is unaffected.
- Kept from Smallville: 10-s step; perception only in one's own space, an event among one's newest 5 is not perceived again; reaction only on something new (an event about the other, or a feeling reaching a level); whole conversation in one step, at most 16 lines; no new chat between the two for 800 steps (about 2.2 h) after one ends; both revise the rest of their day after a talk; items of 1-3 hours are decomposed; plans stored as memories with importance 5; reflection at 150.
- Dropped from Smallville: the 23:00 no-chat gate (an artifact of its hourly schedule ending at 23:00).
- Feelings never force anything (user): no forced bathroom trip (the bladder stays at 100 and is felt as urgent), no falling asleep at a threshold, no going to bed at 06:00. Only the run end puts anyone still up to bed (LAST_NIGHT_CAP).
- An action's type drives the feelings, in proportion to how much of it was done: eat 60 hunger (a whole meal leaves at most 10), snack 20, drink -45 thirst (coffee +15 energy, late coffee hurts sleep), bathroom empties the bladder, exercise costs energy and lifts mood, work costs 1.5 energy per tick.
- Plans: lines that do not resolve are dropped; an overlapping item starts when the earlier one ends; a gap is filled by the earlier item; the first item starts now if nothing is running; a failed plan call keeps the old plan and is retried after 10 minutes at the earliest; a gap of up to 15 minutes is skipped.
- Places: your room, the other's room, the kitchen/living room, or out: <where>; two outings whose names contain one another's words are the same place; "out" with no place is never shared.
- A change (react NOW, or NOW in a text reply) starts at once; the interrupted item resumes afterwards if it had time left. A SAY given with a change is heard by the other if present and opens no conversation.
- Sleep: an item of type sleep at night (or 4 hours or longer) starts the night; the nightly call (thoughts, STATUS, ALARM, three surveys) is kept from v2, so the plan's wake time is not used. A nap ends with its item.
- Decomposition steps are shown to the actor only (duo v2); the other perceives the item.
- Texts: v2 threads without invitations; the last text of a thread (or a reply to one) leads its writer and reader to revise the rest of the day.
- Survey adds "what are you and X to each other" (1 strangers ... 6 a couple) in both scenarios; the couple scenario keeps satisfaction and annoyance.
- Couple scenario: both start in their own rooms at 9:00 (round 1 started both in the kitchen/living room); the "a couple since Sep 21" line is part of the persona as the starting fact, and later changes live only in memory and the nightly STATUS.
- Noise during sleep is not modelled (no noisy flag on free-form actions).

### Duo town round 2 (2026-10-11; user stopped round 1 to fix, results kept in duo_town/results_r1/)

- Schedule lines need a valid type; a reply with an untyped line is asked again (round 1: 82 of 252 meal lines untyped or 'other', so the meal did not reduce hunger).
- The town's 800-step chat buffer is removed (user: no program cooldowns); both see when they last talked; back-to-back talks are counted in the report.
- The strangers' speech line no longer says "Most people are polite but brief with someone they will live with" (round 1: every stranger conversation ended after two lines).
- Phone in hand (an activity mentioning texting, messaging or the phone) asks once at its start whether to text someone; nothing is sent unless the character writes it.
- Going back to bed within 3 hours of waking from the night continues that night (ends with its item; no second nightly call).
- Usual sleep times per shell, by job (world.SLEEP_HABIT), in the persona as information.
