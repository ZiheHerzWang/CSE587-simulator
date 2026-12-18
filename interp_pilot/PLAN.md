# Interpretability pilot, plan 1: A0 and the generation and label jobs

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the first two GPU jobs and the A0 report:
- OLMo reads every trait text as a story judge (A0) and plays every probe-train, probe-val and default scene;
- Qwen rates every reply;
- a CPU script reports whether OLMo reads the levels (gate r ≥ 0.80).

**Architecture:**
- Job lists are built in `splits.py` in calib.py's job shape and run through calib's own `run`, `load_vllm` and `load_records`. Prompts, sampling, resume and record format are therefore identical to the teammate's A and B runs.
- `run.py` has two phases: `gen` (OLMo) and `judge` (Qwen). Each writes append-only jsonl and resumes on resubmission.

**Tech Stack:**
- Python 3.12 in /work/nvme/bbmr/zwang60/envs/vllm (vLLM 0.32.0, transformers 5.19.0, torch 2.13.0, pytest);
- the bigfive_pilot modules prompts.py and calib.py, imported unchanged.

**Spec:** interp_pilot/DESIGN.md. Plans 2 (activations, probes, A1-A3) and 3 (A4 and test) are written after this plan's jobs have run.

## Global Constraints

- **Paths**:
  - OLMo: /work/nvme/bbmr/zwang60/models/olmo3-7b-instruct, rev 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc;
  - Qwen: /scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model, rev 995ad96;
  - caches: /work/nvme/bbmr/zwang60/cache/<triton|inductor|torch|vllm|flashinfer>, HF_HOME /work/nvme/bbmr/zwang60/hf-home. Never the home directory, which is at 95% of quota.
- **OLMo system turn**: empty, `calib.SYSTEM["olmo3"] == ""`. Qwen has none, `system=None`.
- **Sampling**: characters use `calib.SAMPLING` with 200 new tokens. The story judge and the reply judge use `calib.GREEDY` with 40 new tokens. The vLLM seed is 0.
- **Prompts**: `P.scene_prompt(P.persona(p, paragraphs), scene_text)`, `P.story_judge_prompt(P.traits(p, paragraphs))` and `P.reply_judge_prompt(scene_text, reply)`, exactly.
- **Splits**:
  - probe-train: `train/profiles_train.json[200:800]` (T0201-T0800), 8 training scenes, 4 samples;
  - probe-val: `profiles_pull.json` (176), the 16 standard scenes, 1 sample;
  - default: the 4 shells with no trait text, all 150 training scenes and all 16 standard scenes, 4 samples;
  - test (`profiles_gate.json`, held-out scenes): no job in this plan.
- **No edits** to any file outside interp_pilot/. project/ is not a git repository, so there are no commit steps.
- **Who runs what**: Claude runs the CPU tests and the dry runs; the user submits the slurm jobs.

## Review Focus

- A job killed at the 58-minute limit mid-write leaves a cut-off last line. The resubmitted job must skip finished calls and append cleanly (Task 2 test `test_resume_skips_done`).
- A scene that needed a second attempt has an invalid record and then a valid one. Its reply-judge job must be built once, from the valid output (Task 1 test `test_reply_jobs_use_valid_record`).
- Default (shell-only) profiles have no trait text. They must get scene jobs but no story job, and their persona must end at the shell text (Task 1 test `test_default_profiles`).
- Appending OLMo scene records to a file that already holds another model's replies would mix models. `run.py` must refuse (Task 2 test `test_refuses_other_model`).
- Cache variables must point to /work/nvme before vLLM is imported (Task 2 test `test_cache_env`).

---

### Task 1: Splits and job builders

**Files:**
- Create: `interp_pilot/config.py`, `interp_pilot/splits.py`
- Test: `interp_pilot/test_splits.py`

**Interfaces:**
- Produces, in `config.py`:
  - `OLMO`, `QWEN`: Path;
  - `REVISIONS = {"olmo3": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "qwen": "995ad96"}`;
  - `CACHE`, `HF_HOME`: Path;
  - `RESULTS = interp_pilot/results`;
  - `SAMPLES = {"probe_train": 4, "probe_val": 1, "default": 4}`;
  - `N_TRAIN_SCENES = 8`.
- Produces, in `splits.py` (bigfive_pilot is put on `sys.path`, and `prompts as P` is imported):
  - `probe_train_profiles() -> list[dict]`
  - `probe_val_profiles() -> list[dict]`
  - `default_profiles() -> list[dict]`: ids `D-Ethan`, `D-Owen`, `D-Megan`, `D-Claire`; `cells` all `None`; `order` `list("OCEAN")`; `preamble` False.
  - `train_scenes_for(pid: str, scenes: list[dict]) -> list[dict]`: 8 distinct scenes. Rule: `rng = random.Random(f"interp/{pid}")`; for each domain in OCEAN, take one not-yet-taken scene whose `aim.split()` contains the domain (`rng.choice`); then add 3 more with `rng.sample` from the rest. The result is sorted by id.
  - `scene_jobs(split: str, profiles, scenes_for, n: int, paragraphs) -> list[dict]`. Each job is `{"id": f"{split}/{pid}/{sid}/k{j}", "kind": "scene", "profile": pid, "split": split, "scene": sid, "sample": j, "prompt": ..., "max_new_tokens": 200}`. Here `scenes_for(pid) -> list[dict]`.
  - `story_jobs(split: str, profiles, paragraphs) -> list[dict]`. One job per profile with non-empty `P.traits`: `{"id": f"story/{pid}", "kind": "story", "profile": pid, "split": split, "prompt": ..., "max_new_tokens": 40}`.
  - `gen_jobs(paragraphs) -> tuple[list, list]`: (story jobs, scene jobs) for all three splits.
  - `reply_jobs(scene_records: list[dict], scenes_by_id: dict) -> list[dict]`. One job per id with a valid record, from its first valid record: `{"id": rec["id"] + "/reply_qwen", "kind": "judge_reply", "profile", "split", "scene", "sample", "judge": "qwen", "prompt": P.reply_judge_prompt(scene_text, rec["output"]), "max_new_tokens": 40}`.

- [ ] **Step 1: Write the failing tests** in `test_splits.py`:
  - `test_probe_train_profiles`: there are 600; the ids run `T0201`..`T0800`; every cell's split in `train/targets.json` is `"train"`.
  - `test_train_scene_rule`: for 50 profile ids, there are 8 distinct scenes, every domain of OCEAN appears in some aim, and a second call returns the same list.
  - `test_job_counts`: probe-train has 600×8×4 = 19,200 scene jobs, probe-val 176×16 = 2,816, default 4×(150+16)×4 = 2,656. Story jobs number 600 + 176. All ids are unique.
  - `test_prompt_matches_calib`: for `profiles_pull.json[0]` and scene `s01`, the scene prompt equals the prompt of calib's job `P001n/s01`, and the story prompt equals calib's job `P001n/story_qwen`.
    - Get calib's jobs from `calib.character_jobs([p], paragraphs, scenes, stub)` and `calib.judge_jobs([p], paragraphs, scenes, [], "qwen", stub)`.
    - `stub = {n: {"items": [], "stem": "", "instructions": "", "scale": {}} for n in ("bfi2", "ipip50")}`, because data/bfi2.json is not on disk. With empty item lists, the questionnaire jobs it builds are ignored.
  - `test_default_profiles`: 4 profiles; `P.persona(p, paragraphs)` contains no `"\n\n"`; `story_jobs("default", ...)` is empty.
  - `test_reply_jobs_use_valid_record`: two records with the same id `"x/p/s01/k0"`, the first `valid: False, output: ""` and the second `valid: True, output: "I wave."`, each with split, profile, scene and sample. They give exactly one job, and `"Response: I wave." in job["prompt"]`.
- [ ] **Step 2: Run** `cd interp_pilot && /work/nvme/bbmr/zwang60/envs/vllm/bin/python -m pytest -q test_splits.py`. Expected: the tests fail (no module named splits).
- [ ] **Step 3: Implement** `config.py` and `splits.py` with the signatures above.
- [ ] **Step 4: Run** the same command. Expected: all pass.

### Task 2: Runner and job scripts

**Files:**
- Create: `interp_pilot/run.py`, `interp_pilot/gen.slurm`, `interp_pilot/judge.slurm`
- Test: `interp_pilot/test_run.py`

**Interfaces:**
- Consumes: `splits.gen_jobs`, `splits.reply_jobs`; `calib.run`, `calib.load_vllm`, `calib.load_records`, `calib.SAMPLING`, `calib.GREEDY`, `calib.SYSTEM`.
- Produces:
  - `run.py gen [--dry-run]`: writes `results/a0_story_olmo.jsonl` (GREEDY) and `results/scenes_olmo.jsonl` (SAMPLING), with `model_name="olmo3/vllm"`;
  - `run.py judge [--dry-run]`: reads the valid scene records and writes `results/reply_qwen.jsonl` (GREEDY, `"qwen/vllm"`);
  - `set_cache_env() -> None`: sets `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_HOME`, `VLLM_CACHE_ROOT`, `FLASHINFER_WORKSPACE_BASE` under `config.CACHE`, and `HF_HOME`, with `os.environ.setdefault`, and puts the env's `bin` on PATH;
  - `check_model(records, name) -> None`: `sys.exit` if a record with `kind == "scene"` or `"story"` has a `model` whose part before `/` is not `name`;
  - `write_versions(phase) -> None`: `results/versions_<phase>.json` holding sha256[:16] of prompts.py, calib.py, splits.py, run.py, the paragraph files, scenes.json, scenes_train.json, profiles_pull.json, train/profiles_train.json and train/targets.json, plus model path@revision and the sampling settings;
  - the last line of each phase: `[status] <phase>: <n> calls pending`. 0 means done; otherwise resubmit.
- The batch is 512 (calib's vLLM default). `calib.run` gets `insts={}`, because the kinds scene, story and judge_reply need no instrument. Load the model only if something is pending.

- [ ] **Step 1: Write the failing tests** in `test_run.py`. CPU only; no vllm import.
  - `test_cache_env`: after `set_cache_env()` with a clean environ (monkeypatch), every listed variable starts with `/work/nvme/bbmr/zwang60`.
  - `test_refuses_other_model`: `check_model([{"kind": "scene", "model": "qwen/vllm"}], "olmo3")` raises `SystemExit`.
  - `test_resume_skips_done`: write a jsonl holding one valid record for job `a` and a cut-off second line; `calib.load_records` returns 1 record. Then `calib.run` with a fake `generate` returning `["ok"] * len(part)` over jobs `a` and `b` calls generate only for `b`, and the file ends with one full line per record.
  - `test_dry_run`: `run.py gen --dry-run` (subprocess) prints the counts from Task 1 and one rendered OLMo prompt that ends with `<|im_start|>assistant\n`. It needs only the tokenizer, from `config.OLMO`.
- [ ] **Step 2: Run** `/work/nvme/bbmr/zwang60/envs/vllm/bin/python -m pytest -q test_run.py`. Expected: fail.
- [ ] **Step 3: Implement** `run.py`. Then write the two slurm files:
  - both: account `bbmr-delta-gpu`, partition `gpuA40x4-interactive`, `--time=00:58:00`, `--output=logs/ip_%x-%j.log`, `cd` to interp_pilot, run `/work/nvme/bbmr/zwang60/envs/vllm/bin/python -u run.py <phase>`;
  - gen: 1 GPU, 16 CPUs, 64G;
  - judge: 4 GPUs, 32 CPUs, 240G.
- [ ] **Step 4: Run** the tests, then `run.py gen --dry-run` and `run.py judge --dry-run`. Expected: all pass. The gen counts are 776 story and 24,672 scene calls. The judge reports 0 pending, because there are no replies yet.

### Task 3: A0 report

**Files:**
- Create: `interp_pilot/a0_report.py`
- Test: `interp_pilot/test_a0.py`

**Interfaces:**
- Consumes: `results/a0_story_olmo.jsonl`; `train/targets.json` cells (`cells[d][step][version]["target"]`); the profiles from `splits`.
- Produces: `a0_table(records, profiles, targets) -> dict[(split, domain)] -> {"n", "r", "bias", "mae"}`, computed on the first valid record per profile with `P.parse_judge`. Also `results/a0_report.txt`, which adds the parse rate and `PASS`/`FAIL` per domain at r ≥ 0.80. Splits are reported separately and pooled. Omitted domains are skipped.

- [ ] **Step 1: Write the failing test** `test_a0_table`. Two synthetic profiles with known cells, and records whose outputs are `"O: 10\nC: 20\nE: 30\nA: 40\nN: 50"` and `"O: 90\nC: 80\nE: 70\nA: 60\nN: 50"`. Check n and bias against hand-computed values from the cells' targets. A third, unparsable record is counted in the parse rate and excluded from n.
- [ ] **Step 2: Run** `pytest -q test_a0.py`. Expected: fail.
- [ ] **Step 3: Implement**, with Pearson r from numpy.
- [ ] **Step 4: Run.** Expected: pass.

## Hand-off after Task 3

These are the commands for the user:
1. `cd interp_pilot && mkdir -p logs && sbatch gen.slurm`. Resubmit until the log's last line says `0 calls pending`.
2. `sbatch judge.slurm`, the same way.
3. `python a0_report.py`, then paste `results/a0_report.txt` back.
