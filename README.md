<div align="center">

# Do LLM Agents Act Their Personas? <br> Big Five Persona Fidelity from a Single Reply to Ten Days of Interaction

<h3><strong>CSE 587 Final Report, Fall 2026</strong></h3>

Kyuhyeok Seo &emsp; Zihe Wang

The Pennsylvania State University

<a href="#citation"><img src="https://img.shields.io/badge/Report-CSE%20587%20final-b31b1b"></a>
<img src="https://img.shields.io/badge/Python-3.12-blue">
<img src="https://img.shields.io/badge/vLLM-0.32-6f42c1">
<img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c">
<img src="https://img.shields.io/badge/Characters-Qwen3.6%20%7C%20OLMo%203%207B-green">
<img src="https://img.shields.io/badge/Judges-Qwen3.6%20%7C%20Gemma%204%20%7C%20gpt--oss--120b-orange">

</div>

Code and data for the report. LLM agents in simulations receive a personality in text, and the simulation assumes
that they act it out. We test that assumption with Big Five personas set at target percentiles, rated by LLM judges
who never see the persona.
<hr />

## ✨ Highlights

1️⃣ **Reading is not acting.** Careless, rude or anxious characters still tend to act diligent, kind and calm, which is
how the model acts with no persona at all. We call this the *default pull*. In OLMo 3 7B it already appears when the
model reads the persona text, and it grows when the model acts. Questionnaire answers do not show it.<br>
2️⃣ **The fix depends on the model.** For Qwen3.6, text chosen by the behavior it produces reaches a fidelity of
r = .75 and beats four published persona formats. OLMo needs training: two rounds of DPO on judged reply pairs raise
its fidelity from .18 to .70, and a third judge that plays no part in training confirms the gain (.09 to .59).<br>
3️⃣ **Memory costs the persona at once.** Over ten simulated days, the fine-tuned OLMo does not lose its persona day
by day. Fidelity drops once, on the first night its notes enter the prompt, and then stays nearly flat.<br>
4️⃣ **The level is still inside the model, but too weak.** Probes decode the assigned level from OLMo's state before
it replies (r = .73 to .80 in four traits). Adding the persona part of that state once more raises the behavioral gain
from .15 to .26, more than a control persona does, under a decision rule fixed before the run.<br>

<p align="center" width="100%">
  <img src="assets/teaser.png" width="48%">
</p>
<p align="center"><em><b>OLMo 3 7B acts a persona close to its own default</b> (Figure 1). (a) The persona makes Claire
disagreeable and easily upset; her reply is warm and calm. (b) Over 40 held-out personas, characters written as
careless, rude or anxious act almost at the model default, the level OLMo shows with no trait text.</em></p>

> **<p align="justify"> Abstract:** *LLM agents increasingly stand in for people in simulations. Each agent gets a personality in text, and the simulation assumes that the agent acts it out. If it does not, the simulation studies the model rather than the people it represents. Yet this is rarely checked beyond a questionnaire or a single conversation, although simulated agents act and interact for days with memory. Nor have methods for setting a persona been compared under these conditions. We therefore ask three questions. Does a persona show in what an agent does, not only in its questionnaire answers? Which way of setting it works? And does it last through long interaction? We give two LLMs of different sizes Big Five personas at target percentiles in three ways: prompts from prior work, prompts we pick by testing which wording produces the target behavior, and fine-tuning. The agents act in everyday situations, then live ten simulated days with a partner or alone, keeping a daily diary that is added to their later prompts. LLM judges who never see the persona rate the traits shown in the behavior. We find that models struggle to act personalities unlike their own. Careless, rude or anxious characters still tend to act diligent, kind and calm. Questionnaires miss this, because agents answer them by simply following the persona text. The fix depends on the model: careful wording largely fixes it for the larger model, while the smaller model needs fine-tuning. Over ten days, the fine-tuned model's persona does not wear down day by day. Instead, it drops once, as soon as past events enter the prompt, even when those events are another character's. Personas should therefore be tested in interaction, and again once agents have memory.* </p>

# 🚀 News
- [12/2026] 🔥 Final report submitted; the code for every part of the study is in this repository.

## 📑 Contents
- [Overview](#-overview)
- [Results](#-results)
- [What is in this repository](#-what-is-in-this-repository)
- [Layout](#-layout)
- [Setup](#-setup)
- [Data](#-data)
- [Reproducing the report](#-reproducing-the-report)
- [Tests](#-tests)
- [Citation](#citation)

## 🧭 Overview

<p align="center" width="100%">
  <img src="assets/overview.png" width="95%">
</p>
<p align="center"><em><b>A persona can be lost when the model reads it, when it acts it, and when it acts with
memory</b> (Figure 2). (a) A judge rates the persona text; the character model also rates it (reading), answers a
questionnaire (self-report) and acts in scenes that judges rate without seeing the persona (behavior). (b) Each day the
focal character talks with a partner agent or spends the day alone, then writes a note that later prompts show. Each
night it answers held-out probe scenes, which never enter memory.</em></p>

| | Question | Code | Report |
|---|---|---|---|
| **RQ1** | Is the assigned level acted, and is it still inside the model when the reply begins? | `bigfive_pilot/`, `interp_pilot/` | Sec. 5.1 |
| **RQ2** | Which method closes the gap: published prompts, behavior-calibrated text or fine-tuning? | `bigfive_pilot/`, `bigfive_pilot/train/` | Sec. 5.2 |
| **RQ3** | Does the level hold over ten days of interaction with memory? | `drift_pilot/` | Sec. 5.3 |

## 📊 Results

**RQ2: the fix depends on the model.** Fidelity is the correlation between target and judged behavior on the same 40
validation personas (Figure 6, Tables 5 and 6).

<p align="center" width="100%">
  <img src="assets/fix.png" width="60%">
</p>

| Character | Best published format | Calibrated text | DPO round 2 (two judges / third judge) |
|---|---|---|---|
| Qwen3.6-35B-A3B | .66 (adjectives) | **.75** | not trained |
| OLMo 3 7B Instruct | .52 (PersonaLLM) | .18 | **.70** / .59 |

**RQ3: fidelity falls in one step when the first note enters the prompt, then stays nearly flat** (Figure 7). Ten-day
OLMo runs; each night has 120 character-nights (20 personas, 3 conditions, 2 seeds).

<p align="center" width="100%">
  <img src="assets/drop.png" width="60%">
</p>

**RQ1, inside the model: the level is there before the reply, but too weak.** OLMo's replies are pulled more when its
state lies closer to its default (Figure 5). The steering test adds the persona part of OLMo's state (state with trait
text minus state without it) once more after block 20. It ran on the 160 validation personas × 16 scenes with the Qwen
judge, under the rule in `interp_pilot/STEER.md`, which was fixed before the run. Intervals: paired bootstrap over
personas.

<p align="center" width="100%">
  <img src="assets/direction.png" width="60%">
</p>

| Arm (after block 20) | Behavioral gain (95% CI) | Difference from base |
|---|---|---|
| Base model | .150 (.136 to .165) | |
| Persona part of the state × 2 | **.260 (.239 to .282)** | +.110 (.091 to .129) |
| × 3 | .343 (.318 to .368) | +.193 (.169 to .216) |
| × 0 (removed) | .024 (.014 to .034) | −.126 (−.142 to −.109) |
| Control: another persona's part × 2 | .080 (.063 to .098) | −.070 (−.088 to −.052) |

The gain is the slope of the judged level on the target (1 is perfect). Doubling also beats the control by +.180
(.159 to .201), so by the fixed rule behavior *follows* the persona part of the state. The effect comes from
Extraversion, Agreeableness and Conscientiousness. Steering does not remove the default pull: at three times the
dose, low targets in O, C and A are still acted 25 to 43 points too high.

> [!NOTE]
> All judges are LLMs; no person rated the behavior. See the report's Limitations section.

## 📦 What is in this repository

| Part | Folder | Report |
|---|---|---|
| Measuring graded persona acting: characters answer everyday scenes, judges rate the replies, the persona text and a BFI-2 self-report | `bigfive_pilot/` | Sec. 3.1-3.4, 5.1-5.2 |
| Fine-tuning OLMo 3 7B to act at the targets: best-of-8 SFT, DPO (two rounds), GRPO, interaction DPO, note-context DPO | `bigfive_pilot/train/` | Sec. 3.5, 5.2 |
| A ten-day interaction protocol: a focal agent lives with a partner agent or alone, writes a nightly note that later prompts include, and answers the same probe scenes every night; plus a memory swap | `drift_pilot/` | Sec. 3.6, 5.3 |
| OLMo reading versus acting on 744 personas; ridge probes on OLMo's residual stream; the default direction; the steering test | `interp_pilot/` | Sec. 4.3, 5.1 |

## 🗂️ Layout

| Path | Contents |
|---|---|
| `bigfive_pilot/prompts.py` | Persona assembly, scene and judge prompts, BFI-2 and IPIP scoring against human norms |
| `bigfive_pilot/calib.py`, `calib.slurm` | Character and judge runs on a persona set; model registry (`MODELS`, `REVISIONS`, `JUDGES`, `EVAL_JUDGES`) |
| `bigfive_pilot/analyze.py`, `gate.py`, `retest.py`, `pull_compare.py` | Calibration curves, the held-out validation gate, seed retest, default pull across models |
| `bigfive_pilot/methods.py`, `methods_report.py`, `methods.md` | Persona formats (numeric, adjectives, PersonaLLM, BFI-2 statements, no trait text, calibrated) and the fidelity table |
| `bigfive_pilot/judge3_report.py`, `drift_judge3.py`, `drift_judge3.slurm` | The evaluation-only third judge (gpt-oss-120b): validity checks, and ratings of drift runs and memory swaps |
| `bigfive_pilot/train/` | `bon.py` (best-of-n sampling and reply judging), `select.py` (SFT and DPO pairs), `sft.py`, `dpo.py`, `grpo.py`, `awr.py`, `recover.py` (interaction and note-context contexts), `train.slurm`, `grpo.slurm`, `env_setup.sh`, `requirements.lock` |
| `bigfive_pilot/paragraphs_v1/`, `paragraphs_v2/`, `mapping.json` | Persona paragraphs per trait and written step; target percentile to paragraph step (the behavior calibration) |
| `bigfive_pilot/profiles*.json`, `train/profiles_train.json` | Personas: calibration, 40 held-out validation personas, the same 40 in six formats, 1,000 training personas |
| `bigfive_pilot/scenes*.json` | 16 evaluation scenes, 5 held-out scenes, 150 training scenes |
| `drift_pilot/drift.py`, `drift_prompts.py`, `drift.slurm` | The multi-day protocol: conversations, nightly notes, bounded memory, night probes, judges |
| `drift_pilot/drift_report.py`, `swap.py`, `swap.slurm` | Drift tables (signed error, partner pull, solo change); the memory swap |
| `drift_pilot/situations.json`, `solo.json`, `partners*.json` | Daily situations, solo moments, partner agents measured with each character model |
| `interp_pilot/DESIGN.md`, `PLAN.md`, `PLAN2.md`, `STEER.md` | Design, data splits and decision rules of the interpretability study, each written before its runs, with dated user decisions and execution notes |
| `interp_pilot/splits.py`, `run.py`, `gen.slurm`, `judge.slurm`, `labels.py`, `a0_report.py` | Plan 1: OLMo's reading of the persona text, its scene replies and IPIP-50 self-report, the Qwen reply and story judges, and the label tables |
| `interp_pilot/tokval.py`, `positions.py`, `acts.py`, `audit.py`, `probes.py`, `report_a123.py`, `provenance.py` | Plan 2: token-reconstruction check, token positions, residual-stream extraction, text-leakage audit, ridge probes with controls and baselines, the A1-A3 report, identity records for every artifact |
| `interp_pilot/steer.py`, `steer.slurm`, `steer_small.slurm` | The steering test (seven arms, Qwen judge, paired bootstrap, verdict by the fixed rule) |
| `interp_pilot/run_plan2_all.sh`, `relay_check.py` | Relay that runs plan 2 job by job on Delta, with completion and integrity checks |
| `interp_pilot/figures/` | `make_olmo_read_act.py` (Figure 4) and `make_default_direction.py` (Figure 5) |
| `analysis/` | Scripts behind the report's numbers; `make_results.sh` regenerates every summary (see below) |
| `assets/` | Figures shown in this README, cut from the report |
| `tools/relay/` | Helpers that resubmit hour-long jobs on Delta's interactive GPU partitions until a run is done |
| `mbti_pilot/` | Earlier persona pilot. Still imported for the character shells (`bigfive_pilot/prompts.py`, `drift_pilot/drift.py`) |
| `duo_town/` | Engine of the project's first phase. `drift_pilot/drift.py` runs and replays its conversations through `duo_town/driver.py` |
| `DECISIONS.md` | Dated log of design decisions and results |
| `proposal/` | LaTeX source of the project proposal |
| `archive/` | The rest of the first phase (older roommate-simulator engines, replay viewer, old README and SPEC). Not used by the report |

## 🛠️ Setup

The runs used NCSA Delta (Slurm; A100 and H200 nodes for most jobs, A40 for some calibration runs). Paths to models,
environments and caches are written for that cluster (`/work/nvme/bbmr/kseo1/...`; `interp_pilot/config.py` uses
`/work/nvme/bbmr/zwang60/...`); change `MODELS` and `CACHE` in `bigfive_pilot/calib.py`, the paths in
`interp_pilot/config.py`, the `PYTHON_BIN` (or interpreter) lines of the `.slurm` files, and the `--account` lines to
run elsewhere.

- **Inference environment** (characters and judges): Python 3.12 with vLLM 0.32. `calib.py` loads every model through
  `calib.load_vllm` (bf16, `max_model_len` 8192, tensor parallel over the node's GPUs). `interp_pilot` uses the same
  environment; residual-stream extraction and steering run OLMo under Hugging Face Transformers (torch 2.13,
  transformers 5.19).
- **Training environment**: `bash bigfive_pilot/train/env_setup.sh` builds it on a login node; the exact package set is
  in `bigfive_pilot/train/requirements.lock` (torch 2.13, transformers, TRL, PEFT).
- **Models** (Hugging Face revisions pinned in `calib.REVISIONS` and `interp_pilot/config.REVISIONS`): Qwen3.6-35B-A3B
  (character and judge), Gemma 4 31B (judge), gpt-oss-120b (evaluation-only judge), OLMo 3 7B Instruct (character;
  LoRA r16/alpha 32 for fine-tuning).

> [!TIP]
> On Delta, use the 4-GPU partitions (A100x4, A40x4) for `interp_pilot` jobs. In December 2026, several 8-GPU nodes
> came back from a reboot with their GPUs not ready (CUDA error 802).

## 💾 Data

- Included: personas, scenes, persona paragraphs and their calibration map, daily situations, partner agents, the
  1,000 training personas, and the IPIP-50 items and norms (`bigfive_pilot/data/ipip50.json`, public domain).
- **Not included: `bigfive_pilot/data/bfi2.json`.** The BFI-2 items are copyrighted. `bigfive_pilot/data/SOURCES.md`
  lists where the form, scoring key and norms come from and how the file is built. The self-report and observer-form
  measures need it; `test_methods.py` checks that no BFI-2 item text is written into any created file.
- Not included: model weights and the logged runs (`bigfive_pilot/results/`, `drift_pilot/results/`,
  `interp_pilot/results/`, several GB), which hold every prompt, reply, rating and stored state. All runs resume from
  these logs, so an interrupted job is simply submitted again.

## 🔁 Reproducing the report

Every job is submitted from its folder (`bigfive_pilot/`, `drift_pilot/` or `interp_pilot/`); the variables of each
job are documented at the top of its `.slurm` file. On the interactive partitions a job runs for at most an hour and
resumes from its log, so `tools/relay/drift_chain.sh` (and `lib.sh`) resubmit until the run writes its `.DONE` file.

1. **Calibration and validation (Figure 3, Table 4).** Qwen3.6 characters on the calibration personas, then the
   held-out gate and a seed retest:
   `sbatch calib.slurm` (writes `results/calib.jsonl`), `PROFILES=profiles_gate.json OUT=results/gate.jsonl sbatch calib.slurm`,
   `SEED=1 PROFILES=profiles_gate.json OUT=results/gate_retest.jsonl sbatch calib.slurm`.
2. **Persona formats (Table 5, Figures 1 and 6).** `python3 make_profiles_methods.py`, then the 40 personas in six formats
   for each character model: `PROFILES=profiles_methods.json OUT=results/methods_qwen.jsonl sbatch calib.slurm` and
   `CHARACTER=olmo3 PROFILES=profiles_methods.json OUT=results/methods_olmo3.jsonl sbatch calib.slurm`.
3. **Fine-tuning (Table 6, Figure 6).** Best-of-8 sampling, judging, pair selection and training with
   `train/train.slurm` (`STEPS="gen judge:qwen"`, `"judge:gemma"`, `"select sft"`, `dpo`; examples at the top of the
   file). Round 2 samples from the round-1 model (`MODEL_PATH`). GRPO: `train/grpo.slurm`. Interaction and
   note-context DPO: `train/recover.py build`, then the `rgen` and `rmix` steps of `train.slurm`. Each trained model is
   evaluated like step 2, with its name from `calib.MODELS` as the third field of `RUNS`.
4. **Third judge.** `PHASES=judge:gptoss` on any `calib.slurm` run set; `drift_judge3.slurm` for drift runs and swaps.
5. **Ten-day protocol (Figure 7, Tables 7 and 8).** From `drift_pilot/`, for example the round-2 model:
   `bash ../tools/relay/drift_chain.sh r2 10 "olmo3-7b-pf-dpo-r2:results/long_r2_combo:partners_olmo3_dpo.json:notes-facts,persona-last"`.
   The other sets differ in the model and flags (`persona-both`, `memory-k 3`; see `analysis/make_results.sh`).
6. **Memory swap (Table 9).** `swap.slurm` (example at the top of the file) re-asks the night probes of finished runs
   with the notes replaced.
7. **Prompt-layout and note-style ablations with Qwen3.6 (Table 10).** `drift.slurm` with
   `SETS="qwen:results/nomem::no-memory qwen:results/plast::persona-last qwen:results/nfacts::notes-facts ..."`.
8. **Summaries.** `bash analysis/make_results.sh` (CPU only) writes the text behind every table and figure to
   `analysis/results/`. The comments in the script map each output file to its table or figure.
9. **OLMo reading versus acting (Table 2, Figure 4).** From `interp_pilot/` (`DESIGN.md`, `PLAN.md`):
   `sbatch gen.slurm` (OLMo reads every trait text and answers every scene), `PHASE=ipip sbatch gen.slurm` (IPIP-50
   self-report), `sbatch judge.slurm` and `PHASE=qstory sbatch judge.slurm` (Qwen reply and story judges); resubmit
   each until its log ends with `0 calls pending`. Then `python interp_pilot/figures/make_olmo_read_act.py` (CPU).
10. **Probes and the default direction (Table 3, Figure 5).** `PLAN2.md`. `nohup bash run_plan2_all.sh > /dev/null 2>&1 &`
    runs the token check, state extraction and text audit on the login node, one GPU job at a time, and stops at the
    probes gate. After the audit, `nohup bash run_plan2_all.sh --resume-probes <FINGERPRINT> > /dev/null 2>&1 &` runs
    the probes (`220/220 units COMPLETE`). Then `python report_a123.py` and `python figures/make_default_direction.py`
    (CPU). The held-out test personas are never loaded.
11. **Steering test (Sec. 5.1).** `STEER.md`. `sbatch steer.slurm` prepares the vectors, generates seven arms on four
    GPUs, judges and writes `results/steer/report.txt` with the verdict. Generation can also run on single GPUs,
    `sbatch steer_small.slurm 0 1` and `sbatch steer_small.slurm 2 3`; then `steer.slurm` only judges and reports.

Table 1 lists the resources and needs no script. Figure 3 is `proposal/figure/curves.pdf`, drawn by
`proposal/make_figure.py` from `proposal/figure/curves.json`, which `proposal/figure_data.py` computes from the
calibration runs. Figures 1, 2, 6 and 7 are drawn in the report's LaTeX source; the numbers in Figures 1, 6 and 7 come
from `analysis/results/` (Figure 1 from `analysis/fig1_default_pull.py`).

## 🧪 Tests

CPU tests with stub models, run from the folder of each file:
`python3 test_drift.py` (drift_pilot), `python3 test_methods.py` and
`/work/nvme/bbmr/kseo1/envs/vllm/bin/python test_calib.py` (bigfive_pilot), `python3 train/test_pipeline.py` and
`python3 train/test_grpo.py` (bigfive_pilot; the GRPO test re-executes itself in the training environment),
`python -m pytest -q` (interp_pilot; a few tests read the logged runs in `interp_pilot/results/` and stop without them).

<a name="citation"></a>
## 📖 Citation

```bibtex
@misc{seo2026agentsactpersonas,
  title  = {Do {LLM} Agents Act Their Personas? {Big Five} Persona Fidelity from a Single Reply to Ten Days of Interaction},
  author = {Seo, Kyuhyeok and Wang, Zihe},
  year   = {2026},
  note   = {CSE 587 final report, The Pennsylvania State University}
}
```
