# Reading Is Not Acting: Big Five Personas in LLM Agents, from a Single Reply to Ten Days of Interaction

Code and data for the CSE 587 final report by Kyuhyeok Seo and Zihe Wang.

LLM agents in simulations receive a personality in text, and the simulation assumes that they act it out. We test
that assumption with Big Five personas set at target percentiles. LLM judges, who never see the persona, rate the
agent's behavior. The study asks two questions. Does a persona show in what an agent does, not only in its
questionnaire answers? And which way of setting a persona keeps it through long interaction? The code covers three
parts:

| Part | Folder | Report |
|---|---|---|
| Measuring graded persona acting: characters answer everyday scenes, judges rate the replies, the persona text and a BFI-2 self-report | `bigfive_pilot/` | Sec. 3.1-3.4, 5.1-5.2 |
| Fine-tuning OLMo 3 7B to act at the targets: best-of-8 SFT, DPO (two rounds), GRPO, interaction DPO, note-context DPO | `bigfive_pilot/train/` | Sec. 3.5, 5.2 |
| A ten-day interaction protocol: a focal agent lives with a partner agent or alone, writes a nightly note that later prompts include, and answers the same probe scenes every night; plus a memory swap | `drift_pilot/` | Sec. 3.6, 5.3 |

## Layout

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
| `analysis/` | Scripts behind the report's numbers; `make_results.sh` regenerates every summary (see below) |
| `tools/relay/` | Helpers that resubmit hour-long jobs on Delta's interactive GPU partitions until a run is done |
| `mbti_pilot/` | Earlier persona pilot. Still imported for the character shells (`bigfive_pilot/prompts.py`, `drift_pilot/drift.py`) |
| `duo_town/` | Engine of the project's first phase. `drift_pilot/drift.py` runs and replays its conversations through `duo_town/driver.py` |
| `DECISIONS.md` | Dated log of design decisions and results |
| `proposal/` | LaTeX source of the project proposal |
| `archive/` | The rest of the first phase (older roommate-simulator engines, replay viewer, old README and SPEC). Not used by the report |

## Setup

The runs used NCSA Delta (Slurm; A100 and H200 nodes for most jobs, A40 for some calibration runs). Paths to models,
environments and caches are written for that cluster (`/work/nvme/bbmr/kseo1/...`); change `MODELS` and `CACHE` in
`bigfive_pilot/calib.py`, the `PYTHON_BIN` lines of the `.slurm` files, and the `--account` lines to run elsewhere.

- **Inference environment** (characters and judges): Python 3.12 with vLLM 0.32. `calib.py` loads every model through
  `calib.load_vllm` (bf16, `max_model_len` 8192, tensor parallel over the node's GPUs).
- **Training environment**: `bash bigfive_pilot/train/env_setup.sh` builds it on a login node; the exact package set is
  in `bigfive_pilot/train/requirements.lock` (torch 2.13, transformers, TRL, PEFT).
- **Models** (Hugging Face revisions pinned in `calib.REVISIONS`): Qwen3.6-35B-A3B (character and judge), Gemma 4 31B
  (judge), gpt-oss-120b (evaluation-only judge), OLMo 3 7B Instruct (character; LoRA r16/alpha 32 for fine-tuning).

## Data

- Included: personas, scenes, persona paragraphs and their calibration map, daily situations, partner agents, the
  1,000 training personas, and the IPIP-50 items and norms (`bigfive_pilot/data/ipip50.json`, public domain).
- **Not included: `bigfive_pilot/data/bfi2.json`.** The BFI-2 items are copyrighted. `bigfive_pilot/data/SOURCES.md`
  lists where the form, scoring key and norms come from and how the file is built. The self-report and observer-form
  measures need it; `test_methods.py` checks that no BFI-2 item text is written into any created file.
- Not included: model weights and the logged runs (`bigfive_pilot/results/`, `drift_pilot/results/`, several GB), which hold every prompt, reply and rating. All runs resume from these logs, so an interrupted job is simply
  submitted again.

## Reproducing the report

Every job is submitted from its folder (`bigfive_pilot/` or `drift_pilot/`); the variables of each job are documented
at the top of its `.slurm` file. On the interactive partitions a job runs for at most an hour and resumes from its
log, so `tools/relay/drift_chain.sh` (and `lib.sh`) resubmit until the run writes its `.DONE` file.

1. **Calibration and validation (Figure 3, Table 3).** Qwen3.6 characters on the calibration personas, then the
   held-out gate and a seed retest:
   `sbatch calib.slurm` (writes `results/calib.jsonl`), `PROFILES=profiles_gate.json OUT=results/gate.jsonl sbatch calib.slurm`,
   `SEED=1 PROFILES=profiles_gate.json OUT=results/gate_retest.jsonl sbatch calib.slurm`.
2. **Persona formats (Table 4, Figures 1 and 5).** `python3 make_profiles_methods.py`, then the 40 personas in six formats
   for each character model: `PROFILES=profiles_methods.json OUT=results/methods_qwen.jsonl sbatch calib.slurm` and
   `CHARACTER=olmo3 PROFILES=profiles_methods.json OUT=results/methods_olmo3.jsonl sbatch calib.slurm`.
3. **Fine-tuning (Table 5, Figure 5).** Best-of-8 sampling, judging, pair selection and training with
   `train/train.slurm` (`STEPS="gen judge:qwen"`, `"judge:gemma"`, `"select sft"`, `dpo`; examples at the top of the
   file). Round 2 samples from the round-1 model (`MODEL_PATH`). GRPO: `train/grpo.slurm`. Interaction and
   note-context DPO: `train/recover.py build`, then the `rgen` and `rmix` steps of `train.slurm`. Each trained model is
   evaluated like step 2, with its name from `calib.MODELS` as the third field of `RUNS`.
4. **Third judge.** `PHASES=judge:gptoss` on any `calib.slurm` run set; `drift_judge3.slurm` for drift runs and swaps.
5. **Ten-day protocol (Figure 6, Tables 6 and 7).** From `drift_pilot/`, for example the round-2 model:
   `bash ../tools/relay/drift_chain.sh r2 10 "olmo3-7b-pf-dpo-r2:results/long_r2_combo:partners_olmo3_dpo.json:notes-facts,persona-last"`.
   The other sets differ in the model and flags (`persona-both`, `memory-k 3`; see `analysis/make_results.sh`).
6. **Memory swap (Table 8).** `swap.slurm` (example at the top of the file) re-asks the night probes of finished runs
   with the notes replaced.
7. **Prompt-layout and note-style ablations with Qwen3.6 (Table 9).** `drift.slurm` with
   `SETS="qwen:results/nomem::no-memory qwen:results/plast::persona-last qwen:results/nfacts::notes-facts ..."`.
8. **Summaries.** `bash analysis/make_results.sh` (CPU only) writes the text behind every table and figure to
   `analysis/results/`. The comments in the script map each output file to its table or figure.

Table 1 lists the resources and needs no script. Figure 3 is `proposal/figure/curves.pdf`, drawn by
`proposal/make_figure.py` from `proposal/figure/curves.json`, which `proposal/figure_data.py` computes from the
calibration runs. Figures 1, 2, 5 and 6 are drawn in the report's LaTeX source; the numbers in Figures 1, 5 and 6 come
from `analysis/results/` (Figure 1 from `analysis/fig1_default_pull.py`).
Table 2 and Figure 4, the OLMo reading-acting study on 744 personas, are not reproduced by this repository.

## Tests

CPU tests with stub models, run from the folder of each file:
`python3 test_drift.py` (drift_pilot), `python3 test_methods.py` and
`/work/nvme/bbmr/kseo1/envs/vllm/bin/python test_calib.py` (bigfive_pilot), `python3 train/test_pipeline.py` and
`python3 train/test_grpo.py` (bigfive_pilot; the GRPO test re-executes itself in the training environment).
