> **Archived.** This is the README of the project's first phase, the roommate simulator (October 2026). The final
> report studies persona fidelity instead; see the [top-level README](../README.md). The folders below now live
> under `archive/`. Two stay at the top level because the report's code uses them: `mbti_pilot/` (character shells)
> and `duo_town/` (its `driver.py` runs and replays the multi-day conversations of `drift_pilot/`).

# CSE587 Roommate Simulator

An LLM agent simulation of people sharing an apartment in Bloomfield, Pittsburgh, built for a CSE587 course project. Each character is played by the same open-weight language model, steered only by a written persona and its own memories. The study asks whether characters with more similar personalities are more likely to become a couple, and how a rent-increase notice affects a household. Results describe the behavior of LLM agents, not of people.

The full study design (four roommates, 86 days, personality sampling, assignment table, outcomes) is in [`SPEC.md`](SPEC.md). What this repository runs today is the **two-person pilot**: one man and one woman sharing a two-bedroom apartment for a few days. The pilot is used to check that the simulated days, conversations and relationships look human before the four-person study is built.

## Status (2026-10-13)

| Folder | What it is | Status |
| --- | --- | --- |
| [`duo_town/`](duo_town/) | **Current engine.** Two roommates run the way Generative Agents runs Smallville: characters decide everything themselves from what they perceive, their persona and their memories. Two scenarios: strangers moving in, and a couple of two weeks. | Current; round 2 on the GPU: 7 of 8 runs finished (see [Pilot findings](#pilot-findings-so-far)) |
| [`duo_couple/`](duo_couple/) | `duo_v2` started as a couple, with couple-specific actions (dates, affection, bringing something up, breaking up). | Superseded by `duo_town` |
| [`duo_v2/`](duo_v2/) | Second pilot: Generative Agents' clock (10-second steps), daily plans, memory retrieval and reflection, but actions still chosen from a program menu and every object owned by the program. | Superseded |
| [`duo_pilot/`](duo_pilot/) | First pilot (v1): the move-in weekend with 30-minute ticks and menu-based decisions. [`v2_design/`](duo_pilot/v2_design/) holds the notes on how Smallville works, taken from the paper and its released code. | Superseded |
| [`mbti_pilot/`](mbti_pilot/) | Persona-fidelity pilot: can the character model play a written personality? Personas take a questionnaire three times and answer scenes; a blind judge rates them. A follow-up tests how strongly persona text must be written. Also holds the character shells and persona paragraphs that the duo engines import. | Done (summary in `SPEC.md`, section 17) |
| [`viewer/`](viewer/) | Builds a single HTML page that replays runs as a chat, with plans, private thoughts and texts (`build_v2.py` for the menu engines, `build_town.py` for `duo_town`, `page.py` merges them). | Tool |

The earlier engines are kept for comparison and so that their logged runs (not included here) can still be replayed.

## How the current engine works (`duo_town`)

The design follows Park et al. (2023), *Generative Agents: Interactive Simulacra of Human Behavior*, and its released code. The guiding rule, set after earlier pilots read as un-human: **the program keeps the world; the characters decide what to do in it.**

| Thing | Who decides |
| --- | --- |
| Clock, places, who can perceive what (only the same space; texts reach a phone anywhere) | Program |
| Hunger, thirst, bladder, energy, sleepiness, mood | Program numbers, shown to the character only as feelings in words. They never force an action. |
| What to do, where and for how long; when to eat, sleep or nap; whether to talk, text, or change plans | The character's model |
| Food, money and objects | Described by the model, as in Smallville; not tracked |
| Relationship status | Not program state; measured each night by a private survey |

**One step = 10 game seconds.** In each step:

1. **Plan.** On waking (or arriving), each character writes the rest of the day as schedule lines, `HH:MM-HH:MM | place | what you do | type`. The place is the character's room, the other's room, the kitchen/living room, or `out: <where>`. The type (eat, snack, drink, bathroom, sleep, nap, exercise, work, other) only drives the feelings; a line without a valid type is asked for again. Items of 1 to 3 hours are broken into 5-15 minute steps.
2. **Perceive.** A character notices only what happens in its own space: the other arriving, leaving, or starting something. It also notices its own feelings when they reach a level ("You notice you are getting hungry"). An event it has just perceived is not perceived again.
3. **React.** Only when something new was perceived, the character answers one prompt: keep going, start talking to the other, or stop and do something else now (one new schedule line). It may also send a text. With nothing new, characters follow their plans and no model call is made.
4. **Talk.** A conversation is generated as a whole in one step, at most 16 lines. Each speaker also estimates its pause and speaking time, which set the conversation's length in game time. Smallville then blocks a new chat between the two for 800 steps; round 2 removed that block, and both instead see when they last talked. Afterwards both rewrite the rest of their day, which is how plans agreed in conversation enter their schedules.
5. **Text.** Texts are answered in a thread, after a delay the writer chooses. A reply can also change what the writer does now. When an activity puts the phone in hand (texting, scrolling), the character is asked once whether to text someone, or no one.
6. **Remember and reflect.** Every perceived event, conversation and plan becomes a memory with an importance rating from the character's model. Prompts include the memories retrieved by recency, importance and relevance (bge-m3 embeddings). Reflection runs when the summed importance reaches 150.
7. **Night.** Going to bed is a schedule item. At bedtime the character writes private thoughts and a one-line status (read again the next morning), sets an alarm, and answers three shuffled copies of a private survey.

**Scenarios.**

- `strangers`: Saturday, September 5 to Tuesday, September 8. The two found each other on a roommate-finder app and arrive at different times with their boxes.
- `couple`: Saturday, October 3 to Monday, October 5. The two have been a couple since September 21, with a shared history written by the program and the same facts for both.

Each person's persona also states their usual sleep times, set by job (information only). Each run draws two persona paragraphs per person (how generously they share, and whether they keep score), on top of the fixed personality text for each character. The full list of rules and the reasons for them is in [`duo_town/DESIGN.md`](duo_town/DESIGN.md) and in the "Duo town" section of [`DECISIONS.md`](DECISIONS.md).

**Measures.** Nightly private surveys (liking, romantic interest, trust, comfort, mood, and "what are you and X to each other right now"; the couple scenario adds satisfaction and annoyance). Ratings after conversation lines. Each person's reaction after every conversation. The run report also counts repeated lines, "thanks" in speech, and meals eaten within an hour of a full meal, the problems that earlier pilots showed.

## Pilot findings so far

Round 1 of `duo_town` was stopped partway (its outputs are kept locally, not in this repository) and fixed; round 2 has finished 7 of 8 runs.

| Issue in round 1 | Source | Round 2 |
| --- | --- | --- |
| A third of meals did not count (no type, or typed `other`), so people felt starving after lunch | Program and prompt | Fixed: meals are typed `eat`; the remaining `other` lines are cooking, setting the table or dishes |
| One-line remarks and questions that could not be answered while the chat block was on | Program (Smallville's 800-step block) | Block removed |
| No texts in 8 runs | Program: no moment where texting was the question | 10 to 38 texts per run |
| Waking at 3-4 am and going back to bed counted as a second night | Program bookkeeping | Fixed |

Still open after round 2:

- **Stranger conversations end after two lines.** The person replying ends every exchange ("keep this brief"); three of the four characters are written as strongly introverted. The cause (persona, the speech instructions, or how the continue question is asked) is not yet separated.
- **The couple's talk-plan loop.** After every talk both rewrite their plans and restart what they were doing, the other perceives the restart, and they talk again; one run had 36 conversations starting within 10 minutes of the previous one. The banter reads naturally but costs many calls.
- **Early nights.** Bedtimes stay at 22:00-23:00 and natural waking at 5:00-6:00, despite the sleep-habit line; the program's sleepiness curve and a 7-8 hour sleep need produce this cycle.

## Model

- Characters: `Qwen/Qwen3.6-35B-A3B` (revision 995ad96), thinking mode off, temperature 0.7, top_p 0.8, top_k 20, with Hugging Face transformers on 4 GPUs.
- Memory embeddings: `BAAI/bge-m3` (revision 5617a9f).
- Every model call is logged with its prompt and output, so a run can be replayed exactly.

## Running

Requirements:

- Python 3.11 or newer. The engines and their tests use only the standard library.
- GPU runs also need PyTorch and transformers, plus local copies of the two models.

**Tests (no GPU, no model).** Each engine has a deterministic stand-in model (`stub.py`). The tests check that runs are byte-identical for a seed, that an interrupted run resumes to the same end, run-wide invariants, and one rule each.

```bash
cd duo_town
python -m pytest test_town.py      # 16 tests; or call each test_* function directly
```

**A GPU run.** `run_town.py` runs both scenarios × 2 pairs × 2 seeds (8 runs) in lockstep and batches their model calls:

```bash
cd duo_town
python run_town.py --part sims --batch 16
```

The scripts were written for NCSA Delta. Before running elsewhere, change:

- the model paths: `MODEL_DIR` in `mbti_pilot/run_pilot.py` and `BGE_M3` in `duo_town/world.py`;
- the account and partition in `duo_town/run_town.slurm`.

The jobs on Delta are 1-hour interactive jobs. Every batch of calls is logged as it finishes, so a job that times out is simply resubmitted and continues from the log.

**Outputs.** Each run writes these files to `duo_town/results/<scenario>_<pair>_s<seed>/`:

- `llm_calls.jsonl`: every prompt and output;
- `events.jsonl`: everything that happened;
- `state.csv`: body and place every 5 minutes;
- `transcript.md`: a readable account of the run;
- `versions.json`: code hashes, model and sampling.

`results/report.md` summarizes all runs. Run outputs are not included in this repository.

**Reproducibility.** Every random draw comes from a generator seeded by the run seed and what it is for. With the stand-in model, the same seed gives the same event log. With the real model, a run is reproduced by replaying `llm_calls.jsonl`, not by generating again. If a prompt template changes, the replay stops, so a logged run is never silently mixed with new code.

## Documents

- [`SPEC.md`](SPEC.md): the full build spec for the four-person study, its open team decisions (D1-D26) and the persona pilot results.
- [`DECISIONS.md`](DECISIONS.md): every small design choice made while building, with its reason.
- Each engine folder has a `DESIGN.md` describing that version.

## Notes

- All characters, places and events are fictional. Results describe LLM agent behavior only.
- The code, the persona text and the documentation were written with the help of Claude (Anthropic).
- Reference: Park, O'Brien, Cai, Morris, Liang, Bernstein (2023). Generative Agents: Interactive Simulacra of Human Behavior. UIST '23. arXiv:2304.03442.
