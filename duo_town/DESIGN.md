# Duo town: the two-person simulation rebuilt the way Generative Agents runs Smallville

User decision, 2026-10-11, after round 1 of the couple pilot read as un-human: characters decide for themselves what they do, when they eat, sleep or text, and what they say, from what they perceive in their own space, their persona and their own past. The program stops choosing for them: no menus, no invitations as program objects, no cooldowns of our own, no forced eating, sleeping or bathroom trips. It keeps time, places, who can perceive what, the body as feelings, and the measurements. Facts about Smallville are from the paper and its released code (`../duo_pilot/v2_design/town_research.json`); kept from v2 are the 10-second step, memory and retrieval, reflection, daily plans and decomposition, whole conversations with model-estimated pauses and speaking time, text threads, the sleep feelings, the giving-style persona and the couple-stage persona.

## Who decides what

| Thing | Who |
| --- | --- |
| Clock, places, who perceives what (same space only; texts reach the phone anywhere) | Program |
| Hunger, thirst, bladder, energy, sleepiness, mood | Program numbers, shown only as feelings in words; they never force an action (user: "keep them as feelings, not rules") |
| What to do, where, for how long; when to eat, sleep, nap; whether to talk, text, or change plans | Character model (daily plan, decomposition, reactions) |
| Food, deliveries, money, objects | Described by the model, as in Smallville; not tracked (user) |
| Relationship status | Not program state; measured each night by the survey |
| Ratings, surveys, closing reactions | Character model, private, measurement only |

## The step (10 game seconds; Smallville's perceive, retrieve, plan/react, reflect, execute)

1. Waking, the calendar (arrivals, family texts and calls) and texts arriving.
2. Each awake person whose current action has ended takes the next one from their schedule. Schedule items are free text with a place and a type: `HH:MM-HH:MM | place | what you do | type`, where place is your room, the kitchen/living room, or `out: <where>`, and type is one of eat, snack, drink, bathroom, sleep, nap, exercise, work, other (the type only drives the feelings). An item of an hour or more is decomposed into 5-15 minute steps when it starts (Smallville).
3. Perception, same space only: the other arriving or leaving, the other starting something (their own description), and one's own feelings crossing a level (getting hungry, very sleepy). Each perceived event is a memory with a model-rated importance, and is perceived once (Smallville's retention).
4. Reaction (the paper's single question, "should X react, and how"): when something new was perceived, the person answers one prompt: keep going, talk to the other (first line), or do something else now (one schedule line); optionally a text. Talk follows Smallville's gates (not while either is talking or asleep) without its 800-step buffer (round 2); when the two last talked is shown instead. Nothing new perceived means no prompt: people follow their plans.
5. Conversation: the whole talk is generated in one step (Smallville), at most 16 lines, with v2's model-estimated pauses and speaking time setting its length. Afterwards both write a closing reaction (measurement) and their remaining schedule is revised (Smallville rewrites the schedule around the chat).
6. Texts: written when a person decides to (reaction or plan); answered in a thread when read, after the reply delay the writer chooses (v2).
7. Reflection at an importance sum of 150; nightly thoughts and surveys when the night's sleep begins.

## Days and sleep

The day's plan is written on waking (day 1: on arrival or at the start) and includes when to go to bed and when to get up; sleep is a schedule item, so it ends when the person planned. Sleepiness, hunger and the rest appear as feelings in every prompt and as perceived events when they cross a level, so a tired person can choose an early night, but nothing makes them. Fixed obligations (work, school) are shown in the plan prompt as already fixed; skipping one is the character's choice, as in Smallville.

## Scenarios

- `strangers`: v2's move-in (Sat Sep 5 - Tue Sep 8, arrivals, pre-move-in chat, move-in facts, unpacking as a plan activity).
- `couple`: the couple pilot's start (Sat Oct 3 - Mon Oct 5, history, closeness and couple-stage romance paragraphs; caring for the other while keeping one's own needs is a disposition in the persona).

## Measures

Nightly surveys (liking, romantic interest, trust, comfort, mood, plus "what are you and X to each other right now": strangers, roommates, friends, dating, a couple; the couple scenario adds satisfaction and annoyance), sampled ratings after utterances, closing reactions.

## Rules set while building (2026-10-11; details in DECISIONS.md, duo town section)

- Kept from the town: same-space perception with retention 5, reaction only on something new, whole conversations of at most 16 lines, schedule revision after every talk, decomposition of 1-3 hour items, plans as memories. Dropped: the 23:00 no-chat gate.
- Reaction prompt (`prompts.react`): THOUGHT, REACT (continue / talk / change; talk whenever both are free in one place), SAY, TAKES, NOW (one schedule line starting now), MESSAGE. Text replies may carry NOW too.
- Plan prompt (`prompts.plan`): TODAY, then `HH:MM-HH:MM | place | what you do | type` from now until bed, with the day's fixed items shown as information. The last line is going to bed; the nightly call sets the alarm.
- Nothing is forced by the body; only the run end puts anyone still up to bed.

## Running

Both scenarios x 2 pairs x 2 seeds = 8 runs in lockstep, one job script, results in `duo_town/results/`:

```bash
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project
RELAY=/scratch/bbmr/zwang60/w2v_video/IST574/slurm/relay_until_done.sh
MAX_JOBS=40 nohup bash $RELAY gpuA40x4-interactive $PWD/duo_town/run_town.slurm $PWD/duo_town/results/sims.DONE > duo_town/relay_sims.log 2>&1 &
```

Tests: `test_town.py` (16 tests, stub models). There is no pytest on the login node; call each `test_*` function.

## Round 2 (2026-10-11)

Round 1 (`results_r1/`, code in `results_r1/code/`) was stopped by the user partway (couple runs at day 2 of 3, stranger runs at day 3 of 4). Its couple conversations read like a couple, with no parse failures, but:

| Round-1 problem | Source | Round-2 change |
| --- | --- | --- |
| A third of meals did not count (42 meal lines had no type, 40 were typed other), so people felt starving after lunch | Program and prompt: the parser accepted lines without a type, and the prompt never said what a type is | Every schedule line must end with a valid type, or the reply is asked again; the prompt says "eat whenever you have a meal during it, even while doing something else" |
| 29 one-line remarks while the 800-step buffer blocked talk; 7 of them questions that could not be answered | Program (the town's buffer, kept in round 1) | Buffer removed (user); "You last talked with X at HH:MM (N minutes ago)" is shown; the report counts talks that start within 10 minutes of the last one ending |
| All 17 stranger conversations ended after 2 lines | Prompt: "Most people are polite but brief" in the strangers' speech line; 11% of strangers' thoughts echoed brief/polite, 2% of the couple's | Line removed |
| No texts in 8 runs (MESSAGE was none 457 of 462 times) | Program: no moment in the loop where texting is the question; plans said "texting friends" but nothing turned that into a text | An activity whose words mention texting, messaging or the phone asks once, at its start, whether to text someone (or no one) |
| Waking at 3-4 am and going back to bed counted as a second night (extra nightly call and survey) | Program bookkeeping | A sleep within 3 hours of waking from the night continues it: it ends with its schedule item, with no nightly call |
| Bedtimes 20-23 h, written into plans hours before any sleepiness, and natural waking at 4-5 am | The model's default schedule, with no habit in the persona | Each shell gets its usual sleep times by job (world.SLEEP_HABIT); information only |

Also seen, not changed: on Sunday, round-1 Ethan planned to "ride to work" (he has no Sunday work), and on day 3 he introduced himself again ("I'm Ethan"); his retrieved memories held plans and a reflection but not the first meeting.
