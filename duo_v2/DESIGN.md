# Duo pilot v2: the town's time, plans, memory and events

v2 keeps everything v1 decided about bodies, mood, food, privacy and measurement, and replaces how time, daily plans, memory and events work with the mechanisms of Generative Agents (Park et al. 2023), as the user decided on 2026-10-10. Facts about the town come from the paper and its released code; quotes and sources are in `../duo_pilot/v2_design/town_research.json`. v1 stays unchanged in `../duo_pilot/` so its queued jobs still replay.

## Who decides what

| Thing | Who | How it reaches state |
| --- | --- | --- |
| Time, place, body (hunger, thirst, bladder, energy), mood dynamics, taste, inventory, every object's state | Program | Directly (user decision: object state is program-owned) |
| How each person gives and keeps score (generosity, scorekeeping) | Program draw per person and run | Two frozen persona paragraphs (world.GIVING); none in controls and probes |
| What to do now, what to say, private reactions (THOUGHT, INNER) | Character model | Chosen from a menu of what is possible now; the program checks and applies it |
| The day's plan, its revisions, and the steps of a long activity | Character model | Plan items must name menu activities; the program fits them around fixed items |
| How long a pause is (PAUSE) and how long a line takes to say (TAKES); when a text is sent (REPLY_IN) | Character model (user decision) | Clamped: PAUSE 0-60 s, TAKES 0.5-2x the word-count time at 170 words a minute, REPLY_IN 0-240 min; raw and applied values logged |
| Importance of each memory (1-10) | Character model, with its persona first (town prompt) | Used for retrieval and the reflection trigger |
| Reflections, nightly thoughts, STATUS, wake time | Character model | Memory nodes; WAKE clamped (below) |
| Ratings, surveys, closing reactions | Character model | Logged only; the closing MOOD is applied x3, capped at +-10 a day |
| Memory vectors | bge-m3 (on disk) | Logged with the model calls, so a replay never recomputes them |

## Time

- One step is 10 game seconds, the town's only time setting (`sec_per_step = 10`). Game time has no link to the wall clock; the paper's "one second real time is one minute game time" is an observed speed, which its own 25-agent run did not reach.
- v1's per-30-minute body rates are applied per step times 10/1800; mood relaxes toward the morning value by 1 - 0.9^(1/180) per step.
- Days 1-4 (Sat Sep 5 to Tue Sep 8). Day 3 is Labor Day. Day 4 is a work day: Ethan works from home 8:00-12:00 and 13:00-17:00, Megan 9:00-12:00 and 13:00-17:30, Claire teaches 6:45-16:00 out, Owen works a shift 6:30-20:00 out (assumed; his rota is generated in M0). Whoever is at work at 12:00 eats lunch there. Day 2 keeps v1's fixed blocks and family contacts.
- Sleep (user, 2026-10-10): there is no set bedtime. A program sleep pressure (+1 an hour awake, -2 an hour asleep) plus a daily rhythm (sleepiest at 4:00, least at 16:00) is shown as "a bit sleepy", "sleepy" or "very sleepy". Sleep is on the menu in one's own room when a bit sleepy or tired and at least 3 hours after the last sleep. From 20:00 to 6:00 it is the night's sleep: it lasts the person's need (7-8 h, drawn per person) unless the alarm they set in the nightly call rings first; that call shows the next day's obligations, and one that starts while they sleep is missed. Otherwise it is a nap: until the pressure is gone (at most 2 hours) or its alarm. Woken short of the need: 10 less morning energy per missing hour. At sleepiness 20 a person falls asleep; anyone up all night goes to bed at 6:00. Example: up at 8:00, sleepy at 22:45; a nap 15:00-17:00 puts sleepiness off until about 2:30. A work block interrupted by something else resumes when that ends. Sleep quality loses 4 points per hour under 7.5 hours. Bed is from 21:30 by choice, 23:30 at the latest.

## Conversation timing

The town generates a whole conversation inside one step and sets its length from the transcript's character count; it has no per-line timing. v2 also generates a conversation as a whole (the world is frozen meanwhile), but its length is the sum of each speaker's PAUSE and TAKES. Both people count as talking for that long, then are asked what they do next. A pause of 3 s or more is shown to the listener ("after a pause"; 10 s or more, "after a long pause"). A conversation ends when someone says CONTINUE: no, after two silent turns, or at 30 lines.

Texts: the reply is written when the text is read and sent REPLY_IN minutes later; an ACCEPT in it counts when it arrives; an empty text is no reply. The two keep one open thread (a new text joins it), which closes at CONTINUE: no or 30 lines; only a text that opens a thread or carries an invitation prompts a decision. A 'now' plan agreed in a talk starts when the talk ends.

## Plans (town: daily plan, schedule, decomposition, re-planning)

- At waking (day 1: at arrival) one call writes the day in broad strokes (TODAY) and a timed schedule of menu activities (`HH:MM-HH:MM | ACTIVITY | DETAIL`; unknown activities become "other"). The town's two retrieval focal points ("my plan for today", "important recent events") supply the memories.
- The program drops past items, rounds to 5 minutes, makes overlapping items follow each other, and cuts the model's items around fixed obligations and agreed invitations. The plan is stored as a memory (importance 5, as in the town) and shown in every prompt (now, next two).
- Menu options within each action, and the ALSO list, are shown in a fresh seeded order at every decision ('continue' first): v1 picked the first-listed free-time option 80% of the time.
- At an item's time: free time, unpacking, a nap, exercise and shopping start automatically if the body and mood allow; food, invitations, bed and "other" ask the character with the item shown. A self-chosen activity still running makes the item wait; an item whose time passes is missed. Not following the plan, or missing an item, triggers a revision (the same call, "revise the rest of it"), at most once an hour.
- Activities of 1-3 hours are broken by the model into steps in 5-minute increments (the town's decomposition). Steps are narration, shown only to the person doing them (they are written in that person's private voice); the other sees the activity.
- Reactions use the decision prompt with "continue" first, instead of the town's separate yes/no call (which has a likely always-"yes" parse bug).

## Memory (town)

- One stream per character: seeds (the pre-move-in chat and move-in facts, fixed text at arrival), observations (program templates), own thoughts, one node per conversation (one's own view with one's own private reactions), plans, reflections.
- Retrieval is the paper's formula: recency (0.995 per game hour since last retrieved) + importance + relevance (bge-m3 cosine), each min-max normalized, equal weights. The released code differs (weights 0.5/3/2, a rank-based recency in which the oldest memory scores highest) and is not copied. README 8 additions: 12 memories, the 6 newest observations always, at most 3 reflections. Ratings, surveys and closings retrieve without updating last-access times.
- Reflection: when the importance of new memories since the last reflection sums to 150 (paper), the model asks 3 questions about the recent statements, then writes up to 5 insights per question, each citing its evidence. At bedtime it also writes up to 3 thoughts, a line about the roommate, a STATUS line (the town's "currently", shown the next morning) and WAKE.

## Events (town)

Seed memories at arrival, the program's fixed obligations and family contacts, and whatever the characters' plans and conversations produce. No "inner voice" or other experimenter input during a run. Object states never come from a model.

## Cost (stub estimate; real numbers unknown until the first run)

About 1,700 model calls per 4-day run with the stub before the sleep change (range 1,100-2,400; a one-day control 280-400), about 60% of them short importance ratings, plus a similar number of embedding requests. With the sleep change the stub runs take 2,700-3,800, because the stub almost never chooses to sleep and stays up until it falls asleep (about 1:45); a model that goes to bed when sleepy should land in between. The stub never follows its plans, so plan revisions (about 8 a person-day) are an upper bound.

## Tests

`test_v2.py` (39 tests, stub models): byte-identical runs, resume from a cut log with logged vectors, privacy, body rates per step equal v1 per tick, activities end on time, needs re-asked hourly, morning mood grid and short sleep, taste, the conversation clock and clamps, delayed text replies, paper retrieval and reflection, plan parsing and fitting, wake clamps, a work day out, the v1 regressions, and invariants over whole runs, plus one test per bug fixed in the 2026-10-10 review. Run without pytest: call each `test_*` function (see the runner in the session notes).

## Running

Probes first (C35), then the simulation. The sims relay waits for `probes.DONE`, so only one part writes to `results/` at a time (the relay reads progress from that folder, and a crashing part would otherwise look like progress while the other one runs):

```bash
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project
RELAY=/scratch/bbmr/zwang60/w2v_video/IST574/slurm/relay_until_done.sh
DUO_PART=probes nohup bash $RELAY gpuA100x8-interactive $PWD/duo_v2/run_v2.slurm $PWD/duo_v2/results/probes.DONE > duo_v2/relay_probes.log 2>&1 &
DUO_PART=sims MAX_JOBS=30 nohup bash $RELAY gpuA100x8-interactive $PWD/duo_v2/run_v2.slurm $PWD/duo_v2/results/sims.DONE $PWD/duo_v2/results/probes.DONE > duo_v2/relay_sims.log 2>&1 &
```
