# Duo pilot v2: the town's time, plans, memory and events

Status: this is a design only. Nothing has been changed. Evidence labels used throughout:
- **confirmed**: read in code, a log, or on disk.
- **likely**: inferred from code that was read.
- **estimate**: arithmetic resting on stated assumptions.
- **unknown**: not measured yet.

## 0. Summary

- **Time.** "The same time as the town" can only mean **10 game seconds per step**. That is the town's one time setting (`sec_per_step = 10` in both base `meta.json` files, added to `curr_time` after every step; confirmed).
  - The paper's "one second real time is one minute game time" (1 real minute ≈ 1 game hour) describes how fast the sequential code happened to run. It is not a parameter. No downloaded file reads the wall clock (likely), and the paper's own 25-agent run took "multiple days" for 2 game days.
  - Agents never see the wall clock, so it cannot change their behavior. **Set the 10-s step. Log the real-to-game ratio as a measurement and never enforce it.**
- **Engine.**
  - Fixed 10-s steps, as in the town.
  - Body rates are the reviewed per-30-minute numbers divided by 180.
  - An action ends when `t >= end`.
  - A character is prompted only when a trigger fires. There is no prompt every step and no hourly prompt.
- **Conversation timing.**
  - The town has none. It generates the whole dialogue inside one step and sets the length from character count, about 240 characters per game minute.
  - Normal speech (about 150 words per minute, gaps of about 0.2 s) takes less than one 10-s step.
  - Recommendation: the program computes speaking time from word count. The listener's model chooses its PAUSE from labeled options in the call it already makes. Text replies get a model-chosen SEND_IN. This adds no calls.
  - The user's version, where the model also estimates speaking time, runs through the same validation. A small probe decides between the two.
- **Planning.**
  - One morning plan call per character-day, merging the town's daily plan and hourly schedule. Its items must be menu activities.
  - The program breaks items into actions, checks them, inserts fixed obligations and agreed plans, and moves items after reactions.
  - Reactions are folded into the existing decision prompt.
- **Memory.**
  - A town-style memory stream: observations written by the program, the character's own INNER, plans, and reflections with evidence.
  - Retrieval uses the paper's formula, **not** the released code. The code's recency score is inverted and its weights are 0.5/3/2.
  - Embeddings come from bge-m3, with a logged cache.
  - Importance is a hybrid of a fixed table and model scores.
  - Reflections fire on an importance sum and again at night.
- **Cost.** About **77 model calls per character-day** (range 47–129). v1 under the stub makes 38–61. A literal port of the town would make about 250–300, or 750+ with its location, object and emoji calls.

## 1. Goal, method, expected effect

- **Goal.**
  - Days follow a coherent plan, as in the town, instead of a prompt every hour.
  - Characters remember across the day and across days through retrieval, instead of an ever-growing history.
  - Conversations take realistic game time.
  - All of this keeps every standing requirement: needs and mood as numbers shown only as words, the model's own choice to eat or skip food, taste draws, the morning-mood formula, INNER before every line, a separate rating call per line, privacy, and 2 bedrooms with 2 bathrooms.
- **Method.** Port only the town mechanisms the user named (events, schedules, memory, time), adapted to a program-owned state and a validated menu. Do not port the parts that act on a tile map (sector/arena/object choice, pathing, emoji) or let a model write object states.
- **Expected effect (hypotheses to check in transcripts and logs).**
  - Fewer redundant decisions. The paper's Klaus "would eat lunch at 12 pm, but then again at 12:30 pm and 1 pm" until plans were added.
  - Reactions within 10 s instead of within a 30-minute tick.
  - Shorter prompts: retrieval bounded to about 3k tokens, instead of a history of up to 24,000 characters (`sim.BUDGET`).
  - Conversations of realistic length.

## (a) What "the same time as the town" can mean

| Candidate | What the town actually has | Can it shape behavior? |
| --- | --- | --- |
| Game time per step | `sec_per_step: 10`; `self.curr_time += timedelta(seconds=self.sec_per_step)` after each step; README "One game step represents 10 seconds in the game." (confirmed) | **Yes.** It sets how soon an agent perceives and reacts (perceive runs every step), the grain of durations (minutes; 5-minute subtasks), walking (1 tile per step) and cooldowns (800 steps ≈ 2.2 h). Two code paths assume exactly 10 s: the HH:MM:SS equality in `act_check_finished`, and `curr_time + 10 s == chatting_end_time` in `reflect.py` (likely) |
| Wall-clock ratio | Paper Appendix A: "runs sequentially in roughly real-time game time (where one second real time is one minute game time)". No setting exists. The backend waits for `environment/<step>.json` from the browser and sleeps only 0.1 s per loop (confirmed). §8.2: 25 agents for two game days were "taking multiple days to complete", which means at least about 60 real s per game minute (likely) | **No.** Agents never read the wall clock, so no prompt or state can depend on it. In the town it was a result of LLM latency |

**What to set:** `STEP_S = 10` game seconds, a 10-s grid for every scheduled time, and clock times shown to agents at minute resolution.
- Do not pace to wall time. Pacing would only add idle waiting when the run is fast, and cannot be honored when it is slow.
- Each run logs `game_seconds_per_real_second`.
- For us, one world sharing the GPU with 7 others is estimated at 1 real minute ≈ 15–60 game minutes (estimate; section i). This is close to the paper's 1:60 by coincidence, not by design.

The user's wording ("in the town, one real minute is how much simulated time") is therefore answered: the paper says about one game hour, but nothing enforces it, and it does not affect agents. What does affect them is 10 s per step.

## (b) Engine time model

**Fixed 10-s steps, as in the town (recommended), not an event queue.**
- An event queue on a 10-s grid would be equivalent only if every trigger time, including need-threshold crossings and the exponential mood relaxation, were computed analytically. That is more code with no change in behavior.
- Fixed steps cost very little:
  - duo: 2 people × 8,640 steps × 2 days ≈ 35k person-steps;
  - main study: 4 × 743,040 steps ≈ 3M person-steps (estimate: about a minute of Python);
  - in both cases, negligible next to model calls.
- Model calls are not tied to steps. As in the town, almost all steps make no call.

**Order within a step.** This is v1's per-tick order (`Sim.tick`) applied per step:
1. Program events due at this step: arrivals; deliveries; calendar events and family contacts; plan-item starts; fluid reaching the bladder (+60 and +90 min after a drink, per C08); coffee crash (+60 min).
2. Perception: the program writes this step's witnessed events into each character's memory as template observations, using v1's visibility logic (`hear`, `around`, front-door rules).
3. Trigger check. This gives the set of characters to prompt, at most one decision each per step.
4. Decisions from one snapshot. When two decide in the same step, the seeded order breaks ties, keyed `(seed, "order", day, step)` (README 7.3 steps 3–5).
5. Resolve in order: ALSO first, then the main actions (C01).
6. Conversation turns due at this step, in order (see c).
7. Body update for 10 s.
8. Activities with `t >= end` finish. This uses `>=`, not the town's exact string match.
9. Message delivery, invitation expiry, bedtime calls.
10. State rows every 30 game minutes, so `report.py` keeps working; events are logged as they happen.

**How body dynamics scale.**
- `world.py`'s reviewed per-30-minute numbers remain the only source. Each step applies 1/180 of them:
  - hunger awake +5/180, asleep +0.5/180;
  - thirst +5/180 and +1.5/180;
  - bladder +4/180 and +2/180;
  - energy, by activity, `ENERGY[...]`/180;
  - exercise extras per active step.
- Mood relaxation toward the morning mood: factor `0.9 ** (1/180)` per step instead of 0.10 per tick.
- Need penalties (−2 or −3 per tick while a condition holds) become −2/180 or −3/180 per step.
- Exercise mood is still applied when the exercise ends, capped at 8.
- `sleep_quality` and `morning_mood` are unchanged. They are computed at bedtime and at waking, from the fixed obligations only, so a model's plan cannot change morning mood. Night noise counts noisy steps / 180.
- Regression test: 180 steps reproduce v1's per-tick deltas for every activity kind.

**Durations.**
- Activities last whole seconds on the 10-s grid. The defaults are v1's tick counts × 1,800 s (reviewed values):
  - eating a home meal: 30 min;
  - grocery: 90 min;
  - run: 60 min;
  - rest items: 30–90 min.
- A plan item may set its own length within [0.5×, 2×] of the typical length, rounded down to 5 minutes (the town's grain).
- ALSO quick actions (drink, bathroom, snack) take no game time, as in v1 (default).
- Moving between a room and the common space takes 1 step.

**Daily schedule on the grid.** A plan item `HH:MM–HH:MM` becomes a start step and an end step. Its start is a due program event (step 1 above). The mapping to actions is in (d).

**What prompts a character.** This is the town's perceive → react gate, adapted.

The hard gates come first, as in the town's `lets_talk`:
- never while asleep;
- never inside a conversation (turn prompts only);
- never on a call;
- when out, only for a text or an invitation (C04).

After the gates, a character is prompted when any of these happens:
1. Its action ends and no plan item starts automatically.
2. A plan item starts that needs a choice (food, dish, invitation, an unmapped intention) or is blocked.
3. A perceived event addresses it or changes its company:
   - the other speaks to it;
   - the other texts or invites it;
   - the other enters or leaves its space.

   Presence events wake a character at most once per 10 game minutes (default; a refractory period like the town's `retention` and chat buffer). Direct address, texts and invitations always wake.
4. A need crosses a threshold: `check_needs`, once per crossing, re-armed after moving back by 10 (C19).
5. A calendar event or family contact.
6. Waking up or arriving: the plan call.

The hourly rule (`self.t - p.last_prompt >= 2`, README 7.3(c)) is dropped. Plans and action ends replace it, and every action end already prompts unless the next plan item starts by itself.

## (c) Conversation timing

**What the town does** (confirmed):
- The whole dialogue (`agent_chat_v2`, up to 8 rounds or 16 utterances) is generated inside one 10-s step, all at the same timestamp.
- The utterance prompt asks only for the line and an end flag.
- Length is `ceil(int(len(transcript_chars)/8)/30)` minutes, names included. That is about 240 characters per minute, roughly 40 words per minute, about 3–4× slower than speech. The constants are undocumented.
- **No speaking time, listening time or reply latency is modeled.** The user's idea is new, not the town's.

**Human reference values** (from memory; verify before freezing):
- Conversational English runs at about 150 words per minute.
- Gaps between turns are typically about 0.2 s. Stivers et al. 2009, PNAS (10 languages) report means from near 0 to under 0.5 s by language.

**Consequence at a 10-s step.**
- A 15-word line takes about 6 s and a normal gap about 0.2 s, so both fit in one step.
- Per-line timing changes state only through three channels:
  1. Total length, which affects body dynamics, plan displacement and bedtime.
  2. Long silences, which are social signals.
  3. Interleaving with due events: a text arrives, food finishes cooking, a call comes in, a need crosses a threshold.
- So each conversation keeps an **exact sub-step clock**:
  - turn start = previous start + speaking time + pause;
  - before each turn, the world is advanced to that turn's step, so due events land between lines and appear in the next speaker's prompt (body words, "your food is ready", a text);
  - the end time is the exact sum, rounded to the grid only when the world resumes.
- Worked example: 12 lines of about 12 words each.
  - Words/rate plus gaps: about 61 s.
  - Town formula: about 800 characters → int(800/8) = 100 → ceil(100/30) = 4 min.
  - Rounding each turn up to a whole step would give 2 min, so it is not done.

**Options.**

| Option | Speaking time | Reply pause | Effect |
| --- | --- | --- | --- |
| A (user's proposal) | Model writes `TAKES: <seconds>` | Model writes `PAUSE: <seconds>` | Both are model numbers. The program clamps them (TAKES to [0.5×, 2×] of the word-count time; PAUSE to [0, 60] s). Risk: round-number and anchoring estimates (hypothesis), and noise on a quantity the program can compute |
| **B (recommended)** | Program: words / (150 wpm), at least 0.6 s | Model chooses `PAUSE:` from right away / after a moment / after a few seconds / after a long pause. The program maps these to 0.3 / 1 / 4 / 12 s (defaults) | The pause is a character choice (hesitation, eagerness), which fits "models only choose". Speaking time is a fact of the words. No extra calls |
| C (town) | Whole conversation from character count | none | No interleaving, and about 4× too long |
| D (v1) | none (a conversation fills ticks, 6 utterances per tick) | none | Tick-bound |

**How a model-chosen duration enters state without breaking "the program owns state".**
1. It is a named field of a call the program already makes (the turn call). Its order is INNER, then PAUSE, then SAY, then CONTINUE: react, decide how soon to answer, answer.
2. The program parses the field (a label, or a number under A), checks it against a range, and writes **its own applied value** into the conversation clock. The raw text never touches state.
3. Raw and applied values are logged on the utterance event (`pause_raw`, `pause_s`, `speak_s`, `start_s`).
4. Replay reproduces the clock exactly from `llm_calls.jsonl`, and scripted tests set the field through the stub.
5. An unparsable field gets one re-ask (C29), then the fallback: "right away" and the word-count time.

This is the README 7.4 pattern ("DETAIL: ... ticks=3; ... return=21:00", and `leave` "away until stated return (1–8 h)") and the town's own handling of model-written minutes (`i_duration -= (i_duration % 5)` plus an exact-sum check).

**Making latency socially real.** A pause of "a few seconds" or longer is shown to the other person as words, for example `Claire (after a long pause): "..."`. Otherwise latency would have no social effect.

**Texts.**
- The reply turn adds `SEND_IN:` with the options now / in a few minutes / in about an hour / later tonight. The program maps these to 0 / 5 / 60 / 180 min (defaults).
- The reply is written at reading time and delivered at the chosen time. That is one call; the simplification is that its content cannot reflect what happens in between.
- A text to someone asleep is still shown at waking (v1, C23f).

**Probe P-T (decides A versus B; about 400 calls; rule fixed in advance).**
- Speaking time: 40 SAY lines (from probe A or v1 transcripts), each asked 5 times in character: "How many seconds does it take you to say this out loud?". Accept model TAKES only if the median ratio to the word-count time lies in [0.67, 1.5] **and** Spearman ρ with word count is ≥ 0.7.
- Pause: 3 openers (warm question, awkward personal question, rude remark) × 4 personas × 10 samples. Accept PAUSE only if the bootstrap 95% CI of mean pause (awkward or rude minus warm) excludes 0.

**Other conversation rules.**
- Keep `CAP_TALK = 12` (reviewed). The town's cap is 16 utterances.
- `CAP_TICK` disappears.
- A conversation runs alongside activities in the same space; their clocks keep running. Leaving the space ends it.
- During a shared activity, a chance to speak arises at its start and then every 30 game minutes, the same cadence as v1, so cost is unchanged.
- Batching: yield the speaker's rating call or calls **together with** the listener's next turn. Ratings are never shown back, so the two are independent, and batches fill better.

## (d) Planning

**Morning plan (one call per character-day, at waking; on day 1, at arrival).**
- This adapts the town's `daily_planning_v6`, the hourly schedule, and `revise_identity`'s focal points, in the second person.
- Like the town code, which inserts "wake up and complete the morning routine at {h}:00 am" before the model's text, the program writes the fixed items into the prompt.

```text
{PERSONA}

Last night, before sleeping, you summed up where things stand: {STATUS}
{BODY WORDS}. It is {Sunday, September 6}, {9:00 am}. You are in your room. {AROUND}

What you remember that matters for planning today:
{RETRIEVED for "my plan for Sunday, September 6" and "important recent events in my life"}

Already fixed today (you cannot move these):
- 2:00-4:00 pm plan this week's lessons (your room)
- 7:00 pm watch something on the TV with Ethan (you agreed to this)

Plan the rest of your day in broad strokes, the way you would really spend it.
Write 4 to 8 lines in time order, each as:
HH:MM-HH:MM | ACTIVITY | DETAIL
ACTIVITY is one of: {eat, cook, order food, eat out, grocery shopping, exercise, unpack, free time, nap, go out alone, invite Ethan, go to bed}  (order shuffled per call, seeded)
DETAIL: for free time, one of {the shell's free-time list}; for exercise, one of {run | home workout | climbing gym}; for invite Ethan, what you would ask him to do; otherwise leave it empty.
You do not have to fill every hour; leave gaps where you have nothing in mind.
```

**Checks, in order.** Each repair is logged.
1. Parse the lines. Unparsable lines are dropped.
2. Round times down to 5 minutes. Drop items that ended before now; clip to the awake window, which ends at 23:30.
3. Fixed items win: the overlapping parts of model items are cut, and anything shorter than 10 min afterwards is dropped.
4. Overlaps between model items: the later item starts when the earlier one ends.
5. Durations are clamped to the bounds for that activity.
6. An unknown ACTIVITY becomes an "intention" item. Its text is shown, and a full decision prompt fires when it starts.

If the plan fails to parse twice, the plan is empty: the character decides at each action end, as in v1.

The stored plan is shown in every prompt as the current item plus the next two (README D11(4)).

**How plan items map onto the validated menu.**

| Plan activity | At its start time | Call? |
| --- | --- | --- |
| free time (with detail), exercise (with detail), unpack, nap, grocery, go out alone, go to bed (from 21:30) | The program starts the matching menu action directly | 0 |
| eat / cook / order food / eat out | A food-choice prompt listing what is available now, plus "skip it for now". This keeps "may skip food when upset" | 1 |
| invite {other} | The invite part of the menu, if the other is reachable; otherwise the item is dropped and logged | 1 |
| intention (unmapped) | The full decision prompt | 1 |
| fixed obligation | Started by the program (v1 `busy_block`: waits for a meal to end; logged as skipped if never free). Breaking it is logged as `broke_schedule` | 0 |
| agreed plan (accepted invitation) | Program shared activity (v1 `plans`) | 0 (1 for a planned meal at home, C19) |

**Re-planning after a reaction.**
- The town has a model rewrite the window (`new_decomp_schedule`, which must add up exactly); its fallback is "truncated + remaining items".
- Recommended rule for us, with no call:
  - An item whose start passes while the character is busy (conversation, shared activity, out) starts when they are free, with the time it has left.
  - If its end has already passed, it is dropped and `plan_item_missed` is logged.
- The next decision prompt shows the remaining plan, so the character can change course.
- One re-plan call ("Plan the rest of your day", same template) is made only after 60 or more minutes of plan items have been dropped since the last plan call (default; an estimated 0–2 per day).

**Reaction prompt.**
- The town makes a separate yes/no call: "Would X initiate a conversation with Y?". It also has a likely bug in which every parse fails and falls back to "yes".
- Instead, the trigger goes into v1's decision prompt, with `continue` listed first:

```text
{HEADER}
Your plan: now 6:00-7:00 pm cook chili (40 minutes left); next 7:00 pm watch TV with Ethan (agreed).
What just happened: Ethan came into the kitchen/living room.
Do you keep going with what you are doing, or do something else? Choose one ACTION and one of its options as DETAIL:
- continue: keep cooking chili
- talk ... | invite ... | eat ... | ... (v1 menu, built from state)
```

**Fixed day-2 obligations** (`world.BUSY`) are inserted by the program as fixed plan items and shown in the plan prompt as "Already fixed".

**Family calls** (`world.FAMILY`) remain **events injected at program times**, not plan items. README 7.5: "Future calendar events | Nobody until they happen".
- Habits the persona already states, such as Ethan's parents calling every Sunday evening, stay in the persona text.
- A call takes 30 minutes, as in v1 (default), and makes 2 calls (`call_turn`, `call_closing`).

**Seeded memories** (backstory, the pre-move-in chat, `MOVE_IN_FACTS`) become fixed-text seed nodes when the character arrives (see f).

## (e) Memory

**Nodes** (one stream per character; program state):

| Type | Written by | Text | Importance |
| --- | --- | --- | --- |
| seed | Program, at arrival | Fixed facts and the pre-move-in chat, identical in every run | Table (default 5) |
| observation | Program templates over witnessed events (README 8: "No model writes them") | "6:20 pm, kitchen/living room: Claire started cooking stir-fry." Heard speech is stored as `Claire said: "..."`, never as fact | Table |
| own_line | Program | `You said to Claire: "..."` | Table, then the conversation's closing score (hybrid) |
| inner | The character's own INNER (turns, closings, decision THOUGHT) | "(you privately thought) ..." | Table (3), then the closing score |
| plan | Program, from the parsed plan | "Your plan for Sunday: 9:30-10:00 ..." | 5 (the town's fixed value) |
| plan_note | Closing call NOTE field (the town's post-chat "planning thought") | "For your plans: ..." | 5 |
| reflection | Reflection calls, with evidence node ids | Insight text | Model 1–10 (in the same call) |

Never stored as nodes, so they can never reach a prompt:
- the other person's INNER;
- every rating;
- survey answers;
- MOOD numbers.

**Importance.**
- (a) The town: a model rates every node 1–10, persona-specific. That adds about 110 calls per character-day, more than doubling cost.
- (b) README D3: a fixed table. Example values:
  - romantic step 8;
  - confrontation 7;
  - apology 6;
  - invitation or agreed plan 5;
  - family call 5;
  - heard or own line 3;
  - meal taste verdict 3;
  - arrival or departure 2;
  - routine action seen 1.
- **(c) Hybrid (recommended):**
  - The table covers observations and seeds.
  - The closing call gains `IMPORTANCE: how much will you remember this conversation? (1 = routine small talk, like a morning hello; 10 = a conversation that changes things, like a fight or a confession)`. These are the town's `poignancy_chat` anchors. The score is applied to that conversation's line and inner nodes.
  - Reflections are scored inside the reflection call.
  - Zero extra calls, and persona-specific where romance and liking live.
  - Calendar notices always use the table (see f).

**Retrieval.**
- The paper's formula, which README 8 already specifies: score = recency + importance + relevance, each min-max normalized over the candidates, all weights 1.
  - recency = 0.995^(game hours since `last_accessed`);
  - relevance = cosine similarity of bge-m3 embeddings;
  - importance as above.
- **Do not copy the released code.** It uses weights `gw = [0.5, 3, 2]` and recency `decay ** rank` on a list sorted oldest-access first. Re-implemented, the oldest node gets recency 1.0 and the newest 0.0 (confirmed in the findings).
- README additions:
  - top 12;
  - the 6 most recent observations are always included;
  - at most 3 reflections;
  - cosines rounded to 1e-6, with ties broken by node id.
- The returned nodes get `last_accessed = now`. **Rating and survey calls retrieve read-only**, so measuring does not change what the character later remembers.

**Queries by prompt kind.**

| Prompt kind | Query |
| --- | --- |
| decision | the trigger text + the current plan item |
| turn | the other person's name + the last 2 lines |
| rating | reuses that turn's memories, with no new retrieval |
| plan | the town's two focal points |
| reflection | its focal questions |
| survey | the other person's name, read-only |

**Embeddings.**
- `BAAI/bge-m3` revision 5617a9f is on disk at `/scratch/bbmr/zwang60/HeatAtt_Herz/hf-home/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181`. It has `pytorch_model.bin`, `config.json`, the tokenizer and `1_Pooling` (confirmed). The other copy under `hf-cache` holds only tokenizer files.
- Dense vectors come from CLS pooling plus L2 normalization, using plain `transformers` with no new dependency. Run on CPU in fp32 (README D3), inside the same job that holds Qwen across the 4 GPUs.
- Embeddings are cached in `results/<run>/embeddings.jsonl`, keyed by the text's sha256. Replay and resume read the cache and never re-embed. Without it, tiny float differences across hardware could reorder retrieval, change a prompt hash, and stop `driver.Run.replay`.
- The `Sim` receives an `embed` callable, like `generate`. Tests use a hash-based stub.
- Volume: about 110 nodes plus about 60 queries per character-day (estimate). CPU speed is unknown; measure it in the first job.

**Reflection.**
- The town triggers a reflection when the summed importance of perceived **events** since the last one reaches 150 in the paper (250 in the 25-agent bootstrap). The paper reports 2–3 reflections a day.
- With table units, a character-day sums to an estimated 180, so the default threshold is **90**, about 2 per day. Calibrate it on the first run.
- **Two calls per reflection**, not the town's 1 + 3:
  - Focal call: "Given only the information above, what are the 3 most important questions you could answer about yourself and the people in these statements?", over the statements since the last reflection, numbered and time-stamped.
  - Insight call: for each question, retrieve 30 nodes; merge and number them. Then: "What up to 5 high-level insights about yourself and the people around you can you infer from the statements above?". Each answer line reads `INSIGHT: ... | IMPORTANCE: <1-10> | BECAUSE: 1, 5, 3`. BECAUSE numbers not on the shown list are dropped; an insight with no valid evidence is dropped.
- **Nightly call** (replaces v1's `prompts.reflection`): up to 3 thoughts with BECAUSE over today's top nodes, the `ABOUT <OTHER>:` line (kept), and a `STATUS:` line, the town's "currently", read by tomorrow's plan prompt. The `PLAN:` line is removed, because the morning plan replaces it.

**What every prompt shows, in order.**
1. Persona: v1 `persona_text`, fixed; this is the town's identity block.
2. STATUS from last night.
3. Body words and last meal (v1).
4. Time, place and who is around (v1, C22).
5. Plan: the current item and the next two, with fixed or agreed items marked.
6. "What you remember that matters now:": the retrieved nodes in time order, each time-stamped ("Sat 6:20 pm ...").
7. The task block: the decision menu; the current conversation in full, with the character's own INNER inline and excluded from retrieval so nothing appears twice (C22); a rating; or a closing.

Budget: memories at most 1,500 tokens (README 8).

## (f) Events

| Town mechanism | What it does (findings) | Here | Rule |
| --- | --- | --- | --- |
| Seeded memories (`load history`, whispers) | A model rewrites each semicolon-separated phrase into a statement and stores it as a thought (whisper_inner_thought) | **Adopt the seeding, drop the model rewrite.** The program writes fixed seed nodes | README 7.8: starting memories "identical in every run" |
| Inner voice (user directs an agent) | The paper says the user speaks as the agent's "inner voice". Not in the released command loop (only bulk `load history`) | **Reject** for logged runs; it is an experimenter channel. Not to be confused with our INNER field, which is the character's own private reaction | README 9.6; D2; it would confound the manipulations |
| Emergent events (information spreads through talk) | The party and candidacy spread only through chats | **Adopt.** Information moves only through conversation and texts | README 9.3 rule 2 allows choices made by characters |
| Model-decided object states | Every action triggers model calls for an object description and a triple; the states are transient | **Reject.** Inventory, cooking, TV and noise are program state; scene text comes from templates | CLAUDE.md: "Model text never changes state directly" |
| User object edits ("stove is burning") | In the paper only; released `_should_react` ignores object events | Replaced by program calendar events (e.g. the README day-48 outage) | D2 |
| Wait reaction | A model decides to wait for the same target | Not needed: there are 2 bathrooms. The 4-person engine uses the program queue (README 7.3 step 5) | |
| Chat cooldown | 800 steps (about 2.2 h) after any chat, as a hard rule | **Reject** for roommates. Use the 10-minute refractory on presence triggers only | |
| decide_to_talk | A yes/no call with a fallback of "yes" (possible bug) | Folded into the decision prompt; the fallback is `continue` | |

**Calendar notices** (needed by the main study; the 2-day duo has none):
- The notice is a program event at a fixed time.
- The observation node's text is the verbatim notice.
- Its importance comes from the table and is identical in both conditions.
- It is never paraphrased by a model: no whisper rewrite, and no summary.

Then the only difference between `increase` and `no_increase` is the one rent sentence, plus whatever retrieval relevance that sentence produces, which is part of the manipulation. For the 86-day engine, calendar notice nodes should be exempt from the 7-day compression in README 8.

**Town bugs not to copy:**
- exact-match action end;
- the 10-s hard-coded post-chat trigger;
- inverted rank-based recency;
- the decide_to_talk fallback of "yes";
- unseeded `random.choice` in `_choose_retrieved`;
- `expiration` set but never read;
- `seq_chat[-1]` dropping the 480-minute context;
- `daily_req` never regenerated (TODO).

## (g) What stays and what is replaced

**Stays (v1 code, reviewed):**
- Body: hunger, thirst, bladder (with delayed fluid) and energy; the thresholds and words; `check_needs` crossing and re-arming.
- Mood: relaxation toward the morning value, need penalties, taste mood, exercise mood, the closing MOOD report (×3, capped ±10 a day; the one model number applied to state).
- `morning_mood` (yesterday's mood, sleep, busy hours, payday) and `sleep_quality`.
- Food, inventory, delivery, eating out and grocery.
- Taste draws: seeded once per (dish, source); per eater, equal to the quality 3 times in 4.
- Invitations and agreed plans.
- INNER before every line, shown inline only to its owner.
- A separate rating call after each line (every third line sampled 3 times), never shown back.
- 3 shuffled nightly surveys, never stored.
- 2 bedrooms with 2 bathrooms; arrivals; template family contacts.
- One re-ask, then the fallback (C29).
- `llm_calls.jsonl` replay with prompt hashes (C39).
- `random.Random("|".join(key))` seeding, with keys extended from tick to step.
- `versions.json`; the controls (no persona text, no speech instruction).

**Replaced:**

| v1 | v2 |
| --- | --- |
| 30-minute ticks (`TICKS`, `clock(k)`, `at()`), at most one prompt per tick (C19), `CAP_TICK` | 10-s step loop; triggers; at most one decision per step |
| Hourly re-prompt in `wants_prompt` | Plan items and action ends |
| `p.history` plus the 24,000-character `BUDGET` | Memory stream and retrieval |
| Nightly reflection with `PLAN:` | Morning plan call; nightly thoughts with STATUS; importance-triggered reflections |
| `BUSY` shown as a plan line | Fixed plan items |
| One speaking chance per shared-activity tick | Every 30 game minutes |
| Turn format | Adds PAUSE (and SEND_IN for texts) |
| Closing | Adds IMPORTANCE and NOTE |

**New code** (no abstraction without a second use):
- `memory.py`: nodes, retrieval, embedding cache.
- Plan parsing and checks inside `sim.py`.
- New prompts in `prompts.py`.
- New request kinds in `stub.py`.

Each default named above gets one line in DECISIONS.md.

## (h) Tests that must exist

1. **Byte-identical replay:** the same seed and scripted (stub) outputs give an identical `events.jsonl`. This extends the existing `test_same_seed_gives_identical_events`.
2. **Resume:** truncate `llm_calls.jsonl` mid-run and mid-batch; the resumed run reaches the same end. Extends the existing resume test. With the embedding cache present, no embed calls are made on replay.
3. **Body equivalence:** 180 steps equal v1's per-tick deltas for each activity kind and for sleep; threshold crossings are detected within one step.
4. **Time grid:** every event time is a multiple of 10 s; an action ends at the first step with `t >= end` (never hangs); a conversation's turn starts are the exact sums of speaking time and pause.
5. **Interleaving:** a text or a finished dish due mid-conversation shows up in the next turn's prompt.
6. **Duration checks:** out-of-range or unparsable PAUSE, TAKES or SEND_IN values are clamped or fall back; raw and applied values are logged.
7. **Plan checks:** off-menu items, overlaps, past items and fixed-item overlaps repair to the expected list; unmapped items become intentions.
8. **Reaction regression:** each trigger type gives exactly one prompt at the right step:
   - the refractory period suppresses a second presence wake;
   - direct address always wakes;
   - no prompts while asleep;
   - when out, only texts and invitations wake;
   - a busy character's plan item waits, then is dropped and logged when its end passes.
9. **Privacy:** across a full stub run, the other's INNER, ratings, survey answers and MOOD numbers appear in no node and no prompt. This extends `test_private_thoughts_and_ratings_never_reach_any_prompt`, with a stub embedding that would rank them first if they existed.
10. **Retrieval:** with other terms equal, the newest node outranks the oldest (guards against the town's inversion); the 6 most recent are always in; at most 3 reflections; ties are deterministic; rating and survey calls leave `last_accessed` unchanged.
11. **Reflection:** the importance sum fires at the threshold; BECAUSE ids not on the shown list are dropped.
12. **Seeds and notices:** seed nodes are identical across seeds and runs; a calendar notice is stored verbatim.

## (i) Cost

Model calls per character-day:

N = 1 plan + D decisions + U own lines × (1 turn + 5/3 ratings) + K closings + (2R + 1) reflection calls + 3 surveys + P re-plans

- **Defaults** (estimate): D = 20, U = 16 (4 conversations a day × 8 lines, half each), K = 4, R = 2, P = 1.
  - 1 + 20 + 42.7 + 4 + 5 + 3 + 1 ≈ **77**.
  - Add 2 on a family-call day.
  - Range 47–129 for U = 8–30 and D = 15–30.
- **v1 under the stub** (confirmed by a scratch count): 141–200 calls per 2-character run. That is 3.3–3.7 character-days of 14.5 awake hours, so **38–61 per character-day**. The stub's conversations are short, so real numbers are unknown until a live run.
- **A literal town port, without its location/object/emoji calls** (estimate): about 250–300. The extras:
  - hourly schedule about 15;
  - decomposition about 7;
  - `revise_identity` 4;
  - importance for every node about 110;
  - decide_to_talk about 10;
  - a relationship summary per line about 16;
  - post-chat summary, importance, planning, memo and re-plan about 18;
  - per-insight importance and triples about 30.

  The town's 8 calls per new action (sector, arena, object, 2 emoji, 2 triples, object state) × 60–100 actions a day would add about 500–800 more.
- **Pilot wall time** (estimate):
  - About (6 runs × 3.5 + 2 controls × 1.6) character-days × 77 ≈ 1,860 calls.
  - The dose job managed about 38 calls/min: 1,984 calls in a 55-minute job with 2.7 minutes of weight loading, batch 16, 4× A40, reference kernels, shorter prompts.
  - That gives about 50–100 minutes, or 1–2 interactive jobs.

## Risks and alternatives

- **Wake storms at 10 s.** Under ticks, events coalesced (C19); now they do not. The refractory rule limits this. Count stub calls for v1 and v2 on the same scripted day.
- **Lost within-day context.** v1 shows the whole day; v2 retrieves. The 6 most recent observations, the last-meal line and the full current conversation reduce the risk. Read the transcripts for repeated meals.
- **Plans pull every persona toward J.** README 17 found a default pull toward J. A planning prompt may make Claire (P) planful. Measure plan length and adherence by J/P against v1.
- **Model time estimates** (option A) may be anchored and round. Probe P-T decides.
- **Batch fill falls**, because conversations are sequential within a run. Yield ratings with the next turn, and run more seeds in parallel.
- **Simpler alternative:** keep 30-minute ticks and add only plans and memory. Cheaper, but it gives up the user's time decision and reactions within 10 s.

## Decisions and conflicts

The decisions (D-01 to D-26), with options and recommendations, and the conflicts with CLAUDE.md and the README, with each rule quoted, are listed in the structured fields that accompany this proposal.

## Next action

Run v1 once before building v2. It is built and tested. All four jobs (logs `duo-22790781/782/862/91063`) failed at argument parsing, not in the model:
- `--part` received partition names (the `PART` collision with `relay_until_done.sh`);
- then `DUO_PART` was unset.

Resubmitting with `DUO_PART=sims` set in the environment that `sbatch` exports measures real conversation lengths and call counts, which set U, D and the reflection threshold above. Then implement v2 against the stub tests in (h).