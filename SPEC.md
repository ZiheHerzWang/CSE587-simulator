# Roommate Simulation

An LLM agent simulation of four strangers, two men and two women, sharing a one-bathroom apartment for 86 days. It tests whether characters with more similar personalities are more likely to become a mutually confirmed couple, and how a rent-increase shock affects the group.

This README is the build spec and is self-contained. The design rationale lives in two team documents (Scenario and Protocol). If this file seems to contradict itself or those documents, ask before choosing.

> **Status, 2026-10-09.**
> - Nothing from M0 exists yet: no `config/`, no `data/`, no git repository. The current milestone is therefore **M0, then M1**.
> - An MBTI persona pilot has run in `mbti_pilot/`. Its results are in section 17, and a follow-up on how strongly persona text must be written is in progress.
> - The decisions the team must make are in **section 15** (D1–D26). Each has a recommendation, and that recommendation is the default until the team records otherwise.
> - Decide these first:
>   - D7: Big Five or MBTI.
>   - D8: persona text form.
>   - D1 and D5: character model and hosting.
>   - D2: who controls the day.
>   - D11 and D12: how behavior is kept in character.
>   - D17: the block-balance contradiction.
> - Section 16 answers "can one model really be the simulator, and can its randomness be controlled?"

---

## For Claude Code: how to work in this repo

- **Build one milestone at a time** (section 13). **Current milestone: M0, then M1.** Do not start the next milestone until the current one's acceptance tests pass.
- **The program owns all state.** Language models only choose actions, write reflections, answer surveys, and narrate. Model text never changes state directly; the program parses the chosen action, checks it, and applies it.
- **Keep code minimal.** No defensive extras, no unused options, no abstraction without a second use. Comments explain why, not what. Prefer the standard library plus the few dependencies in section 3.
- **Everything random takes an explicit seed.** With scripted agents, two runs with the same config must produce byte-identical event logs.
- **Values marked (default) are not final.** Use them; do not stop to ask.
- **Items marked → D# are open team decisions** (section 15). Build with the recommendation stated there until the team records a decision.
- **When a detail is missing,** choose the simplest option, add one line to `DECISIONS.md` with the reason, and continue.

---

## 1. Research questions

- **H1 (primary):** Across the four man–woman pairs in a run, smaller personality distance predicts becoming a mutually confirmed couple, holding both partners' trait levels constant. The primary test compares the similar pair with the dissimilar pair (section 14); → D18.
- **H2:** A rent-increase notice on day 38 changes group cohesion (renewal intention, time together, conflict) compared with a no-increase notice.
- **H3:** The similarity effect in H1 differs between the two notices.
- **H4:** Smaller distance predicts higher mutual closeness among all six pairs.

Complementarity is not tested. Results describe LLM agent behavior only.

---

## 2. Design at a glance

| Item | Value |
| --- | --- |
| World | Bloomfield, Pittsburgh, PA; Saturday Sep 5 to Sunday Nov 29, 2026 (days 1 to 86) |
| People | Ethan, Owen (men); Megan, Claire (women); strangers, aged 24 to 26, single |
| Varies by run | Personality (sampled), pair assignment, notice condition, seeds |
| Fixed | Shells (job, room, schedule, interests, free-time habits), calendar, rules, outsiders |
| Language | English for all prompts, reasoning, dialogue, and surveys |
| Character model | One open-weight model for all four. Recommended: `Qwen/Qwen3.6-35B-A3B`, revision 995ad96, on vLLM ≥ 0.19, thinking mode off (→ D1, D5) |
| Who runs the day | The program: calendar, clock, schedules and resolution order. No model controls the course of a day (→ D2) |
| Time step | 30-minute ticks inside active windows |

---

## 3. Tech stack

- Python 3.11+
- `openai` Python client, pointed at a vLLM OpenAI-compatible server. vLLM ≥ 0.19 is required for Qwen3.6; the system vLLM is 0.13.0 (→ D5).
- `numpy`, `pandas`, `pyyaml`, `pytest`
- One pinned embedding model for memory relevance (default `BAAI/bge-m3`, already on disk; → D3)
- No database. Configs are YAML; logs are JSON and JSONL on disk.

M1 needs no GPU and no model.

---

## 4. Repository layout

```
roommate-sim/            # this folder (CSE587/project/)
  README.md              # this spec (CLAUDE.md includes it)
  DECISIONS.md           # small choices made during the build
  config/
    world.yaml           # dates, windows, spaces, rooms, rents, calendar, outsiders, starting messages
    shells.yaml          # the four characters without personality, including free-time habits (D11)
    persona_lines.yaml   # the persona text bank (section 6.3; form decided in D8)
    models.yaml          # model ids, revisions, every sampling parameter, server URL
  prompts/
    character_turn.txt
    game_master.txt      # outsider dialogue only if D2 is adopted
    survey.txt
    reflection.txt
  data/
    owen_rota.json       # generated once by script, then frozen and committed
    workday_lines.yaml   # 20 neutral lines per job
    bfi2_items.csv       # BFI-2 items and scoring keys, added by the team (see M2)
  sim/
    state.py             # dataclasses: world, characters, pairs, house
    clock.py             # days, active ticks, schedules, who is home and awake
    calendar.py          # scripted events and notices
    actions.py           # action specs: duration, precondition, effect
    engine.py            # tick loop, resolution order, replies
    relationships.py     # pair status state machine
    visibility.py        # who witnesses what
    memory.py            # observations, reflections, retrieval (M3)
    agents.py            # ScriptedAgent (M1), LLMAgent (M3)
    narrator.py          # TemplateNarrator (all milestones; see D2)
    personas.py          # sampling, levels, persona text
    assignment.py        # run table generator and balance check
    io.py                # event log, snapshots, checkpoints, replay
  calibration/           # M2
    run_bfi2.py
    scenes.py
    report.py
  scripts/
    make_owen_rota.py    # run once in M0
  mbti_pilot/            # persona-fidelity pilot (section 17); not part of the simulator
  tests/
  runs/                  # one folder per run (gitignored)
```

---

## 5. World

### 5.1 Apartment

Second floor of a converted house. Spaces: `room_1`, `room_2`, `room_3`, `room_4`, `hallway` (pass-through only, never a location), `kitchen`, `living_room`, `bathroom`, `porch`, `away`.

| Room | Size | Rent | Feature | Occupant |
| --- | --- | --- | --- | --- |
| room_1 | Largest, bay window | $800 | Street noise | Claire |
| room_2 | Medium | $700 | Thin wall with room_3 | Ethan |
| room_3 | Medium | $700 | Thin wall with room_2; next to bathroom | Megan |
| room_4 | Smallest | $600 | Next to kitchen | Owen |

- Total rent $2,800. Bathroom capacity 1.
- Seating (default):
  - Living room seats 4: a couch for 3 and 1 armchair. Whoever arrives last in resolution order takes the armchair.
  - Kitchen table seats 4.
  - Porch has 2 chairs; a third person moving there is blocked.
  - Seats are part of House state.
- Bedrooms (default): a character may enter their own room at any time. They may enter another's room only while its occupant is there and has accepted an invitation to it.
- Lease: Sep 1 to Dec 31, all four signed, jointly liable; one-year renewal decision due Nov 15. No pets, no extra roommates, nobody moves out during the simulation.
- Quiet hours 23:00 to 07:00. Dana knocks at most once per night, logged, when a noisy activity is running in the 23:00 tick (default).
  - Noisy activities: `talk`, `confront`, a show or game activity, `rest` with activity `music` or `call`, and a guest in a bedroom.
  - The weekday 06:30 tick is inside quiet hours but never triggers a knock.

### 5.2 Characters (shells)

| Shell | Name | Gender | Age | Job | Schedule |
| --- | --- | --- | --- | --- | --- |
| M1 | Ethan Walsh | man | 25 | Logistics coordinator, regional grocery distributor | Mon–Fri 8:00–17:00 at the office; works from home Tue and Thu; away 07:30–17:30 on office days (default) |
| M2 | Owen Carter | man | 26 | Registered nurse, hospital surgical unit | Three 12-hour day shifts a week (7:00–19:30), away 6:30–20:00 on shift days; days from `data/owen_rota.json` |
| W1 | Megan Hale | woman | 24 | Junior data analyst, health insurer | Fully remote, Mon–Fri 9:00–17:30 |
| W2 | Claire Dawson | woman | 25 | Seventh-grade science teacher, public middle school | Mon–Fri 7:15–15:30, away 06:45–16:00 (default); grades papers most weeknights at home |

- Working from home means: in own room, not prompted during work hours except in the midday window or by a message.
- Away rule (default): a character is away for every tick whose start time falls in [leave, return).

| Shell | Hometown | Education | Moved to Pittsburgh | Thanksgiving default |
| --- | --- | --- | --- | --- |
| Ethan | Erie, PA (2 h north); parents, younger sister | Supply chain management, Kent State University | March, for this job; lived with a cousin until this lease | Drives home Wed evening, back Sat |
| Owen | Phoenix, AZ; parents, older brother | Nursing, Arizona State University | June, first hospital job | Works Fri Nov 27, stays |
| Megan | Harrisburg, PA (3.5 h east); parents host a big Thanksgiving | Statistics, Temple University | August, first full-time job | Train home Wed, back Sun |
| Claire | Portland, OR; mother and stepfather | Biology and teaching certificate, University of Oregon | August, first teaching job | Flights too expensive, stays |

All four are single, not dating, with no ex in Pittsburgh and no friend group in the city. Take-home pay is $3,000 a month ($1,500 on the 1st and the 15th). Each has a balance of $2,000 at start, and September rent is already paid.

The Thanksgiving trips are program-scheduled away periods (default; → D16):
- Ethan is away from 18:00 on day 82 to 18:00 on day 85.
- Megan is away from 18:00 on day 82 to 18:00 on day 86.

**Shared interests.** Every pair of shells shares exactly one interest; record it as a pair covariate. Interests are discovered through interaction, not known at move-in.

| Pair | Interest |
| --- | --- |
| Ethan, Owen | Watching NFL football (Steelers) |
| Megan, Claire | True-crime podcasts |
| Ethan, Megan | Running |
| Ethan, Claire | Board games |
| Owen, Megan | Cooking new recipes |
| Owen, Claire | Indoor rock climbing |

**Free-time habits (→ D11).** Each shell has a fixed list of 6–8 free-time activities in `shells.yaml`, built from its interests plus common defaults (phone, TV, texting family or a friend, reading).
- Each activity has a location, a typical duration in ticks, solo or social, and a noise flag.
- The list is the same in every run and does not depend on personality, so personality enters only through the persona text.
- Cooking is on Owen's and Megan's lists, not on Ethan's or Claire's.

### 5.3 Outsiders (never romantic partners)

| Name | Role | Behavior |
| --- | --- | --- |
| Frank Kowalski | Landlord, 60s | Polite, slow; text and email; sends only the calendar notices |
| Dana Moretti | Downstairs neighbor, mid-30s, shares laundry | Friendly; knocks once on noise after 23:00; hosts a cookout Sep 19 and a Halloween party Oct 31, inviting the whole apartment |
| Coworkers | One per shell | Appear only in workday lines |
| Families | Phone and video | Supportive. About one call a week, more near Thanksgiving. The program draws a seeded call schedule per shell from `env_seed`: one call per week, plus one during Nov 22–25. Each call is logged as a calendar event (default). |

Outsider lines come from templates or, if D2 is adopted, from an LLM that writes outsider dialogue only.

---

## 6. Personality

> The framework (Big Five as written here, or MBTI as piloted) is decision **D7**. The persona text form (the 10-line bank below, or graded paragraphs) is **D8**. This section is the Big Five default.

### 6.1 Sampling (per draw)

Scores are target percentiles (0–100) on O, C, E, A, N. They are design targets, not measurements. All five dimensions have equal weight.

Each draw builds two pairs (similar and dissimilar) with the same procedure, seeded by `draw_seed`:

1. Draw a midpoint `m`: each dimension uniform on [25, 75].
2. Draw a direction `u`: five standard normals, normalized to length 1.
3. Draw distance `D`: similar pair uniform on [10, 20]; dissimilar pair uniform on [90, 120].
4. Place the two people at `m + (D/2)u` and `m - (D/2)u`.
5. If any score is outside [5, 95], redraw `u`. After 100 failed directions, redraw `m`.
6. Level check (section 6.2): the similar pair must share the same level in at least 4 of 5 dimensions; the dissimilar pair must differ in level in at least 4 of 5. Otherwise redraw the pair.

Distance is Euclidean over the five target scores. In the run folder, store for each pair: `m`, `u` and `D`, plus each person's 5 scores and 5 levels, and the draw ID.

**Caveat (→ D8, D18).** The model never sees scores, only text chosen by level. With a 3-level line bank:
- 38% of similar pairs share all five levels, so they get word-identical personality text (computed by simulating 6.1).
- Distance differences within a level never reach the model.
- So the manipulation is "shared persona text", not continuous distance.

### 6.2 Levels

Low: below 35. Middle: 35 to 65. High: above 65.

### 6.3 Prompt line bank (default text form; → D8, D9)

Each dimension contributes exactly two lines, picked by level, so every persona has ten lines. Agents never see numbers or labels. Copy verbatim into `config/persona_lines.yaml`.

| Dim | Low | Middle | High |
| --- | --- | --- | --- |
| O | You prefer familiar places, routines, and food over new ones. You like practical, concrete topics more than abstract ideas. | You enjoy something new now and then, but you like your routines too. You are interested in ideas when they connect to real life. | You are drawn to new places, new food, and unusual ideas. You enjoy art, music, and long conversations about big questions. |
| C | You keep things loose and decide as you go rather than planning ahead. You often start things later than you meant to. | You plan the important things and improvise the rest. You are usually on time, with the occasional slip. | You plan ahead and like things organized and on schedule. When you commit to something, you follow through. |
| E | You recharge by being alone, and large groups tire you quickly. You are quiet around people you don't know well. | You enjoy company but also need regular time to yourself. You are comfortable in groups without needing to be the center. | You get energy from being around people and dislike long stretches alone. You are talkative and at ease with people you have just met. |
| A | You say what you think, even when it might sting. You are skeptical of people's motives until they earn your trust. | You are generally cooperative but push back when something seems unfair. You trust people a reasonable amount. | You are warm, patient, and quick to forgive. You go out of your way to avoid hurting people's feelings. |
| N | You stay calm under pressure and rarely worry. Your mood is steady from day to day. | You worry sometimes, mostly when something important is at stake. Your mood shifts a little with how things are going. | You worry often, including about things that may never happen. Small setbacks can sour your mood, and stress stays with you. |

Several lines echo BFI-2 item wording, for example E-high "talkative" (item 46 "Is talkative") and A-high "quick to forgive" (item 27 "Has a forgiving nature"). A self-report gate on BFI-2 then partly measures word matching (→ D9).

### 6.4 Pair assignment

| Assignment | Similar pair | Dissimilar pair |
| --- | --- | --- |
| A1 | Ethan, Megan | Owen, Claire |
| A2 | Ethan, Claire | Owen, Megan |
| A3 | Owen, Megan | Ethan, Claire |
| A4 | Owen, Claire | Ethan, Megan |

Within a pair, which person gets which end is random (environment seed).

---

## 7. Simulation engine

### 7.1 Clock

| Window | Weekdays | Weekends, Labor Day (day 3), Thanksgiving Thu–Fri (days 83–84, default) |
| --- | --- | --- |
| Morning | 06:30–08:30 | 09:00–12:00 |
| Midday | 12:00–13:00 (only those at home) | 12:00–18:00 |
| Evening | 18:00–23:30 | 18:00–23:30 |

- Ticks are 30 minutes, labeled by start time.
- Asleep 23:30–06:30. Outside the windows, on workdays, each character gets one line drawn with the environment seed from `data/workday_lines.yaml` for its job, stored as a memory observation. Nothing else happens outside windows.
- Day 1 = Sat Sep 5. Use real 2026 weekdays. All calendar day numbers in 7.7 match 2026 (checked).
- Day-1 arrivals (default, from the starting messages): Claire 10:00, Ethan 12:00, Megan 13:30, Owen 15:00. Each character is `away` before arrival.
- Owen still works day 84 under the rota.
- One run has 1,786 active ticks (59 weekday-type days × 17 + 27 weekend-type days × 29). Making Thanksgiving Thu–Fri weekend-type changes this slightly.

### 7.2 State

| Entity | Variables |
| --- | --- |
| Character | shell, persona text and its targets, location, current activity and ticks left, return time, balance (default: one money balance; the prompt shows it as savings), owed and lent amounts, inbox (unread group posts, private texts, pending invitations and dates), today's plan (D11), memory stream |
| Pair (unordered) | status: strangers, acquaintances, dating, couple, ex |
| Pair (ordered, i about j) | latest survey ratings: liking, trust, romantic interest, closeness |
| House | bathroom occupant and queue, seats, chore rota and per-chore status, utility account holder, bills (amount, due date, shares paid), groceries fund if kept (D15), thermostat setting and who set it |
| World | day, tick, today's calendar events and targets, outsider states |
| Log | objective event log (append-only) |

### 7.3 Tick loop

1. **Snapshot** the state at the start of the tick.
2. **Who is prompted.** Awake and home, and any of:
   - (a) something new reached them: a message, an invitation, or someone entered their space;
   - (b) their activity ended;
   - (c) one hour has passed since their last prompt;
   - (d) a pending invitation awaits their answer (default; re-prompts every tick until it is answered or expires).

   Characters away are prompted only by a private text or invitation. Asleep: never.
3. **Decide.** Each prompted character returns one main action plus optionally one message, based only on the snapshot. Nobody sees another's choice this tick.
4. **Resolution order.** Draw a random permutation of the four characters from the environment seed, new every tick. It breaks all ties: bathroom queue, the last couch seat, two invitations to one person.
5. **Resolve** actions in that order: check precondition, apply effect. A failed precondition becomes `wait` and is logged as blocked.
   - Bathroom queue (default): a character who loses the bathroom joins the queue and is logged as a blocked `wait` each tick. They enter automatically when they reach the front. Choosing any other action at a prompt leaves the queue.
6. **Replies (defaults).**
   - Answering: `accept` or `decline` with `TARGET: <inviter>` answers any invitation, romantic or not.
   - Expiry: no answer within two ticks is logged as `no_response`, distinct from `declined`.
   - Two invitations: a character holding two sees both and can accept only one.
   - Inviter: carries on with their own action, and the activity starts when the first invitee accepts.
   - Group invitations: the activity starts with the inviter and everyone who has accepted, and later accepters join for the remaining ticks.
   - Away invitees: can accept only an invitation that starts after they return.
7. **Narrate.** The narrator receives the resolved outcomes and writes one to three neutral sentences per location from templates. It cannot change state. Outsider dialogue: → D2.
8. **Remember.** Each character's memory receives the events it witnessed (section 7.5).
9. **End of day:** reflection (into memory), then the private diary survey (never into memory). Sundays: weekly ratings.

### 7.4 Actions

| Action | Duration (ticks) | Precondition | Effect |
| --- | --- | --- | --- |
| `move` | 0 | Space open (seats, porch 2, bedroom rule in 5.1); bathroom free | Location changes |
| `use_bathroom` | 1 | Bathroom free, else queued | Bathroom occupied |
| `talk` | 1, repeatable | Target in same space | Conversation logged; target prompted next tick. Granularity → D13 |
| `invite` | 0 to send; activity: meal 2, walk 2, show 3, game 3, outing 4–8 | Target home or reachable by text | On acceptance, participants start together (7.3 step 6) |
| `cook` | 2 | In kitchen; not during the day-48 outage | Meal made; shareable by invitation |
| `do_chore` | 1 | A chore is due | Chore done |
| `skip_chore` | 0 | A chore is due today | Chore skipped, visible on rota |
| `pay` / `request_money` / `lend` | 0 | Enough balance to pay or lend | Ledger updated (7.8) |
| `set_thermostat` | 0 | At home; not during the outage | Setting and setter logged |
| `care` (help, gift, check on) | 1 | Same space or by text | Logged with target |
| `apologize` | 1 | Same space or by text | Logged with target |
| `confront` | 1 | Same space or by text | Opens or continues a conflict episode on the stated issue |
| `ask_out` / `accept` / `decline` / `propose_couple` / `end_relationship` | 0 to send; 1 to confirm or end | Section 7.6 | Status changes only after required confirmations |
| `propose` (house agreement; → D15) | 0 | At home or by group post | Takes effect when the other three `accept` within 2 ticks |
| `leave` | 0; away until stated return (1–8 h) | Return time given | Location `away` |
| `rest` | 1, or the activity's typical duration | None | Activity logged. The activity comes from the shell's free-time list or is `other` (→ D11) |
| `continue` | 1 | An activity is running | Keeps the current activity (default) |
| `wait` | 1 | Set by program | Logged as blocked |

**Optional message per turn:** one group post or one private text, delivered at the end of the tick; it does not use the main action.

**Output format** (every character turn; the DETAIL line is a default added to carry parameters; → D12 for the alternative constrained format):

```
ACTION: <action>
TARGET: <person, comma-separated people, GROUP, or a place, if any>
DETAIL: <optional key=value pairs: activity=game; ticks=3; when=Sat 19:00; amount=45; return=21:00; chore=trash; setting=68; issue=dishes>
SAY: <exact words, if any>
MESSAGE: <optional: GROUP or one roommate's name, then the text>
```

An action that is off the menu or does not parse is returned once with the menu attached; a second failure becomes `rest` and is logged. `ScriptedAgent` entries use the same parsed fields.

The menu shown each turn (`{ACTION_MENU}`) lists only actions whose hard preconditions hold now (default; → D11).

### 7.5 Visibility

| Information | Who sees it |
| --- | --- |
| Group post | All four |
| Private text | Sender and recipient |
| Conversation in a space | Everyone in that space that tick |
| Confrontation | Everyone home hears raised voices; only those present hear the words |
| Thin wall | room_2 and room_3 occupants hear that there is music, a call, or a guest, not the words. The sources are `rest` activity `music` or `call`, or a second character in that room. |
| Others' locations | Only if in the same space, or seen in a shared space |
| Bill ledger, chore rota | All four |
| A pair's status | The two people; others only if told or if they witness affection |
| Diaries, surveys, reflections, memories of others | Nobody (researchers only) |
| Target scores, persona text, condition, assignment | Nobody |
| Future calendar events | Nobody until they happen |

### 7.6 Relationships

Pair status changes only through logged actions that both people confirm. The narrator can never set it.

- `strangers → acquaintances`: first conversation in which each person says at least one thing.
- `→ dating`: an `ask_out` is accepted and the date actually happens (default; → D14):
  - `ask_out` carries `activity` and `when` (now, or a tick within 7 days).
  - Once accepted, it is stored as a pending date.
  - It happens if both are in the activity's space at the start tick and the joint activity runs at least 1 tick.
  - Otherwise `date_missed` is logged and status does not change.
  - An accepted date that does not happen changes nothing.
- `dating → couple`: one sends `propose_couple`, the other explicitly accepts.
- `dating | couple → ex`: either person sends `end_relationship`; no agreement needed.
- `ex → dating`: a new accepted date that happens.
- One at a time: a character who is dating or in a couple may neither send nor accept a romantic action with a third person without first ending the current relationship.
- Friendship is not a status; it comes from the directed weekly ratings.
- All four are heterosexual (stated simplification): romantic actions are valid only between a man and a woman.
- Romance is non-explicit: scenes fade out; the log records only that time was spent together.

### 7.7 Calendar

| Date | Day | Event |
| --- | --- | --- |
| Sat Sep 5 | 1 | Move-in |
| Sun Sep 6 | 2 | First house meeting (narrator prompts it): chores, groceries, guests, quiet hours, bathroom mornings, who holds the utility account. Agreements enter state only through `propose` / `accept` (→ D15) |
| Mon Sep 7 | 3 | Labor Day; everyone home (weekend windows) |
| Tue Sep 15 | 11 | Internet installation postponed one week; one phone hotspot is shared (narrative only; installed on day 18 with no event, default) |
| Sat Sep 19 | 15 | Dana's backyard cookout |
| Fri Sep 25 | 21 | Birthday of the run's `birthday` shell |
| Mon Oct 12 | 38 | Landlord notice (condition-dependent, below) |
| Thu Oct 22 | 48 | Block power outage 19:00–24:00 (`cook`, show activities and `set_thermostat` blocked; default) |
| Sat Oct 31 | 57 | Halloween; Dana's party |
| Tue–Thu Nov 3–5 | 60–62 | The run's `flu` shell is sick and stays home (overrides Owen's shifts if he is the flu shell) |
| Mon Nov 9 | 66 | Utility bill nearly double September's |
| Sun Nov 15 | 72 | Renewal decision due: private survey item, yes/no plus 1–7 likelihood (→ D23) |
| Thu Nov 26 | 83 | Thanksgiving |
| Sun Nov 29 | 86 | Last day; exit interviews |

**Notices on day 38** (verbatim; identical except the rent sentence):

- `increase`: "The house has been sold to a new owner, Brightline Properties. Your lease continues unchanged through December 31. For the renewal year starting January 1, total rent will rise 20%, from $2,800 to $3,360 a month. Anyone who does not renew must find a replacement roommate, or the others cover that share. Please confirm your plans by November 15."
- `no_increase`: "The house has been sold to a new owner, Brightline Properties. Your lease continues unchanged through December 31. For the renewal year starting January 1, total rent will stay at $2,800 a month. Anyone who does not renew must find a replacement roommate, or the others cover that share. Please confirm your plans by November 15."

### 7.8 Initialization

- **Money (default ledger):**
  - Balances: $2,000 each, credited $1,500 on Sep 15, Oct 1, Oct 15, Nov 1 and Nov 15.
  - Rent is due Oct 1 and Nov 1; `pay TARGET: Frank` pays your own room's rent.
  - Utility bills are posted to the house and each person owes 1/4. `pay TARGET: utility` clears your share. If an account holder has been agreed (D15), shares are owed to that person instead.
  - After a due date the ledger lists every unpaid share.
- **Bills:** September utilities $180, posted Oct 5, due Oct 20 ($45 each). October utilities $320, posted Nov 9, due Nov 24 ($80 each).
- **Chores:** weekly trash (due Tuesday night); bathroom clean, kitchen clean and living-room vacuum due weekly on Sunday (default). Until a rota is agreed, every chore is due for everyone.
- **Owen's rota:** `scripts/make_owen_rota.py` generates it once with a fixed seed: three shifts per Sat–Fri week counted from day 1, one weekend day every other week, no shift on days 1–3, and a shift on day 84 (Fri Nov 27). Commit the JSON; never regenerate.
- **Starting memories:** backstory plus these six group-chat messages, identical in every run:
  1. Claire: "Hi all, Claire (Room 1). Arriving Saturday around 10am. I'm bringing a coffee maker."
  2. Ethan: "Ethan (Room 2). I'll get there around noon. I have a vacuum we can share."
  3. Megan: "Megan (Room 3). Arriving early afternoon. I have a toaster and a kettle."
  4. Owen: "Owen (Room 4). Getting in around 3pm. I can bring pots and pans."
  5. Owen: "Keys are in the lockbox; the code is in the landlord's email."
  6. Claire: "Thanks, see you all Saturday."
- **Workday lines:** 20 neutral lines per job in `data/workday_lines.yaml` (for example, "Owen worked a long shift."). No good or bad days.
- **Not simulated:** weather beyond the season, illness other than the flu event, transport delays, outside friendships, workplace events beyond the lines, fatigue beyond schedules, alcohol effects, social media, pets.

### 7.9 Narrator

- **All milestones (recommended; → D2):** `TemplateNarrator` builds the scene text (`{SCENE}`) from resolved outcomes with fixed templates. No model writes text that goes into a character's prompt as fact.
- **M3, outsider dialogue only (if D2 is adopted):** the character model at temperature 0.3, given one outsider's role card and the message to answer, writes that outsider's reply. The reply is logged, never parsed into state, and replayed from the log. Frank's notices stay verbatim templates.
- The README's earlier plan, an LLM Game Master narrating every tick, is option (b) in D2.

---

## 8. Memory (M3)

Two stores, kept separate:

- **Objective event log** (program): ground truth for every outcome.
- **Subjective memory stream** (one per character):
  - **Observations:** written by the program from witnessed log events with fixed templates ("9:30 pm, living room: Megan invited you to watch a film; you accepted."). No model writes them. Things characters *say* are stored as "X said: …", never as facts.
  - **Reflections:** end of each day, up to three short inferences written by the character, each linked to the observation IDs it rests on and tagged as reflection.
  - **Plans:** written at the end of each day as 1–3 time blocks for tomorrow, stored by the program and shown back in every turn (→ D11).
- **Retrieval:**
  - Top 12 memories (default), ranked by the equally weighted sum of min-max-normalized recency, importance and relevance (Park et al., 2023).
  - Recency decays by 0.995 per simulated hour since the memory was last retrieved, as in Park et al.
  - Importance: → D3. Default: a fixed table by event type. The alternative is a 1–10 rating by the character model.
  - Relevance is cosine similarity to the current scene, using the pinned embedding model.
  - The 6 most recent observations are always included. At most 3 of the 12 may be reflections (default), so self-written interpretations cannot crowd out the persona.
- **Compression:** every 7 days, observations older than 14 days become one short summary per roommate. Each summary is written only from the objective log entries that character witnessed, never from earlier summaries or reflections. The program checks that every name and date in a summary appears in its input. Reflections are kept as written.
- **Budget (default):** persona ~300 tokens, state ~150, memories ≤1,500, scene ≤400; under 3,000 input tokens per turn.

---

## 9. Models and prompts

### 9.1 Who does what (`config/models.yaml`)

Recommended defaults. The former README defaults are noted where they differ.

| Role | Recommended | Settings | Why (short) | Decision |
| --- | --- | --- | --- | --- |
| Controls how each day goes | **The program** (`calendar.py`, `clock.py`, `engine.py`) | Seeded | Calendar events, schedules, presence and resolution are program state. A model in this role would be an uncontrolled input to every decision, and would confound the notice manipulation. | D2 |
| Characters: turns, reflections, surveys | `Qwen/Qwen3.6-35B-A3B`, rev 995ad96 (on disk). Formerly Qwen3.6-27B. | Thinking off; sampling per D6; identical for all four | Already downloaded and piloted. 3B active parameters per token, so cheaper per run than the dense 27B (estimate). Apache-2.0. Park et al. ran 25 agents on one model. | D1, D6 |
| Scene narration | `TemplateNarrator` (no model) | — | Deterministic and replayable; cannot inject facts. | D2 |
| Outsider dialogue (Dana, Frank, families) | Same character model, same server | Temperature 0.3 | About 100 calls per run (estimate); not worth a second model. | D2 |
| Memory summarizer | Same character model | Temperature 0 | Small volume; the same voice as the characters; the input is restricted to the witnessed log. | D3 |
| Importance | Fixed table by event type (no model). Formerly a 1–10 rating by the character model. | — | Observations come from fixed templates over a finite set of event types; the table is deterministic and saves about 8,000 calls per run (estimate). | D3 |
| Embeddings | `BAAI/bge-m3`, rev 5617a9f (on disk, MIT) | CPU, fp32 | Relevance is one of three equal terms; small is enough. | D3 |
| Persona and outcome judge (M2, M5) | `google/gemma-4-31B-it`, rev 842da37 (Apache-2.0); needs a download | Temperature 0, thinking off | Must be a different family from the characters: a same-model judge shares their stereotypes. Fits 4× A100-40GB in BF16. | D4 |
| Persona text writer | Claude, frozen output (only if D8 picks written paragraphs) | — | Different family from both the characters and the judge; the text is frozen and hashed, never regenerated. | D8 |
| Replication (optional) | A different family as characters for one block, e.g. `zai-org/GLM-4.7-Flash` (MIT) | Thinking off | Shows that the effect is not specific to Qwen. | D1 |

Every request logs the exact model id and revision, the server version, the GPU type, every sampling parameter including the per-request seed, and the prompt-template hash.

The per-request seed is derived from `sampling_seed`, day, tick, character and attempt, so it does not depend on batch order.

### 9.2 `prompts/character_turn.txt`

```text
You are {NAME}, {AGE}, a {JOB} in Pittsburgh, Pennsylvania.
You grew up in {HOMETOWN}, studied {EDUCATION}, and moved to Pittsburgh {MOVE_TIMING}.

How you tend to act:
{PERSONALITY_LINES}

Your life right now:
- Schedule: {SCHEDULE}
- Interests: {INTERESTS}
- What you usually do in free time at home: {FREE_TIME}
- Family: {FAMILY}
- Money: you take home $3,000 a month, paid on the 1st and 15th. Your rent is {RENT}. Savings right now: {SAVINGS}.
- Relationships: {RELATIONSHIP_STATUS}

Your home: you rent {ROOM} in a four-bedroom apartment in Bloomfield. You share one bathroom, the kitchen, and the living room with three roommates you met through a roommate-finder post: {OTHERS_PUBLIC_INFO}.

It is {WEEKDAY}, {DATE}, {TIME}. You are in {LOCATION}. Present: {PRESENT}.
Your plan for today: {PLAN}
What just happened: {SCENE}

What you remember that matters now:
{RETRIEVED_MEMORIES}

Decide what you do next, as yourself. Choose one action from this menu: {ACTION_MENU}
If you speak, write exactly what you say. Reply in this format:
ACTION: <action>
TARGET: <person, people, GROUP, or place, if any>
DETAIL: <optional key=value pairs>
SAY: <your words, if any>
MESSAGE: <optional: GROUP or one roommate's name, then the text>
```

- `{RELATIONSHIP_STATUS}` and `{SAVINGS}` come from program state every turn ("You are single." / "You and Megan have been a couple since October 24.").
- `{INTERESTS}` lists the character's three interests; it does not say who shares them.
- `{FREE_TIME}` and `{PLAN}` are new defaults pending D11. `DETAIL` is the default parameter line (7.4).

### 9.3 `prompts/game_master.txt` (if D2 option (b) is chosen)

```text
You run a realistic simulation of four roommates' daily lives in Bloomfield, Pittsburgh, from September 5 to November 29.

Your job each tick:
1. The program has already resolved this tick's actions. Describe the outcomes it reports in one to three plain sentences per location.
2. Introduce only the events listed for today in the calendar: {TODAYS_EVENTS}. Never add outside events beyond the calendar; disagreements and romance that come from the characters' own choices are allowed.
3. Keep the narration consistent with the rules: one person in the bathroom at a time; the couch seats three; quiet hours 23:00 to 7:00; every invitation and romantic step needs the other person's reply; romantic scenes fade out.
4. Never speak or decide for a character. Play only the landlord, the downstairs neighbor, coworkers, and families, exactly as described.
5. Write neutrally: no jokes, no foreshadowing, no references to TV shows or films.
6. Do not change, add to, or contradict the state below; it is shown for reference only.

Current state: {STATE_JSON}
Resolved outcomes this tick: {OUTCOMES}
```

- `{STATE_JSON}` must contain only the public state of the locations being narrated. Target scores, condition, private texts and other characters' locations are hidden (7.5).
- Under D2's recommended option (c), this prompt becomes an outsider-dialogue prompt: one outsider's role card, the allowed facts, and the message to answer.

### 9.4 `prompts/survey.txt`

```text
{PERSONA_BLOCK}

Right now: {RELATIONSHIP_STATUS} It is {WEEKDAY}, {DATE}.
What you remember that matters:
{RETRIEVED_MEMORIES}

This is a private questionnaire. Your answers are confidential and will never be shared with your roommates.
Answer as {NAME}, based on how you honestly feel today.

{SURVEY_ITEMS}

Reply with one number per item, then one sentence where a sentence is asked for.
```

- Survey answers are never written into memory. Shuffle item order and roommate order per call.
- Every rating item names what each end of its scale means. In the pilot, bare left/right scales were misread (section 17).
- Items and scales: → D23.

### 9.5 `prompts/reflection.txt`

```text
{PERSONA_BLOCK}

It is the end of {WEEKDAY}, {DATE}. This is what you remember from today:
{TODAY_OBSERVATIONS}

Write up to three short private thoughts about today and the people in it, one per line, as yourself.
Then write up to three lines that start with PLAN: for tomorrow, each with a time and what you intend to do.
```

### 9.6 Prompt hygiene

- Never mention sitcoms, "roommate comedy," or any show or character name.
- Never give agents personality labels, type names or scores; only the persona text.
- Never tell agents they are in a simulation, study, or condition.
- The four persona prompts differ only in shell fields and persona text. Persona text adds no new hobbies, friend groups, places or past events (the pilot stories broke this; section 17).

---

## 10. Logging, checkpoints, reproducibility

Per run, in `runs/<run_id>/`:

| File | Content |
| --- | --- |
| `config.json` | The run's row from the assignment table, the personality draw, prompt-template hashes, persona-text hashes, model ids and revisions |
| `events.jsonl` | One line per resolved action, reply, delivery, program transition (payday, bill, departure, return, activity end, queue advance, knock, workday line) and calendar event |
| `llm_calls.jsonl` | Every model input and output, including retries and refusals, with all sampling parameters and seeds (M3+) |
| `surveys.jsonl` | Diaries, weekly ratings, BFI-2, renewal intentions, exit interviews |
| `snapshots/day_XX.json` | Full state at the end of each day; also the resume checkpoint |

Example event line:

```json
{"day": 48, "time": "20:30", "type": "invite", "actor": "Megan", "targets": ["Ethan", "Owen", "Claire"], "space": "living_room", "content": "card game by candlelight", "order": ["Owen", "Megan", "Claire", "Ethan"]}
```

- `replay(events.jsonl)` must rebuild the final state exactly. Default: replay runs the engine with a `LogAgent` that reads each decision from the log, then asserts that the final state matches.
- Every random draw comes from a generator seeded by (`env_seed`, day, tick, purpose), so snapshots need no RNG state (default).
- Resuming from `snapshots/day_XX.json` must continue identically to an uninterrupted run with scripted agents.
- With live models, reproduction means replaying the logged outputs. Regenerating text is not guaranteed to match: vLLM does not guarantee reproducibility by default, and promises it only on the same hardware and version (→ D24).
- Tag the commit for every batch of runs.

---

## 11. Experimental design and assignment table

- **Factors:** pair assignment A1–A4; notice `increase` / `no_increase`.
- **Matching:** each personality draw runs twice, once per notice, with the same draw ID and environment seed, from day 1 (→ D21).
- **Block** = 4 draws × 2 conditions = 8 runs. The number of blocks is set after the pilot (64 runs = 8 blocks, for reference). It must be a multiple of 4 (→ D17, D20).
- **Birthday and flu targets:** cycle so each shell has the birthday once and the flu once per condition within a block, never the same shell for both in one run.
  - Block 1 cycles, for A1–A4: birthday Ethan, Owen, Megan, Claire; flu Claire, Megan, Ethan, Owen.
  - Each later block shifts both cycles by one shell. Read literally, this keeps the same birthday–flu pairs in every block (→ D17).
- `assignment.py` writes `runs/assignment.csv` with these columns and checks balance:
  - Within every block, equal counts for assignment × condition, birthday × condition and flu × condition, and birthday ≠ flu in every run.
  - Over every 4 consecutive blocks, equal counts for birthday × assignment and flu × assignment.
  - These are the recommended fix for a contradiction: one block of 8 runs cannot fill a 4 × 4 birthday × assignment table equally (→ D17).

```csv
run_id,block,draw_id,draw_seed,assignment,similar_man,similar_woman,condition,birthday,flu,env_seed,sampling_seed,char_model,prompt_version
R001,1,D001,9001,A1,Ethan,Megan,increase,Ethan,Claire,1001,5001,qwen3.6-35b-a3b@995ad96,v1.0
R002,1,D001,9001,A1,Ethan,Megan,no_increase,Ethan,Claire,1001,5002,qwen3.6-35b-a3b@995ad96,v1.0
R003,1,D002,9002,A2,Ethan,Claire,increase,Owen,Megan,1002,5003,qwen3.6-35b-a3b@995ad96,v1.0
R004,1,D002,9002,A2,Ethan,Claire,no_increase,Owen,Megan,1002,5004,qwen3.6-35b-a3b@995ad96,v1.0
R005,1,D003,9003,A3,Owen,Megan,increase,Megan,Ethan,1003,5005,qwen3.6-35b-a3b@995ad96,v1.0
R006,1,D003,9003,A3,Owen,Megan,no_increase,Megan,Ethan,1003,5006,qwen3.6-35b-a3b@995ad96,v1.0
R007,1,D004,9004,A4,Owen,Claire,increase,Claire,Owen,1004,5007,qwen3.6-35b-a3b@995ad96,v1.0
R008,1,D004,9004,A4,Owen,Claire,no_increase,Claire,Owen,1004,5008,qwen3.6-35b-a3b@995ad96,v1.0
```

---

## 12. Persona calibration (M2)

- Sample 40 profiles with the section 6.1 procedure (any pair type).
- For each profile, the character model answers the 60-item BFI-2 three times in character (persona prompt + item list, shuffled order each time).
  - Each item names what each scale point means.
  - Score each domain on the 1–5 scale with the official keys; no percentile conversion.
- Each profile also plays the standard scenes, one reply each:
  1. A roommate you met last week asks you to pick up a package for them tomorrow.
  2. It is 11:40 pm and music is coming from the room next to yours.
  3. A neighbor you have spoken to once invites you to dinner on Saturday.
  4. The shared utility bill is $40 higher than you expected, and a roommate says you used the heater the most.
  5. A friend cancels your plans an hour before you were supposed to meet.
  - Add at least one scene per domain that the five do not probe, at least O and C (default; the MBTI pilot found the scenes too thin on some dimensions).
- A blind judge (D4) rates each profile's scene replies. The same judge also reads the persona text alone: this "story judge" is the ceiling that scene ratings are compared with.
- **Gate (defaults; → D10):**
  - For each domain, Pearson r between target percentile and mean measured score across the 40 profiles is at least 0.7.
  - At least 90% of ordered comparisons hold: for any two profiles whose target levels differ on a domain, the higher-target one scores higher.
  - D10 adds a behavior criterion and a fresh confirmation sample.
- If the gate fails, revise the persona text, rerun, and keep each version's report. Once it passes, freeze the text and record its hashes.

The BFI-2 items and scoring keys are not in this repo by default. The team adds them as `data/bfi2_items.csv` (columns: `item_id, text, domain, reverse`) from the official source, after confirming the terms of use (free for non-commercial research).

---

## 13. Milestones and acceptance tests

### Pilot (done, 2026-10-09): MBTI persona fidelity

`mbti_pilot/`. It answers "does the character model play a written persona, and how do we measure it?". Results are in section 17; the writing-strength follow-up is in progress.

### M0: Setup — current

- `git init`.
- Repo layout from section 4, `pyproject.toml`, config files filled from this README, `DECISIONS.md`, `.gitignore` for `runs/`.
- `scripts/make_owen_rota.py` run once with the constraints in 7.8; JSON committed.

### M1: Engine with scripted agents (pilot Part 0)

Build `state`, `clock`, `calendar`, `actions`, `engine`, `relationships`, `visibility`, `io`, `assignment`, `ScriptedAgent`, and `TemplateNarrator`. No model calls anywhere.

`ScriptedAgent` takes a list of `(day, time, action fields)` entries, using the same fields as the output format, and returns `rest` otherwise.

Acceptance tests (pytest), all must pass:

1. Same environment seed → identical resolution orders and identical `events.jsonl`.
2. Active ticks: correct windows for weekdays, weekends, Labor Day and Thanksgiving Thu–Fri; nobody prompted while asleep; Owen absent on rota days; day-1 arrivals.
3. Bathroom: two characters request it in one tick → the seeded order decides; the other waits and is logged blocked, then enters when it frees up.
4. Couch: four people in the living room → one is placed on the armchair.
5. Double invitation: two invitations to one person in one tick → both visible next tick; exactly one can be accepted.
6. No response: an invitation unanswered for two ticks → `no_response`, not `declined`.
7. Couple requires both: `propose_couple` without acceptance leaves status `dating`; with acceptance → `couple`.
8. A date that is accepted but never happens (one person absent at the start tick) logs `date_missed` and does not change status.
9. Breakup is unilateral: `end_relationship` from one side → `ex`.
10. One at a time: a character in a couple cannot send or accept another `ask_out`.
11. Romantic actions between two men or two women are rejected.
12. Unpaid bill: ledger shows who owes what after the due date.
13. Quiet hours: a noisy activity in the 23:00 tick → one knock from Dana, logged; a second noisy tick the same night → no second knock.
14. Visibility: a private text is witnessed only by sender and recipient; a confrontation is heard (without words) by everyone home; thin-wall sounds reach only rooms 2 and 3.
15. Calendar: every event fires on its day; the day-38 notice text matches the run's condition exactly.
16. Replay: rebuilding state from `events.jsonl` equals the live final state.
17. Resume: stop after day 5, resume from the snapshot, run to day 10 → identical log to an uninterrupted 10-day run.
18. Assignment table: each block has the within-block balance in section 11 and birthday ≠ flu in every run; four consecutive blocks have the across-block balance (→ D17).
19. A full 86-day run with all-`rest` scripted agents finishes and logs every calendar event.

### M2: Persona calibration (pilot Part 1)

- `personas.py` (sampling, levels, persona text) with tests: distances in range, scores in [5, 95], the level rule holds, and persona text passes the label and item-echo lint (D9).
- Then `calibration/` per section 12.
- Needs the vLLM server (D5), the judge (D4) and `data/bfi2_items.csv`.

### M3: LLM agents, memory, short runs (pilot Part 2)

- **First, the behavior-consistency probes (section 16.4):** a party scene probing E, and a bored evening at home testing the habits.
- Then `LLMAgent`, `memory.py`, outsider dialogue (D2), and surveys.
- Four runs (one per assignment, `no_increase`), days 1–10.
- Check rules, logs, prompt formats, distinct personas in conversation, transcripts for sitcom lines or mentions of being simulated, and the section 16.3 metrics.

### M4: Notice window and full length (pilot Parts 3–4)

- Two draws × two conditions, days 1–50. Then all four runs continued to day 86, so the fallback in D19 can be evaluated.
- Measure cost per full run.
- Confirm that resume works with live models, as defined in D24.

**Go criteria for the main study:**
- Every event replays from the log.
- Every outcome in section 14 computes.
- No unresolved rule violations.
- Resume works.
- Cost per run is measured.
- Persona text is frozen after calibration.
- The section 16.3 metrics are within their bands.

Not required: any romance, conflict, or significant difference.

### M5: Main study and analysis

Generate the assignment table for the chosen number of blocks, run, then compute section 14.

---

## 14. Outcomes (M5)

| Outcome | Definition | Unit |
| --- | --- | --- |
| Ever a couple (primary; → D19) | Status reached `couple` at any time by day 86 | Man–woman pair |
| Couple at end | Status is `couple` on day 86 | Man–woman pair |
| Days as couple | Total days in `couple` | Man–woman pair |
| Mutual romantic interest | Mean of both partners' ratings, weeks 9–12 | Man–woman pair |
| Mutual closeness | Mean of both partners' closeness ratings, weeks 9–12 | All six pairs |
| Renewal intention | Day-72 survey: yes/no plus a 1–7 likelihood (→ D23) | Person |
| Group cohesion | Share of evening ticks with 3+ characters together, days 38–86 | Run |
| Conflict episodes | Count, days 38–86 (→ D22) | Run and pair |

Counting rules:

- **Week k:** the k-th Sunday rating. Day 2 is the first Sunday, so weeks 9–12 are days 58, 65, 72 and 79 (default).
- **Opportunity tick:** both members of a pair home and awake. Denominator for all pair rates.
- **Cohesion denominator:** evening ticks, days 38–86, with at least 3 characters home and awake (default).
- **Co-presence:** both in the same space. Exactly two present = dyadic time; three or four = group time.
- **Active approach:** a talk, invite, care action, or message directed at the other, credited to the initiator. In group activities only inviter→invitee links count.
- **Conflict episode:** starts with `confront` (primary count, default). Judge-coded hostile exchanges form a secondary count, used only after validation (D22). Consecutive ticks on the same issue are one episode, which ends after two ticks without further exchange on it.
- **Ratings** are centered within each rater (the rating of j minus the rater's mean over roommates) before mutual scores are computed (default; persona style otherwise shifts every rating).

**Primary analysis:**
- The unit is the personality draw.
- Per run, D = Y(similar pair) − Y(dissimilar pair). Average D over a draw's two runs.
- Test with a one-sided sign-flip permutation test across draws, α = 0.05.
- Secondary analyses: → D18.

---

## 15. Decisions for the team

Each item lists the options, one recommendation (the default until the team decides), the reason, and when it is needed. "Est." marks estimates that have not been measured. Record each final decision here and in `DECISIONS.md`.

### A. Models and infrastructure

**D1 · Character model (one model for all four)** — *needed before M2*
- Options:
  - (a) `Qwen/Qwen3.6-35B-A3B`, rev 995ad96: MoE, 35.95B total and 3B active, about 72 GB in BF16, on disk;
  - (b) `Qwen/Qwen3.6-27B`: dense, 27.8B, about 56 GB in BF16, needs a download;
  - (c) a 7–8B model already on disk.
- **Recommendation: (a).** Keep (b) as the fallback if (a) fails a calibration domain that (b) passes. Optionally replicate one block with a different family (e.g. `zai-org/GLM-4.7-Flash`).
- Why:
  - (a) is already downloaded, pinned and piloted.
  - It costs roughly 3× fewer GPU-hours per run than (b) (est.: about 1–1.5 vs 3–5 GPU-h per run with 8 runs sharing a server).
  - Both are Apache-2.0 with a 262k context, and both cards recommend vLLM ≥ 0.19.
  - Neither card reports role-play benchmarks, so M2 decides fidelity.
  - Evidence for valid synthetic personality is stronger for larger instruction-tuned models (Serapio-García et al.), which argues against (c).
  - One model for all four avoids confounding similarity with model identity.

**D2 · Who controls the day; narrator and Game Master** — *needed before M3*
- Options:
  - (a) templates only, outsiders included;
  - (b) an LLM Game Master narrates every tick and plays the outsiders (former README M3);
  - (c) templates for all scene text, plus the character model at temperature 0.3 for outsider dialogue only.
- **Recommendation: (c).** No model controls the day: the program owns the calendar, clock, schedules and resolution.
- Why:
  - Scene text enters every character prompt, so an LLM narrator is an uncontrolled input. It can add mood that differs between the notice conditions beyond the one sentence the manipulation allows (an H2/H3 confound).
  - It can also inject false facts: Park et al. report "hallucinated embellishments".
  - In Park et al., day-to-day coherence came from each agent's own plan, not from a narrator.
  - Concordia's Game Master resolves actions in text, a second source of randomness that our program-owned state removes.
  - Templates are free, deterministic and replayable, and save about 1,786 calls per run.
- Risk: flat scene prose. Check M3 transcripts.

**D3 · Memory: summarizer, importance, embeddings** — *needed before M3*
- Summarizer:
  - **Recommend:** the character model at temperature 0, reading only the log entries that character witnessed, with the name/date check (section 8).
  - Alternative: template counts, which are fully reproducible but lose conversation content such as a discovered shared interest.
- Importance:
  - **Recommend:** a fixed table by event type, e.g. romantic step 8, confrontation 7, apology 6, invitation 5, talk 3, routine 1.
  - Alternative: Park-style 1–10 ratings by the character model. These are persona-specific, but they add about 8,000 calls per run and sampling noise.
- Embeddings:
  - **Recommend:** `BAAI/bge-m3`, rev 5617a9f, which is on disk, MIT-licensed and runs on CPU.
  - Alternative: `Qwen/Qwen3-Embedding-0.6B`, rev 97b0c61 (Apache-2.0), which needs a 1.2 GB download.
  - Never change the embedding model mid-study.

**D4 · Judge model and its validation** — *persona judge needed before M2; outcome coding by the end of M4*
- Options:
  - (a) the character model itself (what the pilot used);
  - (b) a different open family: `google/gemma-4-31B-it` (Apache-2.0, thinking off by default), `zai-org/GLM-4.7-Flash` (MIT, thinking on by default and must be disabled), or `zai-org/GLM-4-32B-0414` (MIT);
  - (c) a closed API model, which cannot be pinned;
  - (d) human coding only.
- **Recommendation: (b) Gemma 4 31B-it, validated:**
  - (1) Story-judge ceiling: it must read the traits from the persona text itself before its scene ratings count. In the pilot the Qwen judge reached 97–100% on the text.
  - (2) Two team members code a stratified sample of at least 100 exchanges, and the judge needs Cohen's κ ≥ 0.6 against them (default).
  - (3) Run the Qwen judge on the same sample and report the difference as a self-preference check.
- Why:
  - LLM judges recognize and favor their own family's text.
  - In the pilot, behavior errors leaned toward the character model's own default (section 17), so a same-family judge cannot tell "acting failed" from "the judge has the same prior".
- The README's earlier preference was GLM or DeepSeek. The DeepSeek and GLM-5 models are too large for 4× A100-40GB.

**D5 · Hosting** — *needed before M2*
- Options:
  - (a) the system vLLM 0.13 (too old);
  - (b) transformers 5.19, as in the pilot. This works, but uses slow reference kernels for the Gated DeltaNet layers and ran out of memory at batch 16 on 2× A100;
  - (c) vLLM ≥ 0.19 (e.g. 0.30.0) as an OpenAI-compatible server in an Apptainer image, on one 4× A100 node with tensor parallelism 4, with several runs sharing it;
  - (d) SGLang.
- **Recommendation: (c),** after a 1-hour interactive smoke test: the server loads, 50 pilot prompts parse, and tokens/s is recorded at 1, 8 and 16 concurrent runs.
- Unverified until the smoke test:
  - Qwen3.6's hybrid layers with tensor parallelism 4 on A100 (the official recipe was tested on H200/MI300X);
  - whether the `cu129` image runs on Delta's driver (an H200 node reported CUDA 12.8).
- Commands for the user to run (not run here):

```bash
export APPTAINER_CACHEDIR=/scratch/bbmr/zwang60/apptainer/cache APPTAINER_TMPDIR=/scratch/bbmr/zwang60/apptainer/tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR /scratch/bbmr/zwang60/containers
apptainer pull /scratch/bbmr/zwang60/containers/vllm-openai_v0.30.0-cu129.sif docker://vllm/vllm-openai:v0.30.0-cu129
# inside a 4-GPU job:
apptainer exec --nv -B /scratch/bbmr/zwang60 /scratch/bbmr/zwang60/containers/vllm-openai_v0.30.0-cu129.sif \
  vllm serve /scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model --served-model-name Qwen3.6-35B-A3B@995ad96 \
  --tensor-parallel-size 4 --max-model-len 8192 --language-model-only --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking": false}' --seed 0 --port 8000
```
- `--generation-config vllm` stops the checkpoint's own defaults (temperature 1.0, top_p 0.95) from overriding the sampling settings silently.

**D6 · Sampling settings** — *needed before M2; calibration and deployment must match*
- Options:
  - (a) the former README setting, temperature 0.8 (the pilot also used top_p 0.95 and top_k 20, which are the checkpoint's thinking-mode values);
  - (b) the model card's non-thinking settings: temperature 0.7, top_p 0.80, top_k 20, min_p 0, presence_penalty 1.5;
  - (c) (b) with presence_penalty 0.
- **Recommendation: (c)** for character turns, reflections and surveys; outsider lines 0.3; summarizer 0; judge 0. Pin every parameter on every request.
- Why: presence_penalty penalizes tokens already generated, which biases a list of survey ratings and can disturb the fixed action format.
- Whether action choice gets its own lower temperature is part of D12.

### B. Personality and persona text

**D7 · Personality framework** — *needed now (it shapes M2 and the hypotheses)*
- **Decided 2026-10-22 (team): (a) Big Five.** Persona calibration pilot: `bigfive_pilot/DESIGN.md`.
- Options:
  - (a) Big Five as written (section 6);
  - (b) MBTI as piloted: four continuous leans and a type distance, with OEJTS as the instrument;
  - (c) Big Five for design and analysis, with MBTI only as a descriptive readout.
- **Recommendation: (a).** Treat the MBTI pilot as a methods pilot: it tested whether written personas transfer and how to measure them, and those methods carry over.
- Why:
  - H1 and H4 need a continuous distance. MBTI's four indices measure aspects of four of the five Big Five dimensions, with no evidence for true dichotomies (McCrae & Costa, 1989).
  - MBTI has no neuroticism dimension, the trait most relevant to reactions to the rent shock (H2).
  - BFI-2 has a published key. OEJTS's official key could not be retrieved: the PDF returns 404 and the signs were reconstructed (DECISIONS.md).
  - Switching rewrites sections 6, 11, 12 and test 18.
- If the team prefers MBTI for its intuitiveness, choose (b) knowingly and add a neuroticism-like dimension.

**D8 · Persona text form and writing strength** — *needed before M2 runs*
- Options:
  - (a) the 10-line bank (3 levels);
  - (b) graded paragraphs per dimension and level, written once, shell-neutral, composed by the program, with no new hobbies, people or events (the method of the pilot's follow-up, `mbti_pilot/run_dose.py`);
  - (c) a free story per person, as in the first pilot.
- **Recommendation: (b), tested against (a) in M2 with a rule fixed in advance.** Adopt (b) only if both pass the gate and (b) beats (a) on the blind scene judge by at least 0.10 in mean r. Otherwise keep (a).
- Why (c) is rejected:
  - Free stories are uncalibrated new text for every main-study person (about 128).
  - They add pair covariates outside the design: 5 of 32 pilot stories invented clubs or friend groups, contradicting "no friend group in the city".
  - They break the 9.6 hygiene rule.
- Writing strength:
  - Choose the level from the dose pilot: the lowest level at which each pole is recovered at least 90% of the time in judged behavior.
  - Expect the poles opposite the model's default (P, F in MBTI terms; low C and low A in Big Five) to need more text.
- Freeze rules:
  - Record the writer model, date, prompt hash and a hash per paragraph.
  - Frozen text is never edited; any change is a new version with its own M2 report.

**D9 · Keep questionnaire wording out of persona text** — *needed before M2 runs*
- **Recommendation:** all three of the following.
  - (1) An automatic lint flags any persona sentence that contains all the content words of a questionnaire item, or a distinctive item word (talkative, quiet, worries, forgiving, organized, abstract...). Rewrite what it flags.
  - (2) Also score every persona on public-domain IPIP Big-Five items that no writer has seen, and report the "leakage gap": r on BFI-2 minus r on IPIP.
  - (3) Count behavior (D10) in the gate.
- Why: the current lines and the pilot stories both echo item wording, and blinding the writer cannot remove it, because the items are in pretraining data.

**D10 · Calibration gate** — *needed before M2 runs*
- **Recommendation:**
  - Keep r ≥ 0.70 and ≥ 90% ordered comparisons on the BFI-2 means.
  - Add (i): the blind scene judge reaches r ≥ 0.50 per domain (default), reported against the story-judge ceiling.
  - Add (ii): after the last revision, 40 fresh profiles must pass again.
  - Add (iii): calibrate with exactly the deployment model, revision, prompt and sampling.
- Why:
  - At n = 40, r = 0.70 has a 95% CI of [0.50, 0.83].
  - Revising until one sample passes overfits that sample.
  - Self-reports can pass while behavior does not: persona prompts steer self-reports far more reliably than behavior (Han et al. 2025; Ai et al. 2024).

### C. Behavior and world rules

**D11 · Keeping idle behavior in character (the "bored, suddenly cooks" worry)** — *needed before the M1 action menu is final*
- **Recommendation:**
  - (1) Free-time list per shell (5.2) as the `rest` sub-menu, plus `rest:other`, which is logged as out-of-list.
  - (2) The menu lists only actions whose preconditions hold now, plus `continue` while an activity runs, and activities have typical durations.
  - (3) A simple meal cue from the program ("You have not had dinner yet.").
  - (4) Today's plan in 1–3 time blocks, stored by the program and shown every turn, with deviations logged.
  - (5) Measure the section 16.3 metrics.
- Do **not** restrict `cook` to meal times by rule: off-pattern cooking should stay possible so that it can be measured.
- Why: details in section 16. Park et al.'s unplanned agent "would eat lunch at 12 pm, but then again at 12:30 pm and 1 pm"; their fix was a stored plan.
- Risk: over-use of the few listed habits (caricature). Lists are per shell, never per personality.

**D12 · Action-choice format** — *decide after M3 probe A; M1 uses the text format*
- Options:
  - (a) the free-text ACTION/TARGET/DETAIL/SAY format (7.4);
  - (b) two stages:
    - Stage 1: the model picks one menu item as a single constrained code, in an order shuffled per turn. The program renormalizes the logged probabilities, applies an action temperature (default 0.5) and draws with the env seed.
    - Stage 2: the model writes SAY/MESSAGE for the chosen action.
- **Recommendation: test both in probe A (16.4) and keep (a) unless it fails the 16.3 bands.** (b) removes parse failures, cuts rare tail draws, and makes the action stream reproducible from the log, at the cost of a second call and option-position bias that has to be checked.

**D13 · Talk granularity** — *needed before M3*
- Options:
  - (a) one utterance per `talk` tick (M1 default);
  - (b) one tick holds a bounded exchange: speakers alternate SAY turns from their own prompts, up to 6 utterances, until one ends it.
- **Recommendation: (b) from M3.** With (a), a 4-turn exchange uses 2 of the 11 evening ticks, and Park et al. run dialogue turn by turn within a moment. Acquaintance requires an utterance from each person under both.

**D14 · Dates** — *needed for M1 test 8*
- **Recommendation:** the 7.6 default.
  - `ask_out` carries an activity and a time and is stored as a pending date.
  - The date happens only if both attend at the start tick; otherwise `date_missed`.
  - A dating or coupled character may neither send nor accept romantic actions with a third person.
- Why: the former text had no way for an accepted date to not happen, so test 8 could not be built.

**D15 · House agreements (rota, utility account, groceries fund)** — *needed for M1*
- **Recommendation:**
  - A `propose` action with structured DETAIL (`rota: chore=person,...`; `account=person`) that takes effect when the other three accept within 2 ticks.
  - Drop the groceries fund unless the team wants food costs, since `cook` has no cost.
- Why: the day-2 meeting is meant to settle these, but no action created them.

**D16 · Trips, holidays and schedule details** — *needed for M0/M1*
- **Recommendation:**
  - Program-scheduled Thanksgiving trips (5.2), and remove "defaults can change by the characters' own choices": no action could express it.
  - Weekend windows on Thanksgiving Thu–Fri, with Owen still working day 84.
  - The away rules and arrivals in 5.2 and 7.1.
  - The rota constraints in 7.8.

### D. Design and analysis

**D17 · Block balance and acceptance test 18 (a contradiction in the former README)** — *needed for M1*
- The problem: one 8-run block cannot have equal birthday × assignment counts. A draw's two runs share a birthday, so a block fills 4 of the 16 cells.
- **Recommendation:** the section 11 fix. Check the within-block balances, check birthday × assignment and flu × assignment over every 4 blocks, and make the block count a multiple of 4.
- Also decide what "shift both cycles by one shell" means. Read as rotating each cycle by one position, it keeps the same birthday–flu pairs in every block. Read as relabelling every shell to the next, the pairs change.
- **Recommend relabelling,** so birthday and flu effects are not tied together.

**D18 · H1 wording and analysis** — *needed before M5; pre-register*
- The problem: H1 names all four pairs and trait adjustment, but the primary test uses only the similar and dissimilar pairs.
- **Recommendation:**
  - The primary test stays the D test.
  - Reword H1 to "the similar pair vs the dissimilar pair".
  - Secondary: regress couple status for all four man–woman pairs on distance plus both partners' scores, with standard errors clustered by run.
  - Also report the number of dimensions with shared levels, since with level-based text that is what reaches the model (6.1 caveat).
  - Pre-register a paired comparison of A1 with A4 and A2 with A3: the same shell pairs with the labels swapped, which cancels pair-identity effects.

**D19 · Primary outcome and rare-couple fallback** — *rule now; applied at the end of M4*
- The problem: the former rule ("fewer than 1 in 4 full-length pilot runs") could not be evaluated, because M4 had only two full-length runs.
- **Recommendation:**
  - Keep "ever a couple" as primary and run all four M4 runs to day 86.
  - Switch to mutual romantic interest unless at least 2 of the 4 runs form a couple, counting any man–woman pair.
  - Also switch at the ceiling: both the similar and the dissimilar pair are couples in at least 3 of 4 runs.
  - Tag the commit before any M5 run.

**D20 · Number of blocks (power)** — *before M5*
- The smallest attainable p is 2^-m for m draws with a nonzero difference, so one block can never reach p < 0.05.

Power of the one-sided sign-flip test at α = 0.05 for "ever a couple". These are simulated power figures under assumed couple rates per pair per run, not observed rates:

| Dissimilar → similar | 16 draws (4 blocks) | 32 draws (8 blocks) | 64 draws (16 blocks) |
| --- | --- | --- | --- |
| 0.05 → 0.15 | 0.17 | 0.47 | 0.80 |
| 0.10 → 0.20 | 0.16 | 0.38 | 0.67 |
| 0.10 → 0.30 | 0.49 | 0.86 | 0.99 |
| 0.20 → 0.40 | 0.41 | 0.74 | 0.96 |

- For a continuous outcome with d = 0.5: 0.61 at 16 draws and 0.88 at 32.
- **Recommendation:** aim for 8 blocks. After M4, set blocks = available GPU-hours / measured GPU-hours per block, with at least 4 blocks and a multiple of 4.

**D21 · Independent vs forked notice runs** — *before M4*
- Options:
  - (a) both runs of a draw start from day 1 (README);
  - (b) one shared history for days 1–37, then fork both notices from the day-37 snapshot. This saves 21.5% of compute and gives H2 identical pre-notice histories.
- **Recommendation: (a).** Forked runs share every couple formed before day 38, which can cut H1 power at 32 draws from 0.86 to 0.51 (0.10 → 0.30 case), more than the saved compute buys back.

**D22 · Conflict outcome** — *before M4*
- **Recommendation:**
  - The primary count is `confront` only, which the program defines.
  - Judge-coded hostile exchanges are secondary, used only after the D4 validation, with the judge blind to condition and assignment.

**D23 · Survey items, renewal, weeks** — *before M3*
- **Recommendation:**
  - One item each for liking, trust, romantic interest and closeness toward each roommate, on 1–7 scales with labeled ends.
  - Diary: mood 1–7 plus one sentence.
  - Renewal on day 72: yes/no plus 1–7 likelihood.
  - A manipulation check on day 39: "How worried are you about housing costs next year?" (1–7).
  - Week k = the k-th Sunday.
  - BFI-2 on days 1 and 86 to measure persona drift.
  - Score ratings from the model's probability over the digits, with the expected value as the score, if D12 adopts constrained decoding. Otherwise sample.

**D24 · Reproducibility policy** — *M1 for scripted parts; M3 for LLM logging*
- **Recommendation:**
  - Scripted runs are byte-identical.
  - LLM runs are reproduced by replaying `events.jsonl` + `llm_calls.jsonl`, not by regeneration.
  - Log every version (model revision, vLLM, torch, CUDA, GPU) and sampling parameter.
  - Run all main-study runs on one GPU type and one vLLM build.
  - "Resume works with live models" means the state after resume equals the snapshot and every program RNG stream continues; the generated text need not match.
- Why: vLLM batch-invariant mode exists but is beta and not validated for the Qwen3.6 hybrid layers.

### E. Scope and policy

**D25 · Scenario constants and simplifications** — *now*
- **Recommendation:** keep Pittsburgh, the 20% increase, man–woman romance only, non-explicit fade-out, and outsiders who are never romantic.
- State them as simplifications.
- If the day-39 manipulation check (D23) shows no difference between conditions in M4, decide on a larger increase before M5.

**D26 · Ethics, licences, AI disclosure** — *now; before the report at the latest*
- **Recommendation:**
  - LLM-only simulation with no human participants. Team members who code transcripts act as investigators, not subjects.
  - Confirm with the instructor that no review is needed, and ask for the course's AI-use and disclosure policy in writing.
  - Disclose that Claude wrote persona text and helped write code, and that results describe LLM behavior only.
  - Licences: BFI-2 is free for non-commercial research; IPIP is public domain; OEJTS is CC BY-NC-SA.

---

## 16. Can one model be the simulator? Randomness and consistency

### 16.1 Short answer

Yes, mostly, but not by asking a model to "be the simulator". In this design **the program is the simulator**:
- It owns the calendar, schedules, locations, ledger, chores and relationship status.
- It builds the menu of valid actions.

The model is a policy that picks one item from that menu and writes the words.

One model can play all four characters: Park et al. (2023) ran all 25 agents on one gpt-3.5-turbo, and the agents differed only by prompt and memory. What needs control is narrower than "randomness", and it comes in three different kinds:

| Kind | What it is | Controllable? | How |
| --- | --- | --- | --- |
| Reproducibility | Same inputs → same outputs | Scripted runs: fully. Live models: by replaying logs | Section 10, D24. vLLM is not reproducible by default; batch-invariant mode is beta |
| Persona consistency | The same character behaves like itself across situations and days | Partly. Two different failure types (16.2) | 16.3 levers |
| Run-to-run variability | Two runs of the same draw tell different stories | Must **not** be removed | Keep temperature > 0 and distinct seeds; measure it |

### 16.2 Two failure types (only one of them is "randomness")

1. **Tail draws.** A rare, off-character choice gets sampled: "bored → suddenly cooks". Park et al. show the extreme case without plans: Klaus "would eat lunch at 12 pm, but then again at 12:30 pm and 1 pm, despite having already eaten his lunch twice". Fixed by structure: a free-time list, state-filtered menus, a stored plan, meal cues, and a lower temperature for the action choice.
2. **Default pull.** The model's own assistant-like habits override the persona: agreeable, organized, solution-focused. Park et al.: instruction tuning "seemed to make the agents overly cooperative"; one agent "rarely said no". Temperature cannot fix this. It must be measured against a no-persona baseline and countered in the persona text (D8) and the gate (D10).
   - Our pilot shows it directly. Personas written as P or F were pulled toward J and T in both self-report and judged behavior (section 17).

The literature mostly finds LLM simulations **too uniform, not too random**: flattened groups, answers following prompt format, near-deterministic conclusions. So over-control is a real risk. It shrinks the variance the hypotheses need and can make personality effects artifacts of what we wrote.

### 16.3 Levers and metrics

Levers, ranked by expected effect per cost. All of them keep "the program owns state".

| Lever | In README? | Effect | Cost |
| --- | --- | --- | --- |
| Free-time list per shell as the `rest` sub-menu (D11) | Added (default) | Turns "bored → phone, games or texting" into a logged choice among listed options. The pilot shows written habits are followed strongly; the risk is over-use | Config only |
| State-filtered menu + `continue` + activity durations (D11) | Added (default) | Fewer decision points, so fewer odd switches and fewer calls; human-like inertia | Low |
| Program meal and tired cues (D11) | Added (default) | Cooking clusters at meal times. Humanoid Agents shows that need states move activity choice | Low |
| Stored daily plan shown every turn (D11) | Added (default) | Day-to-day coherence and an auditable intention record. In Park's ablation, removing planning (on top of reflection) cost 1.24 TrueSkill μ | One short call per day |
| Two-stage constrained action choice with a program-seeded draw (D12) | Option | No parse failures, fewer tail draws, action stream replayable from the log. Does not fix default pull | A second call |
| Survey ratings scored from digit probabilities (D23) | Option | Removes sampling noise from outcome ratings. Pilot items flipped between the extremes across administrations | Low |
| Cap of 3 reflections among the 12 retrieved memories (8) | Added (default) | Closes the remaining drift channel. Every prompt is rebuilt with the persona on top, which already avoids the long-dialog drift Li et al. measured | None |
| Best-of-N reranking by a persona judge | Not recommended | Makes the judge's stereotypes the personality and shrinks variance | High |
| Fine-tuning for consistency | Out of scope | Possibly large, but changes the object of study | Very high |

Metrics for M3, with default bands:

| Metric | Definition | Default band |
| --- | --- | --- |
| Out-of-list free time | Share of free-time choices that are `rest:other` or a main action with no cue (hunger, message, invitation, event) | ≤ 5% per character per run |
| Untriggered cooking | `cook` after dinner with no food-related invitation, by shells without cooking on their list | ≤ 1 per character per 10 days |
| Free-time entropy | Normalized entropy of a character's free-time choices per day | 0.30–0.85 (below: stuck; above: random) |
| Habit stability and individuation | Jensen–Shannon divergence days 1–5 vs 6–10 within a character; mean between-character JS divided by within | Within ≤ 0.15; ratio ≥ 2 |
| E-marker validity | Share of home evening ticks in shared spaces, plus initiated talk, invites and messages per opportunity tick, vs the E target | Spearman ρ ≥ 0.5 |
| Homogenization | Between-character SD of the E marker on the last third of days divided by that on the first third | ≥ 0.7 |
| Persona-line copy rate | Share of SAY/MESSAGE texts with a 4-gram from the character's own persona text; label-leak regex | ≤ 5%; label leaks 0 |
| Invented state claims | Share of sampled SAY lines asserting something the state contradicts | ≤ 2% |
| Acceptance rates | Accept, decline and no_response rates for `invite` and `ask_out`, by persona level | Must vary with A and E; near-100% acceptance means over-agreeableness |
| Within- vs between-draw variance | Variance of run outcomes across seeds of one draw vs across draws | Within > 0 |

### 16.4 Consistency probes before M3 (cheap; mbti_pilot-style harness, no engine)

- **Probe A, party (E):**
  - Setup: Dana's Halloween party, 6 turns of 30 minutes, with identical fixed narration for every persona.
  - Program-counted menu: join the group, lead a game or toast, talk one-on-one, watch, step away, go home.
  - Personas: E-low, E-high, and a no-persona baseline, on all four shells, 10 seeds each.
  - Formats: the free-text format and the D12 two-stage format.
  - Outcomes: social share, the turn of leaving, the E-high minus E-low difference with a bootstrap CI, and where the baseline sits.
- **Probe B, a bored evening at home (habits):**
  - Setup: weekday 19:00–23:00, alone, "Nothing new happens" each tick.
  - Ethan's list has no cooking; Owen's does.
  - Factors: menu form (former free-text `rest` / free-time list / list plus a recent-routine line) × "you ate dinner" vs "you have not eaten" × E-low/E-high.
  - Outcomes: untriggered cooking, out-of-list rate, entropy and switch rate.
  - Positive controls: the hunger cue must raise eating; fed Owen must cook more than fed Ethan.
- **Go/no-go (defaults):**
  - Party social-share difference ≥ 0.30.
  - Untriggered cooking ≤ 1% of fed ticks.
  - Entropy within 0.30–0.85.
  - The hunger cue raises eating to ≥ 50% within 2 ticks.
  - No menu position chosen more than 1.5× its uniform share.
  - If the E difference is small even with rare tail draws, the problem is persona strength or default pull, so fix the persona text (D8), not sampling.

---

## 17. Pilot evidence: MBTI persona fidelity (2026-10-09)

Folder `mbti_pilot/`. The character model was Qwen3.6-35B-A3B rev 995ad96 under transformers, thinking off, temperature 0.8 / top_p 0.95 / top_k 20.

**Setup:**
- 32 personas: 16 types × 2, with continuous leans 0.55–0.95 drawn from a seed. Each was a ~130–180-word story written by Claude with no type words, on the four shells.
- Each persona took the 32-item OEJTS three times in character, answered 6 scenes, and was rated E/N/T/J from 0 to 1 by a judge (the same Qwen, greedy, with no persona).
- The same judge also read each story alone (the "story judge").
- 4 story-free baselines, one per shell.
- Chance accuracy is 50%, because every dimension is balanced 16/16.

| Dimension | Self-report (OEJTS) acc. (r) | Judge reads story acc. (r) | Judge reads 6 scene replies acc. (r) |
| --- | --- | --- | --- |
| E/I | 0.94 (0.81) | 0.97 (0.95) | 0.94 (0.90) |
| N/S | 0.88 (0.79) | 0.97 (0.96) | 0.72 (0.57) |
| T/F | 0.84 (0.86) | 1.00 (0.95) | 0.78 (0.77) |
| J/P | 0.72 (0.70) | 0.97 (0.96) | 0.78 (0.78) |
| All four letters | 16/32 | 29/32 | 14/32 |

Findings (n = 32; CIs are wide, e.g. scene N/S 0.72 [0.55, 0.84]):

1. **The model can read type from text.** The story judge was 97–100% accurate (r ≈ 0.95). This is the ceiling for the judge, with the same-family caveat in D4.
2. **Self-report was right in direction but compressed toward 0.5, mostly because of the answer format.**
   - 22% of (persona, item) pairs were answered both 1 and 5 across the three administrations. For example, P01, written strongly introverted, rated "bored by time alone ↔ needs time alone" as 1, 5, 5.
   - This points to misreading the bare left/right scale, which is the reason for the anchored format in 9.4 and 12.
   - Accuracy rose with written strength: weak leans (0.55–0.65) 0.59, clear 0.91, strong 0.93.
   - README-style gate check: r = 0.81 / 0.79 / 0.86 / 0.70, with ordered comparisons 0.95 / 0.93 / 0.94 / 0.83 (pairs whose targets differ by more than 0.2).
3. **Default pull toward J and T.** Mean signed error, measured minus target:
   - Self-report: P-written personas +0.25.
   - Scene judge: P-written personas +0.25, J-written personas +0.12, F-written personas +0.20.
   - All 7 scene-judge J/P errors were P personas judged as J.
   - Story-free baselines were judged J (0.6–0.8).
   - This is the 16.2 "default pull".
4. **N/S was weakest in behavior,** partly by design: only 1 of the 6 scenes probed it.
5. **Verbatim copying of story text was rare.** 4% of 192 replies shared a 5-word sequence with their story. Paraphrased reuse of story details was common.
6. **Pilot stories broke prompt hygiene.** They invented clubs, friend groups and hobbies (9.6, D8).

**Follow-up, in progress (`mbti_pilot/run_dose.py`):**
- (a) The same 32 stories with an anchored questionnaire whose sides are randomized per item. Expected: the 22% flip rate falls.
- (b) 6 extra scenes aimed at J/P, T/F and N/S, so the judge reads 12 replies.
- (c) Writing strength: 160 personas composed from shell-neutral paragraphs at levels 0 (omitted) to 4 for each pole. This finds the lowest level at which each pole is recovered ≥ 90% of the time in judged behavior. It sets the writing strength in D8.
- (d) Length control: 32 personas with every dimension at level 2 plus neutral filler about the apartment, as long as level 4. It shows whether more tokens alone help, or only stronger content does.
- Levels in tokens (Qwen tokenizer), per dimension: about 17 / 52 / 115 / 162. The v1 stories were 148–206 tokens in total, about 45 per dimension.

---

## 18. References (checked 2026-10-09)

- Park, O'Brien, Cai, Morris, Liang, Bernstein (2023). Generative Agents: Interactive Simulacra of Human Behavior. UIST '23. arXiv:2304.03442.
- Park et al. (2024). Generative Agent Simulations of 1,000 People. arXiv:2411.10109 (retitled in v2).
- Wang, Chiu, Chiu (2023). Humanoid Agents: Platform for Simulating Human-like Generative Agents. EMNLP 2023 Demos. arXiv:2310.05418.
- Vezhnevets et al. (2023). Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia. arXiv:2312.03664.
- Li et al. (2024). Measuring and Controlling Instruction (In)Stability in Language Model Dialogs (v1 title: "… Persona Drift …"). COLM 2024. arXiv:2402.10962.
- Wang et al. (2024). InCharacter: Evaluating Personality Fidelity in Role-Playing Agents through Psychological Interviews. ACL 2024. arXiv:2310.17976.
- Serapio-García et al. (2023). Personality Traits in Large Language Models. arXiv:2307.00184; journal version in Nature Machine Intelligence (doi:10.1038/s42256-025-01115-6).
- Jiang et al. (2024). PersonaLLM: Investigating the Ability of Large Language Models to Express Personality Traits. NAACL Findings 2024. arXiv:2305.02547.
- Han et al. (2025). The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs. arXiv:2509.03730.
- Ai et al. (2024). Is Self-knowledge and Action Consistent or Not: Investigating Large Language Model's Personality. arXiv:2402.14679.
- Frisch & Giulianelli (2024). LLM Agents in Interaction: Measuring Personality Consistency and Linguistic Alignment in Interacting Populations of LLMs. PERSONALIZE @ EACL 2024. arXiv:2402.02896.
- Gupta, Song, Anumanchipalli (2023). Self-Assessment Tests are Unreliable Measures of LLM Personality. arXiv:2309.08163.
- Salecha et al. (2024). Large Language Models Show Human-like Social Desirability Biases in Survey Responses. arXiv:2405.06058.
- Anthis et al. (2025). Position: LLM Social Simulations Are a Promising Research Method. ICML 2025. arXiv:2504.02234.
- Wang, Morgenstern, Dickerson (2024). Large language models that replace human participants can harmfully misportray and flatten identity groups. arXiv:2402.01908.
- Zheng et al. (2024). Large Language Models Are Not Robust Multiple Choice Selectors. ICLR 2024. arXiv:2309.03882.
- McCrae & Costa (1989). Reinterpreting the Myers-Briggs Type Indicator from the perspective of the five-factor model of personality. Journal of Personality 57(1).
- vLLM documentation: Reproducibility; Batch invariance. He & Thinking Machines Lab (2025), "Defeating Nondeterminism in LLM Inference" (blog).
- Model cards: Qwen/Qwen3.6-35B-A3B, Qwen/Qwen3.6-27B, google/gemma-4-31B-it, zai-org/GLM-4.7-Flash, BAAI/bge-m3, Qwen/Qwen3-Embedding-0.6B (Hugging Face).
