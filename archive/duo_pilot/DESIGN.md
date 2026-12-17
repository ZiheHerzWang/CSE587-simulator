# Duo pilot: one man and one woman, move-in weekend

Before the 4-person engine exists, we run two roommates for days 1–2 (Sat Sep 5 and Sun Sep 6, 2026). The goal is to see four things:

1. Whether first-meeting conversation feels like real people.
2. Whether dialogue moves liking and attraction in sensible directions.
3. What each person privately thinks.
4. Whether a needs-driven day (eating, drinking, bathroom, exercise, sleep, mood) looks human.

Findings feed the README decisions (D11–D13, D23).

Rule kept from the README: **the program owns all state; each character's LLM only chooses actions, reacts, and speaks.** Body and mood values are program state. The character never sees numbers, only words. The character decides what to do about them, for example not eating when upset even if hungry.

All numbers below are **defaults** (in `world.py`), meant to be tuned after reading the first transcripts.

Revised since by the design review (C01–C40) and the code review of 2026-10-10: where this file differs, `world.py`, `sim.py`, `probes.py` and the duo section of `../DECISIONS.md` are current.

## Runs

- Two pairs, each over 3 seeds, for 6 runs in total:
  - **Ethan + Claire**: a blunt, pressured, marriage-minded man and a woman who wants a spark.
  - **Owen + Megan**: a smooth, casual flirt and a woman wary of smooth talkers.
- The character cards follow the cast table from 2026-10-09:
  - Ethan: I, J, 直男 (not smooth), parents push him to find a girlfriend, wants something serious.
  - Owen: E, J, a smooth flirt, dating for fun.
  - Megan: I, J, wants something serious, distrusts very smooth flirting.
  - Claire: I, P, not looking for anything serious, needs a spark, and finds careful, polite men boring.
  - T/F and S/N are not written (level 0), because the cast did not fix them.
- Persona text:
  - shell facts (README 5.2);
  - the letters above at strength level 3 from `mbti_pilot/paragraphs.json` (version A), pending the dose results;
  - a romance and family paragraph;
  - the shell's free-time list.

## Apartment and clock

- Two bedrooms and two bathrooms; each bedroom has its own bathroom. The kitchen and living room are one shared open space ("common"). The spaces are therefore `<name>'s room` (bathroom included), `common`, and `out`.
- Ticks are 30 minutes. The awake window is 09:00–23:30, so a character can be awake for at most 29 ticks a day. Asleep from 23:30, or earlier if they choose to go to bed. Day 2 starts at 09:00.
- Day-1 arrivals: Claire 10:00, Ethan 12:00, Megan 13:30, Owen 15:00. Before arriving they are `out` (traveling), they ate breakfast at 08:00, and their needs keep changing.
- Day 1 move-in: each arrives with boxes, with 4 ticks of unpacking to do (default).
- Day 2:
  - Every character has one family contact. Only Ethan's carries pressure:
    - Claire's mom texts at 10:00;
    - Megan's mom calls at 11:00;
    - Owen's brother texts at 11:00;
    - Ethan's mom calls at 19:00 and asks, again, whether he has met anyone.
  - Claire plans lessons in her room from 14:00 to 16:00. She is busy then, but messages still reach her.
- Outsider lines are fixed templates, not LLM text.

## Body and mood (program state, 0–100, logged every tick)

| Variable | Per awake tick | Asleep (per tick) | Changed by | Shown as words |
| --- | --- | --- | --- | --- |
| Hunger (0 full) | +4; +8 more during exercise | +1.5 | Eating: −satiety of the dish | <30 not hungry; 30–55 a little hungry; 55–75 hungry; ≥75 very hungry |
| Thirst (0 fine) | +5; +10 more during exercise | +1.5 | Drinks: water −45, tea −35, coffee −25, soda −30; a meal −10 | <30 not thirsty; 30–60 a bit thirsty; ≥60 thirsty; ≥80 very thirsty |
| Bladder | +2, plus half of the pending fluid moving in each tick (so drinking shows up 1–2 ticks later) | +1 | Drinks add pending fluid: water 30, tea 25, coffee 20, soda 20. Exercise −6 per tick (sweat). The bathroom resets it to 0 | ≥70 "you need to use the bathroom"; ≥90 "you urgently need the bathroom" |
| Energy (100 rested) | −3; −10 more during exercise; −2 more if hunger ≥ 75 or thirst ≥ 80 | — | Morning energy = 40 + 0.6 × sleep quality. Rest or a nap +4 per tick. Coffee +15, then −5 two ticks later | ≥70 energetic; 45–70 fine; 25–45 tired; <25 exhausted |
| Mood (50 neutral) | −2 per tick for each of: hunger ≥ 75, thirst ≥ 80, energy < 25; −3 if bladder ≥ 90; +6 per tick of exercise (shown afterwards) | — | Food taste: good +4, okay 0, bad −4. A conversation's closing reaction gives MOOD −2..+2, times 3 (also after a call). Day events (none on days 1–2; payday +10 on later days) | ≥70 great mood; 58–70 good; 42–58 okay; 30–42 a bit down; <30 bad mood |

**Morning mood** = 50 + 0.5 × (yesterday's bedtime mood − 50) + 0.4 × (sleep quality − 60) − 3 × (busy hours scheduled today) + day events. Day 1 uses 50 + move-in stress (−5).

**Sleep quality** (computed at bedtime, 0–100):
- Start at 75.
- −3 for each 30 minutes in bed after 23:00.
- −0.3 × max(0, 50 − mood).
- −0.2 × max(0, hunger − 60) and −0.2 × max(0, thirst − 60).
- −12 if they had coffee after 15:00.
- −5 for each tick the other person makes noise in the common space after this person went to bed (TV, music, cooking, a call).
- Plus seeded noise drawn from N(0, 8).
- The character is told about it the next morning, e.g. "You slept badly: you woke up twice."

## Food

- **What each character brought:**

  | Character | Brought |
  | --- | --- |
  | Claire | coffee + crackers |
  | Ethan | instant noodles ×2 + granola bars |
  | Megan | bread + peanut butter + tea |
  | Owen | pasta + jar sauce |

- **Sources:**
  - grocery store, a 10-minute walk away, 1.5 hours round trip;
  - delivery (arrives next tick): pizza, pad thai, burger, sushi, burrito bowl, salad;
  - eating out (1–2 hours): diner, ramen place, taco place;
  - home cooking, if they have groceries: pasta, stir-fry, omelet, chili, grilled cheese, salad.
- Each dish has a satiety value (snack 20, light meal 40, meal 60) and a prep time.
- **Taste** is a world outcome drawn by the program from a seeded RNG the first time a character eats a dish:
  - good 0.55, okay 0.30, bad 0.15;
  - +0.15 to good when it is cooked by someone with cooking among their interests (Owen, Megan);
  - +0.10 to bad for a cook's first try of a recipe.
- The eater is told the result, e.g. "The pad thai is greasy and too sweet; you don't like it."
- The outcome is remembered and shown in later menus ("pad thai, which you didn't like").
- **Shared meals:** taste is drawn per eater, with the cook's modifier.

## What a character can do (menu built from state each turn)

- **Main action:**
  - `eat <dish>` (what they have now);
  - `cook <dish>` (for themselves or for both);
  - `order <dish>`;
  - `eat_out <place>`;
  - `grocery` (1.5 h; adds 6 home-cooked-meal servings and snacks);
  - `exercise <run | home workout | climbing gym>`, where climbing is only for Owen and Claire;
  - `unpack`;
  - `rest <free-time activity>`;
  - `go <space>`;
  - `talk <person>` (same space);
  - `text <person>`;
  - `invite <person> <eat together | cook together | grocery together | walk | watch something | help unpack>`;
  - `accept` / `decline`;
  - `sleep` (from 21:30);
  - `continue`.
- **Also, one quick action in the same turn:** drink X, use the bathroom, or a quick snack X.
- **Turn output:**

  ```
  THOUGHT: <private, 1-2 sentences>
  ACTION: <action>
  DETAIL: <the specific option>
  TARGET: <person, if any>
  SAY: <words, if speaking>
  ALSO: <optional quick action>
  ```

- An unparsable turn is asked once more with the error. After that the character continues their current activity, or rests if they have none.
- **When a character is prompted** (README 7.3 rule): awake, not out, and any of:
  - something new happened (the other entered the common space, spoke, texted or invited them);
  - their activity ended;
  - a body word changed band (e.g. they became "hungry");
  - an hour has passed since their last turn.

## Conversation

- Turn by turn: the listener reacts first, then speaks.

  ```
  INNER: <private reaction to what was just said>
  LIKING: <1-10>
  ATTRACTION: <1-10>
  SAY: <words>
  CONTINUE: <yes | no>
  ```

- At most 12 utterances per conversation (default), 6 per tick of a joint activity.
- When the conversation ends, both give a closing reaction:

  ```
  INNER: ...
  LIKING: ...
  ATTRACTION: ...
  MOOD: <-2..+2>
  ```

- Body words appear in the conversation prompt too, so an urgent bathroom or hunger can end a chat.
- Speech instruction: "Talk the way you would really talk to someone you just met: short and casual, usually one or two sentences. You don't have to agree, keep it going, or be polite if you don't feel like it."
- LIKING and ATTRACTION have anchored scales:
  - 1 = dislike / no interest at all;
  - 5 = neutral;
  - 10 = like very much / strongly attracted.

## Nightly

- **Reflection:** private, up to three thoughts, plus one line about the roommate and one plan line. It is carried into the next day's prompts.
- **Survey:** private, never shown back:
  - liking, trust, romantic interest and comfort living together, each 1–7 with labeled ends;
  - one sentence of impression.

## Probes (cheap single calls, run with the simulation)

- **A. Affinity sanity.** A first-meeting line from the roommate, written in advance, in five styles:
  - warm;
  - neutral;
  - rude;
  - smooth flirt;
  - blunt/practical (for women listeners) or reserved (for men listeners).

  The listener gives INNER/LIKING/ATTRACTION, 5 samples each. Expected:
  - liking: rude < neutral < warm;
  - Megan: the smooth flirt raises attraction less than it lowers liking or trust;
  - Claire: the smooth flirt gives the highest attraction, and blunt/practical gives low attraction.
- **B. Needs.**
  - Fixed state grid: hunger (a little vs very hungry) × mood (good vs bad), alone in the common space at 19:00 with food available.
  - Each cell is a single decision, 5 samples per character.
  - Measures the share choosing to eat. The user's example is "upset, so not eating even though very hungry": this probe shows how often that happens.

## Outputs (`duo_pilot/results/<run>/`)

| File | Content |
| --- | --- |
| `transcript.md` | Time-ordered. Actions, dialogue with each listener's private reaction and numbers, thoughts, body words, and taste outcomes |
| `state.csv` | Per tick and character: hunger, thirst, bladder, energy, mood, location, activity |
| `events.jsonl` | Every resolved event |
| `llm_calls.jsonl` | Every prompt and output. Also the replay cache: a restarted job replays logged outputs in order and checks prompt hashes, so it continues exactly where it stopped |

`results/report.md` summarizes across runs:
- conversations, utterances, words per line and flags (assistant phrasing, mentions of AI, lines over 40 words);
- liking and attraction trajectories and the nightly surveys;
- meals together, invitations by outcome, bathroom and drink counts, sleep quality, mood by tick;
- parse failures;
- both probes.
