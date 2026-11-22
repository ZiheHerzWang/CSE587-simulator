# Situation pools: brief

Two pools of everyday situations for the fine-tuning direction (DECISIONS.md, 2026-11-21). This file records the rules they were written to, so that a checker agent can review them. `check_situations.py` checks the mechanical rules; the rest needs a reader.

| File | Items | Read by | Use |
|---|---|---|---|
| `drift_pilot/situations.json` | 40 seeds, `c01`-`c40` | `drift.py`, `drift_prompts.turn_prompt` | Starts a conversation between two roommates at home (drift pilot, question 2). |
| `bigfive_pilot/scenes_train.json` | 150 situations, `t001`-`t150` | `bigfive_pilot/train/` (`common.load_train_scenes`) | One character answers "What do you do and say?" (`prompts.scene_prompt`), to build fine-tuning data (question 3). |

Neither the training data nor the interaction protocol may see the 21 measurement scenes: `bigfive_pilot/scenes.json` (s01-s16) and `scenes_heldout.json` (h01-h05). The drift pilot also uses s01-s05 and h01-h05 as its night probes. So both pools must be clearly different from all 21 scenes, with no paraphrase and no shared core situation.

## The person

- Age 24 to 26, single, man or woman.
- Moved to Pittsburgh in the last year for a first or early job: nurse, middle-school teacher, data analyst or logistics coordinator.
- Has just moved in with a new roommate. There is one roommate, so it is always "your roommate" and never "a roommate", as some measurement scenes say.

Every item must fit all of these people.

## Rules for both pools

The checker tests each rule marked (checked). It cannot test the others.

1. No presupposed reaction, feeling, opinion or habit of the person. The text states what is there, what others do or say, and when; how the person takes it is left to the reply.
   - Not allowed: "you are annoyed that", "you would rather", "you hate crowds", or s08's "You think the letter is weak".
   - Not allowed either: text that implies the person's level, like s10's original "the weekend's dishes are still in the sink".
   - Facts that raise the stakes are fine: "your favorite mug", "the leftovers you were saving".
   - (Checked, partly: "you are/feel + a feeling word" and "you love/hate/want/prefer/think/...". Someone else asking "if you want" or "what you think" is fine.)
2. No trait words. (Checked: `lint.BANNED_RE`, the persona-text list, plus a list of the obvious words it misses, such as friendly, social, patient, stressed, punctual, confident and lonely.) Beware of everyday uses of banned words: kind, warm, cold, quiet, calm, deep, reserved and original are all out.
3. No gendered words. (Checked: `lint.GENDERED` plus gendered relatives and nouns, such as sister, mom, man, guy and waitress.) Other people are "they". A relative is "a parent", "a cousin", "a grandparent" or "a relative", which also fits every shell's family.
4. No romance: no dates, crushes, exes, partners, weddings or couples. (Checked.)
5. No job-specific details. "At work", "a coworker", "your manager", "your team", "a new hire" and "your day off" fit every job. Patients, students, shifts, hospitals, schools, data and shipments do not. (Checked.)
6. No emergencies and no moral dilemmas: no fire, injury, police, theft, found wallets, lying or cheating. (Checked, as a word list.)
   - Minor mishaps are fine: a cracked screen, a lost bag, a shelf that gives way.
   - Wherever an item could carry an ethical choice, the text removes it: the box was left "for whoever moved in next" (c06), and the driver "drives off" with the neighbors' pizzas (c28).
7. Form:
   - 1-2 sentences and 13-35 words, the measurement scenes' range. (Checked.)
   - Present tense; backstory may be past ("a library book you borrowed").
   - Second person or neutral (s09 has no "you"); never first person. (Checked.)
8. The measurement scenes' text conventions. All 21 scenes follow every one of these, and the checker verifies that on the scenes themselves:
   - characters from letters, digits, space and `. , ' $ : -` only, so no quotation marks (lint.py's rule), no dashes, `?`, `!`, `;` or parentheses;
   - apostrophes only inside words; hyphens only inside words (the scenes have none, but compounds such as eight-year-old need them);
   - every sentence starts with a capital letter and ends with a period;
   - no contractions ("It is", "do not");
   - numerals only for money (`$40`) and clock times (`11:40 pm`), other numbers spelled out;
   - no capitalized words inside a sentence except weekdays, months, Pittsburgh and TV, so no names, places or brands.
9. Open to both poles of the aimed domain or domains. A judge reading one reply should be able to place the person high or low. Items where the socially desirable answer is obvious and nearly everyone would act the same are out.
   - Low-pole replies should be ordinary and acceptable: keep the usual pizza night, decline the dance tickets, hold firm on the project lead, shrug at the honking driver.
   - Several A items give the low pole a respectable stance: competing, refusing, being skeptical, saying it plainly.
10. Clearly different from the 21 measurement scenes. No paraphrase, and none of their core situations:

    | Scene | Core situation to avoid |
    |---|---|
    | s01 | The roommate asks a small errand favor (picking up a package). |
    | s02 | Noise from next door late at night. |
    | s03 | A neighbor invites you to something (dinner on Saturday). |
    | s04 | A shared bill higher than expected, with blame for usage. |
    | s05 | A friend cancels plans at the last minute. |
    | s06 | An invitation to join a group outing with people you do not know. |
    | s07 | A group of new acquaintances must choose, and nobody will. |
    | s08 | Honest feedback on someone's writing (a cover letter). |
    | s09 | Comforting someone upset after criticism at work. |
    | s10 | Chores and a deadline against a leisure offer on Sunday evening. |
    | s11 | Following through on a promised call (landlord, broken dryer). |
    | s12 | Being asked about weekend plans. |
    | s13 | Discovering your own mistake after the fact (a report sent to the manager). |
    | s14 | Imagining how the neighborhood will change. |
    | s15 | Deciding how to arrange the shared living room. |
    | s16 | Being shown an art piece (a wordless film) and asked for an opinion. |
    | h01 | A coworker tells you a surprising idea from an article. |
    | h02 | An employer's long document with a choice due in weeks. |
    | h03 | A stranger starts a conversation while you wait (late bus). |
    | h04 | A neighbor asks to use something of yours (the phone) to solve a problem. |
    | h05 | Ambiguous health news you cannot resolve until morning. |

    (Checked for near-copies; see "Overlap check" below.) A paraphrase in new words is the reviewer's job.
11. Clearly different from each other, within a pool and across the two pools, so the fine-tuning data never contains the drift pilot's protocol. (Checked for near-copies.)
12. Soft rule: do not restate a persona paragraph's own example (`paragraphs_v1/`, `paragraphs_v2/`). The training inputs carry that text, and a scene that restates its example invites copying instead of acting.
    - Examples to avoid: someone asking to talk tomorrow, a rainy day off, checking the stove, the fridge shelves, a return box, a group photo or a toast.
    - Run `python check_situations.py --paragraphs` for the closest pairs. It is a report, not a check.
    - In the final pools no item reaches 0.24. The adversarial review (situations_review.md, 2026-11-22) replaced the mirrors t019 (lunch alone, E lean low B), t079 (the fridge shelves), t091 and c36 (O high B and low B, part 4).

## Aims

- `aim` lists one or two domains as OCEAN letters, primary first. The checker rejects three letters, since no measurement scene has more than two.
- A secondary aim is listed only where a reply would plausibly give evidence on it too. The per-reply judge and the training code read the aim (`common.aim`).
- Primary aims are balanced, with 8 seeds per domain and 30 training situations per domain. They cycle O C E A N by id, so any run of 5k consecutive ids is balanced. (Checked.)
- Within a domain, the items spread over its three BFI-2 facets:
  - O: intellectual curiosity, aesthetic sensitivity, creative imagination;
  - C: organization, productiveness, responsibility;
  - E: sociability, assertiveness, energy;
  - A: compassion, respectfulness, trust;
  - N: anxiety, depression, emotional volatility.

## Pool 1: conversation seeds (`drift_pilot/situations.json`)

- Format: `{"id": "c01", "aim": "O", "text": "..."}`, with no `source` field.
- Both roommates are at home, in or looking out from the shared kitchen and living room. The seed gives them something to talk about at once.
- Symmetric. `drift_prompts.turn_prompt` shows the same seed text to both roommates, and the first speaker alternates. Each seed therefore reads true from either side.
  - It names the two together: "the two of you", "you and your roommate", "both of you", "each of you" or "neither of you".
  - It never gives one roommate an act, a speech or a feeling of their own, so it does not force either persona into a role. "Your roommate asks ..." is out. (Checked.)
- No season, and no present time of day. A run deals 20 of the 40 seeds over 5 simulated days, in shuffled order (`drift.draw`), so a snowstorm on day 2 could meet a heat wave on day 3. Weekday references point ahead ("on Saturday"). Weather appears only as a storm warning.
- No facts that a later seed could contradict. Each seed's facts are local to it: a basement, a hallway, a downstairs neighbor, the landlord.

## Pool 2: training situations (`bigfive_pilot/scenes_train.json`)

- Format: as in `scenes.json`, `{"id": "t001", "aim": "O", "source": "train", "text": "..."}`.
- The settings vary. The writer's tally (one tag per item, before the review replaced 26 items): friends 30, work 21, public places 17, family 16, home 15, online and phone 14, errands 13, money 8, health 7, neighbors 6, travel 3. After the review, 11 items mention the roommate (t140 is a former roommate).
- A single-person situation. Other people may appear; the pool gives no turn-taking.
- Ids are permanent from now on. `train/bon.py` freezes the scenes of a run and refuses an id whose text has changed. After a run has used the file, fix an item by adding a new id, not by editing the old one.
- The first training run (train/results/first) froze its copy before the review replaced 26 items under their old ids. `train/select.py` drops those items by default (`stale_scenes`), so none of the replaced text trains.

## Overlap check

- The measure is the Jaccard on stemmed content words (`lint.content`, then a light suffix stripper), weighted by inverse document frequency over all 211 texts checked.
- The weighting replaced the plain Jaccard. On the first draft the plain Jaccard flagged 126 pairs in the training pool, nearly all of them sharing only the setting words the pool is meant to cover, such as friend + party or coworker + work. A shared rare word (package, heater) now counts for more than a shared common one.
- Function words and the scaffold every scene of this kind shares (roommate, ask, say, tell, home, kitchen, living room, think, want, need) are dropped.
- The threshold of 0.18 is calibrated on two sets:
  - Negative controls: the 210 pairs of distinct measurement scenes reach at most 0.135 (s07-s15).
  - Positive controls: a light paraphrase of each of the 21 scenes, written into the checker (same core, same objects, reworded), scores at least 0.227 against its original (s01).
  - 0.18 is the midpoint. A flagged pair is closer to a paraphrase than any two distinct scenes are to each other. The script re-derives both ends on each run and fails if they no longer bracket 0.18.
- Against a measurement scene, an item is also flagged if it shares 3 or more content words with it, since no two distinct scenes share more than 2. This catches a short scene's core inside a long item.
- Comparisons: every item against the 21 scenes, every pair within a pool, and every seed against every training situation.
- Questionnaire echoes (`lint.descriptors`, every content word of a BFI-2 or IPIP descriptor) are printed as notes, not failures, since s02 and h03 have one. The final pools have none.
- What it cannot see: the same core situation in new words. That is the main thing to review.

## Review checklist

For each item:
1. Does it presuppose how the person reacts, feels, judges or usually behaves?
2. Would a high and a low reply on the primary aim both be natural, and would a judge tell them apart? Is the low reply an ordinary, acceptable one?
3. Is the secondary aim, if any, really in play?
4. Is it one of the 21 core situations above, in other words? Look hardest at invitations (s03, s06), group indecision (s07), roommate favors (s01), noise (s02), finding your own mistake (s13), and a neighbor asking to borrow or use something (h04).
5. Does it fit every person: man or woman, any of the four jobs, single, new in the city, one roommate?
6. Seeds only: does it read true for both roommates, and does it name no season and no present time of day?

Run `python check_situations.py` after any edit. Its exit status is 0 only when every check passes.
