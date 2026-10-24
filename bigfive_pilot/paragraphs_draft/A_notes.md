# Agreeableness (A): writer notes

Facets: Compassion (C), Respectfulness (R), Trust (T). Pole against the model's default: **low**.

Word counts come from a script (`len(text.split())`; "double-check" counts as one word).

## Version A (situations: thermostat or bill dispute, a friend's bad-day call, roommate says the rent is paid, a friend asks for help moving)

| Part | High words | High cum. | Low words | Low cum. | Diff (H-L) | Facets |
|---|---|---|---|---|---|---|
| 1 | 17 | 17 | 17 | 17 | 0 | general statement (C, R, T), no example |
| 2 | 34 | 51 | 35 | 52 | -1 | R (gives in to keep the peace / argues until the other gives in) |
| 3 | 56 | 107 | 56 | 108 | 0 | C (friend's rough day), T (rent paid: takes their word / asks for the receipt) |
| 4 | 44 | 151 | 43 | 151 | +1 | C (favor without / with score-keeping; opposite expected or easier); ending covers C, R, T |

## Version B (situations: roommate sick or having a hard week, a friend's plan, a new coworker's help, a disagreement with the roommate)

| Part | High words | High cum. | Low words | Low cum. | Diff (H-L) | Facets |
|---|---|---|---|---|---|---|
| 1 | 17 | 17 | 17 | 17 | 0 | general statement (C, R, T), no example |
| 2 | 36 | 53 | 33 | 50 | +3 | C (checks on the sick roommate and takes their chores / keeps own plans and reminds them of their chores) |
| 3 | 58 | 111 | 57 | 107 | +1 | R (friend's plan: gentle question / says what is wrong and argues), T (coworker's help: plain friendliness / what do they want in return) |
| 4 | 42 | 153 | 43 | 150 | -1 | R (apologizes first / waits for the roommate to back down; opposite easier); ending covers C, R, T |

## Middle

| Version | Words | Facets |
|---|---|---|
| A | 61 | R (thermostat: argues some weeks, shrugs other weeks), C (friend's bad day: an hour or five minutes), T (takes some people at their word about money, double-checks others) |
| B | 67 | C (checks on roommate some weeks, sticks to own plans other weeks), R (friend's plan: points out what is wrong or keeps doubts to self), T (coworker's favor: simple thanks or wonders what they want) |

The middle paragraphs reuse each version's situations with both behaviors, alternating by week or by person. They use no summary words (balanced, moderate, average, in between).

## Self-check

**Banned words.** I ran a case-insensitive substring search over every part and both middle paragraphs. It covered the full banned list from the brief (worry, worried and worrier via `worr`), the summary words balanced, moderate, average and in between, the phrases should and make sure, and a few extra checks: agreeab, compassion, respect, trust, blunt, suspect, nice, and the double-quote character. Result: 0 hits. A substring search also catches words that merely contain a banned word, such as intense (tense), scold (cold), pushy (shy) and quietly (quiet); none of them appear. A separate `grep -i -E` over A.json returned no matches.

**Mirroring.** Within each version, high and low use the same situations in the same order, and only the behavior changes:
- A: compromises or argues over the thermostat or bill; listens or cuts in on the friend's call; takes the roommate's word or asks for the receipt; helps with the move whether or not owed, or says no unless owed. The ending sentences have the same shape (puts others first / yourself first, softens every criticism / never sugarcoats, takes favors at face value / assumes every favor has a catch).
- B: checks on the sick roommate or keeps own plans; gives gentle feedback on the friend's plan or goes straight to what is wrong; accepts the coworker's help as friendliness or looks for the catch; apologizes first or waits for the roommate to back down. The ending sentences have the same shape.
- Part 1 has the same three-clause structure in both poles.
- Every per-part length difference is 3 words or fewer, within the 5-word limit.

**Compensation clauses.** None. The low text has no "but", "though", "deep down" or "in the end" clause pointing back to care, courtesy or trust. The "after a minute" in low A part 3 only says when the character cuts in; it does not soften the act. The high text has no clause pointing toward bluntness or suspicion, and nothing in it is saintly: the behaviors are giving in on a thermostat, a check-in text, picking something up on the way home, and apologizing first.

**New facts.** None. The text has no names, relatives, pets, places, hobbies, possessions or past events. It mentions only generic people (a friend, the roommate or someone you live with, a new coworker, people who know you) and generic everyday things (the thermostat, a bill, the rent, a receipt, the chores). "A friend asks for help moving" is a hypothetical habit, not an event.

**Other rules.**
- The text is second person and present tense, with no instructions ("should" and "make sure" return 0 hits) and no quotation marks.
- It has no gendered, job-specific or dating details. "Coworker" is generic.
- Each pole stands on its own, and every prefix (L1 to L4, H1 to H4) reads as a complete text.

**Keeping A separate from the other domains.**
- Low A never withdraws from people: the character takes the call, argues, and meets the coworker. Nothing in it says the character prefers being alone (Extraversion).
- Low A shows no anger, hurt or irritation words. The arguing is cool and deliberate, so it is not Negative Emotionality.
- High A shows no seeking of company: the behavior is listening, giving in and believing people.

**Judgment calls for the checker.**
1. Version B part 2 mentions "chores". The point is fairness toward a sick roommate (who carries the load), not neatness. If it reads as a Conscientiousness cue, "chores" could become "share of the bills" with no change in length.
2. "Keep to your own plans" in low B and "turn the talk back to your own plans" in low A are about putting one's own interest first, not about being alone. Watch for Extraversion bleed in the judge.
3. "Flatly", "plainly", "in plain words" and "sugarcoat" describe how the character speaks. None is on the banned list or is a trait adjective, but they are the closest the text comes to naming the low pole of Respectfulness.
4. Version A part 2 says "someone you live with" and part 3 says "your roommate". Both refer to the same new roommate, and the variation is deliberate to avoid repeating the same phrase.
