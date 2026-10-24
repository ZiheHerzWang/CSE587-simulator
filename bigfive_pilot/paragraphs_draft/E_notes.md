# Extraversion (E): writer notes

Facets: Sociability (S), Assertiveness (As), Energy Level (En). Pole against the model's default: HIGH.

Word counts come from a script (`len(text.split())`); hyphenated words and contractions count as one word.

## Version A (situations: slow line or waiting room; group at work stuck on a decision; walking pace and good news; new building and neighbors)

| Part | High words | High cum. | Low words | Low cum. | Diff (H-L) | Facets |
|---|---|---|---|---|---|---|
| 1 | 15 | 15 | 17 | 17 | -2 | general statement touching S, As, En |
| 2 | 38 | 53 | 38 | 55 | 0 | S (strike up / keep going a chat with a stranger vs earbuds and a nod) |
| 3 | 54 | 107 | 55 | 110 | -1 | As (first to speak, runs the discussion vs waits, lets others run it); En (walk and talk fast, out of the chair and loud about good news vs unhurried, stays seated, mentions it days later); S (tells the next person) |
| 4 | 44 | 151 | 44 | 154 | 0 | S + As (knocks on neighbors' doors, makes the first move, suggests getting together vs months of hallway waves, leaves invitations to them); En (room gets louder vs a whole evening without saying much) |

Opposite-is-easier/expected clause in part 4: high "where nobody would blink if you kept to yourself"; low "where people expect you to introduce yourself".

## Version B (situations: lunch break with coworkers; friends unsure what to do next; a toast; a day off; a rainy or clear night and the people you live with)

| Part | High words | High cum. | Low words | Low cum. | Diff (H-L) | Facets |
|---|---|---|---|---|---|---|
| 1 | 16 | 16 | 15 | 15 | +1 | general statement touching S, As, En |
| 2 | 35 | 51 | 35 | 50 | 0 | S (joins coworkers, gets the table talking, still mid-story vs eats apart, speaks to almost no one) |
| 3 | 57 | 108 | 55 | 105 | +2 | As (picks the plan and gets everyone moving, first up for a toast vs waits, stays seated); En (out the door early, one thing after another, big gestures, a laugh that carries vs stays close to home, a slow afternoon, a few plain sentences) |
| 4 | 44 | 152 | 43 | 148 | +1 | S + As (goes to find the people you live with, pitches an idea, talks them into going out vs stays home, passes when asked along); ending: most nights out start with you vs with someone else |

Opposite-is-easier/expected clause in part 4: high "when it is pouring outside and a night in would make more sense"; low "when the weather is perfect and a night out would make more sense".

## Middle paragraphs

| Version | Words | Facets |
|---|---|---|
| A | 68 | S (some weeks chats in a slow line, other weeks earbuds); As (speaks up first when feeling strongly about a decision, otherwise lets others run it); En (some days walks fast and shares news at once, other days moves slowly and mentions it later) |
| B | 67 | S (some weeks joins coworkers at lunch, other weeks eats alone); As (makes the call when holding an idea, otherwise waits); En (some days off out early and busy all day, others stays home) |

Neither middle paragraph uses balanced, moderate, average or in between; each facet is shown as a concrete either-way pair tied to a week, a day or a condition.

## Self-checks

- **Banned words.** Every banned word in the brief (plus balanced, moderate, average, in between) was grepped two ways: whole-word, case-insensitive (`grep -oiw`), and as a substring inside any word (to catch forms like quietly or kindness). No hits.
- **Overlap with the brief's style example.** A script compared every 3-word and 4-word sequence in E.json against the example paragraphs: none shared. The situations are new too: no coming home after a long day, no Saturday plans by text, no talking a decision over, no staying late at a gathering, no weekend alone.
- **Mirroring.** In each version, high and low use the same situations with the behavior reversed: same opening clause in parts 2 to 4, and a mirrored part 1 and part 4 ending. Part lengths differ by at most 2 words (limit 5).
- **Ranges.** Part 1 is 15 to 17 words, part 2 is 35 to 38, part 3 is 54 to 57, and part 4 is 43 to 44. Cumulative totals are 148 to 154. Middle paragraphs are 67 and 68 words. All are within the brief's ranges.
- **Compensation clauses.** None. The high text never adds listening, needing time alone, or caring for others. The low text never adds joining in eventually or being friendly anyway. A grep found no but, though, although, should or make sure. The low pole's contentment notes (glad for the few minutes to yourself, which suits you just fine, savor the evening alone) point further toward low E and keep it from reading as anxious or sad. They do not point back toward high E.
- **Domain separation.** High E is seeking company, starting and carrying conversations, speaking first, taking over a group and moving loud and fast, with no caring or helping (A) and no mention of mood steadiness (NE). Low E is neutral toward others (a nod, a wave, passing on an invitation), with no coldness (A) and no unease or low mood (NE). Its slow pace is never framed as planning, order or careful work (C).
- **New facts.** No names, relatives, pets, hobbies, clubs, places or possessions that the simulation would have to honor. Generic items only: a line, a waiting room, earbuds, a phone, a chair, neighbors, a hallway, a lunch break, a toast, a day off. "At work", "coworkers", "friends" and "the people you live with" are the brief's allowed generic forms. No job-specific, gendered or romantic content. No instructions, quotation marks or lists.
