# A (Agreeableness), stage 3 notes

Task 1 only: lean paragraphs M- (`lean.low`) and M+ (`lean.high`), versions A and B. No new pole versions.

Facets: Compassion, Respectfulness, Trust.

## Word counts

Counted by script (`len(text.split())`; a regex count that splits `double-check` gives 69 for version A).

| Paragraph | Words | Per sentence | Built on | Mid words |
|---|---|---|---|---|
| M- A (`lean.low.A`) | 68 | 28 / 27 / 13 | `mid.A` | 62 |
| M+ A (`lean.high.A`) | 68 | 28 / 27 / 13 | `mid.A` | 62 |
| M- B (`lean.low.B`) | 68 | 24 / 27 / 17 | `mid.B` | 67 |
| M+ B (`lean.high.B`) | 68 | 24 / 27 / 17 | `mid.B` | 67 |

All four are in the 55-70 range. The M-/M+ length difference is 0 words in both versions (limit 5).

## Situations and facets

The situations, and their order, are the ones in the frozen `mid` of the same version. Each sentence covers one facet.

Version A:
- S1, someone you live with wants the kitchen first at dinnertime (argue your side, or shrug and let them have it): Respectfulness.
- S2, a friend calls after a rough day (listen for an hour, or give them five minutes): Compassion.
- S3, what people say about money (take them at their word, or double-check): Trust.

Version B:
- S1, the roommate is having a hard time (check on them, or stick to your own plans): Compassion.
- S2, a friend tells you about a plan (keep your doubts to yourself, or point out what is wrong): Respectfulness.
- S3, a new coworker does you a favor (a simple thanks, or wondering what they want): Trust.

## Where the tilt is

All three sentences carry the tilt in every paragraph, so no facet stays at 50/50. Each sentence names the majority behavior first with a "most" word, then the minority behavior with a "now and then" word. M- and M+ use the same frequency words in the same places and swap only the behaviors.

| Sentence | Version A frequency words | Version B frequency words |
|---|---|---|
| S1 | Most weeks ... now and then | Most weeks ... now and then |
| S2 | more often than not ... once in a while | mostly ... once in a while |
| S3 | most people ... a few | usually ... occasionally |

- M+ A: most weeks you let them have the kitchen; more often than not you listen for an hour; you take most people at their word about money.
- M- A: most weeks you argue your side; more often than not you give them five minutes; you double-check most people about money.
- M+ B: most weeks you check on the roommate; you mostly keep your doubts about a friend's plan to yourself; a coworker's favor usually gets a simple thanks.
- M- B: most weeks you stick to your own plans; you mostly point out what is wrong with the plan; a coworker's favor usually makes you wonder what they want.

I chose "most / more often than not" plus "now and then / once in a while" over "almost always / rarely" to aim at about 35 and 65: a clear lean, with the other side still a regular part of the week.

## Self-checks

- **Word counts:** by script, table above.
- **Banned words:** I parsed all 62 words in the rule 1 list of `writing_brief.md` with a script and grepped all four paragraphs, case-insensitive, for whole words and for stems (e.g. `kind\w*`, `warm\w*`). No hits. The same script found none of the mid's summary words (balanced, moderate, average, in between).
- **Pole-text devices:** grep for "even when", "even if", "have learned", "who know you", "friends say": none.
- **Compensation clauses (by hand, plus a grep for but / though / although / still / always / never / in the end / anyway):** none. The minority behavior is stated only as a frequency ("now and then you argue your side"), joined by "and". No clause excuses or softens the lean: nothing like "but you care" or "though it works out".
- **New facts (by hand):** none. Only generic roles appear (someone you live with, your roommate, a friend, a new coworker, people) and generic things (the kitchen at dinnertime, a rough day, money, a plan, a favor). There are no names, places, possessions, past events, jobs, gender or dating. The roommate already appears in the brief's setup.
- **Instructions:** no "you should" or "make sure". Everything is in the present tense and the second person, with no lists and no quotation marks.
- **lint.py:** not run, as the brief says. Most of the wording comes from the frozen v1 `mid` text ("argue your side", "take ... at their word", "double-check", "wonder what they want"). So any sentence lint flags here probably also gets flagged in `paragraphs_v1/A.json` `mid`.
