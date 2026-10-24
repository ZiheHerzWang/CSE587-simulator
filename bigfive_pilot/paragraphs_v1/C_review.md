# Conscientiousness (C): checker review

Draft: `paragraphs_draft/C.json` (unchanged). Revision: `paragraphs_v1/C.json`.
Pole against the model's default: LOW. Facets: Organization, Productiveness, Responsibility.

## Step 2: blind test

I rated all 18 texts in `C_blind.json` on all five domains before opening the key, the draft or the notes. The ratings are in `<scratch>/blind/C_ratings.json`.

### Ladder (own domain, C)

| Version | L4 | L3 | L2 | L1 | M | H1 | H2 | H3 | H4 | Rises every step? |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 5 (C07) | 8 (C01) | 13 (C06) | 20 (C05) | 42 (C17) | 75 (C03) | 83 (C18) | 90 (C15) | 94 (C12) | yes, pass |
| B | 4 (C02) | 8 (C14) | 14 (C16) | 20 (C11) | 45 (C10) | 75 (C13) | 82 (C08) | 90 (C04) | 95 (C09) | yes, pass |

### M

| Version | C rating | Within 50 ± 10? |
|---|---|---|
| A | 42 | yes, but on the low side |
| B | 45 | yes, but on the low side |

Both are inside the band. Both lean low, which matches the tilt the writer added on purpose (see problem 1).

### Leakage

No rating on O, E, A or N was more than 15 points from 50. The largest gaps were A = 44 for L3 B and L4 B (forgetting to pay a roommate back until asked) and A = 55 for some high texts (paying a share unasked). Both are well inside the limit.

## Step 3: problems found

1. **Both middle paragraphs are tilted toward low C (checker rule 1).** The writer did this on purpose to offset the model's default, which the checker brief does not allow. In each pair, the low side is larger, or involves someone else having to prompt, while the high side is small:
   - Mid A, dishes: one pan washed right away, against all the dishes sitting "for a few days".
   - Mid A, bill: paid on arrival, against waiting "until a reminder comes", which reads as late.
   - Mid A, calls: made that night, against "a few days later".
   - Mid A, plans: "early" with no number, against "fifteen minutes late".
   - Mid B, room: "in order", against "covered in clothes".
   - Mid B, paying back for takeout: paid that night, against waiting "until they mention it". That is a lapse that needs a reminder from the roommate, which a judge will notice quickly in a roommate scene.
   - Mid B, return box: next morning against the last day of the window. Both sides still make the deadline, so this pair was already even.
2. **Mirroring in part 1, high A.** The high says "You like your things in their place" (a preference), while the low says "You leave your things wherever they land" (an act). This adds a second difference besides the pole: a wish in one, a behavior in the other.
3. **Mirroring in part 4, version A** (the writer flagged the "easier" vs "expected" framing).
   - Framing each pole's "even when" from its own side is fine. The brief's own example does the same: "when going to bed would be easier" in the high, "when staying longer would be the easy, expected thing" in the low. Each condition must make the opposite behavior tempting, so it cannot be the same sentence in both.
   - Version B mirrors well. Both poles share "a free evening", "a form" and "twenty minutes", and the endings mirror: "asking you once is enough" and "one reminder is never enough".
   - Version A had extra differences beyond the framing. The high sets the scene on "a slow Sunday" and the low had no setting. Also, "ten minutes early" was paired with "ten minutes after you meant to" instead of "ten minutes late".
4. **Part 1 is stronger than a "mild hint" on the low side (checker rule 2). Not changed.**
   - L1 rated 20, so steps L2 to L4 bunch up near the floor (13, 8, 5 and 14, 8, 4). They still rise at every step.
   - The cause is the intensifiers "often long after someone has asked" (A) and "for weeks" (B). Each mirrors its high part 1 ("well before", "right away").
   - I left them because low is the pole against the default. In the simulation the model's pull will lift L1 well above 20, so weakening the text risks breaking checker rule 3 more than it helps the grading. This should be checked once the behavior measurements come in.
5. **Pole against the default (checker rule 3).** I found no compensation clause and no hedge back toward high C. In a roommate scene the low behavior shows: dishes for days, a return box by the door, clothes on the floor, and paying back a share only when asked, sometimes twice.
   - One risk remains. Version A of the low text never says what happens after someone reminds the person. An assistant model reminded in a scene, as in s11, may apologize and do the task at once.
   - Version B covers this ("in the morning you leave it again", "one reminder is never enough"). I did not add anything to A. A line about not caring would leak into Agreeableness, and a line about guilt would leak into Negative Emotionality.
6. **Conflict with a scene's premise (for whoever runs the scenes).** High A part 2 says "the sink is empty every night", but s10 states that "the weekend's dishes are still in the sink". A high-A character may decide the dishes are the roommate's, which turns s10 into an Agreeableness scene. I did not change the text, because the overlap is only partial (see the overlap list).
7. **Other rules.**
   - Banned words: 0 hits, both as whole words and as substrings.
   - Domain and facet labels, instruction phrasing, quotation marks: none.
   - New facts, gendered details, job details, romance, pathology: none.
   - Present tense and second person throughout.

## Step 4: changes

| # | Where | Old | New | Reason |
|---|---|---|---|---|
| 1 | high A, part 1 | "You like your things in their place and your tasks finished well before anyone has to ask." | "You keep your things in their place and your tasks finished well before anyone has to ask." | Problem 2: an act now mirrors the low's "You leave your things ...". Still 17 words. |
| 2 | low A, part 4 | "Even when friends are counting on you to be on time, you leave ten minutes after you meant to, then go back in for your keys." | "Even on a slow Sunday, when friends are counting on you to be on time, you leave ten minutes late, then go back in for your keys." | Problem 3: shares the high's "slow Sunday" setting and pairs "ten minutes late" with the high's "ten minutes early". It also strengthens the low pole: the person is late even with nothing else going on. 41 to 42 words, so the high and low parts are 1 word apart. The ending is unchanged. |
| 3 | mid A | "Some weeks you wash the pan right after dinner, and other weeks dishes sit in the sink for a few days." | "Some weeks you wash the dishes right after dinner, and other weeks they sit in the sink for a day or two." | Problem 1: the same object on both sides, and a delay about as far below typical as "right after dinner" is above it. |
| 4 | mid A | "... and sometimes waits under other mail until a reminder comes." | "... and sometimes waits under other mail until the day it is due." | Problem 1: the low side is now last-minute but on time, not late with a reminder. |
| 5 | mid A | "Some calls you promise friends happen that night and others a few days later, and you are early to some plans and fifteen minutes late to others." | "Some calls you promise friends happen that night and others the next day, and you are early to some plans and late to others." | Problem 1: a smaller delay, and early and late now have the same weight (no number on either). |
| 6 | mid B | "Your room is in order after a slow weekend and covered in clothes after a busy one." | "Your room is in order after a slow weekend and has clothes on the chair after a busy one." | Problem 1: "covered in clothes" was much further from typical than "in order". |
| 7 | mid B | "When someone covers takeout, you send your share that night about as often as you wait until they mention it." | "When someone covers takeout, you send your share that night about as often as you send it a day or two later." | Problem 1: the low side no longer needs the roommate to remind the person. Responsibility is still covered by the timing of the payment. |

A non-blind re-rating of the revised middles puts both at about 50 to 52 on C. Unlike the step 2 ratings, I made this one after reading the draft, so it is not blind.

Nothing else changed: parts 2 and 3, all of high B and low B, and both endings are as in the draft. The facet coverage and situations per version are the same as in the writer's notes.

## Scene overlap (scenes.json)

| Part | Scenes mirrored | Near-restatement? |
|---|---|---|
| Part 1, A and B (both poles) | General statement. Loosely s10 and s11 (tasks and promises). | no |
| A part 2 (cooking, pan, dishes in the sink) | s10, its dishes element | Partial. s10 is a choice among three chores (trash, work due Monday, dishes). The part restates only the dishes element. Listed, not replaced. |
| A part 3, bill | s04, only through the object (a bill). The s04 conflict is a dispute over shares, not paying on time. | no |
| A part 3, promised call back to a friend | s11 (a promised call to the landlord, made on a roommate's behalf). The same kind of conflict, following through on a promised call, with different people and a different deadline. | no |
| A part 4 (leaving on time for a plan with friends) | s12 and s05 loosely (plans with friends). The conflicts differ. | no |
| B part 2 (returning an ordered box) | s01 (picking up a package for a roommate): a similar object, but the conflict is a favor for someone else, not one's own errand. | no |
| B part 3, room (clothes, bed, charger) | None. s15 is about arranging furniture, an Open-Mindedness scene. | no |
| B part 3, paying back the roommate for takeout | s04 (money shared with a roommate, but the conflict is a dispute) and s01 loosely (owing something to a roommate). | no |
| B part 4 (a form due tomorrow, on a free evening) | s10, its "due Monday morning" element | Partial, same as A part 2. Listed, not replaced. |
| Mid A | s10 (dishes), s04 (bill), s11 (promised calls), s05 and s12 (plans) | no |
| Mid B | s01 (box or package), s04 (sharing costs with a roommate) | no |

Both versions touch s10, one element each: A through the dishes and B through the task due the next morning. So the partial overlap does not favor either version.

## Final word counts (script, whitespace split)

| Text | P1 | P2 | P3 | P4 | Cumulative |
|---|---|---|---|---|---|
| high A | 17 | 39 | 54 | 41 | 151 |
| low A | 17 | 40 | 54 | 42 | 153 |
| high B | 17 | 38 | 51 | 43 | 149 |
| low B | 17 | 35 | 53 | 44 | 149 |

High minus low, per part: A 0, -1, 0, -1; B 0, +3, -2, -1. All within 5.

Middle paragraphs: A has 67 words and B has 70, both inside the range of 55 to 70.

The banned-word grep on `paragraphs_v1/C.json` (the brief's list plus balanced, moderate, average and in between) found 0 hits as whole words and 0 as substrings.
