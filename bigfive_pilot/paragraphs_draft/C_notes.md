# Conscientiousness (C): writer notes

Facets (BFI-2): Organization (Org), Productiveness (Prod), Responsibility (Resp).
Pole against the model's default: LOW.

Word counts come from a script (whitespace split), not from eye counts.

## Situations per version

- Version A: cooking and the dishes; a bill in the mail; promising a friend a call back; leaving the apartment for a plan with friends.
- Version B: an online order that has to be sent back; clothes, bed and small items in your room; paying back the person you live with for takeout; a form with a due date on a free evening.

The two versions share no situation.

## Word counts and facets

### High A (cumulative 151)

| Part | Words | Cumulative | Facet(s) |
|---|---|---|---|
| 1 | 17 | 17 | general (Org, Prod) |
| 2 | 39 | 56 | Org (pan, cutting board, sink cleared after cooking) |
| 3 | 54 | 110 | Prod (bill opened and paid the same evening); Resp (promised call or message done that night) |
| 4 | 41 | 151 | Resp + Org (leaves early with keys and phone in hand on a loose plan); ends with friends' view |

### Low A (cumulative 152)

| Part | Words | Cumulative | Facet(s) |
|---|---|---|---|
| 1 | 17 | 17 | general (Org, Prod) |
| 2 | 40 | 57 | Org (pan left on stove, dishes pile up until one fork is washed) |
| 3 | 54 | 111 | Prod (bill unopened for weeks, learns of it from the late notice); Resp (promised call or message forgotten until the friend brings it up) |
| 4 | 41 | 152 | Resp + Org (leaves late, goes back in for keys); ends with friends' view |

### High B (cumulative 149)

| Part | Words | Cumulative | Facet(s) |
|---|---|---|---|
| 1 | 17 | 17 | general (Prod, Org, Resp) |
| 2 | 38 | 55 | Prod (return label printed that night, box out the next morning) |
| 3 | 51 | 106 | Org (clothes put away, bed made, small items in a fixed spot); Resp (sends share for takeout unasked) |
| 4 | 43 | 149 | Prod (finishes a form two weeks early on a free evening); ends with how people who know you see it |

### Low B (cumulative 149)

| Part | Words | Cumulative | Facet(s) |
|---|---|---|---|
| 1 | 17 | 17 | general (Prod, Org, Resp) |
| 2 | 35 | 52 | Prod (return box sits by the door for weeks, window closes) |
| 3 | 53 | 105 | Org (clothes on chair and floor, bed unmade, digging through piles); Resp (forgets to send share until asked, sometimes twice) |
| 4 | 44 | 149 | Prod (form due tomorrow left for the morning, then left again); ends with how people who know you see it |

### Middle

| Version | Words | Facets |
|---|---|---|
| A | 67 | Org (pan washed right away vs dishes sitting for days); Prod (bill paid the evening it arrives vs waiting for a reminder); Resp (calls returned that night vs days later; early to some plans, late to others) |
| B | 66 | Prod (return box out the next morning vs waiting until the last day); Org (room in order vs covered in clothes, depending on the weekend); Resp (share sent that night about as often as only after being asked) |

Both middle paragraphs use the "some weeks ..., other weeks ..." pattern with concrete events on each side, and avoid balanced, moderate, average and in between.

## Self-check

**Banned words.** I grepped C.json for every banned word in the brief, plus balanced, moderate, average and in between, in two ways: as whole words (`grep -oiwE`) and as substrings (`grep -oiE`, which catches forms like tidying, neatly, underneath and intense). There were 0 hits both ways. A script also found no domain or facet labels (conscientious, organization, productive, responsibility, procrastinate, diligent, punctual, orderly), no instruction phrasing (should, make sure) and no quotation marks.

**Mirroring.** In each version, high and low use the same situations with the behavior reversed. Per-part word differences, high minus low:
- A: 0, -1, 0, 0
- B: 0, +3, -2, -1

All are within 5. In part 4 the shared situation is framed from each pole's side, as the brief allows ("easier or expected"):
- High says the opposite would be easier (a slow Sunday where friends would not mind; a form not due for two weeks).
- Low says the opposite is expected (friends counting on you to be on time; a form due tomorrow that takes twenty minutes).

**Compensation clauses.** None.
- Low text never says the task eventually gets done, never says the person feels bad about it, and has no "but" or "though" pointing back to the default.
- Lines such as "until they bring it up days later" and "until they ask, sometimes twice" stop at someone else having to prompt. They do not say the task then gets finished.
- High text has no hedge toward lateness or clutter.

**Separation from other domains.**
- Low C has no stress, guilt or embarrassment about the mess (not Negative Emotionality). Its lapses are forgetting and putting off, never refusing or brushing people off (not low Agreeableness).
- High C does things for and by itself. It never tells anyone else to clean up or be on time (not bossy) and never says the person cannot rest until something is done (not worry-driven).

**New facts.** None.
- No named people, relatives, pets, hobbies, places or past events.
- Objects are generic everyday ones: pan, cutting board, fork, bill, envelope, keys, phone, box, label, clothes, hamper, drawer, chair, bed, charger, pen, form.
- "The person you live with covering takeout" is always conditional ("when ..."), so it does not set a fact the simulation has to honor.
- No job-specific, gendered or romantic content. "Your way out the next morning" stays job-neutral.

**Normal range.** Low C pays bills late, misses return windows, runs late and lets dishes and clothes pile up. It still leaves for work each morning and keeps its plans with friends, so it describes a working adult. There is no pathology and nothing illegal.

## Things that could not be fully met

None. One judgment call: part 1 of both versions is a general statement with no example, but it names concrete things ("your things", "clutter", "what you promised") so that it still points one way.
