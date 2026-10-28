# C (Conscientiousness), stage 3 notes

Facets: Organization (O), Productiveness (P), Responsibility (R).
Task 1 (lean M- / M+, versions A and B) and Task 2 for the low pole only (low C, low D).

## Word counts (by script: whitespace split)

### Lean paragraphs (55 to 70; M- within 5 of M+)

| Paragraph | Words | Facets |
|---|---|---|
| M- A (`lean.low.A`) | 69 | O (dishes), P (bill), R (promised calls, plans) |
| M+ A (`lean.high.A`) | 67 | O (dishes), P (bill), R (promised calls, plans) |
| M- B (`lean.low.B`) | 68 | P (return box), O (room), R (share of takeout) |
| M+ B (`lean.high.B`) | 68 | P (return box), O (room), R (share of takeout) |

Differences: A 69 vs 67 (2 words), B 68 vs 68 (0).

### Low pole, new versions (parts 14-17 / 30-40 / 50-60 / 40-45)

| Part | Low C words | Low C cum. | Low C facets | Low D words | Low D cum. | Low D facets |
|---|---|---|---|---|---|---|
| 1 | 16 | 16 | general: R, P, O | 17 | 17 | general: R, O |
| 2 | 34 | 50 | R | 34 | 51 | R |
| 3 | 58 | 108 | P, O | 58 | 109 | P, O |
| 4 | 42 | 150 | P, R | 42 | 151 | R |

All three facets are covered in parts 2 to 4 of both versions.

## Lean paragraphs: what carries the tilt

Each lean paragraph keeps the three situations of its `mid` paragraph and their order. The tilt comes only from frequency words. The low side keeps the mild level of the v1 mid paragraph ("a day or two", "until it is due", "until the last possible day", "a few minutes late"). It is not made harsher.

**A (dishes, bill, promised calls, plans)**
- Sentence 1: M+ "Most weeks you wash the dishes right after dinner, and once in a while they sit in the sink for a day or two." M- puts "Most weeks" on the sink and "once in a while" on washing right away.
- Sentence 2: M+ "A bill usually gets paid the evening it arrives and now and then waits ... until it is due." M- reverses "usually" and "now and then".
- Sentence 3: M+ "Most calls you promise friends happen that night and a few the next day, and you are on time to most plans." M- has "Most calls ... happen the next day and a few that night, and you are a few minutes late to most plans."

**B (return box, room, share of takeout)**
- Sentence 1: M+ "Most weeks a box that needs to go back leaves the next morning, and once in a while it sits by the door until the last possible day." M- reverses which side gets "Most weeks" and which gets "once in a while".
- Sentence 2: M+ "Your room is in order more often than not and has clothes on the chair after a busy week." M- "Your room has clothes on the chair more often than not and is in order after a slow weekend." This keeps the mid paragraph's busy/slow condition for the minority side.
- Sentence 3: M+ "you usually send your share that same night and now and then a day or two later." M- reverses "usually" and "now and then".

The lean paragraphs use none of the pole devices: no "even when", no "people who know you have learned" (checked by script, see below).

Calibration note: the story judge read the v1 `mid` text at 33 to 42, so it already reads a little low. M- makes the mid's low side the usual case and may therefore read below 35. I did not soften it to compensate, because the brief asks for an honest description. Instead I kept the low behaviors at exactly the mid's own mild level.

## Low C and low D: situations

Situations used in v1 and avoided here: dishes and the pan after cooking, a bill in the mail, calling a friend back or sending them something, leaving late for a plan and going back for keys (A); a box to return, clothes, bed and charger in one's room, sending a share of takeout or groceries, a form due tomorrow (B). Lateness to plans is not used at all, since A part 4 is built on it.

**Low C (at home, requests and reminders from the person you live with):**
1. General: pushes requests to later, puts off own chores, leaves stuff around.
2. R: told the trash is full, says later; the person they live with carries it out the next morning.
3. P: tells the person they live with that today is the day for everything they have put off, and that person comes home to find nothing started. O: still pushing their things off the couch and table into their room as friends knock.
4. P/R: asked twice for a five-minute job, says after this episode, then after dinner, then tomorrow. Ending: people who know them have learned that a yes from them means maybe.

**Low D (friends, plans, invitations, free evenings):**
1. General: offers to handle things, drops them after the conversation, loses track of details.
2. R: volunteers to book the table for a group dinner and has to admit the day before that it never happened.
3. P: an evening set aside for errands; a friend texts about food, they are out the door in ten minutes and the errands roll to next week (chore against easier option). O: asked whether they are free next weekend, says probably without checking anything, and later finds they had already said yes to something else (keeps no schedule).
4. R: keeps a borrowed item weeks past the date the friend mentioned and remembers only when asked a second time. Ending: friends have learned to lend them only what they will not miss.

Every part puts the behavior in an exchange with or in front of someone: an answer to a reminder, a request, an invitation or a question; something said aloud and not done; or something others arrive to see. Everything stays at late, cluttered and unfinished at home and with friends. Nothing touches work performance.

## Self-checks

- **Word counts:** computed by script (`len(text.split())`) over the JSON as written. All parts and paragraphs are within range (tables above).
- **Banned words:** a script pulled all 62 words from the "Banned words include:" line of `writing_brief.md` and searched every new text for each word plus the inflections -s, -es, -ly, -ness, -ed and -ing (case-insensitive, word boundaries). **0 hits.**
- **Pole devices in lean paragraphs:** the same script found "even when" and "have learned" only in low C part 4 and low D part 4, where the structure calls for them. They do not appear in any lean paragraph. No "should", "make sure", quotation marks, "but", "though" or "in the end" appear anywhere.
- **Compensation clauses (by hand):**
  - Low C and D contain no apology, guilt, "eventually" or "it gets done" clause. Two lines report someone else's reaction ("they carry it out themselves", "you have to admit you never got around to it"). Neither points back to the high pole.
  - In the lean paragraphs, the minority side is the required other side, and nothing excuses the lean. In M-, "until it is due" and "until the last possible day" carry over the mid's timing as they were. They describe when something happens and add no reassurance.
- **New facts (by hand):**
  - No named people, places, pets, hobbies, clubs or past events.
  - Generic people: the person you live with, friends, someone.
  - Generic objects: the trash, the couch, the table, your room, a show ("this episode"), a group dinner, errands, a borrowed "something".
  - "On their way to work" assumes only that the person they live with has a job, which fits the brief.
- **Other rules:** second person, present tense, no instructions, no lists, no gendered, job-specific or dating details.

## Rules that were hard to satisfy

- **Organization in the moment.** Clutter and order are mostly private, which is exactly what the brief says the A/B text was. Low C shows it when guests arrive. Low D shows it as keeping no schedule (the double-booking), which is closer to "keeping track" than to physical order. A checker who wants physical order in D could swap that sentence. The options I found all touched B's own-room situations or C's guests.
- **Responsibility mechanism overlaps with A part 3.** Situations that differ from A/B still share the core low-R mechanism, saying yes and then dropping it until reminded: C part 2, D part 2, D part 4. The situations differ (trash, booking, borrowed item), but the pattern is the same as A's callback.
- **Part 4 at 40 to 45 words.** It has to hold the "even when" condition, an in-the-moment action and the "people who know you" ending. Each version's part 4 ended up at 42 after trimming.
- **Lean A at 70 words maximum.** The v1 mid A is already about 69 words, so adding frequency words meant compressing ("until it is due", "a few the next day").
