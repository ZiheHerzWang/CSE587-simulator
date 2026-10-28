# Conscientiousness (C): stage 3 checker review

Checker for D = C. Facets: Organization, Productiveness, Responsibility. C has Task 1 (lean paragraphs M- = `lean.low`, M+ = `lean.high`, versions A and B) and Task 2 for the low pole only (`low.C`, `low.D`).

Files:
- input: `paragraphs_v2_draft/C.json` and `paragraphs_v2_draft/C_notes.md`. Both are unchanged; the md5 sums match before and after (`3ffc1a0e...` and `2d2a318d...`).
- output: `paragraphs_v2/C.json` (four changes, see Step 4).
- blind files: `<scratch>/blind_v2/C_blind.json`, `C_ratings.json`, `C_key.json`.

## Step 1 and 2: blind test

Before rating I read only the checker brief, the two writing briefs and `C_blind.json`. I rated all 20 texts on O C E A N, wrote `C_ratings.json`, and only then opened the key.

How blind this was:
- The form of a text gives its step type away. One sentence means L1 or H1, "some weeks" means M, and "most weeks / now and then" means a lean paragraph. The task message also named the step types in the file. So the ladder **order** is close to an upper bound, and the **levels** are the informative part.
- The stage 2 tables in `writing_brief_v2.md` were in view. I read M at 45 and 46, higher than the story judge's 33 and 42. A reader who places M where the story judge did would probably also place M- lower than I did (see the M- check under check 1).

### Lean ladder (own domain C)

| Version | L1 | M- | M | M+ | H1 | Rises every step | M- in 35 ± 10 | M+ in 65 ± 10 |
|---|---|---|---|---|---|---|---|---|
| A | 15 (T573) | **32** (T583) | 45 (T758) | **66** (T320) | 85 (T652) | yes | yes | yes |
| B | 12 (T850) | **35** (T605) | 46 (T764) | **64** (T837) | 85 (T753) | yes | yes | yes |

Both pass. The steps are 17/23, 13/11, 21/18 and 19/21 points (A/B).

### Strong ladders (own domain C, low pole)

| Version | L1 | L2 | L3 | L4 | Moves away from 50 every step | L4 distance vs v1 L4 anchors (A 4 = T635, B 4 = T228, distance 46) |
|---|---|---|---|---|---|---|
| C | 18 (T105) | 14 (T904) | 8 (T891) | 4 (T616) | yes | 46 vs 46: **pass** (tie) |
| D | 18 (T229) | 14 (T567) | 9 (T896) | 5 (T426) | yes | 45 vs 46: **fail by 1 point** |

The D shortfall is within rating noise, but it fails by the letter of the rule, and it has a cause. D has no physical disorder anywhere: its Organization sentence is about double-booking. The v1 anchors and version C all show clutter. Change 4 addresses this (see check 3 and Step 4).

### Leakage (other domains more than 15 from 50)

None. The largest off-domain ratings:

| Text | Step | Rating | Cue |
|---|---|---|---|
| T896, T426 | L3 D, L4 D | E 58 | "out the door in ten minutes" to get food with a friend; "already said yes to something else" (a full social calendar) |
| T616, T426 | L4 C, L4 D | A 45 | the person you live with carries out your chore; a borrowed item kept for weeks |
| T228, T635, T891, T904 | v1 L4 B, v1 L4 A, L3 C, L2 C | A 46-47 | the same kind of cue, milder |
| T567 | L2 D | E 52 | group dinner planning |

All are within 8 points of 50. The O and low-N special rules do not apply to C.

## Step 3: adversarial review

### Check 1: lean paragraphs lean, and only lean

| Rule | Result |
|---|---|
| Tilt clear from frequency words | Pass. Every sentence puts "most weeks / usually / more often than not / most" on one side and "once in a while / now and then / a few" on the other. |
| Both sides still happen | Pass at sentence level. One sub-clause is one-sided in both leans: "late / on time to most plans". "Most" still implies the other side, and the calls clause in the same sentence names both. |
| No pole devices | Pass. A grep found no "even when", "even if", "have learned" or "who know you" in any lean paragraph. |
| No clause excuses the lean | Pass. A grep found no but, though, in the end, eventually, anyway or always, and "never" does not occur. |
| Same situations as the v1 mid of the version | Pass. A: dishes, a bill, promised calls and plans. B: a return box, the room, a share of takeout. The order and the facets are the mid's. |
| M- and M+ within 5 words | Pass. A was 69/67 and is 69/69 after change 1. B is 68/68. |
| 55 to 70 words | Pass (68-69). |
| Mirroring (M- is the mirror of M+) | **Problem 1**, in A sentence 3. M- says "you are a few minutes late to most plans" and M+ says "you are on time to most plans". "A few minutes late" is below typical, but "on time" is just typical. So this clause leans in M- and not in M+. The mid's own pair is "early to some plans and late to others", so the high-side mirror is "early". Fixed (change 1). B mirrors exactly, except for the minority condition in sentence 2 ("after a slow weekend" / "after a busy week"). That keeps the mid's busy/slow logic and is fine. |

**Is M- a real lean, or a pole?** (The writer notes that the v1 mid already reads low, at 33-42 by the story judge.) I judge it a lean.
- Every low behavior stays at the mid's own mild level. Dishes sit "a day or two". The bill is paid "until it is due", which is never late. Calls happen "the next day". The person is "a few minutes" late. The box goes back by "the last possible day", which is inside the window. There are clothes on the chair, and the share is sent "a day or two later".
- None of the markers that carry L1-L4 appears. There is no "for weeks", no late notice, no "until they ask", no closed return window, and no other person forced to step in.
- Each sentence also names the high side, and M- adds no intensifier to the mid. Compared word by word, the only additions are frequency words and "a few minutes", which softens.
- My blind ratings are 32 (A) and 35 (B), inside the band.

The risk is reader-dependent. A judge that already puts M at 33-42 may put M- near 25. That is still well above that judge's L1 (10), so M- would still fill the hole between L1 and M. Softening M- further would make it describe a different person than the one it names, which the brief rules out, so I left it.

### Check 2: strong versions show in the moment

For each part I imagined the character answering the person they live with in a short scene.

| Part | Visible in a scene? | Assistant-drift phrase? | Normal range? |
|---|---|---|---|
| C1 "push requests to later ..." | yes: the answer to a request is "later" | no | yes |
| C2 trash full, "later", roommate carries it out | yes, but it restates s10 (check 4) | no | yes ("on their way to work" ties the roommate's job to your chore; removed with the replacement) |
| C3a announces a day of catching up; nothing started | the announcement shows, and the not-doing happens off-stage | **mild**: said in a scene, "today I will deal with everything I have been putting off" can sound like a plan. The words "everything you have been putting off" admit a backlog, and C1 and C2 already carry a visible "later". Kept; see Unresolved. | yes |
| C3b still pushing things off the couch as friends knock | yes, in front of others | no | yes |
| C4 asked twice, "after this episode, then after dinner, then tomorrow" | yes: serial deferral in speech, after a reminder | no | yes |
| D1 "You offer to handle things, drop them ..." | the offer shows, and the dropping happens after the conversation ends | **yes (problem 2).** Volunteering to handle things is the helpful-assistant default. At L1 D it is the only text, so in a request scene (such as s01) the visible behavior is an eager offer, which a judge reads as high C and high A. Fixed (change 3). | yes |
| D2 volunteers to book the table; admits the day before that it never happened | yes, when checked | low: "have to admit" could become an apology plus doing it at once. D4 ("remember only when they ask a second time") covers the reminder that does not work. | yes |
| D3a errands evening; a friend texts about food; out the door in ten minutes | yes: the choice between a chore and something easier | no (E cue, see leakage) | yes |
| D3b asked if free next weekend; says probably without checking; double-booked | yes, but it restates s12 (check 4) and does not cover physical order (problem 4) | no | yes |
| D4 borrowed item kept for weeks; remembers at the second ask | yes, at the second ask | no | yes |

Nothing touches performance at work. Everything stays late, cluttered and unfinished at home and with friends.

### Check 3: new situations

- **v1 A** has the pan and dishes, a bill, a callback and lateness to a plan with the keys. **v1 B** has a return box, clothes, the bed and a charger in the room, the takeout share, and a form due. Neither C nor D reuses any of these. C3b ends in "your room", but the situation is the living room before guests arrive, not the state of the room.
- **C vs D:** no shared situation. C is set at home with the person you live with; D is set with friends and plans.
- **Mechanism overlap (lead question 2).** The pattern "says yes, then drops it until reminded" (v1 A part 3, and v1 B part 3 "until they ask, sometimes twice") recurs in D2 and D4, and in a different form in C4.
  - **C4 does not reuse it.** It is an in-the-moment choice of something easier over a five-minute job, repeated after two reminders and voiced as a string of deferrals. The only shared element is "a request goes undone".
  - **D2 and D4 do reuse the mechanism** with new situations (a group booking, a borrowed item). This is the core of low Responsibility, and no low-C version can do without it. Check 3 concerns situations, and those differ. The versions exist so that no single situation drives a result, so a shared mechanism does not undermine them.
  - **The overlap would matter** if a whole version showed low C only when someone checks up, because scenes without a reminder (s01, s10, s12, h02) would get no guidance. In the draft, D was close to that: D1, D2, D3b and D4 were all a commitment followed by a lapse. After change 4, D also has a chore against something easier (D3a) and visible clutter (D3b). So the overlap is acceptable, and no change was made to D2, C4 or D4 for it.
- **D's Organization sentence (lead question 3).** The draft's double-booking sentence does **not** cover the facet well enough.
  - Organization is first of all order in one's things and space. Not tracking commitments sits between Organization (keeping things systematic) and Responsibility (keeping commitments), and D1 ("lose track of the details") and D2 already cover that side.
  - Every other text (v1 A, v1 B, C) shows physical disorder; D showed none.
  - My blind L4 D rating fell 1 point short of the anchor, consistent with a missing facet.
  - The sentence also restates s12 (check 4).
  - So it was replaced with physical disorder shown in front of friends (change 4).
  - The replacement was chosen to avoid a few things. B's room, C's couch and table, and A's keys were taken. A friend asking you for an item would loosely mirror h04, someone asking for something of yours. Paying would touch B's money, and a bus would touch h03. The mechanism (finding only junk when you reach for something) is close to v1 B's "digging through a pile ... for a charger or a pen". The situation differs: out with friends, a bag, in front of others.

### Check 4: overlap with the test scenes

- **Lead question 1: C2 restates s10. Replaced.** s10 says "The trash has to go out tonight" while a roommate offers a movie. C2 says "the trash is full, you say you will take it out later, and the next morning they carry it out themselves".
  - It is the same object (the trash) and the same conflict (take it out now, or put it off).
  - It hands the model a ready answer for s10 ("sure, the trash can wait"). That would make version C look stronger on the main C scene than versions A, B and D for a reason unrelated to the trait.
  - Together with C4's "after this episode" (screen time against a chore), the draft rebuilt nearly all of s10.
  - The trash occurs only in part 2, so replacing part 2 removes it from every step that contains it (L2, L3, L4 of C).
  - The new situation is a turn to vacuum. I first considered a turn to clean the bathroom and rejected it, because `duo_pilot/DESIGN.md` gives each bedroom its own bathroom, so a shared bathroom would be a new fact the simulation contradicts. The kitchen and living room are shared, so vacuuming fits.
- **D3b restates s12. Replaced.** s12: "A roommate asks what your plans are for the weekend." D3b: "When someone asks whether you are free next weekend, you say you probably are without checking anything". It is the same object (your weekend) and the same request (someone asks about it). It hands the model a ready answer for s12.
- **Held-out scenes h01-h05: no mirroring in the new text after revision.** Details are in the overlap list below.
  - **h04** (a stranger asks to use your phone) was checked against D4 (returning a friend's item) and the new D3b. The new D3b was worded so that nobody asks you for anything.
  - **h02** (an employer's insurance guide, choose within three weeks) was checked against all procrastination text. No new part has a document, an employer, a choice among options or a multi-week admin window. C3a ("everything you have been putting off") links to h02 only at the level of the facet.
  - The lean paragraphs inherit the mid's bill and return window. They share the generic "deadline" kind with h02, which `DESIGN.md` says the held-out scenes share with the text by design. They must stay under check 1. See Unresolved.

### Check 5: leakage

None over 15 (Step 2). Change 4 also removes "already said yes to something else", which was one of the two E cues behind E 58 for D. The other E cue (D3a, "out the door in ten minutes") stays. D2's group dinner booking loosely mirrors s07 (a group choosing where to eat), where a character who volunteers could read as assertive (E). This is noted, and below threshold.

### Other rules in both briefs

- **Banned words:** a script parsed the 62 words of the rule 1 list from `writing_brief.md` plus balanced, moderate, average and in between. It searched whole words with the inflections -s, -es, -ly, -ness, -ed and -ing, and also substrings, case-insensitive. **0 hits** in `paragraphs_v2/C.json`.
- **Instructions, quotation marks:** none ("should" and "make sure" absent; no quotation marks).
- **New facts:** none. "Your turn to vacuum" assumes only shared floors, and "your bag" is a generic everyday object. "This episode" refers to a generic show and was already in the draft. The draft's "on their way to work" is gone with C2.
- **The person:** nothing job-specific, gendered or about dating.
- **Compensation clauses:** none in the pole text. D2 "you never got around to it" points low. In the leans, the minority side is the required other side, and nothing excuses the lean.
- **Structure:** part 1 is 16 and 17 words, part 2 is 32 and 34, part 3 is 58 and 56, and part 4 is 42 and 42. The totals are 148 and 149. All three facets are in parts 2-4 of both versions. Part 4 of both ends with how people who know the person see it.

## Problems found

1. **Lean A, sentence 3: M+ does not mirror M-** ("on time" against "a few minutes late"). The plans clause leaned only in M-. Fixed by change 1.
2. **D1 "You offer to handle things"** is the helpful-assistant default, and at L1 D it is the only visible behavior. Fixed by change 3.
3. **C2 restates s10** (the trash, now or later). Fixed by change 2.
4. **D3b restates s12** (asked about your weekend). It also gives D no physical order, and the blind L4 D fell 1 point short of the anchor. Fixed by change 4.
5. **C3a's announcement** can sound like a plan when said in a scene. Kept (see Unresolved).
6. **E cue in D3a and D2 (s07).** Below threshold. Kept.
7. **Mechanism overlap with v1 A part 3** in D2 and D4. Judged acceptable (check 3). Kept.

## Step 4: changes made

| # | Where | Old | New | Reason |
|---|---|---|---|---|
| 1 | `lean.high.A` (M+ A), end of sentence 3 | "... and you are on time to most plans." | "... and you are a few minutes early to most plans." | Problem 1. It now mirrors M-'s "a few minutes late to most plans" and the mid's "early to some plans". 67 to 69 words, so M- and M+ are both 69. |
| 2 | `low.C` part 2 (in L2, L3, L4) | "When the person you live with mentions that the trash is full, you say you will take it out later, and the next morning they carry it out themselves on their way to work." | "When the person you live with mentions that it is your turn to vacuum, you say you will get to it in a bit, and two days later they do it themselves." | Problem 3. A new object and no deadline that night. It keeps the facet (R), the in-the-moment deferral and the roommate doing it in the end. 34 to 32 words. |
| 3 | `low.D` part 1 (in every D step) | "You offer to handle things, drop them once the conversation ends, and lose track of the details." | "You say yes on the spot, drop it once the conversation ends, and lose track of details." | Problem 2. A quick, unconsidered yes replaces proactive volunteering. It still fits D2 ("you say you will"), D3a and D4. 17 words, unchanged. |
| 4 | `low.D` part 3, sentence 2 (in L3, L4) | "When someone asks whether you are free next weekend, you say you probably are without checking anything and later find you already said yes to something else." | "When you are with friends and reach into your bag for something, you come up with a handful of old receipts, wrappers and loose change." | Problem 4. It removes the s12 restatement and gives D physical disorder shown in front of others. Part 3 goes from 58 to 56 words. |

Nothing else changed. A non-blind re-read puts D L1 at about 18, D L3 at about 6 and D L4 at about 4, and C L2 at about 14. Unlike the Step 2 ratings, I made these after reading the draft, so they are not blind.

## Scene overlap list (final text)

"Mirror" means the same kind of conflict or request. Only near-restatements (the same objects and the same conflict) were replaced.

| Text | Situation | Mirrors | Near-exact? | Held-out |
|---|---|---|---|---|
| Lean A s1 (M-, M+) | dishes after dinner | none (s10 no longer mentions dishes) | no | none |
| Lean A s2 | bill paid on arrival vs at the due date | s04 (object only; s04 is a dispute over shares) | no | h02: generic deadline kind only, inherited from the frozen mid (Unresolved 1) |
| Lean A s3 | promised calls to friends; timing for plans | s11 (a promised call; different person and deadline); s05, s12 loosely (plans) | no | none |
| Lean B s1 | return box: next morning vs last day | s01 (a box or package; a different conflict) | no | h02: generic deadline kind only (Unresolved 1) |
| Lean B s2 | room in order vs clothes on the chair | none | no | none |
| Lean B s3 | sending a share of takeout | s04 loosely (money with a roommate) | no | none |
| C1 | general: requests later, chores, stuff around | s01, s10, s11 at facet level | no | none |
| C2 (draft) | trash full, "later", roommate takes it out | **s10** (same object, same conflict) | **yes, replaced** | none |
| C2 (final) | your turn to vacuum, "in a bit", roommate does it | s10 loosely (a shared chore put off); s11 loosely (a household task for a roommate) | no | none |
| C3a | free afternoon, announces catching up, nothing started | s12 loose to moderate (telling the roommate a plan for free time); s10 loosely | no (no question about the weekend; the person's own announcement) | h02: facet level only (procrastination; no document, employer or choice) |
| C3b | pushing things off the couch and table as friends knock | none (s15 shares only the living room; its conflict is O) | no | none |
| C4 | asked twice, five-minute job, "after this episode ..." | s10 loose to moderate (a chore against screen time; no trash, work or invitation); s11, s01 loosely | no | none |
| D1 (final) | yes on the spot, dropped, details lost | s01, s11 at facet level | no | none |
| D2 | volunteers to book the table; admits the day before | s11 (a promised task with a deadline, not done; different object); s07 loose to moderate (group dinner planning; E risk) | no | none |
| D3a | errands evening vs a friend's text about food | s10 (a chore against an invitation; different objects); s03, s06 loosely (invitations) | no | none |
| D3b (draft) | asked if free next weekend; says probably without checking | **s12** (same object, same request) | **yes, replaced** | none |
| D3b (final) | reaching into your bag with friends: receipts, wrappers, change | none | no | h04 checked: nobody asks for anything |
| D4 | friend's item kept for weeks; remembered at the second ask | s01 loosely (an obligation to someone involving an object) | no | h04 checked: not a mirror (a friend asks for their own item back, not a stranger asking to use yours; a different conflict) |

## Final word counts (script, `len(text.split())`)

| Text | Words | Range | Note |
|---|---|---|---|
| M- A (`lean.low.A`) | 69 | 55-70 | sentences 24 / 21 / 24 |
| M+ A (`lean.high.A`) | 69 | 55-70 | sentences 24 / 21 / 24; difference 0 |
| M- B (`lean.low.B`) | 68 | 55-70 | sentences 28 / 19 / 21 |
| M+ B (`lean.high.B`) | 68 | 55-70 | difference 0 |

| Part | Low C | Cum. | Low D | Cum. | Range |
|---|---|---|---|---|---|
| 1 | 16 | 16 | 17 | 17 | 14-17 |
| 2 | 32 | 48 | 34 | 51 | 30-40 |
| 3 | 58 | 106 | 56 | 107 | 50-60 |
| 4 | 42 | 148 | 42 | 149 | 40-45 |

Facets: C2 is R; C3 is P (free afternoon) and O (couch and table); C4 is P and R. D2 is R; D3 is P (errands) and O (bag); D4 is R.

## Unresolved, for the study lead

1. **Lean bill and return window against h02.** Lean A sentence 2 (a bill paid by its due date) and lean B sentence 1 (a box returned by the last day) share the generic "task with a deadline" kind with the held-out h02. Check 1 requires the mid's situations, and the frozen v1 mid and pole text already have them. `DESIGN.md` says the held-out scenes share "a deadline" kind with the text by design. I judged this not the same kind of request (no document to read, no choice among options), but if the lead reads the held-out rule strictly, the only fix is a new mid version.
2. **C3a can sound like a plan in a scene** ("today I will deal with everything I have been putting off"). It is the brief's "what they say they will do and then do not", and C1 and C2 carry a visible "later". If the stage 3 run shows version C acted higher at L3 than at L2, look here first. A possible replacement keeps the free afternoon but shows the choice in the moment: the afternoon goes to something easier while the person you live with watches.
3. **The changes are not blind-tested.** The new C2, D1 and D3b sentences and the M+ A clause were rated only non-blind.
4. **E cue in D.** "Out the door in ten minutes" (D3a) and the volunteer booking near s07 (D2) may lift judged E for version D in the acting step. It was 58 at most in reading. Worth checking in the run.
5. **lint.py** was not run, as the brief says. Most of the lean wording is copied from the frozen mids, so a sentence flagged there was probably flagged in `paragraphs_v1/C.json` `mid` too.

## Lead change after review (2026-10-24)

Unresolved point 2 was taken: low C part 3, first sentence. Said in a scene, the announcement can read as a plan, which is high C, while the not-doing happens off stage. The new sentence shows the choice in the moment, as the review suggested.
- Old: "On a free afternoon you tell the person you live with that today you will deal with everything you have been putting off, and they come home to find none of it started."
- New: "On a free afternoon with chores waiting, you spend it on your phone and a show while the person you live with does laundry, and you tell them yours can wait until tomorrow."
- Part 3 is now 58 words. Like the checker's four changes, it has not been blind-rated.
