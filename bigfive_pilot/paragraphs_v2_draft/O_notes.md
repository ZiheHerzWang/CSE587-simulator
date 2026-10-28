# O (Open-Mindedness), stage 3 draft: notes

Facets: IC = Intellectual Curiosity, AS = Aesthetic Sensitivity, CI = Creative Imagination.

New text only: `lean` (M- = `lean.low`, M+ = `lean.high`, versions A and B) and pole versions C and D for both poles, mirrored.

## Word counts (by script)

Counted with `len(text.split())` on `O.json` (a hyphenated word such as "what-ifs" counts as one word).

### Lean paragraphs (target 55-70; M- within 5 of M+)

| Version | M- | M+ | Diff |
|---|---|---|---|
| A | 68 | 67 | 1 |
| B | 68 | 68 | 0 |

### Pole versions C and D (targets 14-17 / 30-40 / 50-60 / 40-45; cumulative about 145-155)

| Version | Part | High | High cum. | Low | Low cum. | Diff |
|---|---|---|---|---|---|---|
| C | 1 | 16 | 16 | 15 | 15 | 1 |
| C | 2 | 39 | 55 | 37 | 52 | 2 |
| C | 3 | 56 | 111 | 60 | 112 | 4 |
| C | 4 | 42 | 153 | 42 | 154 | 0 |
| D | 1 | 15 | 15 | 17 | 17 | 2 |
| D | 2 | 35 | 50 | 34 | 51 | 1 |
| D | 3 | 55 | 105 | 52 | 103 | 3 |
| D | 4 | 45 | 150 | 44 | 147 | 1 |

Every part is within its range, and high and low are within 5 words of each other in every part. Low C part 3 (60) and high D part 4 (45) sit at the top of their ranges.

## Facets per part

### Lean (built on `paragraphs_v1/O.json` `mid`, same situations and facets)

- A: sentence 1 (moon question) IC; sentence 2 (song during the dishes) AS; sentence 3 (cooking something never made) CI.
- B: sentence 1 (storm at the window) AS; sentence 2 (what-ifs on a long ride) CI; sentence 3 (pausing a documentary to look things up) IC.

### Version C (situations: a fix at home, news about a gadget or science, walking into a new place, choosing the Friday plan)

| Part | Situation | Facet(s) |
|---|---|---|
| 1 | General: what the person steers talk toward and proposes | IC, CI |
| 2 | Something at home needs fixing (sticking drawer, dark corner): high talks through an unusual fix made from what is lying around; low suggests the standard part or a plain lamp | CI |
| 3a | Someone mentions news about science or a new gadget: high's first reply is a question about how it works; low's first reply is about cost or what it changes | IC |
| 3b | Walking into a new place with friends: high comments on the light, colors and sound of the room; low takes a seat and talks about the week, and the room goes unmentioned | AS |
| 4 | Friends choosing the Friday plan, the usual spot or something none of them has tried (a lecture on an unfamiliar subject, an odd exhibit); ends with how people who know the person see their pick | CI, IC |

### Version D (situations: explaining something, a new app at work, a friend's photos, small talk)

| Part | Situation | Facet(s) |
|---|---|---|
| 1 | General: what the person says, ideas and how things look and sound, or practical matters | IC, AS |
| 2 | Explaining something (directions across town, the rules of a game): high reaches for an unexpected comparison or makes up a little story on the spot; low gives the plain steps as they were once explained, with nothing added | CI |
| 3a | A new app or system arrives at work: high asks why it was built that way and what happens behind the screen; low asks which buttons to press | IC |
| 3b | A friend shows photos on a phone: high stops on the striking light or shapes and says what caught their eye; low asks where each was taken | AS |
| 4 | Small talk and an idea like how a bridge holds its weight: high brings it up when the weather would be easier; low, when friends bring it up, adds how long it takes to cross at rush hour; ends with how people who know the person see talk with them | IC |

Distance from A/B: none of the C/D situations appear in v1 O (v1 uses the moon question, a radio song during the dishes, cooking, a new street on the way home, a storm at the window, stories on a long ride, a documentary, a rerun or foreign show at night). C and D share no situation with each other. The sound of the room in C 3b replaced a first-draft "song playing", which was too close to v1 A's radio song.

Every C/D part shows the tendency as something said or done with or in front of another person: a first reply, a comment on entering, a suggestion for the evening, how something is explained, a question to a coworker, a reaction to photos, what the person brings up or adds in small talk.

## Lean paragraphs: sentences that carry the tilt

Every sentence carries the tilt. Each one keeps the `mid` situation and turns "some X ... other X" into a majority side and a minority side:

| Version | Sentence | M+ (high usually, low now and then) | M- (mirror) |
|---|---|---|---|
| A | 1 | "Most weeks you chase a small question ... now and then one slips by." | "Most weeks a small question ... slips by; now and then you chase one ..." |
| A | 2 | "More often than not, a song on the radio stops you ...; once in a while it is just background." | "More often than not, a song ... is just background ...; once in a while one stops you ..." |
| A | 3 | "Most nights you cook something you have never made, and some nights a meal you know by heart." | "Most nights you cook a meal you know by heart, and some nights something you have never made." |
| B | 1 | "When a storm rolls in, you usually stand at the window ...; once in a while you glance out ..." | "... you usually glance out ...; once in a while you stand at the window ..." |
| B | 2 | "On most long rides your mind drifts into what-ifs, and on a few it stays on the traffic." | "On most long rides your mind stays on the traffic, and on a few it drifts into what-ifs." |
| B | 3 | "Most weekends you pause a documentary ...; now and then you put on a show you have already seen." | "Most weekends you put on a show you have already seen; now and then you pause a documentary ..." |

M- and M+ use the same clauses with the majority and minority sides swapped, so the lean is the only difference between them. No "even when ...", no "people who know you ...", and no softening clause.

## Self-checks

- **Word counts:** by script, table above. All in range.
- **Banned words:** the list was parsed directly from `writing_brief.md` (62 words). Each word was searched case-insensitively at a word boundary with any suffix allowed (for words ending in "e" the "e" was dropped, so "creative" also catches "creativity"). 0 hits across all 20 texts. A second search for the facet and trait stems (curio-, imagin-, creat-, invent-, origin-, artist-, art, music, abstract, intellect-, aesthet-, sensitiv-, beaut-, poe-, open-, trait, "new idea") also found 0 hits. "Odd", "unusual", "unexpected" and "plain" describe things, not the person, and are not on the list.
- **Lean devices:** a script found no "even when/on/in", "people who know", "have learned", "but", "though", "although" or "still" in any lean paragraph.
- **Compensation clauses (hand check):** none. No high part points back to the practical or familiar side, and no low part adds a clause like "though you enjoy hearing about it". The lean paragraphs mention the other side only as frequency ("now and then", "once in a while", "some nights", "on a few") and never excuse the lean.
- **New facts (hand check):** none that the simulation would have to honor. Everything is generic or hypothetical ("like a drawer that sticks", "like directions across town", "like how a bridge holds its weight"): a phone, a lamp, a part, an app or system at work, a lecture, an exhibit, photos. "The usual spot" and "on a Friday" name no place, in the same way v1's "your usual way home" names no route. No named people, relatives, pets, hobbies, instruments or past events. No job-specific, gendered or romantic detail. "A new app or system arrives at work" fits a nurse, a teacher, an analyst and a logistics coordinator.
- **Mirroring:** high C/low C and high D/low D use the same situation in every part with the behavior reversed, within 5 words per part. In part 4 the mirror follows v1's pattern: the high person proposes the novel option when the familiar one is easier, and the low person prefers the familiar one when friends float the novel one.
- **Kept apart from Agreeableness:** both poles talk to people equally often and equally pleasantly. Only the content changes: how something works versus what it costs, the light in a room versus the week, an unexpected comparison versus the plain steps. The high person is never more interested in the other person's feelings, and the low person never brushes anyone off. In low D 4 the person joins the friends' idea with a practical angle ("how long it takes to cross at rush hour") instead of cutting it off. In low C 4 they "put in a word for" the usual spot instead of overruling anyone.
- **Normal range:** low O reads as practical and concrete (cost, the week, which buttons to press, the standard part), never as dull or uninformed. High O is not superhuman: one unusual fix, a second question, a remark about the light.

## Hard to satisfy

- **Visibility versus the E confound.** Showing O "in what the person says" pulls toward talk and initiative, which the judges could read as Extraversion (commenting on entering a room, bringing up an idea in small talk, suggesting the Friday plan). I held the amount of speech constant across poles: the low person also speaks in every scene, but about practical matters. This keeps the pole difference in content. It may still leave a small E bleed in the high versions.
- **Low part 4 mirror without reading as low A.** The rule "holds even when the opposite would be easier or expected" for low O means preferring the familiar when friends offer something new, and that drifts toward being disagreeable. I used mild verbs ("put in a word for", "what you add is") so the low person engages rather than refuses.
- **Avoiding questionnaire-like wording without seeing the items.** I steered away from phrases like "new ideas", "art", "music" and "abstract" by guesswork. Lint may still flag something, especially in the part 1 general statements ("steer toward ideas", "chase ideas", "keep to practical matters").
- **Lean A sentence 3 plausibility.** "Most nights you cook something you have never made" is how M+ has to read with v1 `mid` A's cooking situation. It is a strong habit for a 65th-percentile person, but the frame comes from the frozen mid text.
