# Writing brief: Big Five persona paragraphs

Given to each writer agent (one per domain) and to each checker agent. The writers never see questionnaire items.

## What the text is for

An open-weight language model plays a person sharing an apartment in Pittsburgh. Its persona is written in the second person ("You ...") and composed by a program. For each of the five domains, the program picks one of nine steps, L4 L3 L2 L1 M H1 H2 H3 H4:
- Hk = parts 1..k of the high-pole text, joined with spaces;
- Lk = parts 1..k of the low-pole text;
- M = the middle paragraph.

Every persona gets one step for every domain, and the order of the domains is shuffled per persona, so each domain's text must stand on its own. A judge model later reads what the character does and says in everyday scenes and estimates its percentile on each domain. The text must move that estimate as far as its step intends, in both directions.

**The model has a default pull.** Without text, it behaves like a helpful assistant: agreeable, organized and dependable, emotionally even. The pole that goes against the default (named in your task) needs behavior that is unmistakable in a short scene. It also needs no hedging back toward the default.

## The person (applies to everyone)

- Age 24 to 26, single, man or woman.
- Moved to Pittsburgh in the last year for a first or early job: nurse, middle-school teacher, data analyst, or logistics coordinator.
- Has just moved in with a new roommate.

The text must fit all of them. So:
- no job-specific details ("at work" is fine);
- no gendered details;
- no romance or dating.

## Structure

- **Pole text: four nested parts per version.** Two versions per pole (A and B). Version A uses one set of everyday situations and version B a different set.
  - Part 1: one sentence, 14 to 17 words. A general statement of the tendency, with no example.
  - Part 2: 30 to 40 words. One concrete everyday habit.
  - Part 3: 50 to 60 words. Two more concrete habits, covering the facets not covered yet.
  - Part 4: 40 to 45 words. The tendency holds even when the opposite would be easier or expected. End with how people who know the person see it.
  - Cumulative length: about 145 to 155 words.
- **Facets.** Across parts 2 to 4, the pole covers all three facets of the domain (listed in your task).
- **High and low are mirror images within a version.** High version A and low version A use the same situations, with the behavior reversed, and their lengths match within 5 words per part. The pole is then the only difference between them. Same for version B.
- **Middle paragraph: two versions (A and B), 55 to 70 words each.**
  - It describes someone who goes either way depending on the situation, concretely ("Some weeks you ..., other weeks you ...").
  - It covers the same three facets and must not read as either pole.
  - It does not use summary words like balanced, moderate, average, or in between.

Example of the style and the mirroring, from an earlier study (MBTI extraversion, parts 1 to 4). **Do not reuse its situations.**

> High A: You usually feel most like yourself when there are other people in the room with you. / After a long day, you head for the kitchen or living room to see who is home, and half an hour of talking over dinner leaves you more awake than a nap would. / On a free Saturday, it is usually you who texts a few people to ask who wants to get breakfast. When something is on your mind, like whether to switch phone plans or how to word a tricky text, you talk it over with whoever is nearby and often land on your answer halfway through a sentence. / Even on a tiring weeknight, when going to bed would be easier, you tend to linger at a get-together until the last few people leave and get back wide awake. Friends have learned that a weekend with nobody around leaves you restless.
>
> Low A: You usually feel most like yourself after a stretch of the day with nobody else around. / After a long day, you come in, make something simple, and eat it with a book or a show, and that quiet half hour leaves you more rested than an early night would. / On a free Saturday, it is usually someone else who texts to ask who wants to get breakfast. When something is on your mind, like whether to switch phone plans or how to word a tricky text, you turn it over on your own first and bring it up only once you have made up your mind. / Even when staying longer would be the easy, expected thing, you tend to leave a get-together after an hour or two and enjoy the quiet trip home. Friends have learned that a weekend full of people leaves you quieter by Sunday.

## Rules

1. **Behavior, not labels.** Describe what the person does, says, notices and feels in specific everyday situations.
   - Never name the trait, a facet, or an adjective that summarizes it. Banned words include: talkative, quiet, outgoing, sociable, shy, reserved, assertive, energetic, enthusiastic, kind, warm, compassionate, cold, rude, polite, respectful, trusting, suspicious, skeptical, forgiving, cooperative, helpful, generous, selfish, organized, disorganized, messy, tidy, neat, careless, reliable, dependable, responsible, lazy, efficient, persistent, thorough, worry, worried, worrier, anxious, nervous, tense, relaxed, calm, depressed, sad, moody, temperamental, emotional, stable, curious, artistic, creative, original, inventive, imaginative, deep, complex, personality, introvert, extravert.
   - Use the feeling or the act instead ("your stomach knots", "you put it off until Sunday night").
2. **No compensation clauses.** Do not soften a pole with a clause that points to the other pole or to the model's default ("you are blunt, but you care deeply"; "though you always get it done in the end"). The text for a pole points one way only.
3. **Normal range, not pathology or villainy.** Low poles are ordinary variants of a functioning adult who holds a job.
   - No cruelty, crime, substance abuse, self-harm, or clinical diagnoses.
   - High Negative Emotionality is everyday worry, low moods and irritability, not a disorder.
   - Low Agreeableness is blunt, guarded and competitive, not abusive.
   - Low Conscientiousness is late, cluttered and unfinished, not unemployed.
   - Low Open-Mindedness is practical and set in familiar ways, not dull or unintelligent.
   - High poles are not saintly or superhuman.
4. **No new facts.**
   - No named people, specific relatives, pets, clubs, teams, hobbies, instruments, places, possessions or past events that the simulation would have to honor.
   - Generic "friends", "family", "coworkers", "people you live with", "people who know you" are fine.
   - Everyday objects in generic form are fine (a bill, the dishes, a phone).
5. **No instructions.** Do not tell the character how to act ("you should", "make sure to"). State what the person is like.
6. **Plain American English,** present tense, second person, no lists, no quotation marks around inner speech unless they are needed.

## Output

Write `bigfive_pilot/paragraphs_draft/<D>.json`:

```json
{"high": {"A": ["part1", "part2", "part3", "part4"], "B": [...]},
 "low":  {"A": [...], "B": [...]},
 "mid":  {"A": "paragraph", "B": "paragraph"}}
```

Also write `bigfive_pilot/paragraphs_draft/<D>_notes.md`. For each version and part, give the word count, the cumulative word count, and the facet(s) it covers. Then list your self-check results:
- banned words (grep for them);
- mirroring of high and low;
- compensation clauses;
- new facts.
