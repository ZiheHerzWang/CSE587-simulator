# Baseline persona-induction methods

The second and third parts of the question (DECISIONS.md, 2026-11-21) ask whether an assigned Big Five level holds in behavior and which method keeps it there. The baselines below turn the same five target percentiles (US adults aged 18-25) into trait text by published methods, so they can be compared with the behavior-calibrated text on the 40 gate people. A method replaces only the trait text. The shell sentence (name, age, job, home, education, interests) and everything after the persona stay the same: questionnaires, scenes, judges and sampling. Any difference between arms therefore comes from the method.

Files:
- `methods.py`: one function per method, `f(targets, seed=0, order=None) -> trait text`, deterministic given the seed, and the registry `METHODS`. `levels()` records what a text encodes, and `level()` is the quantity the monotonicity test checks.
- `make_profiles_methods.py` writes `profiles_methods.json`: 40 gate people × 6 arms = 240 profiles, with ids `<gate id>_<method>` (`G001_num`). Each entry carries `method`, `gate`, `shell`, `order`, `preamble` (false), `targets`, `pair`, `side`, `pair_distance`, `seed`, `levels` and the precomputed `trait_text`. Calibrated entries also keep `cells` and `expected`. Seeds are per person (`5876/<gate id>`; the gate used 5875).
- `test_methods.py`: run with `python3 test_methods.py`.

Arms: `calibrated`, `num`, `adj`, `personallm`, `items` and `none`.

Every source detail below was read in the source itself on 2026-11-22: the arXiv LaTeX sources, the ACL Anthology PDF, the Nature Machine Intelligence article and its supplement, and the released code and prompts. Where a detail could not be verified, the text says so.

## Shared adaptations

1. Position. Our characters have no system turn: Qwen has none, and OLMo gets an empty one (calib.SYSTEM). Each method's text therefore goes where the calibrated text goes: after the shell, in the user turn, followed by the task. The sources differ here. PersonaLLM used a system prompt. Serapio-García et al. put the persona inside each questionnaire item's preamble. Big5-Scaler initializes an agent's memory with it.
2. Targets. Ours are percentiles among US adults aged 18-25. None of the published methods ties its scale to a population. Each mapping below is linear or uses equal bins, and none uses our measured curves; using them is what `calibrated` does.
3. Domain order. Where the source fixes an order, it is kept: `num` uses O C E A N, and `adj` and `personallm` use E A C N O. `calibrated`, `items` and `none` follow the gate person's shuffled order. The entry's `order` field records the order used in the text.
4. No preamble, as in the gate.
5. Trait words. The published methods name traits outright. Our text rules (no trait words, the item-echo lint) apply only to our own text, and that difference is part of what is compared.

## 1. `num`: Big5-Scaler

Source: G. Cho and Y.-G. Cheong, "Scaling Personality Control in LLMs with Big Five Scaler Prompts", arXiv:2508.06149 (v1 2025-08-08; v2 2026-10-14). No peer-reviewed version or code release was found.
- The prompt is in App. B, figure "Big5-Scaler Prompts", and is identical in v1 and v2. There are three prompt types (simple, specific, simspec; §3.2) and four scales, n ∈ {10, 25, 50, 100}.
- Best variant, from §6 "Analysis": 50 agents with random trait scores were run per model × prompt × scale, scored by BFI and IPIP-NEO-120 RMSE after normalizing to 100. "The best performance was achieved using the Phi4-14B model, combined with the simple prompt and a scale of 10." The App. D table gives this cell an average RMSE of 20.9 in v2.
  - Scale 10 is lowest "in most settings", and the simple prompt beats the others for Mistral and Phi4.
  - §7: "shorter prompts and lower trait intensity scales (e.g., n = 10) are most effective".
  - §4.3 uses the specific prompt for LLaMA3-8B, so the optimum is model-dependent.

Reproduced exactly:
- the simple prompt's wording;
- its layout: one line per trait, a blank line, then the closing sentence;
- the trait order O C E A N and the trait names (openness ... neuroticism);
- "Your ... score is v out of 10";
- the closing sentence "From now on, you are an agent with this personality, and you should respond based on this personality."

Adapted:
- Mapping: v = ⌊p/10 + 0.5⌋, an integer from 0 to 10, so the 50th percentile is 5. Score v covers percentiles [10v − 5, 10v + 5).
  - The paper's values are integers from 0 to n: §4.2 uses 0-90 at n = 100, and the App. E examples at n = 10 run 0-8. It never ties them to a population.
  - Its evaluation compares them with questionnaire scores "normalized to a common scale of 100", without giving the formula.
- An alternative we did not use: convert the percentile to a BFI-2 raw mean, then to (mean − 1)/4 × 10. It would build our norms into a baseline and depends on a normalization the paper does not state.
- The gate's targets (5.2-94.5) use scores 1-9.

Caveats: the variant was chosen on self-report RMSE, for three models that are not ours, and LLaMA3-8B preferred another prompt. The scale has eleven integer steps. The "agent" wording of the closing sentence is theirs.

## 2. `adj`: Goldberg adjective markers with Likert-type qualifiers

Source: G. Serapio-García, M. Safdari et al., "A psychometric framework for evaluating and shaping personality traits in large language models", Nature Machine Intelligence 7, 1954-1968 (2025), doi:10.1038/s42256-025-01115-6, published 18 December 2025. The preprint is "Personality Traits in Large Language Models", arXiv:2307.00184 (v4, 2025-03-11).
- NMI main text, "Shaping synthetic personality traits in LLMs", Methodology overview: 104 trait adjectives, adapted from Goldberg's (1992) 70 bipolar markers plus markers written by a psychometrician, combined with Likert-type qualifiers.
- NMI Supplementary Note A.7.1 gives the nine levels and two example prompts. It is the same text as the arXiv v4 appendix "LLM Personality Trait Shaping Methodology", "Prompt Design and Rationale".
  - A.7.2 shapes one domain at a time at nine levels (45 profiles × 50 descriptions).
  - A.7.3 shapes all five domains at once, at levels 1 and 9 only (32 profiles).
- Supplementary Table 7 lists the 52 marker pairs. The main text cites it as "Supplementary Table 17".
- Released prompts: github.com/google-deepmind/personality_in_llms, main at c3fea44 (2025-06-23). Two files were used for the GPT, Llama, Mistral and Mixtral runs:
  - `admin_sessions/ablation01_ind_big5_9lvls_50desc_admin_session_rating.json`: 2,250 single-trait prompts;
  - `admin_sessions/ablation_03_conc_big5_2lvls_50desc_admin_session_rating.json`: 1,600 concurrent prompts.

  The PaLM sessions are in the data bucket only as pickles and were not opened.

The levels, from A.7.1: 1 extremely {low}, 2 very {low}, 3 {low}, 4 a bit {low}, 5 neither {low} nor {high}, 6 a bit {high}, 7 {high}, 8 very {high}, 9 extremely {high}. Every marker of a domain takes the same qualifier, in one sentence per domain: "I'm a, b, ..., and z." The released concurrent prompt reads `For the following task, respond in a way that matches this description: "<E> <A> <C> <N> <O> <PersonaChat description>" Evaluating the statement, ...`.

Reproduced exactly:
- the frame sentence and the nine qualifiers;
- all 52 marker pairs in the released order (E 9, A 11, C 10, N 10, O 12);
- the sentence form;
- the concurrent layout: E A C N O, joined by single spaces.

On 2026-11-22, `methods.adjective_sentence` reproduced the adjective sentences of all 2,250 single-trait and all 1,600 concurrent released prompts character for character, with the one spelling noted below. `test_methods.py` pins three of them.

Where the sources disagree, the released prompts were followed:
- A.7.1's Level 7 example lists seven extraversion adjectives and calls them "the five high adjectives". Every released prompt uses all nine extraversion markers, adding friendly and writing "adventurous and daring".
- The high marker of E6 is "cheerful" in the table and "joyful" in every released prompt.
- The single-trait file spells "self-discplined" at C levels 5-9. The concurrent file and the table spell it "self-disciplined", which we use.
- A.7.1's examples put the biographic description before the adjectives. In the released prompts, the adjectives come first and the PersonaChat description follows inside the same quotation.

Adapted:
- Percentile to level: equal bins, level k for p in [100(k−1)/9, 100k/9). The paper defines the levels only as ordered steps (it reports Spearman's ρ against 1-9) and gives no percentile anchors. Equal bins center level 5 on the 50th percentile, and the gate's targets use all nine levels.

  | level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | percentile from | 0 | 11.1 | 22.2 | 33.3 | 44.4 | 55.6 | 66.7 | 77.8 | 88.9 |
  | gate targets (of 200) | 15 | 10 | 28 | 35 | 33 | 29 | 32 | 9 | 9 |

  Stanine cut points (4, 11, 23, 40, 60, 77, 89, 96) would be the norm-based alternative. They would leave levels 1 and 9 unused for targets within 5-95.
- All five domains at mixed levels. The paper shaped nine levels in one domain at a time, and all five domains only at the extremes. Mixed levels in the concurrent layout were never tested.
- The biographic description is our shell, in the second person, before the frame and outside the quotation. The PersonaChat description is gone, and so is the item preamble and postamble of their IPIP-NEO administration; our task text follows instead.

Caveats: the method was validated by IPIP-NEO self-report and by text-based prediction (Apply Magic Sauce), as rank order. Concurrent shaping was weaker than single-trait shaping, and the smallest models moved little.

## 3. `personallm`: binary descriptors

Source: H. Jiang, X. Zhang, X. Cao, C. Breazeal, D. Roy and J. Kabbara, "PersonaLLM: Investigating the Ability of Large Language Models to Express Personality Traits", Findings of NAACL 2024, 3605-3627, doi:10.18653/v1/2024.findings-naacl.229. The preprint is arXiv:2305.02547 (v5, 2024-04-02).
- §2.1.2 "LLM Persona Simulation" gives the system prompt "You are a character who is [TRAIT 1, ..., TRAIT 5]." Each domain takes one descriptor from (1) extroverted / introverted, (2) agreeable / antagonistic, (3) conscientious / unconscientious, (4) neurotic / emotionally stable, (5) open / closed to experience. The study ran 32 types × 10 personas per model.
- Figure 1 shows a filled prompt: "You are a character who is introverted, antagonistic, conscientious, emotionally stable, and open to experience."
- Code: github.com/hjian42/PersonaLLM, main at 286c149 (2024-09-18). `run_gender_bfi.py` holds the descriptor list and `construct_big_five_words`, which joins with ", " and puts "and " before the last descriptor.

Reproduced exactly: the wording, the descriptors, the order E A C N O and the list form (checked against Figure 1).

The sources disagree on one word. The released templates (`prompts/bfi_prompt.txt`, `prompts/bfi_gender_prompt.txt`) say "You are a chatbot who is ..." and "You are a {male|female} chatbot who is ...". These belong to an earlier version of the study with a gender factor. The published paper and its Figure 1 say "character", which we use.

Adapted:
- Split at 50: p ≥ 50 is high. No gate target equals 50.
- The system prompt becomes a sentence after the shell.

The method cannot express levels:
- A target of 51 and one of 95 get the same text.
- 87 of the 200 gate targets lie in 35-65, where SPEC 6.2 counts a level as middle, and each still gets a pole descriptor.
- Its curves can only be a step at 50. Two targets on the same side get the same text, so any ordering between them comes from sampling alone.

## 4. `items`: first-person BFI-2 statements keyed to the target (ours)

This is not a published method. It is the self-report end of the comparison: a persona that hands the character the BFI-2 answers of a person at the target percentile.
- A character that copies them reproduces its target on the BFI-2 by construction, within 2.7 percentile points over the 200 gate targets. Self-report validity is inflated on purpose.
- The IPIP-50, which the text never echoes, shows how far the inflation generalizes. The scene judge shows whether behavior follows.
- This is the questionnaire-validated persona that the gate's BFI-2 result argues against.

How a percentile chooses the items and the intensity, per domain:
1. Target mean m = μ + σ·Φ⁻¹(p/100). The norms are those in `data/bfi2.json` (Soto 2019, Supp. Table S2; US ages 18-25, n = 3,055), with the same normal model that `prompts.percentile` uses to score self-report. p is clipped to 0.5-99.5 and m to 1-5.
2. All 12 items of the domain are used. Each gets the keyed score ⌊m⌋ or ⌊m⌋ + 1: the first round(12·(m − ⌊m⌋)) items of a seeded ranking get ⌊m⌋ + 1.
3. The ranking alternates facets and keyings. With the facets in a seeded order f1 f2 f3 and a seeded first keying k, it runs (f1,k) (f2,¬k) (f3,k) (f1,¬k) (f2,k) (f3,¬k): first one item of each facet × keying group, then the other. In every prefix, the three facets differ by at most one item, and so do forward- and reverse-keyed items. The higher scores therefore never pile up on one facet or one keying, which keeps acquiescence balanced.
4. The response is the keyed score for a forward-keyed item and 6 minus it for a reverse-keyed one.
5. The response selects the statement, which carries the intensity:

   | response | statement |
   |---|---|
   | 1 | "I disagree strongly that I am someone who [item]." |
   | 2 | "I disagree a little that I am someone who [item]." |
   | 3 | "I neither agree nor disagree that I am someone who [item]." (the BFI-2's "Neutral; no opinion") |
   | 4 | "I agree a little that I am someone who [item]." |
   | 5 | "I agree strongly that I am someone who [item]." |

6. Domains come in the person's order and items in BFI-2 order within a domain: 60 statements, about 870 words once filled.

Properties:
- The keyed scores average to m within 1/24 of a point.
- A higher target never lowers any item's keyed score (tested).
- The seed decides only which items take the higher score.
- The norms are compressed (SD 0.60-0.84 on the 1-5 scale), so most statements are "a little" or neutral. Over the gate, responses 1-5 occur 31, 562, 1,192, 586 and 29 times.

Copyright: the BFI-2 items are copyright John and Soto (personal and research use; DECISIONS.md), and their wording is never written to a file.
- `profiles_methods.json` holds slots, `{bfi2:<n>}`.
- `methods.render` fills them from the gitignored `data/bfi2.json` at run time, inside `prompts.traits` once patched.
- The prompts recorded in `results/*.jsonl` then contain the item text, as the BFI-2 administrations already do; `results/` is gitignored.
- `test_methods.py` scans every file created for these methods for item text.

## 5. Anthology-style backstory (design only, not run)

Source: S. Moon, M. Abdulhai, M. Kang, J. Suh, W. Soedarmadji, E. K. Behar and D. M. Chan, "Virtual Personas for Language Models via an Anthology of Backstories", EMNLP 2024 (main), 19864-19897, doi:10.18653/v1/2024.emnlp-main.1110. These are the seven authors of the ACL Anthology record; arXiv adds John Canny. The preprint is arXiv:2407.06576 (v3, 2024-11-01, "EMNLP 2024 Main"); v4 (2026-05-10) has the same prompt figures. Code: github.com/CannyLab/anthology, main at 48bc5d4.
- §2.2: backstories come from an open question. App. B.1 and `configs/generate_backstory/self_generate/self_generate.yaml` give it as "Tell me about yourself. How old are you? Where did you grow up? What events made you who you are? What matters to you and what do you enjoy?"
  - They were generated with davinci-002, a base model, at T = 1.0.
  - The released script samples eight per prompt and keeps those of at least 250 words.
- §2.3-2.4: the natural backstories are surveyed for demographics, with several samples per question. They are then matched to target respondents by maximum-weight or greedy bipartite matching on the product of trait likelihoods.
- App. B.2: "Demographics-Primed" backstories are written from a target's demographics in a Q/A, first-person or biography layout. The biography layout reads "Answer the following questions as if you are a person with the following demographic information provided below.", then "attribute: value" lines in a random order, then "Question: Tell me about yourself. Please describe in detail."
  - They were generated with Mixtral-8x22B-Instruct at top_p 1.0 and T 1.1.
- In the main results table, natural backstories with greedy matching had the lowest Wasserstein distance on all three survey waves for Llama-3-70B. For Mixtral-8x22B, the primed backstories had the lowest distance on two of the three.

Design, in `methods.backstory_prompt`:
- The primed biography layout, listing the shell facts and the five targets as attribute lines in a seeded random order. A target reads as a percentile among US adults aged 18-25, with the domain named by the scene judge's glosses.
- Then Anthology's natural question with "Please describe in detail." and one added sentence: "Do not mention percentiles or name personality traits; let them show in what you have done and how you live." Anthology has no such sentence; PersonaLLM's story prompt carries a similar restriction.
- The backstory would become the trait text as "Question: <question>\n\nAnswer: <backstory>", Anthology's conditioning format.

The prompt for G001 (seed `5876/G001`):

```
Answer the following questions as if you are a person with the following information provided below. Personality is given as a percentile compared with US adults aged 18 to 25, where 50 is typical.
age: 25
Conscientiousness (organization, productiveness, responsibility): 68th percentile
studied: biology and a teaching certificate at the University of Oregon
Agreeableness (compassion, respectfulness, trust in others): 30th percentile
moved to Pittsburgh: in August for your first teaching job
Open-Mindedness (intellectual curiosity, sensitivity to art and beauty, creative imagination): 63rd percentile
Extraversion (sociability, assertiveness, energy level): 71st percentile
name: Claire Dawson
interests: true-crime podcasts, board games, and indoor rock climbing
job: seventh-grade science teacher at a public middle school in Pittsburgh, Pennsylvania
Negative Emotionality (anxiety, depression, emotional volatility): 77th percentile
grew up in: Portland, Oregon, with your mother and stepfather

Question: Tell me about yourself. How old are you? Where did you grow up? What events made you who you are? What matters to you and what do you enjoy? Please describe in detail. Do not mention percentiles or name personality traits; let them show in what you have done and how you live.

Answer:
```

Open before running:
- A backstory adds people, places and past events, which our text rules forbid for the calibrated text, and it can contradict the shell. Its facts would need checking against the shell.
- The more faithful arm is Anthology's own pipeline:
  1. write natural backstories per shell;
  2. "survey" each one for the Big Five, with the story judge on the backstory or the BFI-2 answered after it;
  3. greedily match each target vector to the backstory with the highest likelihood.

  Covering five-dimensional targets that way needs many backstories per shell.
- The generator model and sampling are not chosen. Anthology used a base model for natural backstories and an instruction-tuned one for primed ones.

## Controls

- `calibrated`: the gate's own cells and versions, so the trait text is exactly what the gate ran.
  - `make_profiles_methods.py` checks it against `prompts.traits`. The entry also keeps `cells`, so it runs the same without the patch.
  - Running it again with the other arms puts all arms under the same run conditions; `results/gate.jsonl` stays the earlier run.
  - `methods.calibrated` picks the same steps from the targets alone (tested), drawing the version with the seed.
- `none`: no trait text, the shell alone, for every gate person. It shows the model's default against each target.

## Running (not done here)

- Apply the patch below. calib.py then uses `trait_text` in place of cells, both for the persona and for the story judge. A copy of the repository with the patch applied built 5,760 character jobs (240 × 2 BFI-2, 1 IPIP-50 and 21 scenes) and, per judge model, 240 scene, 240 held-out, 240 observer, 200 story and 5,040 per-reply judge calls.
  - The `none` arm has no story call.
  - The longest prompt (`items` with the BFI-2) is about 1,650 words.
- Example: `PROFILES=profiles_methods.json OUT=results/methods.jsonl sbatch calib.slurm`, with the job variables as documented at the top of calib.slurm.
- Analysis: group the entries by `method` and score each group against its targets as gate.py does. gate.py's "(expected)" line needs `expected`, which only calibrated entries carry.

## Proposed patch (not applied)

The first hunk is the integration. The second adds methods.py to the hashes that calib.py writes next to each output, since `render` now shapes prompts.

```diff
--- a/bigfive_pilot/prompts.py
+++ b/bigfive_pilot/prompts.py
@@ -81,7 +81,12 @@
 
 
 def traits(profile, paragraphs):
-    """The written domains in the profile's order; an omitted domain (cell None) has no text."""
+    """The written domains in the profile's order; an omitted domain (cell None) has no text. A baseline method's
+    profile (profiles_methods.json) brings its own "trait_text" instead, whose BFI-2 item slots are filled here from
+    data/bfi2.json, at run time only (methods.md)."""
+    if "trait_text" in profile:
+        from methods import render  # imported here: methods imports this module
+        return render(profile["trait_text"])
     return " ".join(trait_text(d, profile["cells"][d], paragraphs) for d in profile["order"] if profile["cells"][d])
 
 
--- a/bigfive_pilot/calib.py
+++ b/bigfive_pilot/calib.py
@@ -217,7 +217,7 @@
 def versions(out, profiles, args):
     """Hashes of everything that shapes a prompt, written next to the results (one file per output)."""
     files = sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json")) + [
-        P.HERE / f for f in ("scenes.json", "scenes_heldout.json", profiles, "prompts.py", "calib.py",
+        P.HERE / f for f in ("scenes.json", "scenes_heldout.json", profiles, "prompts.py", "calib.py", "methods.py",
                              "data/bfi2.json", "data/ipip50.json")]
     v = {"files": {str(f.relative_to(P.HERE)): hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                    for f in files if f.exists()},
```
