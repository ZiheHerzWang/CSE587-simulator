# Sources for bfi2.json and ipip50.json

All files were retrieved on 2026-10-22. Downloads are in `downloads/<name>/` and are treated as untrusted data. Text dumps and intermediate files are in `work/`. Scripts are in `scripts/`.

Scripts (run with `python3 -I`, or the scratch venv / qwen36 env with `-I`; all paths passed as arguments):
- `scripts/pdftext.py`, `scripts/xlsxdump.py`, `scripts/html2text.py`: text extraction helpers.
- `scripts/build_ipip50_items.py`: parses the IPIP sample questionnaire page and the scoring key page, then checks them against each other.
- `scripts/ipip50_norms.py`: computes the IPIP-50 norms from the BIG5 and IPIP-FFM datasets.
- `scripts/build_bfi2.py`: parses the BFI-2 form, item list, SPSS syntax, descriptives xlsx, and the paper/supplement tables, then builds `bfi2.json`.
- `scripts/build_ipip50.py`: builds `ipip50.json`.

---

## 1. BFI-2 (Soto & John, 2017)

### URLs used

| URL | Local file | What it is |
|---|---|---|
| https://www.colby.edu/academics/departments-and-programs/psychology/research-opportunities/personality-lab/the-bfi-2/ | `downloads/colby_bfi2_page/page.html`, `page2.html` | Official Colby Personality Lab BFI-2 page. **The live page returned HTTP 403 (Cloudflare "Attention Required") to curl and WebFetch.** |
| https://web.archive.org/web/20260511100935id_/(same URL) | `downloads/colby_bfi2_page_wayback/page_20260511.html` (gzip), `.dec.html` | Internet Archive snapshot of the same page from 2026-05-11. This is where the page text and licence text were read. |
| https://web.archive.org/web/20260822190141id_/(same URL) | `downloads/colby_bfi2_page_wayback/page_20260822.*` | Snapshot from 2026-08-22. Same licence sentence and the same file links. |
| https://www.colby.edu/wp-content/uploads/2013/08/bfi2-form.pdf | `downloads/bfi2_files/bfi2-form.pdf` | **Official 60-item self-report form (p.1) and scoring key (p.2).** Downloaded directly from colby.edu (HTTP 200). This is the main source for item text, scale labels and keys. |
| https://www.colby.edu/wp-content/uploads/2013/08/bfi2-item-list.pdf | `downloads/bfi2_files/bfi2-item-list.pdf` | Official list of items by domain and facet ("r" marks reverse-keyed items). Used as a cross-check. |
| https://www.personalitylab.org/storage/bfi2-syntax.sps | `downloads/bfi2_files/bfi2-syntax.sps` | Official SPSS scoring syntax. Used to cross-check the reverse-keyed items and facet formulas. |
| https://www.colby.edu/wp-content/uploads/2024/03/bfi2-descriptives.xlsx | `downloads/bfi2_files/bfi2-descriptives.xlsx` | Official "Descriptive statistics for the BFI-2 (from the representative US adult samples used in Soto, 2019)". This is SPSS output with one sheet ("BFI-2 Descriptives - Adults", N = 3,071) and no age breakdown. |
| https://www.colby.edu/wp-content/uploads/2013/08/Soto_John_2017.pdf | `downloads/bfi2_files/Soto_John_2017.pdf` | Soto & John (2017) JPSP article, including the correction notice. Used for Table 5, the Study 3 sample descriptions, and the Appendix cross-check. |
| https://web.archive.org/web/2026id_/https://www.colby.edu/.../personality-lab/publications-and-cv/ | `downloads/colby_lab_pubs_wayback/pubs.html` | Archived Colby publications page. Used only to find the Soto (2019) PDF link. |
| https://www.colby.edu/wp-content/uploads/2019/05/Soto_2019.pdf | `downloads/soto_2019/Soto_2019.pdf` | Soto (2019) Psychological Science article (LOOPR). Gives the sample sizes and the sampling method. |
| https://osf.io/download/6w8qt/ (OSF project https://osf.io/d3xb7, folder "1 Soto - 2019 ...") | `downloads/soto_2019_supp/Soto_2019_supplement.pdf` | Soto (2019) Online Supplemental Material. **Supplemental Table S2** has BFI-2 domain M and SD for the adult and young-adult samples. |
| https://www.ocf.berkeley.edu/~johnlab/bfi.html, measures.html, download.html | `downloads/johnlab_page/` | Oliver John's Berkeley Personality Lab FAQ, which has the second licence statement. The English BFI-2 download there sits behind a request form (`bfi.php`). I did not submit that form. |

### Licence / terms of use (verbatim)

- Colby page (Wayback snapshots of 2026-05-11 and 2026-08-22): "The BFI-2 items are copyright 2015 by Oliver P. John and Christopher J. Soto. Permission is granted for personal and research use of the BFI-2."
- Form PDF footer: "BFI-2 items copyright 2015 by Oliver P. John and Christopher J. Soto."
- Berkeley John lab FAQ (bfi.html): "Christopher J. Soto and I hold the copyright to the BFI-2 and it is not in the public domain per se. However, it is freely available for researchers to use for non-commercial research purposes. Please keep us posted on your findings." and "If you are interested in using the BFI-2 for commercial purposes, please submit a request to ucbpersonalitylab@gmail.com. At this time, the BFI-2 is for non-commercial uses only."
- Soto & John (2017) Appendix note: "BFI-2 items copyright 2015 by Oliver P. John and Christopher J. Soto. Reprinted with permission." The APA PDF also carries this notice: "This article is intended solely for the personal use of the individual user and is not to be disseminated broadly."
- **Reproducing or posting the item text is not addressed explicitly** by either official page. Non-commercial research use is clearly allowed. Before putting the item text in a public repo or a paper appendix, ask Christopher Soto (christopher.soto@colby.edu; the address appears on the Colby page).

### Verification done

- Item text, scale labels and instructions were parsed from the form PDF (pypdf).
- The scoring key on form p.2 was compared with the item-list PDF (facet membership, reverse flag, text) and with the SPSS syntax (RECODE list, facet MEAN formulas). All 60 items agree.
- The Soto & John (2017) Appendix matches the form for all 60 items once trailing periods and letter case are ignored. The Appendix has capitalization glitches ("abstract Ideas", "Enthusiasm", "new Ideas"), so the form wording is used.
- Item 59 has a double space after the comma in the form PDF text stream. It was collapsed to a single space, which is how the item-list PDF prints it. Items 42 and 48 use the typographic apostrophe (U+2019) as printed.

### BFI-2 norms recorded (1-5 scale)

| Sample | n | E | A | C | N (Neg. Emotionality) | O (Open-Mindedness) |
|---|---|---|---|---|---|---|
| **Primary:** Soto (2019) Suppl. Table S2, young adults 18-25, two US quota samples pooled (computed here from the published 2-decimal M/SD) | 3,055 | 3.16 (0.72) | 3.59 (0.60) | 3.56 (0.70) | 3.01 (0.84) | 3.71 (0.64) |
| - young adults, survey 1 (mean age 22.10) | 1,550 | 3.17 (0.72) | 3.60 (0.60) | 3.58 (0.70) | 3.00 (0.85) | 3.73 (0.64) |
| - young adults, survey 2 (mean age 21.70) | 1,505 | 3.14 (0.72) | 3.58 (0.61) | 3.53 (0.69) | 3.03 (0.82) | 3.69 (0.64) |
| Soto & John (2017) Table 5, Internet validation sample, combined (ages 18-74, M = 28.73, 65% < 30, 82% US) | 1,000 | 3.23 (0.80) | 3.68 (0.64) | 3.43 (0.77) | 3.07 (0.87) | 3.92 (0.65) |
| Soto & John (2017) Table 5, student validation sample (equal-gender estimate; M age 21.68) | 459 | 3.25 (0.71) | 3.66 (0.62) | 3.44 (0.64) | 2.89 (0.76) | 3.66 (0.64) |
| Colby descriptives xlsx = Soto (2019) adult samples (18+, mean ages about 46; quota-representative of the US) | 3,071 | 3.22 (0.73) | 3.82 (0.63) | 3.89 (0.72) | 2.72 (0.90) | 3.65 (0.69) |

Notes:
- The Soto (2019) samples came from the Qualtrics Online Sample service. Quota sampling made them "approximately representative of the United States population in terms of sex, race, and ethnicity". The adult samples were also quota-matched on age, education and income.
- The xlsx N of 3,071 equals 1,559 + 1,512 (the two adult surveys), and its means agree with Table S2.
- The Berkeley FAQ says: "There is no official BFI-2 manual with published norms." The paper it cites for age norms (Srivastava et al., 2003) used the original BFI, not the BFI-2. I did not use it.

---

## 2. IPIP 50-item Big-Five Factor Markers

### URLs used

| URL | Local file | What it is |
|---|---|---|
| https://ipip.ori.org/new_ipip-50-item-scale.htm | `downloads/ipip_site/new_ipip-50-item-scale.htm` (UTF-16) | **Official 50-item sample questionnaire.** Gives item numbers 1-50, text, and the (factor, key) code for each item, plus the instructions and anchors. |
| https://ipip.ori.org/newBigFive5broadKey.htm | `downloads/ipip_site/newBigFive5broadKey.htm` | **Official scoring key** with "+ keyed" and "– keyed" lists for the 10-item and 20-item scales. The 10-item lists were used as a cross-check. |
| https://ipip.ori.org/newScoringInstructions.htm | `downloads/ipip_site/newScoringInstructions.htm` | Scoring instructions. A -keyed item scores 5..1. |
| https://ipip.ori.org/ | `downloads/ipip_site/index.htm` | Home page with the public-domain statement. Page last modified 07/02/26. |
| https://ipip.ori.org/newPermission.htm | `downloads/ipip_site/newPermission.htm` | Permission statement. |
| https://ipip.ori.org/newNorms.htm | `downloads/ipip_site/newNorms.htm` | IPIP "Norms and Data Sets" page. It warns about the BIG5 dataset and recommends IPIP-FFM. |
| https://ipip.ori.org/newBigFive5broadTable.htm | `downloads/ipip_site/newBigFive5broadTable.htm` | Psychometric table, downloaded for reference only. |
| (https://ipip.ori.org/newPublicDomainStatus.htm) | `downloads/ipip_site/newPublicDomainStatus.htm` | My guessed URL. It returned 404 and was not used. |

### Licence (verbatim)

- Home page: "The items and scales are in the public domain, which means that one can copy, edit, translate, or use them for any purpose without asking permission and without paying a fee."
- Permission page: "Because the IPIP has been placed in the public domain, permission has already been automatically granted for any person to use IPIP items, scales, and inventories for any purpose, commercial or non-commercial.." (the double period is on the page).
- 50-item page: "Second, because the IPIP is in the public domain, users have complete freedom to use the IPIP in any way that suits their purposes."

### Verification done

- The (n, text, factor, key) values parsed from the sample questionnaire were compared with the 10-item +/- lists on the scoring key page. All 50 agree: I 5+/5-, II 6+/4-, III 6+/4-, IV 2+/8-, V 7+/3-.
- The sample-page note gives the factor numbering: "(1) Extraversion, (2) Agreeableness, (3) Conscientiousness, (4) Emotional Stability, or (5) Intellect/Imagination". The key page labels are "Factor I (Surgency or Extraversion)", "Factor II (Agreeableness)", "Factor III (Conscientiousness)", "Factor IV (Emotional Stability)" and "Factor V (Intellect or Imagination)".
- The response anchors on the sample page are Very Inaccurate, Moderately Inaccurate, Neither Accurate Nor Inaccurate, Moderately Accurate, and Very Accurate. The scoring-instructions page words the midpoint as "Neither Inaccurate nor Accurate".

### Norm datasets (Open-Source Psychometrics Project)

| URL | Local file | What it is |
|---|---|---|
| https://openpsychometrics.org/_rawdata/ | `downloads/openpsych_rawdata_page/rawdata.html` | Raw-data index. The page has no licence statement. |
| https://openpsychometrics.org/_rawdata/BIG5.zip | `downloads/openpsych_BIG5/BIG5.zip`, `extracted/codebook.txt`, `extracted/data.csv` | **Used for the norms.** Collected c. 2012; 19,719 rows; has age (free text), gender, race, engnat, hand, source and country. |
| https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip | `downloads/openpsych_IPIP_FFM/...` | Collected 2016-2018; 1,015,341 rows. **It has no age variable**, so it was used only for an all-ages comparison. |
| https://openpsychometrics.org/about/, /tests/IPIP-BFFM/, /tests/BIG5.php, /printable/big-five-personality-test.pdf | `downloads/openpsych_pages/` | About page, test pages and the old printable test (linked from the IPIP norms page). |

How the datasets were checked:
- Both codebooks use first-person items ("I am the life of the party."). After dropping the leading "I " and capitalizing, every codebook item matches an IPIP item text exactly, one-to-one.
- The within-factor column order (E1..E10, N1..N10/EST1..EST10, A, C, O) follows IPIP numbering order.
- The dataset labels (E/EXT, N/EST, A/AGR, C/CSN, O/OPN) agree with the IPIP factor of each item. The BIG5 "N" columns hold IPIP factor IV items, and their raw responses are not reversed.
- All keys were applied from the IPIP site, not from the dataset labels.
- Cronbach alphas in the 20-30 samples range from .79 to .92. Every corrected item-total r is at least .28, which confirms the keying.

Differences from IPIP administration:
- Both datasets used a 1 = Disagree, 3 = Neutral, 5 = Agree scale, not the IPIP accuracy anchors.
- The BIG5 codebook gives the presentation order as "E1, N2, A1, C1, O1, E2......", which is probably a typo.

Exclusions:
- The BIG5 codebook recommends no exclusions beyond "0=missed". It notes that ages under 13 were not recorded.
- I dropped rows with any 0 or missing item (1 row, which was all zeros). I then kept self-reported age 20-30 inclusive. Non-numeric or absurd ages, such as 999999999, fall out with this filter.
- US means `country == "US"` (the participant's technical location).
- 13 respondents aged 20-30 gave the same answer to all 50 items. They were kept, because the codebook does not recommend dropping them.
- For IPIP-FFM I followed the codebook's recommendation ("For max cleanliness, only use records where this value is 1", IPC == 1) and then dropped rows with any 0 or missing item.

IPIP-50 norms (1-5 item-mean metric, after keying; N = 6 - Emotional Stability, so the SDs are equal):

| Sample | n | O | C | E | A | N |
|---|---|---|---|---|---|---|
| **BIG5, age 20-30, all countries** | 7,900 | 3.91 (0.61) | 3.35 (0.70) | 3.02 (0.91) | 3.85 (0.68) | 3.11 (0.84) |
| **BIG5, age 20-30, US** | 2,913 | 3.99 (0.59) | 3.45 (0.71) | 3.06 (0.96) | 3.95 (0.69) | 3.03 (0.86) |
| BIG5, all ages, all countries (comparison) | 19,718 | 3.91 (0.63) | 3.35 (0.73) | 3.01 (0.92) | 3.84 (0.71) | 3.10 (0.86) |
| IPIP-FFM, all ages, all countries, IPC == 1 (comparison) | 603,322 | 3.94 (0.62) | 3.34 (0.74) | 2.91 (0.91) | 3.76 (0.74) | 3.08 (0.86) |
| IPIP-FFM, all ages, US, IPC == 1 (comparison) | 300,604 | 3.95 (0.62) | 3.41 (0.75) | 2.94 (0.93) | 3.83 (0.74) | 3.04 (0.87) |

Dataset licence: **none stated.** I found no licence on https://openpsychometrics.org/_rawdata/, in either codebook, or on the about page. The about page mentions a Creative Commons licence only for the site's own open-source measures. The raw-data page says only: "For general public edification the data collected through the personality tests on this website is dumped here. All data is anonymous." The current test page says responses "may be used for research or otherwise distributed."

---

## Could not verify / caveats

1. **The live Colby BFI-2 page could not be read.** It returns HTTP 403 from Cloudflare. Its text and licence were read from Internet Archive snapshots dated 2026-05-11 and 2026-08-22. The linked files themselves (form, item list, xlsx, paper PDFs) were downloaded live from colby.edu and personalitylab.org.
2. **BFI-2 item-text reproduction rights are unclear.** Permission covers "personal and research use" and "non-commercial research purposes". Neither page says whether the item text may be posted publicly.
3. **No BFI-2 norms exist for exactly ages 20-30.** The closest published norms are Soto (2019) young adults aged 18-25 (mean age about 22). The pooled 3,055 values are my sample-size-weighted combination of two published rows. The Soto & John (2017) internet sample is a looser match, with mean age 28.7.
4. **The IPIP site advises against using the BIG5 dataset.** BIG5 is the only Open-Source Psychometrics IPIP-50 dataset that has age. Its 20-30 values are close to the all-ages IPIP-FFM values: within 0.1 on O, C and N, and about 0.1 higher on E and A. The two datasets also used agreement anchors rather than the IPIP accuracy anchors. Ages are self-reported free text. The data are not representative samples, and duplicate submissions cannot be removed because BIG5 has no IP field.
5. The OCEAN letters for IPIP factors (I = E, II = A, III = C, IV = N reversed, V = O) are my mapping. IPIP calls factor V "Intellect or Imagination", not Openness.
