# Four years of reading (2023–2026) — DSA 210 project

**Presentation:** [`index.html`](index.html), a one-page site with an interactive bookshelf of all 96 books and the findings. On GitHub: *Settings → Pages → Deploy from a branch → main / (root)*.

Rebuild everything: `python src/eda.py && python src/hypothesis_tests.py && python src/build_site.py`

## Data
- `data/raw/reading_list.csv` — my own reading log, kept month by month in a paper notebook since January 2023 (96 books). Ratings are out of 10 (written as out of 100 in the notebook); books I never rated are left blank on purpose, nothing is imputed.
- `data/manual/first_published.csv` — year each work was first published. Filled by hand; rows with a note are uncertain.
- `data/manual/original_titles.csv` — the original title of each work (used to search Open Library) and `volume_share` (0.5 for a book that the Turkish edition splits into two volumes).
- `data/manual/page_overrides.csv` *(optional)* — hand-checked page counts that override the APIs.

## Enrichment
```bash
python src/enrich_books.py
```
Looks up each work's length on Open Library (median page count over all its editions, searched by original title; split Turkish volumes get their share). Google Books is used only if `GOOGLE_BOOKS_API_KEY` is set. Every API answer is cached in `data/cache/`, and writes `data/derived/books_enriched.csv` plus `data/derived/needs_review.csv` for matches to check by hand.

## Exploratory analysis (EDA)
```bash
python src/eda.py        # figures/eda_*.png and data/derived/eda_summary.json
```
First observations (to be tested properly in the next step):
- **A steady habit.** 96 books in 47 months, about two a month; only one month (Dec 2024) without a finished book.
- **Summer is reading season.** June–September average 2.5–2.8 books a month; March averages 1.2.
- **A generous rater.** Ratings out of 10: median 8.7, IQR 8.3–9.2, lowest 7.2, slightly left-skewed.
- **Classics score higher than fantasy** (medians 9.1 vs 8.5) — a candidate hypothesis.
- **Wheel of Time:** ratings dip through books 6–10 and recover at book 12, a U-shape that a correlation barely detects (Spearman ρ = −0.39).
- **Length does not predict rating** (Spearman ρ = −0.06, p = 0.65).
- **Missing ratings are not random:** 88 % of novels are rated, 19 % of non-fiction (Fisher's exact p ≈ 9e-9). The missingness depends on a recorded variable, so it is not MCAR; it is consistent with MAR. Rating-based analyses use rated books only and say so.
- **71 % of the authors write in English**, but almost all were read in Turkish translation.

## Hypothesis tests
```bash
python src/hypothesis_tests.py   # data/derived/hypothesis_tests.csv, figures/test_randomisation.png
```
Five primary hypotheses, directions fixed in the script's header before running it. Bonferroni over 5 tests (each needs p < 0.01).

| | Hypothesis | Test | Result | p (Bonferroni) | Verdict |
|---|---|---|---|---|---|
| H1 | Classics rated higher than fantasy | Mann-Whitney U, one-sided | medians 9.1 vs 8.5 | 0.008 | ✅ reject H₀ |
| H2 | More books per month in summer (Jun–Aug) | randomisation test on 47 months | +0.73 books/month | 0.074 | ❌ not after correction |
| H3 | Same kind of book read back-to-back | randomisation test on reading order | 20 same-kind pairs vs 22.4 expected | 1.000 | ❌ no streaks |
| H4 | Turkish originals vs translations | Mann-Whitney U, two-sided | medians 8.95 vs 8.7 (n = 4 vs 58) | 1.000 | ❌ too few originals |
| H5 | Older works rated differently | Spearman, two-sided | ρ = 0.20 | 0.53 | ❌ |

What the robustness checks change:
- **H1 is a Wheel of Time effect.** Without its 11 books, fantasy's median rises to 9.1 — the same as the classics — and p = 0.10. I do not rate fantasy lower; I rate the middle of one long series lower.
- **H2 and the garden of forking paths.** With June–September (the window the EDA chart suggested) p = 0.001, but that window was chosen after looking, so it is reported as exploratory only. The pre-registered June–August window does not survive the correction.
- **H3:** I actually alternate kinds slightly *more* than chance (20 vs 22.4), though not significantly either way.
- **H5:** age is tangled with "classic": overall ρ = +0.20, but without classics ρ = −0.24. A confounder can flip the sign of a correlation.
