"""Hypothesis tests on the reading log.

The five primary hypotheses and their directions were written down before
running this file (after the EDA, which is why H2 uses the calendar summer
June-August that was fixed in advance, not the June-September window that the
EDA chart made look best; that one is reported as exploratory only).

  H1  Classics are rated higher than fantasy            one-sided Mann-Whitney U
  H2  I finish more books per month in summer (Jun-Aug)  one-sided randomisation test on months
  H3  I read the same kind of book back-to-back          one-sided randomisation test on reading order
  H4  Turkish originals vs translations differ in rating two-sided Mann-Whitney U
  H5  Older works get different ratings                  two-sided Spearman correlation

Bonferroni over the 5 primary tests: alpha = 0.05 / 5 = 0.01.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DERIVED, FIG = ROOT / "data" / "derived", ROOT / "figures"
N_PERM, SEED, M_TESTS = 10_000, 210, 5
BLUE, ORANGE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "figure.dpi": 150,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
rng = np.random.default_rng(SEED)


def kind(row):
    """Coarse kind of book used for the streak test."""
    if row.category == "Kurgu dışı":
        return "Non-fiction"
    return {"Fantastik": "Fantasy", "Bilimkurgu": "Sci-fi", "Klasik": "Classics",
            "Modern/çağdaş edebiyat": "Modern literary"}.get(row.subgenre, "Other fiction")


def load():
    d = pd.read_csv(DERIVED / "books_enriched.csv")
    d["order"] = np.arange(len(d))                 # notebook order = reading order
    d["kind"] = d.apply(kind, axis=1)
    d["first_published"] = pd.to_numeric(d.first_published, errors="coerce")
    d["book_age"] = d.year - d.first_published
    d["series"] = d.series.fillna("")
    return d


def perm_p(observed, sims, alternative):
    if alternative == "greater":
        k = (sims >= observed).sum()
    elif alternative == "less":
        k = (sims <= observed).sum()
    else:
        k = (np.abs(sims - sims.mean()) >= abs(observed - sims.mean())).sum()
    return (k + 1) / (len(sims) + 1)


# H1 -------------------------------------------------------------------------
def h1(d):
    r = d.dropna(subset=["rating10"])
    cl, fa = r.loc[r.subgenre == "Klasik", "rating10"], r.loc[r.subgenre == "Fantastik", "rating10"]
    u, p = stats.mannwhitneyu(cl, fa, alternative="greater")
    # robustness: 11 Wheel of Time books are not independent of each other -> drop that series
    fa2 = r.loc[(r.subgenre == "Fantastik") & (r.series != "Zaman Çarkı"), "rating10"]
    u2, p2 = stats.mannwhitneyu(cl, fa2, alternative="greater")
    return dict(hypothesis="H1", claim="Classics are rated higher than fantasy", test="Mann-Whitney U, one-sided",
                n=f"{len(cl)} vs {len(fa)}", estimate=f"medians {cl.median():.1f} vs {fa.median():.1f}",
                effect=round(u / (len(cl) * len(fa)), 2), p=p,
                robustness=f"without Wheel of Time: n = {len(cl)} vs {len(fa2)}, medians {cl.median():.1f} vs {fa2.median():.1f}, p = {p2:.4f}")


# H2 -------------------------------------------------------------------------
def monthly(d):
    months = pd.period_range("2023-01", "2026-11", freq="M")
    per = d.groupby(pd.PeriodIndex(pd.to_datetime(dict(year=d.year, month=d.month, day=1)), freq="M")).size()
    return pd.DataFrame({"n": per.reindex(months, fill_value=0).values, "month": [m.month for m in months]})


def season_test(m, summer_months, alternative="greater"):
    is_s = m.month.isin(summer_months).to_numpy()
    n = m.n.to_numpy()
    obs = n[is_s].mean() - n[~is_s].mean()
    sims = np.array([(lambda s: n[s].mean() - n[~s].mean())(rng.permutation(is_s)) for _ in range(N_PERM)])
    return obs, sims, perm_p(obs, sims, alternative), int(is_s.sum())


def h2(d):
    m = monthly(d)
    obs, sims, p, ns = season_test(m, [6, 7, 8])
    obs2, _, p2, ns2 = season_test(m, [6, 7, 8, 9])
    np.save(DERIVED / "_h2_sims.npy", sims)
    return dict(hypothesis="H2", claim="More books per month in summer (Jun-Aug)", test="randomisation test on 47 months, one-sided",
                n=f"{ns} summer vs {len(m) - ns} other months", estimate=f"+{obs:.2f} books/month",
                effect=round(obs, 2), p=p,
                robustness=f"exploratory Jun-Sep window (chosen after seeing the EDA): +{obs2:.2f} books/month, p = {p2:.4f}"), (obs, sims)


# H3 -------------------------------------------------------------------------
def same_kind_pairs(kinds, series, skip_same_series=False):
    a, b = kinds[:-1], kinds[1:]
    same = a == b
    if skip_same_series:
        s1, s2 = series[:-1], series[1:]
        same = same & ~((s1 == s2) & (s1 != ""))
    return int(same.sum())


def h3(d):
    k, s = d.kind.to_numpy(), d.series.to_numpy()
    obs = same_kind_pairs(k, s)
    idx = np.arange(len(d))
    sims = np.array([same_kind_pairs(k[p], s[p]) for p in (rng.permutation(idx) for _ in range(N_PERM))])
    p = perm_p(obs, sims, "greater")
    # robustness: a series read volume after volume makes streaks by itself -> ignore same-series pairs
    obs2 = same_kind_pairs(k, s, True)
    sims2 = np.array([same_kind_pairs(k[p], s[p], True) for p in (rng.permutation(idx) for _ in range(N_PERM))])
    p2 = perm_p(obs2, sims2, "greater")
    np.save(DERIVED / "_h3_sims.npy", sims)
    return dict(hypothesis="H3", claim="Same kind of book read back-to-back more than chance", test="randomisation test on reading order (10,000 shuffles), one-sided",
                n=f"{len(d)} books, {len(d) - 1} consecutive pairs", estimate=f"{obs} same-kind pairs vs {sims.mean():.1f} expected",
                effect=round(obs / sims.mean(), 2), p=p,
                robustness=f"ignoring pairs from the same series: {obs2} vs {sims2.mean():.1f} expected, p = {p2:.4f}"), (obs, sims)


# H4 -------------------------------------------------------------------------
def h4(d):
    r = d.dropna(subset=["rating10"])
    tr, tl = r.loc[r.read_language == "Türkçe (orijinal)", "rating10"], r.loc[r.read_language == "Türkçe (çeviri)", "rating10"]
    u, p = stats.mannwhitneyu(tr, tl, alternative="two-sided")
    return dict(hypothesis="H4", claim="Turkish originals vs translations differ in rating", test="Mann-Whitney U, two-sided",
                n=f"{len(tr)} vs {len(tl)}", estimate=f"medians {tr.median():.2f} vs {tl.median():.1f}",
                effect=round(u / (len(tr) * len(tl)), 2), p=p,
                robustness="only 4 rated Turkish originals: very low power, a null result says little")


# H5 -------------------------------------------------------------------------
def h5(d):
    r = d.dropna(subset=["rating10", "book_age"])
    rho, p = stats.spearmanr(r.book_age, r.rating10)
    fic = r[(r.subgenre != "Klasik")]
    rho2, p2 = stats.spearmanr(fic.book_age, fic.rating10)
    return dict(hypothesis="H5", claim="Older works get different ratings", test="Spearman correlation, two-sided",
                n=f"{len(r)} books", estimate=f"rho = {rho:.2f}", effect=round(rho, 2), p=p,
                robustness=f"age is tangled with 'classic': without classics rho = {rho2:.2f}, p = {p2:.2f}")


def figures(h2s, h3s):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (obs, sims), lab, t in [
        (a1, h2s, "summer minus other months (books/month)", "H2 · Summer effect vs. shuffled seasons"),
        (a2, h3s, "same-kind consecutive pairs", "H3 · Genre streaks vs. shuffled reading order")]:
        bins = np.arange(sims.min() - 0.5, sims.max() + 1.5, 1) if sims.dtype.kind == "i" else 40
        ax.hist(sims, bins=bins, color=GRAY, edgecolor="white")
        ax.axvline(obs, color=ORANGE, linewidth=2.5)
        ax.text(obs, ax.get_ylim()[1] * 0.95, "  observed", color=TEXT, fontsize=9, va="top")
        ax.set_xlabel(lab); ax.set_ylabel("shuffles (of 10,000)")
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "test_randomisation.png"); plt.close(fig)


def main():
    d = load()
    r1 = h1(d)
    r2, h2s = h2(d)
    r3, h3s = h3(d)
    r4, r5 = h4(d), h5(d)
    res = pd.DataFrame([r1, r2, r3, r4, r5])
    res["p_bonferroni"] = (res.p * M_TESTS).clip(upper=1)
    res["significant_at_0.05_after_bonferroni"] = res.p_bonferroni < 0.05
    res["p"] = res.p.round(5); res["p_bonferroni"] = res.p_bonferroni.round(4)
    res.to_csv(DERIVED / "hypothesis_tests.csv", index=False)
    figures(h2s, h3s)
    for f in ["_h2_sims.npy", "_h3_sims.npy"]:
        (DERIVED / f).unlink(missing_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(res[["hypothesis", "n", "estimate", "effect", "p", "p_bonferroni", "significant_at_0.05_after_bonferroni"]].to_string(index=False))
    for r in res.itertuples():
        print(r.hypothesis, "robustness:", r.robustness)


if __name__ == "__main__":
    main()
