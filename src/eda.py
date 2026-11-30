"""Exploratory data analysis of the reading log (figures + summary numbers).

Input : data/derived/books_enriched.csv
Output: figures/eda_*.png, data/derived/eda_summary.json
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
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # validated categorical slots 1-3
GRAY, TEXT, TEXT2, GRID = "#b8b8b8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
EN_SUB = {"Fantastik": "Fantasy", "Klasik": "Classics", "Modern/çağdaş edebiyat": "Modern literary"}


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")


def load():
    d = pd.read_csv(DERIVED / "books_enriched.csv")
    d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
    d["rated"] = d.rating10.notna()
    d["season"] = d.month.map(SEASON)
    d["first_published"] = pd.to_numeric(d.first_published, errors="coerce")
    d["book_age"] = d.year - d.first_published
    d["group"] = d.subgenre.map(EN_SUB).fillna("Other")
    return d


def fig_timeline(d, S):
    months = pd.period_range(d.date.min(), d.date.max(), freq="M")
    per = d.groupby(d.date.dt.to_period("M")).agg(n=("title", "size"), pages=("page_count", "sum")).reindex(months, fill_value=0)
    x = np.arange(len(months))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, gridspec_kw=dict(hspace=0.35))
    a1.bar(x, per.n, color=BLUE, width=0.75)
    a2.bar(x, per.pages, color=BLUE, width=0.75)
    for a, lab in [(a1, "books"), (a2, "pages (work length)")]:
        a.set_ylabel(lab); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    ticks = [i for i, m in enumerate(months) if m.month in (1, 7)]
    a2.set_xticks(ticks, [months[i].strftime("%b %Y") for i in ticks])
    for i, m in enumerate(months):
        if m.month == 1 and i:
            for a in (a1, a2):
                a.axvline(i - 0.5, color=GRID, linewidth=1)
    title(a1, "A steady habit: about two books a month for four years",
          f"{len(d)} books, Jan 2023 – Nov 2026. Only one month without a finished book.")
    fig.savefig(FIG / "eda_1_timeline.png"); plt.close(fig)
    S["books_per_month_mean"] = round(per.n.mean(), 2)
    S["months_without_book"] = int((per.n == 0).sum())


def fig_season(d, S):
    by = d.groupby("month").size().reindex(range(1, 13), fill_value=0)
    years = d.groupby("month").year.nunique().reindex(range(1, 13))
    rate = by / years
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = [ORANGE if 6 <= m <= 9 else BLUE for m in range(1, 13)]
    ax.bar(range(1, 13), rate, color=cols, width=0.7)
    for m, v in zip(range(1, 13), rate):
        ax.text(m, v + 0.05, f"{v:.1f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("books per month (average over years)")
    title(ax, "Summer is reading season", "Orange = June–September, the summer break. March is the quietest month.")
    fig.savefig(FIG / "eda_2_seasonality.png"); plt.close(fig)
    S["books_by_season"] = d.season.value_counts().to_dict()


def fig_ratings(d, S):
    r = d.rating10.dropna()
    bins = int(np.ceil(np.log2(len(r)))) + 1          # Sturges
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1, 1.2]))
    a1.hist(r, bins=bins, color=BLUE, edgecolor="white", linewidth=2)
    a1.axvline(r.median(), color=TEXT, linewidth=1.5, linestyle=(0, (3, 3)))
    a1.text(r.median() + 0.03, a1.get_ylim()[1] * 0.92, f"median {r.median():.1f}", fontsize=8.5)
    a1.set_xlabel("rating (out of 10)"); a1.set_ylabel("books")
    title(a1, "A generous rater", f"{len(r)} rated books · {bins} bins (Sturges) · lowest score {r.min():.1f}")
    g = d[d.rated & d.group.isin(["Fantasy", "Classics", "Modern literary"])]
    order = ["Classics", "Modern literary", "Fantasy"]
    colors = {"Classics": BLUE, "Modern literary": AQUA, "Fantasy": ORANGE}
    rng = np.random.default_rng(3)
    for i, k in enumerate(order):
        v = g.loc[g.group == k, "rating10"]
        a2.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=40, color=colors[k], edgecolor="white", linewidth=1.5, zorder=3)
        a2.vlines(v.median(), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
        a2.text(9.95, i, f"n={len(v)}, median {v.median():.1f}", va="center", fontsize=8.5, color=TEXT2)
    a2.set_yticks(range(3), order); a2.set_xlabel("rating (out of 10)"); a2.set_xlim(7.0, 10.9)
    a2.xaxis.grid(True, color=GRID); a2.set_axisbelow(True)
    title(a2, "Classics score higher than fantasy", "Each dot is a book (small jitter); black bar = median.")
    fig.tight_layout(); fig.savefig(FIG / "eda_3_ratings.png"); plt.close(fig)
    S["rating"] = dict(n=int(len(r)), mean=round(r.mean(), 2), median=round(r.median(), 2), sd=round(r.std(), 2),
                       q1=round(r.quantile(.25), 2), q3=round(r.quantile(.75), 2), min=r.min(), max=r.max(),
                       skew=round(float(stats.skew(r)), 2), sturges_bins=bins)
    S["rating_by_group"] = {k: dict(n=int((g.group == k).sum()), median=float(g.loc[g.group == k, "rating10"].median()))
                            for k in order}


def fig_wot(d, S):
    w = d[d.series == "Zaman Çarkı"].copy()
    w["n"] = w.title.str.extract(r"Zaman Çarkı (\d+)").astype(int)
    w = w.sort_values("n")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(6.5, 10.5, color="#f2f2f2", zorder=0)
    ax.text(8.5, 8.62, "books 7–10:\nthe fandom's \"slog\"", ha="center", fontsize=8.5, color=TEXT2)
    ax.plot(w.n, w.rating10, color=BLUE, linewidth=2, zorder=2)
    ax.scatter(w.n, w.rating10, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for r in w.itertuples():
        ax.text(r.n, r.rating10 + 0.06, f"{r.rating10:.1f}", ha="center", fontsize=8.5)
    ax.annotate("Sanderson\ntakes over", xy=(12, w.rating10.iloc[-1]), xytext=(11.2, 7.45), fontsize=8.5, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8))
    ax.set_xticks(w.n); ax.set_xlabel("Wheel of Time book number"); ax.set_ylabel("my rating")
    ax.set_ylim(7.2, 8.8); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    rho, p = stats.spearmanr(w.n, w.rating10)
    title(ax, "Twelve books of one series: a dip, then a recovery",
          f"Spearman ρ = {rho:.2f} (p = {p:.2f}). A U-shape is a real pattern that a correlation barely sees.")
    fig.savefig(FIG / "eda_4_wheel_of_time.png"); plt.close(fig)
    S["wot"] = dict(ratings=w.rating10.tolist(), spearman=round(rho, 2), p=round(p, 3))


def fig_missing(d, S):
    cat_en = {"Roman": "Novel", "Kurgu dışı": "Non-fiction", "Tiyatro": "Drama", "Öykü": "Stories", "Şiir": "Poetry"}
    by_cat = d.groupby("category").rated.agg(["mean", "size"]).rename(index=cat_en).sort_values("size", ascending=False)
    by_year = d.groupby("year").rated.agg(["mean", "size"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    y = np.arange(len(by_cat))
    a1.barh(y, by_cat["mean"], color=BLUE, height=0.6)
    for yi, (k, r) in zip(y, by_cat.iterrows()):
        a1.text(r["mean"] + 0.01, yi, f"{r['mean']:.0%} of {int(r['size'])}", va="center", fontsize=8.5)
    a1.set_yticks(y, by_cat.index); a1.invert_yaxis(); a1.set_xlim(0, 1.15)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); a1.set_xlabel("share of books with a rating")
    a2.bar(by_year.index.astype(str), by_year["mean"], color=BLUE, width=0.6)
    for x, (k, r) in enumerate(by_year.iterrows()):
        a2.text(x, r["mean"] + 0.02, f"{r['mean']:.0%}", ha="center", fontsize=8.5)
    a2.set_ylim(0, 1); a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ct = pd.crosstab(d.category == "Roman", d.rated)
    odds, p = stats.fisher_exact(ct)
    title(a1, "Unrated books are mostly non-fiction", f"Novel vs other: Fisher's exact test p = {p:.1e}. Not MCAR: missingness depends on a recorded column (category), consistent with MAR.")
    title(a2, "…and I rate a little less often each year")
    fig.tight_layout(); fig.savefig(FIG / "eda_5_missing_ratings.png"); plt.close(fig)
    S["missing"] = dict(n_missing=int((~d.rated).sum()),
                        share_rated_by_category={k: round(v, 2) for k, v in by_cat["mean"].items()},
                        share_rated_by_year={int(k): round(v, 2) for k, v in by_year["mean"].items()},
                        fisher_novel_vs_other_p=float(p))


def fig_pages_rating(d, S):
    x = d.dropna(subset=["rating10", "page_count"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = {"Classics": BLUE, "Fantasy": ORANGE, "Modern literary": AQUA, "Other": GRAY}
    for k, c in colors.items():
        v = x[x.group == k]
        ax.scatter(v.page_count, v.rating10, s=42, color=c, edgecolor="white", linewidth=1.5, label=k, zorder=3)
    rho, p = stats.spearmanr(x.page_count, x.rating10)
    ax.set_xlabel("length of the work (pages)"); ax.set_ylabel("rating (out of 10)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    title(ax, "Long books are not rated higher", f"Spearman ρ = {rho:.2f} (p = {p:.2f}), n = {len(x)}.")
    fig.savefig(FIG / "eda_6_pages_vs_rating.png"); plt.close(fig)
    S["pages"] = dict(n=int(d.page_count.notna().sum()), median=float(d.page_count.median()),
                      q1=float(d.page_count.quantile(.25)), q3=float(d.page_count.quantile(.75)),
                      spearman_with_rating=round(rho, 2), p=round(p, 2))


def fig_countries(d, S):
    c = d.author_country.str.rstrip("?").replace({"ABD": "USA", "Birleşik Krallık": "UK", "Türkiye": "Turkey",
        "Rusya": "Russia", "Fransa": "France", "Almanya": "Germany", "Japonya": "Japan", "Kanada": "Canada",
        "Arjantin": "Argentina", "Avusturya": "Austria"}).value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(c))
    ax.barh(y, c.values, color=BLUE, height=0.6)
    for yi, v in zip(y, c.values):
        ax.text(v + 0.4, yi, str(v), va="center", fontsize=8.5)
    ax.set_yticks(y, c.index); ax.invert_yaxis(); ax.set_xlabel("books")
    share = (c.get("USA", 0) + c.get("UK", 0)) / c.sum()
    title(ax, f"{share:.0%} of the authors write in English", "…even though I read almost all of them in Turkish.")
    fig.savefig(FIG / "eda_7_author_countries.png"); plt.close(fig)
    S["countries"] = c.to_dict()


def main():
    d = load()
    S = dict(n_books=len(d), n_rated=int(d.rated.sum()))
    fig_timeline(d, S); fig_season(d, S); fig_ratings(d, S); fig_wot(d, S)
    fig_missing(d, S); fig_pages_rating(d, S); fig_countries(d, S)
    (DERIVED / "eda_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
