"""Build index.html (GitHub Pages) from the derived data."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"


def kind(r):
    if r.category == "Kurgu dışı":
        return "Non-fiction"
    return {"Fantastik": "Fantasy", "Bilimkurgu": "Sci-fi", "Klasik": "Classics",
            "Modern/çağdaş edebiyat": "Modern literary"}.get(r.subgenre, "Other fiction")


def main():
    d = pd.read_csv(DERIVED / "books_enriched.csv")
    tests = pd.read_csv(DERIVED / "hypothesis_tests.csv")
    books = []
    for i, r in enumerate(d.itertuples()):
        fp = pd.to_numeric(r.first_published, errors="coerce")
        books.append(dict(i=i, year=int(r.year), month=int(r.month), title=r.title, author=r.author,
                          kind=kind(r), pages=None if pd.isna(r.page_count) else int(r.page_count),
                          rating=None if pd.isna(r.rating10) else float(r.rating10),
                          first=None if pd.isna(fp) else int(fp)))
    months = (d.year.max() - d.year.min()) * 12 + d[d.year == d.year.max()].month.max() - d[d.year == d.year.min()].month.min() + 1
    facts = dict(books=len(d), months=int(months), per_month=len(d) / months,
                 pages=int(d.page_count.sum()), rated=int(d.rating10.notna().sum()),
                 median_rating=float(d.rating10.median()))
    data = dict(books=books, tests=tests.to_dict("records"), facts=facts)
    payload = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/")
    html = (ROOT / "src" / "site_template.html").read_text(encoding="utf-8").replace("__DATA__", payload)
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print("wrote index.html", facts)


if __name__ == "__main__":
    main()
