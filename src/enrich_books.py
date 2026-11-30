"""Add a page count to every book in the reading list.

Main source: the Open Library search API (free, no key). It is searched with the
work's original title (data/manual/original_titles.csv) and the author's surname,
and the median page count over all editions of the work is taken. If nothing is
found, the Turkish title is tried. Turkish editions that split one book into two
volumes (e.g. "Parlayan Sözler 1. Cilt") get their share (volume_share = 0.5).

Optional second source: Google Books, only if you set an API key
(export GOOGLE_BOOKS_API_KEY=...). Without a key Google often answers
"429 Too Many Requests", so it is skipped by default.

Every API answer is cached in data/cache/, so a re-run is fast and repeatable.
If a source starts refusing (429), the script stops calling it for the rest of
the run instead of waiting.

Run:   python3 src/enrich_books.py
Out:   data/derived/books_enriched.csv
       data/derived/needs_review.csv   (rows to check by hand)
Hand-checked numbers go in data/manual/page_overrides.csv (title,page_count,note)
and win over the APIs.
"""
import csv
import hashlib
import json
import os
import re
import statistics
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, MANUAL = ROOT / "data" / "raw", ROOT / "data" / "manual"
CACHE, DERIVED = ROOT / "data" / "cache", ROOT / "data" / "derived"
MIN_SIMILARITY = 0.6
PAUSE_S = 1.0
GOOGLE_KEY = os.environ.get("GOOGLE_BOOKS_API_KEY", "")
DISABLED = set()          # sources that refused us during this run


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.replace("ı", "i").replace("İ", "I").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def clean_turkish_title(title: str) -> str:
    t = re.sub(r"\s*\(.*?\)\s*", " ", title).strip()
    t = re.sub(r"\s+\d+\.\s*Cilt$|\s+Cilt\s+\d+$|\s+I{1,3}$", "", t)
    return t.strip()


def author_key(author: str) -> str:
    first = author.split("&")[0].strip()
    return "" if first.startswith("(") else first.split()[-1]


def get_json(url: str, source: str):
    """Cached GET. Returns None if the source refuses or the network fails."""
    if source in DISABLED:
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "DSA210-reading-project/1.0 (student project)"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(PAUSE_S)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"   {source} says 429 Too Many Requests -> skipping {source} for this run")
                DISABLED.add(source)
                return None
            print(f"   {source} HTTP {e.code}, retrying")
        except Exception as e:
            print(f"   {source} network error ({e}), retrying")
        time.sleep(3)
    return None


def open_library(search_title: str, author: str):
    params = {"title": search_title, "limit": 10,
              "fields": "title,author_name,number_of_pages_median,edition_count"}
    if author:
        params["author"] = author
    data = get_json("https://openlibrary.org/search.json?" + urllib.parse.urlencode(params), "openlibrary")
    docs = [d for d in (data or {}).get("docs", []) if d.get("number_of_pages_median")]
    if not docs:
        return None
    # best title match; among equals, the work with most editions (the "main" work)
    d = max(docs, key=lambda d: (round(similarity(search_title, d.get("title", "")), 1), d.get("edition_count", 0)))
    return dict(pages=d["number_of_pages_median"], sim=similarity(search_title, d.get("title", "")),
                matched=d.get("title", ""), source="openlibrary")


def google_books(title: str, author: str, lang: str):
    if not GOOGLE_KEY:
        return None
    q = f'intitle:"{title}"' + (f" inauthor:{author}" if author else "")
    url = "https://www.googleapis.com/books/v1/volumes?" + urllib.parse.urlencode(
        {"q": q, "langRestrict": lang, "maxResults": 20, "printType": "books", "key": GOOGLE_KEY})
    data = get_json(url, "googlebooks")
    cands = []
    for it in (data or {}).get("items", []):
        v = it.get("volumeInfo", {})
        if (v.get("pageCount") or 0) >= 20:
            cands.append(dict(pages=v["pageCount"], sim=similarity(title, v.get("title", "")),
                              matched=v.get("title", ""), source=f"googlebooks_{lang}"))
    good = [c for c in cands if c["sim"] >= MIN_SIMILARITY]
    if not good:
        return max(cands, key=lambda c: c["sim"], default=None)
    best = max(good, key=lambda c: c["sim"])
    return dict(best, pages=int(statistics.median(c["pages"] for c in good)))


def main():
    books = list(csv.DictReader(open(RAW / "reading_list.csv", encoding="utf-8")))
    orig = {r["title"]: r for r in csv.DictReader(open(MANUAL / "original_titles.csv", encoding="utf-8"))}
    first_pub = {r["title"]: r for r in csv.DictReader(open(MANUAL / "first_published.csv", encoding="utf-8"))}
    overrides = {}
    if (MANUAL / "page_overrides.csv").exists():
        overrides = {r["title"]: r for r in csv.DictReader(open(MANUAL / "page_overrides.csv", encoding="utf-8"))}

    out, review = [], []
    for i, b in enumerate(books, 1):
        t = b["title"]
        print(f"[{i:3d}/{len(books)}] {t}")
        o = orig.get(t, {})
        share = float(o.get("volume_share") or 1)
        auth = author_key(b["author"])
        tr_title = clean_turkish_title(t)

        if t in overrides:
            hit = dict(pages=int(overrides[t]["page_count"]), sim=1.0, matched="(manual)", source="manual")
            share = 1.0                      # overrides are already per volume
        else:
            hit = None
            tries = []
            if o.get("search_title"):
                tries.append(lambda: open_library(o["search_title"], auth))
            tries.append(lambda: open_library(tr_title, auth))
            lang = "en" if b["read_language"].startswith("İngilizce") else "tr"
            tries.append(lambda: google_books(tr_title, auth, lang))
            for attempt in tries:
                h = attempt()
                if h and (hit is None or h["sim"] > hit["sim"]):
                    hit = h
                if hit and hit["sim"] >= MIN_SIMILARITY:
                    break

        ok = bool(hit) and hit["sim"] >= MIN_SIMILARITY
        fp = first_pub.get(t, {})
        row = dict(b,
                   page_count=round(hit["pages"] * share) if hit else "",
                   page_source=hit["source"] if hit else "",
                   matched_title=hit["matched"] if hit else "",
                   match_similarity=round(hit["sim"], 2) if hit else "",
                   volume_share=share,
                   first_published=fp.get("first_published", ""),
                   first_published_note=fp.get("note", ""))
        out.append(row)
        if not ok:
            review.append(dict(title=t, author=b["author"],
                               problem="no page count found" if not hit else "doubtful match",
                               matched_title=row["matched_title"], page_count=row["page_count"]))

    DERIVED.mkdir(parents=True, exist_ok=True)
    with open(DERIVED / "books_enriched.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    with open(DERIVED / "needs_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["title", "author", "problem", "matched_title", "page_count"])
        w.writeheader(); w.writerows(review)
    found = sum(1 for r in out if r["page_count"] != "")
    print(f"\nPage counts found for {found}/{len(out)} books; {len(review)} rows to check in data/derived/needs_review.csv")
    if DISABLED:
        print("Skipped after refusals:", ", ".join(sorted(DISABLED)), "- wait an hour and run again; cached answers are kept.")


if __name__ == "__main__":
    main()
