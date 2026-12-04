"""
Research Compass - Step 1: collect a multidisciplinary paper corpus from OpenAlex.

Strategy (stratified random sampling):
  OpenAlex classifies every work into one of 26 "fields" (e.g. Medicine, Physics,
  Arts and Humanities). For each field we draw a seeded random sample of English
  journal articles that have abstracts, then clean, deduplicate and keep an equal
  number per field. The fixed seed makes the sample reproducible.

Run:
    python data_collection.py            # uses cached raw data if present
    python data_collection.py --refresh  # re-download everything

Outputs:
    data/raw/field_<id>.json   raw API results (one file per field)
    data/papers.csv            clean dataset
    data/collection_log.json   parameters + summary of this run
"""

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from language_filter import LanguageFilter

# ----------------------------------------------------------------------------
# Parameters (all recorded in data/collection_log.json)
# ----------------------------------------------------------------------------
API_URL = "https://api.openalex.org/works"
TARGET_TOTAL = 25000
SAMPLE_PER_FIELD = 1100    # oversample: ~10% get dropped during cleaning
PER_PAGE = 200             # results per request (API max is 200)
MAX_REQUESTS = 300         # hard cap per run (expected ~160); free budget is ~1000/day
MIN_REMAINING = 100        # stop if the API says fewer requests than this remain today
# Only download the fields we use (keeps data/raw/ small; same cost per request)
SELECT = ("id,title,abstract_inverted_index,publication_year,doi,primary_location,"
          "open_access,best_oa_location,authorships,primary_topic,keywords,cited_by_count")
CACHE_TAG = "oa2"          # part of raw filenames; change when the filter changes
SEED = 42                  # same seed -> same sample
FROM_YEAR = 2000
MIN_ABSTRACT_WORDS = 50    # shorter "abstracts" are usually junk or stubs
MAX_ABSTRACT_WORDS = 1000  # longer ones are usually full text captured by mistake
MIN_ENGLISH_RATIO = 0.10   # share of common English words; real English abstracts are ~0.3
ENGLISH_STOPWORDS = {
    "the", "of", "and", "in", "to", "a", "is", "for", "with", "that", "on", "are", "by",
    "this", "as", "was", "were", "from", "be", "an", "at", "or", "which", "we", "these",
}
BASE_FILTER = (
    "is_oa:true,"  # open access only: every paper must be freely readable
    # licensed open access only; "bronze" (free at the publisher's discretion, no
    # license) often needs a login - see clean_corpus.py
    "oa_status:gold|diamond|green|hybrid,"
    "has_abstract:true,type:article,language:en,"
    "is_retracted:false,is_paratext:false,"
    f"from_publication_date:{FROM_YEAR}-01-01"
)
# Optional: free key from https://openalex.org/settings/api raises your daily budget.
API_KEY = os.environ.get("OPENALEX_API_KEY")

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"


# ----------------------------------------------------------------------------
# API helpers
# ----------------------------------------------------------------------------
request_count = 0


def get_json(url, params, max_retries=5):
    """GET with retries. Backs off on rate limits (429) and server errors (5xx).

    Budget guard: refuses to exceed MAX_REQUESTS per run, and stops if the API's
    X-RateLimit-Remaining header says the daily budget is nearly used up.
    """
    global request_count
    if API_KEY:
        params = {**params, "api_key": API_KEY}
    for attempt in range(1, max_retries + 1):
        if request_count >= MAX_REQUESTS:
            raise RuntimeError(f"Stopped: reached MAX_REQUESTS={MAX_REQUESTS} for this run.")
        try:
            request_count += 1
            resp = requests.get(url, params=params, timeout=30)
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None and int(remaining) < MIN_REMAINING:
                raise RuntimeError(f"Stopped: only {remaining} API requests left today.")
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = int(resp.headers.get("Retry-After", 2 ** attempt))
                print(f"    HTTP {resp.status_code}, retrying in {wait}s ({attempt}/{max_retries})")
                time.sleep(wait)
                continue
            resp.raise_for_status()  # other 4xx = our mistake, don't retry
        except (requests.ConnectionError, requests.Timeout) as err:
            wait = 2 ** attempt
            print(f"    Network error ({err.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url} after {max_retries} attempts")


def get_fields():
    """List the 26 OpenAlex fields, each with its parent domain."""
    data = get_json("https://api.openalex.org/fields", {"per-page": 50})
    return [
        {
            "field_id": f["id"].rsplit("/", 1)[-1],
            "field": f["display_name"],
            "domain": f["domain"]["display_name"],
        }
        for f in data["results"]
    ]


def fetch_field_sample(field_id):
    """Fetch a seeded random sample of works for one field, page by page.

    Note: OpenAlex's `sample` parameter works with page-based paging, not cursor
    paging. Cursor paging (cursor=*) is what you'd use to walk a full result set.
    """
    works, page = [], 1
    while len(works) < SAMPLE_PER_FIELD:
        params = {
            "filter": f"{BASE_FILTER},primary_topic.field.id:{field_id}",
            "sample": SAMPLE_PER_FIELD,
            "seed": SEED,
            "per-page": PER_PAGE,
            "page": page,
            "select": SELECT,
        }
        batch = get_json(API_URL, params)["results"]
        if not batch:
            break  # field has fewer matching works than we asked for
        works.extend(batch)
        page += 1
        time.sleep(0.2)  # be polite
    return works


# ----------------------------------------------------------------------------
# Cleaning helpers
# ----------------------------------------------------------------------------
def reconstruct_abstract(inverted_index):
    """OpenAlex stores abstracts as {word: [positions]}. Rebuild the text.

    Example: {"Deep": [0], "learning": [1, 3], "is": [2]} -> "Deep learning is learning"
    """
    if not inverted_index:
        return ""
    positions = [(pos, word) for word, poses in inverted_index.items() for pos in poses]
    return " ".join(word for _, word in sorted(positions))


def clean_abstract(text):
    """Remove non-content noise found by auditing the data."""
    text = re.sub(r"\\[a-zA-Z]+|\\\S|[${}]", " ", text)           # LaTeX: \ensuremath, \!, $, {}
    text = re.sub(r"^\s*(abstract|summary)\b[\s:.-]*", "", text, flags=re.I)  # leading label
    # Copyright notices: "(© 2009 Wiley ...)" near the end -> cut to the end;
    # "© 2025 Society of X." elsewhere -> remove just that sentence.
    notice = r"\(?\s*(copyright\s*)?Â?©\s*\d{4}"
    m = re.search(notice, text, flags=re.I)
    if m and len(text) - m.start() < 150:
        text = text[: m.start()]
    else:
        text = re.sub(notice + r"[^.]*\.", " ", text, flags=re.I)
    return " ".join(text.split())


# Front matter that OpenAlex's is_paratext filter misses (e.g. "Foreword", "In This Issue")
FRONT_MATTER_TITLE = re.compile(
    r"^(foreword|preface|editorial|editor'?s? note|in this issue|letters?( to the editor)?|"
    r"erratum|errata|corrigendum|correction|book reviews?|contents|index|introduction)$",
    re.I,
)
PAYWALL_TEXT = re.compile(r"log in or register|subscribe to journal", re.I)


def english_ratio(text):
    """Fraction of words that are very common English words.

    OpenAlex's `language` label is guessed mostly from the title, so some papers have
    an English title but a Korean/Russian/Indonesian abstract. This catches them.
    """
    words = text.lower().split()
    if not words:
        return 0.0
    return sum(w.strip(".,;:()") in ENGLISH_STOPWORDS for w in words) / len(words)


def short_id(url):
    """'https://openalex.org/W123' -> 'W123'."""
    return url.rsplit("/", 1)[-1] if url else ""


def flatten_work(w, field_info):
    """Turn one nested API record into a flat row for the CSV."""
    loc = w.get("primary_location") or {}
    source = loc.get("source") or {}
    oa = w.get("open_access") or {}
    best_oa = w.get("best_oa_location") or {}
    topic = w.get("primary_topic") or {}
    authors = [a["author"] for a in w.get("authorships", []) if a.get("author")]
    doi = (w.get("doi") or "").lower().replace("https://doi.org/", "")
    return {
        "openalex_id": short_id(w["id"]),
        "title": " ".join((w.get("title") or "").split()),
        "abstract": clean_abstract(reconstruct_abstract(w.get("abstract_inverted_index"))),
        "publication_year": w.get("publication_year"),
        "doi": doi,
        "landing_page_url": loc.get("landing_page_url") or "",
        "is_oa": oa.get("is_oa", False),
        "oa_status": oa.get("oa_status") or "",
        "oa_url": oa.get("oa_url") or "",                    # best free link (PDF or page)
        "pdf_url": best_oa.get("pdf_url") or "",             # direct PDF, when known
        "license": best_oa.get("license") or "",             # e.g. cc-by; empty for bronze
        "authors": "; ".join(a.get("display_name") or "" for a in authors),
        "author_ids": "; ".join(short_id(a.get("id")) for a in authors),
        "venue": source.get("display_name") or "",
        "primary_topic": topic.get("display_name") or "",
        "subfield": (topic.get("subfield") or {}).get("display_name") or "",
        "field": field_info["field"],
        "domain": field_info["domain"],
        "keywords": "; ".join(k["display_name"] for k in w.get("keywords", [])),
        "cited_by_count": w.get("cited_by_count", 0),
    }


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main(refresh=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect raw data (cached per field so re-runs don't spend API budget)
    fields = get_fields()
    print(f"Found {len(fields)} OpenAlex fields. Sampling {SAMPLE_PER_FIELD} works from each.\n")
    rows, n_retrieved = [], 0
    for f in fields:
        # sample size is in the filename, so changing it never reuses a stale cache
        raw_path = RAW_DIR / f"field_{f['field_id']}_{CACHE_TAG}_n{SAMPLE_PER_FIELD}.json"
        if raw_path.exists() and not refresh:
            works = json.loads(raw_path.read_text())
            note = "cached"
        else:
            works = fetch_field_sample(f["field_id"])
            raw_path.write_text(json.dumps(works))
            note = "downloaded"
        n_retrieved += len(works)
        print(f"  {f['field']:<45} {len(works):>4} works ({note})")
        rows.extend(flatten_work(w, f) for w in works)

    df = pd.DataFrame(rows)

    # 2. Validate: keep only records with a real title and a usable English abstract
    df["abstract_words"] = df["abstract"].str.split().str.len()
    has_abstract = (df["abstract_words"] >= MIN_ABSTRACT_WORDS) & (df["title"].str.len() > 0)
    n_with_abstract = int(has_abstract.sum())
    not_too_long = df["abstract_words"] <= MAX_ABSTRACT_WORDS
    is_english = df["abstract"].map(english_ratio) >= MIN_ENGLISH_RATIO
    n_too_long = int((has_abstract & ~not_too_long).sum())
    n_not_english = int((has_abstract & not_too_long & ~is_english).sum())
    is_junk = df["title"].str.strip().str.match(FRONT_MATTER_TITLE) | df["abstract"].str.contains(PAYWALL_TEXT)
    keep = has_abstract & not_too_long & is_english
    n_junk = int((keep & is_junk).sum())
    has_link = df["oa_url"] != ""  # must have a free full-text link
    n_no_link = int((keep & ~is_junk & ~has_link).sum())
    df = df[keep & ~is_junk & has_link]
    # stricter language check on titles + abstracts (see language_filter.py)
    print("Checking languages...")
    lang_ok = LanguageFilter().reasons(df) == ""
    n_not_english += int((~lang_ok).sum())
    df = df[lang_ok]

    # 3. Deduplicate: first by OpenAlex ID, then by DOI (ignoring empty DOIs)
    df = df.drop_duplicates(subset="openalex_id")
    n_after_id = len(df)
    df = df[(df["doi"] == "") | ~df.duplicated(subset="doi")]
    n_after_dedup = len(df)

    # 4. Balance: same number of papers per field (keeps sampled order -> reproducible)
    per_field = TARGET_TOTAL // len(fields) + 1
    df = df.groupby("field", sort=False).head(per_field)
    df = df.head(TARGET_TOTAL).drop(columns="abstract_words").reset_index(drop=True)

    out_path = DATA_DIR / "papers.csv"
    df.to_csv(out_path, index=False)

    # 5. Summary
    print(f"\nAPI requests this run: {request_count}")
    print("\n=== Summary ===")
    print(f"Retrieved from API:        {n_retrieved}")
    print(f"With usable abstract:      {n_with_abstract}  (>= {MIN_ABSTRACT_WORDS} words)")
    print(f"  dropped, too long:       {n_too_long}  (> {MAX_ABSTRACT_WORDS} words)")
    print(f"  dropped, not English:    {n_not_english}")
    print(f"  dropped, front matter / paywall text: {n_junk}")
    print(f"  dropped, no free full-text link: {n_no_link}")
    print(f"After dedup (ID):          {n_after_id}")
    print(f"After dedup (ID + DOI):    {n_after_dedup}")
    print(f"Final (balanced, capped):  {len(df)}")
    print("\nPapers per domain:")
    print(df["domain"].value_counts().to_string())
    print("\nPapers per field:")
    print(df["field"].value_counts().to_string())
    print(f"\nYears: {df['publication_year'].min()}-{df['publication_year'].max()} "
          f"(median {int(df['publication_year'].median())})")
    print(f"Open access: {df['is_oa'].mean():.0%}   With DOI: {(df['doi'] != '').mean():.0%}")
    print(f"\nSaved clean dataset to {out_path.resolve()}")

    log = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "api_url": API_URL,
        "filter": BASE_FILTER,
        "stratified_by": "primary_topic.field.id",
        "sample_per_field": SAMPLE_PER_FIELD,
        "seed": SEED,
        "min_abstract_words": MIN_ABSTRACT_WORDS,
        "max_abstract_words": MAX_ABSTRACT_WORDS,
        "min_english_ratio": MIN_ENGLISH_RATIO,
        "target_total": TARGET_TOTAL,
        "counts": {
            "retrieved": n_retrieved,
            "with_abstract": n_with_abstract,
            "dropped_too_long": n_too_long,
            "dropped_not_english": n_not_english,
            "dropped_front_matter_or_paywall": n_junk,
            "dropped_no_oa_link": n_no_link,
            "after_dedup_id": n_after_id,
            "after_dedup_id_doi": n_after_dedup,
            "final": len(df),
        },
        "per_field": df["field"].value_counts().to_dict(),
    }
    (DATA_DIR / "collection_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect a multidisciplinary OpenAlex corpus.")
    parser.add_argument("--refresh", action="store_true", help="ignore cached raw data and re-download")
    main(refresh=parser.parse_args().refresh)
