"""
Research Compass - extra quality cleaning of data/papers.csv (no re-download needed).

  1. Language: drop papers whose title or abstract isn't English (language_filter.py).
  2. Access: drop "bronze" open-access papers. Bronze = free to read only at the
     publisher's discretion, with no open license. In a check of 152 links opened in
     Chrome, bronze links hit a login page 16% of the time vs 0-5% for the licensed
     kinds (gold, diamond, green, hybrid), and bronze access can disappear any time.

The original is kept as data/papers_before_cleaning.csv and every removal is listed
(with its reason) in data/cleaning_log.csv, so nothing is lost.

Run:  python clean_corpus.py
"""

import json
from pathlib import Path

import pandas as pd

from language_filter import LanguageFilter

PAPERS = Path("data/papers.csv")
BACKUP = Path("data/papers_before_cleaning.csv")
REMOVED_LOG = Path("data/cleaning_log.csv")
SUMMARY = Path("data/cleaning_summary.json")

DROP_OA_STATUS = {"bronze"}


def main():
    df = pd.read_csv(PAPERS, keep_default_na=False)
    if not BACKUP.exists():
        df.to_csv(BACKUP, index=False)
    print(f"{len(df):,} papers")

    print("Checking languages (about a minute)...")
    reasons = LanguageFilter().reasons(df)
    bronze = df["oa_status"].isin(DROP_OA_STATUS)
    reasons = reasons.where(reasons != "", bronze.map(
        {True: "access: bronze (no license, often needs login)", False: ""}))

    removed = df[reasons != ""].assign(reason=reasons[reasons != ""])
    kept = df[reasons == ""]
    removed[["openalex_id", "title", "field", "oa_status", "reason"]].to_csv(REMOVED_LOG, index=False)
    kept.to_csv(PAPERS, index=False)

    summary = {
        "before": len(df), "after": len(kept), "removed": len(removed),
        "removed_by_reason": removed["reason"].value_counts().to_dict(),
        "papers_per_field_after": kept["field"].value_counts().to_dict(),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"Kept {len(kept):,}, removed {len(removed):,}:")
    for reason, n in summary["removed_by_reason"].items():
        print(f"  {n:5,}  {reason}")


if __name__ == "__main__":
    main()
