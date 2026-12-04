# Research Compass

Personalized academic-paper recommender (prototype). **Current stage: Streamlit web app on top of
the recommendation backend; evaluation next.**

## Setup & run

```bash
# one-time: create a project-local Python environment and install packages
python3 -m venv .venv
source .venv/bin/activate        # do this in every new terminal; prompt shows (.venv)
pip install -r requirements.txt

streamlit run app.py                 # the app in your browser (http://localhost:8501)
python cli.py                        # same app in the terminal
python recommender.py "some query"   # one-off top-3 search, no profile
python explore_corpus.py             # vocabulary stats + top words per field
python clean_corpus.py               # extra cleaning of data/papers.csv (language, access)
python data_collection.py            # rebuild the corpus (re-uses data/raw/ cache if present)
python data_collection.py --refresh  # re-download from OpenAlex
```

## How the app works

Three ways in, from the dashboard:

- **Deep dive:** search for something. It becomes a *topic* with its own profile. Each round shows
  **2 core papers** (closest matches) and **1 branch paper**: still relevant, but from a different
  OpenAlex subfield than the core two. If a new search resembles an existing topic, you're asked
  whether to continue that one.
- **Continue:** the dashboard shows up to 3 of your topics, picked at random but favoring ones you
  haven't visited lately, each with its best unseen paper.
- **Explore:** 3 random papers from 3 different fields. Purely random, no learning. Papers you mark
  interested go to **Discoveries**, where any one can start a new deep dive.

Each round shows 3 papers side by side, each in its own scrollable box with the full abstract,
so you can judge a paper without leaving the page; the title opens the free full text.
Rate all three to get the next round. Ratings: interested, not interested, already know, skip. "Broken link? Hide it" hides a paper
whose link leads to a login page, blank page or dead page, and records the link.

| Rating | Effect on the topic's profile | Hidden from |
|---|---|---|
| Interested | pulls toward this paper | everywhere |
| Not interested (core paper) | pushes away from it | this topic only; may still suit another topic |
| Not interested (branch paper) | none (the branch is an experiment) | this topic only |
| Already know | mild pull | everywhere |
| Skipped | none | everywhere |
| Explore: interested | saved to Discoveries | everywhere |
| Explore: other | none | Explore only |
| Broken link reported | none | everywhere |

## How recommendations work

- **Text representation** (`recommender.py`): TF-IDF over title + abstract, with stemming
  (Snowball), sublinear term frequency, English + research-filler stop words, `min_df=5`,
  `max_df=0.5`. Stored as a sparse matrix (~24 MB).
- **Ranking:** cosine similarity between a topic's profile vector and every paper.
- **Feedback** (`engine.py`): Rocchio relevance feedback, per topic, recomputed from that topic's
  full history: `1.0·search + 1.0·mean(seed paper) + 0.75·mean(interested) + 0.4·mean(known)
  − 0.25·mean(not interested, core only)`. Negative weights are kept so dislikes can push similar
  papers down. These weights are starting points, to be tuned in evaluation.
- **Saved state** (`user_profile.py` → `user_profile.json`): topics with their ratings,
  Discoveries, and papers seen in Explore.

## Data

Optional: set `OPENALEX_API_KEY` (free at https://openalex.org/settings/api). Without a key,
OpenAlex allows a shared free budget of ~1,000 requests/day per IP; a full run uses ~160.
The script stops itself at 300 requests per run, or if fewer than 100 remain today.

### Collection procedure

- Source: OpenAlex `/works` endpoint.
- Filter: `is_oa:true, has_abstract:true, type:article, language:en, is_retracted:false, is_paratext:false, from_publication_date:2000-01-01`.
  Open access only, so every paper has a free full-text link (`oa_url`; `pdf_url` when a
  direct PDF is known, about 72%). The earlier all-access corpus is kept as `data/papers_v1_all.csv`.
- Stratified sampling: for each of the 26 OpenAlex *fields* (`primary_topic.field.id`), draw a
  random sample of 1,100 works with `seed=42` (reproducible). Only the needed fields are
  downloaded (`select=`).
- Cleaning: rebuild abstracts from `abstract_inverted_index`; strip LaTeX markup, leading
  "Abstract" labels and copyright notices; require a title and 50–1,000 words; drop non-English
  abstracts (common-English-word ratio < 0.10; OpenAlex's language label is title-based); drop
  front matter ("Foreword", "In This Issue", …) and scraped paywall text; require a free link;
  deduplicate by OpenAlex ID then DOI; keep up to 962 per field (24,953 papers).
- Extra cleaning (`clean_corpus.py`, applied 2026-12-04; also built into `data_collection.py`
  for future runs):
  - **Language** (`language_filter.py`): removed 884 papers whose title or abstract isn't
    English (mostly Indonesian, Portuguese and Spanish titles over English abstracts).
    Main signal: a title using more foreign function words (*dan, di, de, em, et*) than
    English ones (*of, in, the*). Backed up by the lingua language detector.
  - **Access**: removed 2,953 "bronze" papers (free only at the publisher's discretion,
    no license). Opening 152 sampled links in Chrome, bronze links hit a login page 16% of
    the time vs 0-5% for licensed open access (gold, diamond, green, hybrid).
  - Result: **21,116 papers**, 718-874 per field. Original kept as
    `data/papers_before_cleaning.csv`; every removal and its reason is in `data/cleaning_log.csv`.
- Exact parameters and counts for each run: `data/collection_log.json`.

### Data files

| File | Contents |
|---|---|
| `data/raw/field_<id>_oa2_n1100.json` | Unmodified API records, one file per field |
| `data/papers.csv` | Clean dataset, one row per paper |
| `data/collection_log.json` | Parameters + summary counts |
| `data/papers_before_cleaning.csv` | Corpus before language/access cleaning (local only, not in git) |
| `data/cleaning_log.csv`, `data/cleaning_summary.json` | Papers removed by cleaning, and why |
| `data/papers_v1_all.csv` | Earlier corpus including paywalled papers (local only, not in git) |

## Known limitations

- Free links are not guaranteed. In a check of 60 random links, ~57% opened for an automated
  checker, ~25% were refused (403) by hosts that block bots but work in a browser (PubMed Central,
  Wiley, ScienceDirect), and ~18% were dead or timed out. Bronze OA (12%) has no license and may
  disappear. Bronze papers are now removed; the DOI page is shown as a fallback link, and
  "Broken link? Hide it" handles the rest.
- Branch papers are only as good as the corpus: where few papers combine two themes, the branch
  can drift to a looser match (e.g. a general sleep-health paper for "memory consolidation during sleep").
- The "continue existing topic?" check misses synonyms ("AI" vs "artificial intelligence") and
  sometimes asks about unrelated searches that share a word.
- The language filter is heuristic: a few non-English papers (mostly Indonesian titles with
  no function words) remain, and a few English papers were removed.
- `data/raw/` (the API download cache) was deleted, so rebuilding the corpus re-downloads
  from OpenAlex (~160 requests).
- Each paper is labeled by its *primary* field only, so interdisciplinary work is counted under one field.
