"""
Research Compass - Step 2: look at the text before modeling it.

Questions this answers:
  1. How big is the vocabulary, and how many words are rare?
  2. What words characterize each field? (a sanity check that the text carries
     enough signal to tell disciplines apart - the premise of a TF-IDF recommender)

Run:  python explore_corpus.py
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

df = pd.read_csv("data/papers.csv", keep_default_na=False)
texts = df["title"] + ". " + df["abstract"]
print(f"{len(df)} papers, avg {texts.str.split().str.len().mean():.0f} words each\n")

# --- 1. Vocabulary size -------------------------------------------------------
# CountVectorizer splits text into tokens and counts them per document.
# stop_words="english" drops filler words like "the", "of", "and".
counts = CountVectorizer(stop_words="english")
X = counts.fit_transform(texts)              # sparse matrix: papers x words
doc_freq = (X > 0).sum(axis=0).A1            # how many papers each word appears in
print(f"Distinct words:                  {len(doc_freq):>6}")
print(f"  appear in only 1 paper:        {(doc_freq == 1).sum():>6}  ({(doc_freq == 1).mean():.0%})")
print(f"  appear in >= 5 papers:         {(doc_freq >= 5).sum():>6}")
print(f"  appear in > 20% of papers:     {(doc_freq > 0.2 * len(df)).sum():>6}")

vocab = counts.get_feature_names_out()
top = np.argsort(-doc_freq)[:15]
print("Most widespread words:", ", ".join(vocab[top]))

# --- 2. Distinctive words per field -------------------------------------------
# TF-IDF = term frequency x inverse document frequency. A word scores high in a
# paper when it is frequent there but rare across the corpus. Averaging TF-IDF
# over a field's papers surfaces the words that set that field apart.
tfidf = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.5)
T = tfidf.fit_transform(texts)
terms = tfidf.get_feature_names_out()
print(f"\nTF-IDF vocabulary (min_df=5, max_df=0.5): {len(terms)} words")

# Sparse storage: a paper uses only ~100 of the ~20k vocabulary words, so storing
# every zero would be wasteful. scipy's CSR format stores only non-zero entries.
n_cells = T.shape[0] * T.shape[1]
sparse_mb = (T.data.nbytes + T.indices.nbytes + T.indptr.nbytes) / 1e6
print(f"Matrix: {T.shape[0]} papers x {T.shape[1]} words, type {type(T).__name__}")
print(f"  non-zero: {T.nnz} of {n_cells:,} cells ({T.nnz / n_cells:.2%}), "
      f"avg {T.nnz / T.shape[0]:.0f} words per paper")
print(f"  memory: {sparse_mb:.0f} MB sparse vs {n_cells * 8 / 1e9:.1f} GB if stored dense\n")
print("Top words per field:")
for field, idx in df.groupby("field").indices.items():
    mean_scores = T[idx].mean(axis=0).A1
    best = terms[np.argsort(-mean_scores)[:8]]
    print(f"  {field[:38]:<38} {', '.join(best)}")
