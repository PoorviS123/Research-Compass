"""
Research Compass - Step 3: content-based recommendations with TF-IDF.

How it works:
  1. Each paper (title + abstract) becomes a TF-IDF vector: one number per vocabulary
     word, high when the word is frequent in this paper but rare in the corpus.
  2. Your interest keywords are turned into a vector with the SAME fitted vectorizer,
     so both live in the same "word space".
  3. Papers are ranked by cosine similarity to your interest vector (the angle between
     vectors: 1 = same word mix, 0 = no words in common).

Run:
    python recommender.py "reinforcement learning for robot control"
"""

import re
import sys

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PAPERS_CSV = "data/papers.csv"

# Words that appear across every discipline and say nothing about topic
# (found by explore_corpus.py), plus LaTeX markup that leaks into abstracts.
RESEARCH_FILLER = {
    "study", "studies", "studied", "using", "used", "use", "based", "results", "result",
    "paper", "article", "research", "proposed", "present", "presented", "approach",
    "aim", "aims", "objective", "background", "conclusion", "conclusions", "findings",
    "ensuremath", "mathrm", "mathbf", "textit", "emph",
}
STOP_WORDS = ENGLISH_STOP_WORDS | RESEARCH_FILLER

_stemmer = SnowballStemmer("english")


def tokenize(text):
    """Lowercase, split into words, drop stop words, and stem.

    Stemming chops words to a common root ("sleeping" -> "sleep", "memories" ->
    "memori", "consolidation" -> "consolid"), so a paper about "the sleeping brain"
    matches a query about "sleep". Roots can look odd; that's fine for matching.
    """
    words = re.findall(r"\b[a-z][a-z0-9]+\b", text.lower())
    return [_stemmer.stem(w) for w in words if w not in STOP_WORDS]


class Recommender:
    def __init__(self, papers_csv=PAPERS_CSV, ngram_range=(1, 1)):
        self.papers = pd.read_csv(papers_csv, keep_default_na=False)
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,  # we tokenize ourselves
            lowercase=False,     # tokenize() already lowercases
            sublinear_tf=True,   # count = 1 + log(count): matching 3 query words beats
                                 # repeating 1 word 20 times
            min_df=5,      # ignore words in fewer than 5 papers (typos, names, one-offs)
            max_df=0.5,    # ignore words in more than half the papers (no signal)
            ngram_range=ngram_range,  # (1, 2) would add two-word phrases; try later
        )
        texts = self.papers["title"] + ". " + self.papers["abstract"]
        self.paper_vectors = self.vectorizer.fit_transform(texts)  # 5000 x vocab, sparse

    def vectorize_query(self, text):
        """Turn free-text interests into a vector in the same space as the papers."""
        vec = self.vectorizer.transform([text])
        if vec.nnz == 0:  # nnz = number of non-zero entries
            print(f"Warning: none of the words in {text!r} are in the vocabulary.")
        return vec

    def recommend(self, profile_vector, k=3, exclude_ids=()):
        """Return the k most similar papers, skipping any OpenAlex IDs in exclude_ids."""
        scores = cosine_similarity(profile_vector, self.paper_vectors).ravel()
        ranked = self.papers.assign(score=scores).sort_values("score", ascending=False)
        ranked = ranked[~ranked["openalex_id"].isin(set(exclude_ids))]
        return ranked.head(k)

    def matched_terms(self, profile_vector, paper_index, n=5):
        """Words that contributed most to a match - useful for explaining results."""
        contrib = profile_vector.multiply(self.paper_vectors[paper_index]).toarray().ravel()
        top = np.argsort(-contrib)[:n]
        vocab = self.vectorizer.get_feature_names_out()
        return [vocab[i] for i in top if contrib[i] > 0]


def show(rec, profile, results):
    for i, (idx, row) in enumerate(results.iterrows(), 1):
        print(f"\n{i}. [{row.score:.3f}] {row.title}")
        print(f"   {row.field} | {row.publication_year} | {row.venue or 'unknown venue'}")
        print(f"   matched on: {', '.join(rec.matched_terms(profile, idx))}")
        label = "Free PDF" if row.pdf_url else "Free full text"
        print(f"   {label}: {row.pdf_url or row.oa_url}")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or input("Describe your research interests: ")
    rec = Recommender()
    profile = rec.vectorize_query(query)
    show(rec, profile, rec.recommend(profile, k=3))
