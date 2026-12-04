"""
Research Compass - recommendation logic for the three ways of using the app.

  Deep dive  : a topic's round = 2 core papers + 1 branch paper (relevant, but from a
               different subtopic). Ratings update only that topic's profile.
  Explore    : 3 random papers from 3 different fields. Purely random, no learning.
               Papers you like go to Discoveries.
  Dashboard  : up to 3 topics (picked at random, favoring ones not visited lately),
               each with its best unseen paper, plus your Discoveries.

Each topic's profile vector is recomputed from its history (Rocchio feedback):

    vector = ALPHA * search text  + SEED * mean(seed papers)
           + BETA * mean(interested) + BETA_KNOWN * mean(known)
           - GAMMA * mean(not interested, core papers only)

Branch papers you dislike are NOT subtracted: the branch is our experiment, not
something you asked for, so rejecting it shouldn't count against that subtopic.
"""

import random
from datetime import datetime, timezone

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# Rocchio weights (textbook: 1 / 0.75 / 0.15). Starting points; evaluation will tune.
ALPHA = 1.0
SEED = 1.0          # a topic started from a Discovery is anchored on that paper
BETA = 0.75
BETA_KNOWN = 0.4
GAMMA = 0.25

CANDIDATE_POOL = 50        # branch paper is chosen from the top-N relevant papers
BRANCH_MIN_RELEVANCE = 0.6  # branch must score >= 60% of the 2nd core paper's score
# "Continue your existing topic?" is asked if EITHER the search words overlap
# (>= 0.5) OR the two searches find similar papers (>= 0.85). Tested on example pairs:
# catches most related searches; occasionally asks about unrelated ones (one click);
# misses synonyms ("AI" vs "artificial intelligence").
SIMILAR_WORDS_THRESHOLD = 0.5
SIMILAR_RESULTS_THRESHOLD = 0.85
SIMILAR_RESULTS_K = 20
DASHBOARD_TOPICS = 3
EXPLORE_PAPERS = 3


class Engine:
    def __init__(self, recommender, profile):
        self.rec = recommender
        self.profile = profile
        self.papers = recommender.papers
        self.row_of = {pid: i for i, pid in enumerate(self.papers["openalex_id"])}

    # --- vectors -------------------------------------------------------------------
    def _mean_vector(self, ids):
        rows = [self.row_of[i] for i in ids if i in self.row_of]
        if not rows:
            return 0
        return np.asarray(self.rec.paper_vectors[rows].mean(axis=0)).ravel()

    def topic_vector(self, topic_id, use_feedback=True):
        """Rocchio profile for one topic. use_feedback=False gives the search-only baseline."""
        topic = self.profile.topics[topic_id]
        vec = ALPHA * self.rec.vectorize_query(topic["query"]).toarray().ravel()
        vec = vec + SEED * self._mean_vector(topic["seed_ids"])
        if use_feedback:
            fb = topic["feedback"]
            liked = [f["openalex_id"] for f in fb if f["label"] == "interested"]
            known = [f["openalex_id"] for f in fb if f["label"] == "known"]
            disliked = [f["openalex_id"] for f in fb
                        if f["label"] == "not_interested" and f["kind"] == "core"]
            vec = vec + BETA * self._mean_vector(liked) + BETA_KNOWN * self._mean_vector(known)
            vec = vec - GAMMA * self._mean_vector(disliked)
        norm = np.linalg.norm(vec)
        return csr_matrix(vec / norm if norm else vec)

    def top_terms(self, topic_id, n=8):
        dense = self.topic_vector(topic_id).toarray().ravel()
        vocab = self.rec.vectorizer.get_feature_names_out()
        return [vocab[i] for i in np.argsort(-dense)[:n] if dense[i] > 0]

    # --- topics ----------------------------------------------------------------------
    def _results_centroid(self, query_vector):
        top = self.rec.recommend(query_vector, k=SIMILAR_RESULTS_K)
        return np.asarray(self.rec.paper_vectors[top.index].mean(axis=0))

    def find_similar_topic(self, query):
        """Return the topic_id of the most similar existing topic, or None."""
        q = self.rec.vectorize_query(query)
        q_results = self._results_centroid(q)
        best, best_score = None, 0.0
        for tid, topic in self.profile.topics.items():
            t = self.rec.vectorize_query(topic["query"])
            words = cosine_similarity(q, t)[0, 0]
            results = cosine_similarity(q_results, self._results_centroid(t))[0, 0]
            similar = words >= SIMILAR_WORDS_THRESHOLD or results >= SIMILAR_RESULTS_THRESHOLD
            if similar and max(words, results) > best_score:
                best, best_score = tid, max(words, results)
        return best

    def start_topic_from_discovery(self, openalex_id):
        # Named after the paper's specific OpenAlex topic (e.g. "Flood Risk Assessment and
        # Management"), searched with its title, and anchored on the paper itself.
        # (A subfield name like "Global and Planetary Change" was too vague: it pulled
        # in astronomy papers via the word "planetary".)
        paper = self.papers.iloc[self.row_of[openalex_id]]
        name = paper["primary_topic"] or paper["subfield"] or paper["field"]
        tid = self.profile.add_topic(name=name, query=paper["title"], seed_ids=[openalex_id])
        self.profile.remove_discovery(openalex_id)
        return tid

    # --- the three modes ---------------------------------------------------------------
    def deep_dive_round(self, topic_id):
        """2 core papers + 1 branch paper. Returns a list of paper dicts with 'kind'."""
        self.profile.touch(topic_id)
        vector = self.topic_vector(topic_id)
        pool = self.rec.recommend(vector, k=CANDIDATE_POOL,
                                  exclude_ids=self.profile.hidden_in_topic(topic_id))
        core = pool.head(2)
        rest = pool.iloc[2:]
        floor = BRANCH_MIN_RELEVANCE * core["score"].iloc[-1] if len(core) else 0
        branch = rest[(~rest["subfield"].isin(core["subfield"])) & (rest["score"] >= floor)].head(1)
        kind = "branch"
        if branch.empty:  # no different subtopic is relevant enough: use the next best
            branch, kind = rest.head(1), "core"
        out = [dict(row, kind="core") for _, row in core.iterrows()]
        out += [dict(row, kind=kind) for _, row in branch.iterrows()]
        return out

    def explore_round(self, rng=random):
        """3 random papers from 3 different random fields."""
        hidden = self.profile.hidden_in_explore()
        available = self.papers[~self.papers["openalex_id"].isin(hidden)]
        fields = rng.sample(sorted(available["field"].unique()), EXPLORE_PAPERS)
        out = []
        for field in fields:
            options = available[available["field"] == field]
            row = options.iloc[rng.randrange(len(options))]
            out.append(dict(row, kind="explore"))
        return out

    def dashboard(self, rng=random):
        """Up to 3 topics (favoring least recently visited) with their best unseen paper."""
        topic_ids = list(self.profile.topics)
        picked = []
        if topic_ids:
            # weight = days since last visit + 1, so neglected topics come up more often
            now = datetime.now(timezone.utc)
            weights = [1 + (now - datetime.fromisoformat(self.profile.topics[t]["last_visited"]))
                       .total_seconds() / 86400 for t in topic_ids]
            while topic_ids and len(picked) < DASHBOARD_TOPICS:
                t = rng.choices(topic_ids, weights=weights)[0]
                i = topic_ids.index(t)
                picked.append(t)
                topic_ids.pop(i)
                weights.pop(i)
        cards = []
        for tid in picked:
            best = self.rec.recommend(self.topic_vector(tid), k=1,
                                      exclude_ids=self.profile.hidden_in_topic(tid))
            topic = self.profile.topics[tid]
            cards.append({
                "topic_id": tid,
                "name": topic["name"],
                "n_rated": len(topic["feedback"]),
                "paper": dict(best.iloc[0]) if len(best) else None,
            })
        # skip saved papers that a later data cleaning removed from the corpus
        discoveries = [d for d in self.profile.discoveries if d["openalex_id"] in self.row_of]
        return {"topics": cards, "discoveries": discoveries}
