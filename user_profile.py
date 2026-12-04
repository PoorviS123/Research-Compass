"""
Research Compass - the saved user profile (user_profile.json).

What's stored:
  topics       one entry per deep dive: its search text, optional seed papers,
               and every rating made inside it
  discoveries  papers marked "interested" in Explore mode
  explore_seen papers already shown in Explore (so Explore doesn't repeat itself)
  broken_links papers whose link you reported as broken (login page, blank, dead)

Hiding rules (which papers can appear where):
  interested / known / skipped / opened  -> hidden everywhere (you've seen it)
  not interested in a topic              -> hidden in THAT topic only; it may suit another
  shown in Explore, not liked            -> hidden from Explore only
  liked in Explore                       -> hidden everywhere (it's in Discoveries)
  link reported broken                   -> hidden everywhere
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROFILE_PATH = Path("user_profile.json")
SEEN_EVERYWHERE = {"interested", "known", "skipped", "opened"}
LABELS = {"interested", "not_interested", "known", "skipped", "opened"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class UserProfile:
    def __init__(self, data=None):
        data = data or {}
        self.topics = data.get("topics", {})            # topic_id -> topic dict
        self.discoveries = data.get("discoveries", [])  # list of paper dicts
        self.explore_seen = data.get("explore_seen", [])
        self.seen_in_deleted_topics = data.get("seen_in_deleted_topics", [])
        self.broken_links = data.get("broken_links", [])  # list of {openalex_id, url, at}

    # --- persistence ----------------------------------------------------------
    @classmethod
    def load(cls, path=PROFILE_PATH):
        return cls(json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path=PROFILE_PATH):
        data = {
            "version": 2,
            "topics": self.topics,
            "discoveries": self.discoveries,
            "explore_seen": self.explore_seen,
            "seen_in_deleted_topics": self.seen_in_deleted_topics,
            "broken_links": self.broken_links,
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    # --- topics -----------------------------------------------------------------
    def add_topic(self, name, query, seed_ids=()):
        topic_id = "t_" + uuid.uuid4().hex[:8]
        self.topics[topic_id] = {
            "name": name,
            "query": query,
            "seed_ids": list(seed_ids),  # papers a topic was started from (Discoveries)
            "created_at": now(),
            "last_visited": now(),
            "feedback": [],
        }
        return topic_id

    def rename_topic(self, topic_id, name):
        self.topics[topic_id]["name"] = name

    def delete_topic(self, topic_id):
        # Its ratings go, but papers already seen in it stay hidden everywhere.
        seen = [f["openalex_id"] for f in self.topics[topic_id]["feedback"]
                if f["label"] in SEEN_EVERYWHERE]
        self.seen_in_deleted_topics.extend(seen)
        del self.topics[topic_id]

    def touch(self, topic_id):
        self.topics[topic_id]["last_visited"] = now()

    # --- ratings ----------------------------------------------------------------
    def rate_in_topic(self, topic_id, paper, label, kind="core"):
        """kind is 'core' or 'branch' (the relative wildcard in a deep-dive round)."""
        assert label in LABELS, label
        self.topics[topic_id]["feedback"].append({
            "openalex_id": paper["openalex_id"],
            "title": paper["title"],
            "label": label,
            "kind": kind,
            "at": now(),
        })

    def rate_in_explore(self, paper, label):
        self.explore_seen.append(paper["openalex_id"])
        if label == "interested":
            self.discoveries.append({
                "openalex_id": paper["openalex_id"],
                "title": paper["title"],
                "field": paper["field"],
                "subfield": paper["subfield"],
                "at": now(),
            })

    def report_broken_link(self, paper, url):
        self.broken_links.append({"openalex_id": paper["openalex_id"], "url": url, "at": now()})

    def remove_discovery(self, openalex_id):
        self.discoveries = [d for d in self.discoveries if d["openalex_id"] != openalex_id]

    # --- what's hidden where ------------------------------------------------------
    def hidden_everywhere(self):
        ids = {f["openalex_id"] for t in self.topics.values() for f in t["feedback"]
               if f["label"] in SEEN_EVERYWHERE}
        ids |= {d["openalex_id"] for d in self.discoveries}
        ids |= set(self.seen_in_deleted_topics)
        ids |= {b["openalex_id"] for b in self.broken_links}
        for t in self.topics.values():
            ids |= set(t["seed_ids"])
        return ids

    def hidden_in_topic(self, topic_id):
        disliked_here = {f["openalex_id"] for f in self.topics[topic_id]["feedback"]
                         if f["label"] == "not_interested"}
        return self.hidden_everywhere() | disliked_here

    def hidden_in_explore(self):
        return self.hidden_everywhere() | set(self.explore_seen)
