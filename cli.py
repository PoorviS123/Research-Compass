"""
Research Compass - terminal interface (for testing until the Flask app exists).

Run:  python cli.py

From the dashboard you can start a new deep dive, continue a topic, explore at
random, or turn a Discovery into a topic. Everything is saved to user_profile.json
after each round.
"""

from engine import Engine
from recommender import Recommender
from user_profile import UserProfile

RATINGS = {"i": "interested", "n": "not_interested", "k": "known", "s": "skipped"}
KIND_LABEL = {"core": "", "branch": "  ↳ branch: a related angle", "explore": ""}


def link(url, text):
    """Clickable text in terminals that support it (VS Code, iTerm2); plain text elsewhere."""
    return f"\033]8;;{url}\033\\{text}\033]8;;\033\\" if url else text


def show_paper(n, p):
    url = p["pdf_url"] or p["oa_url"]
    kind = KIND_LABEL.get(p.get("kind"), "")
    print(f"\n{n}. {link(url, p['title'])}{kind}")
    print(f"   {p['field']} › {p['subfield']} | {p['publication_year']} | {p['venue'] or 'unknown venue'}")
    print(f"   {'Free PDF' if p['pdf_url'] else 'Free full text'}: {url}")
    if p["doi"]:
        print(f"   Backup (DOI page): https://doi.org/{p['doi']}")


def ask(prompt, allowed):
    while True:
        ans = input(prompt).strip().lower()
        if ans in allowed:
            return ans
        print(f"  Please type one of: {', '.join(sorted(allowed))}")


def deep_dive(engine, profile, topic_id):
    topic = profile.topics[topic_id]
    while True:
        papers = engine.deep_dive_round(topic_id)
        if not papers:
            print("No more papers for this topic.")
            return
        print(f"\n===== Deep dive: {topic['name']} =====")
        print("Profile's top words:", ", ".join(engine.top_terms(topic_id)))
        for n, p in enumerate(papers, 1):
            show_paper(n, p)
        print()
        back = False
        for n, p in enumerate(papers, 1):
            ans = "s" if back else ask(
                f"Paper {n}: [i]nterested [n]ot interested already [k]now [s]kip [b]ack: ",
                set(RATINGS) | {"b"})
            if ans == "b":
                back, ans = True, "s"  # still counts as shown
            profile.rate_in_topic(topic_id, p, RATINGS[ans], p["kind"])
        profile.save()
        if back:
            return


def explore(engine, profile):
    while True:
        papers = engine.explore_round()
        print("\n===== Explore: 3 random papers =====")
        for n, p in enumerate(papers, 1):
            show_paper(n, p)
        print()
        back = False
        for n, p in enumerate(papers, 1):
            ans = "s" if back else ask(
                f"Paper {n}: [i]nterested (save to Discoveries) [n]ot interested [s]kip [b]ack: ",
                {"i", "n", "s", "b"})
            if ans == "b":
                back, ans = True, "s"
            profile.rate_in_explore(p, RATINGS[ans])
        profile.save()
        if back:
            return


def new_search(engine, profile):
    query = input("What do you want to dive into? ").strip()
    if not query:
        return
    similar = engine.find_similar_topic(query)
    if similar:
        name = profile.topics[similar]["name"]
        if ask(f"This looks related to your topic '{name}'. Continue it? [y/n]: ", {"y", "n"}) == "y":
            return deep_dive(engine, profile, similar)
    topic_id = profile.add_topic(name=query, query=query)
    deep_dive(engine, profile, topic_id)


def main():
    print("Loading corpus...")
    engine = Engine(Recommender(), UserProfile.load())
    profile = engine.profile

    while True:
        board = engine.dashboard()
        print("\n================ Research Compass ================")
        if not board["topics"]:
            print("No topics yet. Start with a deep dive, or explore at random.")
        for n, card in enumerate(board["topics"], 1):
            print(f"\n[{n}] {card['name']}  ({card['n_rated']} rated)")
            if card["paper"]:
                p = card["paper"]
                print(f"     next up: {link(p['pdf_url'] or p['oa_url'], p['title'][:90])}")
        if board["discoveries"]:
            print("\n★ Discoveries:")
            for n, d in enumerate(board["discoveries"], 1):
                print(f"   [d{n}] {d['title'][:80]}  ({d['subfield']})")
        n_more = len(profile.topics) - len(board["topics"])
        if n_more > 0:
            print(f"\n(+{n_more} more topics; they rotate onto the dashboard)")

        choices = {"s", "e", "q"} | {str(n) for n in range(1, len(board["topics"]) + 1)}
        choices |= {f"d{n}" for n in range(1, len(board["discoveries"]) + 1)}
        ans = ask("\n[s]earch (new deep dive)  [1-3] continue topic  [e]xplore  "
                  "[d#] dive into a discovery  [q]uit: ", choices)
        if ans == "q":
            break
        if ans == "s":
            new_search(engine, profile)
        elif ans == "e":
            explore(engine, profile)
        elif ans.startswith("d"):
            discovery = board["discoveries"][int(ans[1:]) - 1]
            topic_id = engine.start_topic_from_discovery(discovery["openalex_id"])
            profile.save()
            deep_dive(engine, profile, topic_id)
        else:
            deep_dive(engine, profile, board["topics"][int(ans) - 1]["topic_id"])


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nBye! Progress up to the last finished round is saved.")
