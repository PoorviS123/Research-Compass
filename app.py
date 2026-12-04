"""
Research Compass - web interface (Streamlit).

Run:   .venv/bin/streamlit run app.py        (opens http://localhost:8501)

How Streamlit works, briefly: the whole script re-runs from top to bottom every
time you click something. Anything that must survive a click lives in
st.session_state (a dict kept for your browser tab). Slow work that never changes,
like loading and vectorizing 25,000 papers, is cached with st.cache_resource so
it happens only once.

Pages (st.session_state.view):
  home     dashboard: search box (deep dive), 3 topic cards, Explore, Discoveries
  topic    a deep dive: 2 core papers + 1 branch paper per round
  explore  3 random papers from 3 different fields
"""

import html
import urllib.parse

import streamlit as st

from engine import Engine
from recommender import Recommender
from user_profile import UserProfile

st.set_page_config(page_title="Research Compass", page_icon="🧭", layout="wide")

BOX_HEIGHT = 540        # px: each paper box scrolls inside this height
CARD_HEIGHT = 300       # px: preview box on the dashboard's topic cards

TOPIC_RATINGS = [("interested", "Interested"), ("not_interested", "Not for this topic"),
                 ("known", "Already know it"), ("skipped", "Skip")]
EXPLORE_RATINGS = [("interested", "Save to Discoveries"), ("not_interested", "Not interested"),
                   ("skipped", "Skip")]
SAVED_TEXT = {"interested": "Marked interested", "not_interested": "Marked not interested",
              "known": "Marked as already known", "skipped": "Skipped",
              "broken": "Link reported as broken; this paper is now hidden"}

# Background: two tiles of small black speckles and 4-point stars, layered at
# different sizes (260px and 370px) so the repeats rarely line up and the pattern
# doesn't look like a grid. Only the first tile has a gold star.
STAR = "M0-7L1.6-1.6 7 0 1.6 1.6 0 7-1.6 1.6-7 0-1.6-1.6z"
SPECKLE_TILE = f"""<svg xmlns='http://www.w3.org/2000/svg' width='370' height='370'><g fill='#111'>
<circle cx='40' cy='80' r='.9' opacity='.3'/><circle cx='170' cy='40' r='1.2' opacity='.22'/>
<circle cx='300' cy='95' r='.8' opacity='.3'/><circle cx='85' cy='215' r='1' opacity='.26'/>
<circle cx='250' cy='250' r='.7' opacity='.3'/><circle cx='345' cy='330' r='1.1' opacity='.22'/>
<circle cx='140' cy='330' r='.8' opacity='.28'/>
<path transform='translate(320 190) scale(.7)' opacity='.22' d='{STAR}'/></g></svg>"""
SPECKLES_URL = "data:image/svg+xml," + urllib.parse.quote(" ".join(SPECKLE_TILE.split()))
STAR_TILE = f"""<svg xmlns='http://www.w3.org/2000/svg' width='260' height='260'><g fill='#111'>
<circle cx='18' cy='32' r='1.1' opacity='.32'/><circle cx='96' cy='14' r='.8' opacity='.28'/>
<circle cx='150' cy='70' r='1.3' opacity='.22'/><circle cx='210' cy='28' r='.9' opacity='.32'/>
<circle cx='240' cy='120' r='1' opacity='.28'/><circle cx='60' cy='110' r='.7' opacity='.3'/>
<circle cx='120' cy='160' r='1.2' opacity='.2'/><circle cx='30' cy='200' r='.9' opacity='.28'/>
<circle cx='190' cy='200' r='.8' opacity='.32'/><circle cx='90' cy='240' r='1.1' opacity='.22'/>
<circle cx='232' cy='236' r='.7' opacity='.28'/>
<path transform='translate(180 130)' opacity='.25' d='{STAR}'/>
<path transform='translate(44 150) scale(.6)' opacity='.3' d='{STAR}'/></g>
<path transform='translate(110 60) scale(.8)' fill='#c8902e' opacity='.6' d='{STAR}'/></svg>"""
STARS_URL = "data:image/svg+xml," + urllib.parse.quote(" ".join(STAR_TILE.split()))

NAVY, TEAL, GOLD = "#1f3a5f", "#2a7f7a", "#c8902e"
CARD_COLORS = [NAVY, TEAL, GOLD]   # top stripe of the 3 topic cards

CSS = """
<style>
.stApp {background-color: #ffffff;
        background-image: url("__STARS__"), url("__SPECKLES__");
        background-size: 260px 260px, 370px 370px;
        background-position: 0 0, 95px 140px;
        background-attachment: fixed;}
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1, h2, h3 {font-weight: 600; letter-spacing: -0.01em;}

/* boxes stay plain white so the speckles never sit behind text you're reading */
[class*="st-key-rcbox"], [data-testid="stExpander"] details, .stTextInput input
    {background: #ffffff;}
[class*="st-key-rcbox"] {border-radius: 0.6rem;}

.rc-hero {text-align: center; margin: 0.6rem 0 1.4rem;}
.rc-hero-mark {color: __GOLD__; font-size: 1.4rem; letter-spacing: 0.6rem;}
.rc-hero-title {font-size: 2.9rem; font-weight: 600; color: __NAVY__;
                letter-spacing: -0.01em; line-height: 1.15;}
.rc-hero-sub {color: #5b6270; font-size: 1.05rem; margin-top: 0.35rem;}

.rc-section {font-size: 0.8rem; letter-spacing: 0.09em; text-transform: uppercase;
             color: __NAVY__; font-weight: 600; border-bottom: 1px solid #e5e7eb;
             padding-bottom: 0.35rem; margin: 2rem 0 0.9rem;}
.rc-star {color: __GOLD__; margin-right: 0.35rem;}

.rc-card-head {height: 4.9rem; border-top: 4px solid; padding-top: 0.6rem; overflow: hidden;}
.rc-card-name {font-size: 1.15rem; font-weight: 600; line-height: 1.3; color: #1a1a1a;
               display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
               overflow: hidden;}
.rc-card-count {font-size: 0.82rem; color: #6b7280; margin-top: 0.15rem;}

.st-key-explore-btn button {background: __GOLD__; border-color: __GOLD__; color: #fff;}
.st-key-explore-btn button:hover {background: #b07a20; border-color: #b07a20; color: #fff;}

.rc-kind {font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
          color: __NAVY__; margin-bottom: 0.45rem;}
.rc-kind.branch {color: __GOLD__;}
.rc-kind.explore {color: __TEAL__;}
.rc-title {font-size: 1.12rem; font-weight: 600; line-height: 1.35; margin-bottom: 0.5rem;}
.rc-title a {color: __NAVY__; text-decoration: none;}
.rc-title a:hover {text-decoration: underline;}
.rc-meta {font-size: 0.85rem; color: #555; margin-bottom: 0.2rem;}
.rc-authors {font-size: 0.85rem; color: #555; font-style: italic; margin-bottom: 0.2rem;}
.rc-links {font-size: 0.85rem; margin: 0.6rem 0 0.9rem;}
.rc-links a {color: __TEAL__;}
.rc-label {font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
           color: #6b7280; margin-bottom: 0.3rem;}
.rc-abstract {font-size: 0.95rem; line-height: 1.62; color: #222;
              text-align: justify; hyphens: auto;}
.rc-muted {color: #6b7280; font-size: 0.9rem;}
.rc-disc a {color: __NAVY__; font-weight: 600; text-decoration: none;}
.rc-disc a:hover {text-decoration: underline;}
</style>
"""
for name, value in {"__STARS__": STARS_URL, "__SPECKLES__": SPECKLES_URL, "__NAVY__": NAVY, "__TEAL__": TEAL,
                    "__GOLD__": GOLD}.items():
    CSS = CSS.replace(name, value)


# --- setup -------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading and indexing 25,000 papers (first launch only)…")
def load_recommender():
    return Recommender()


def init_state():
    s = st.session_state
    if "engine" not in s:
        s.engine = Engine(load_recommender(), UserProfile.load())
        s.view, s.topic_id = "home", None
        s.round, s.rated, s.board, s.pending = None, {}, None, None


def go(view, topic_id=None):
    """Switch page and forget the previous page's round."""
    s = st.session_state
    s.view, s.topic_id = view, topic_id
    s.round, s.rated, s.board, s.pending = None, {}, None, None
    st.rerun()


# --- paper display -----------------------------------------------------------------
def esc(text):
    """Make text safe to put inside HTML ($ would otherwise start a math formula)."""
    return html.escape(str(text)).replace("$", "&#36;")


def paper_url(p):
    return p["pdf_url"] or p["oa_url"]


def paper_html(p, abstract=True):
    kind = p.get("kind")
    badge = {"core": '<div class="rc-kind">Core match</div>',
             "branch": '<div class="rc-kind branch">Branch · related, from another subfield</div>',
             "explore": f'<div class="rc-kind explore">{esc(p["field"])}</div>'}.get(kind, "")
    authors = [a for a in p["authors"].split("; ") if a]
    author_line = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    meta = f'{esc(p["field"])} › {esc(p["subfield"])} · {p["publication_year"]}'
    venue = f'<div class="rc-meta">{esc(p["venue"])}</div>' if p["venue"] else ""
    links = f'<a href="{esc(paper_url(p))}" target="_blank">' \
            f'{"Free PDF" if p["pdf_url"] else "Free full text"} ↗</a>'
    if p["doi"]:
        links += f' &nbsp;·&nbsp; <a href="https://doi.org/{esc(p["doi"])}" target="_blank">DOI page ↗</a>'
    out = (f'{badge}<div class="rc-title"><a href="{esc(paper_url(p))}" target="_blank">'
           f'{esc(p["title"])}</a></div><div class="rc-meta">{meta}</div>{venue}'
           f'<div class="rc-authors">{esc(author_line)}</div><div class="rc-links">{links}</div>')
    if abstract:
        out += f'<div class="rc-label">Abstract</div><div class="rc-abstract">{esc(p["abstract"])}</div>'
    return out


def rating_buttons(p, options, on_rate):
    pid = p["openalex_id"]
    done = st.session_state.rated.get(pid)
    if done:
        st.success(SAVED_TEXT[done])
        return
    cols = st.columns(2)
    for i, (label, text) in enumerate(options):
        primary = label == "interested"
        if cols[i % 2].button(text, key=f"{label}-{pid}", width="stretch",
                              type="primary" if primary else "secondary"):
            on_rate(p, label)
            st.session_state.rated[pid] = label
            st.rerun()
    # login page, blank page, dead link: hide the paper and remember the link
    if st.button("Broken link? Hide it", key=f"broken-{pid}", type="tertiary"):
        profile = st.session_state.engine.profile
        profile.report_broken_link(p, paper_url(p))
        profile.save()
        st.session_state.rated[pid] = "broken"
        st.rerun()


def paper_row(papers, options, on_rate):
    """The 3 papers side by side, each in its own scrollable box, ratings underneath."""
    for col, p in zip(st.columns(3, gap="medium"), papers):
        with col:
            with st.container(height=BOX_HEIGHT, border=True, key=f"rcbox-{p['openalex_id']}"):
                st.markdown(paper_html(p), unsafe_allow_html=True)
            rating_buttons(p, options, on_rate)


def next_round_button(papers, label):
    s = st.session_state
    all_rated = all(p["openalex_id"] in s.rated for p in papers)
    st.write("")
    _, mid, _ = st.columns([2, 1, 2])
    if mid.button(label, type="primary", width="stretch", disabled=not all_rated):
        s.round, s.rated = None, {}
        st.rerun()
    if not all_rated:
        mid.caption("Rate all three to continue.")


def section(title):
    st.markdown(f'<div class="rc-section"><span class="rc-star">✦</span>{esc(title)}</div>',
                unsafe_allow_html=True)


# --- pages -------------------------------------------------------------------------
def home_page():
    s = st.session_state
    eng, prof = s.engine, s.engine.profile

    st.markdown('<div class="rc-hero"><div class="rc-hero-mark">✦ ✦ ✦</div>'
                '<div class="rc-hero-title">Research Compass</div>'
                '<div class="rc-hero-sub">Open-access papers, recommended from what you '
                'tell it you like.</div></div>', unsafe_allow_html=True)

    # 1. Deep dive search + Explore, in one row ---------------------------------------------
    section("Start a deep dive, or explore")
    with st.form("search", border=False):
        c1, c2, c3 = st.columns([5, 1, 1.5], vertical_alignment="bottom")
        query = c1.text_input("Search", placeholder="e.g. memory consolidation during sleep",
                              label_visibility="collapsed")
        submitted = c2.form_submit_button("Dive in", type="primary", width="stretch")
        explore_clicked = c3.form_submit_button("✦ Explore something new", width="stretch",
                                                key="explore-btn")
    st.markdown('<p class="rc-muted">Explore shows 3 random papers from 3 different fields. '
                'Nothing is learned from it; papers you save go to Discoveries.</p>',
                unsafe_allow_html=True)
    if explore_clicked:
        go("explore")
    if submitted and query.strip():
        query = query.strip()
        if eng.rec.vectorizer.transform([query]).nnz == 0:
            st.warning("None of those words appear in the corpus. Try different wording.")
        else:
            similar = eng.find_similar_topic(query)
            if similar:
                s.pending = {"query": query, "similar": similar}
            else:
                start_search_topic(query)
    if s.pending:
        name = prof.topics[s.pending["similar"]]["name"]
        st.info(f'"{s.pending["query"]}" looks related to your topic **{name}**. '
                f'Continue that topic?')
        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("Continue existing topic", type="primary", width="stretch"):
            go("topic", s.pending["similar"])
        if b2.button("Start a new topic", width="stretch"):
            start_search_topic(s.pending["query"])

    # 2. Continue topics ----------------------------------------------------------------------
    if s.board is None:
        s.board = eng.dashboard()
    board = s.board
    section("Continue a topic")
    if not board["topics"]:
        st.markdown('<p class="rc-muted">No topics yet. Start a deep dive above, '
                    'or explore.</p>', unsafe_allow_html=True)
    else:
        for i, (col, card) in enumerate(zip(st.columns(3, gap="medium"), board["topics"])):
            with col, st.container(border=True, key=f"rcbox-card-{i}"):
                # fixed-height header (name clamped to 2 lines) keeps the 3 boxes aligned
                st.markdown(
                    f'<div class="rc-card-head" style="border-color:{CARD_COLORS[i]}">'
                    f'<div class="rc-card-name" title="{esc(card["name"])}">{esc(card["name"])}</div>'
                    f'<div class="rc-card-count">{card["n_rated"]} papers rated</div></div>',
                    unsafe_allow_html=True)
                with st.container(height=CARD_HEIGHT, border=False):
                    if card["paper"]:
                        st.markdown('<div class="rc-label">Next up</div>' +
                                    paper_html(card["paper"]), unsafe_allow_html=True)
                    else:
                        st.markdown('<p class="rc-muted">No unseen papers left.</p>',
                                    unsafe_allow_html=True)
                if st.button("Continue →", key=f"cont-{card['topic_id']}", width="stretch"):
                    go("topic", card["topic_id"])
        n_more = len(prof.topics) - len(board["topics"])
        if n_more > 0:
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.caption(f"+{n_more} more topic{'s' if n_more > 1 else ''}; "
                       "topics you haven't visited lately come up more often.")
            if c2.button("Shuffle", width="stretch"):
                s.board = None
                st.rerun()

    # 3. Discoveries: one full-width section ----------------------------------------------------
    section("Discoveries")
    with st.container(border=True, key="rcbox-discoveries"):
        if not board["discoveries"]:
            st.markdown('<p class="rc-muted">Papers you save while exploring appear here. '
                        'Any one of them can start a deep dive.</p>', unsafe_allow_html=True)
        for n, d in enumerate(board["discoveries"]):
            if n:
                st.divider()
            p = eng.papers.iloc[eng.row_of[d["openalex_id"]]]
            c1, c2, c3 = st.columns([6, 1.2, 0.9], vertical_alignment="center")
            c1.markdown(f'<div class="rc-disc"><a href="{esc(paper_url(p))}" target="_blank">'
                        f'{esc(d["title"])}</a><br><span class="rc-muted">{esc(d["field"])} › '
                        f'{esc(d["subfield"])}</span></div>', unsafe_allow_html=True)
            if c2.button("Deep dive", key=f"dd-{d['openalex_id']}", width="stretch"):
                tid = eng.start_topic_from_discovery(d["openalex_id"])
                prof.save()
                go("topic", tid)
            if c3.button("Remove", key=f"rm-{d['openalex_id']}", width="stretch"):
                prof.remove_discovery(d["openalex_id"])
                prof.save()
                s.board = None
                st.rerun()

    # 4. All topics (the dashboard only shows 3) ---------------------------------------------------
    if prof.topics:
        st.write("")
        with st.expander(f"All topics ({len(prof.topics)})"):
            for tid, t in sorted(prof.topics.items(), key=lambda kv: kv[1]["last_visited"],
                                 reverse=True):
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                c1.markdown(f"**{esc(t['name'])}** <span class='rc-muted'>· {len(t['feedback'])} "
                            f"rated · last visited {t['last_visited'][:10]}</span>",
                            unsafe_allow_html=True)
                if c2.button("Open", key=f"open-{tid}", width="stretch"):
                    go("topic", tid)


def start_search_topic(query):
    prof = st.session_state.engine.profile
    tid = prof.add_topic(name=query, query=query)
    prof.save()
    go("topic", tid)


def topic_page():
    s = st.session_state
    eng, prof, tid = s.engine, s.engine.profile, s.topic_id
    if tid not in prof.topics:
        go("home")
    topic = prof.topics[tid]

    if st.button("← Dashboard"):
        go("home")
    st.title(topic["name"])
    terms = ", ".join(eng.top_terms(tid))
    st.markdown(f'<p class="rc-muted">Deep dive · {len(topic["feedback"])} papers rated · '
                f'profile keywords: {esc(terms)}</p>', unsafe_allow_html=True)

    if s.round is None:
        s.round = eng.deep_dive_round(tid)
        prof.save()  # records the visit time
    if not s.round:
        st.info("You've seen every paper that matches this topic.")
        return

    def rate(p, label):
        prof.rate_in_topic(tid, p, label, p["kind"])
        prof.save()

    paper_row(s.round, TOPIC_RATINGS, rate)
    next_round_button(s.round, "Next 3 papers")

    st.write("")
    with st.expander("Manage this topic"):
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        new_name = c1.text_input("Rename", value=topic["name"])
        if c2.button("Save name", width="stretch") and new_name.strip():
            prof.rename_topic(tid, new_name.strip())
            prof.save()
            st.rerun()
        st.divider()
        sure = st.checkbox("I want to delete this topic (papers you've seen stay hidden)")
        if st.button("Delete topic", disabled=not sure):
            prof.delete_topic(tid)
            prof.save()
            go("home")


def explore_page():
    s = st.session_state
    eng, prof = s.engine, s.engine.profile

    if st.button("← Dashboard"):
        go("home")
    st.title("Explore")
    st.markdown('<p class="rc-muted">Three random papers from three different fields. '
                'Save anything that sparks your interest to Discoveries.</p>',
                unsafe_allow_html=True)

    if s.round is None:
        s.round = eng.explore_round()

    def rate(p, label):
        prof.rate_in_explore(p, label)
        prof.save()

    paper_row(s.round, EXPLORE_RATINGS, rate)
    next_round_button(s.round, "3 more random papers")


# --- main ------------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
init_state()
{"home": home_page, "topic": topic_page, "explore": explore_page}[st.session_state.view]()
