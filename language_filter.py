"""
Research Compass - is this paper actually in English?

OpenAlex's `language: en` label isn't enough: many papers have an English abstract
but an Indonesian/Portuguese/... title, which usually means the paper itself is
not in English. A paper is removed if ANY of these is true:

  1. Title mostly in a non-Latin script (Cyrillic, Arabic, Chinese, ...).
  2. Title uses more foreign "function words" (dan, di, pada / de, da, em / et, des ...)
     than English ones (the, of, in, with ...). Function words are a strong signal
     because every sentence needs them, while jargon ("Splenic Incarceration") is
     unknown to any language model.
  3. Title has NO English function words, and two independent checks agree it isn't
     English: the lingua language detector, AND fewer than half its words appear in
     the corpus's English abstracts. (Either check alone wrongly flags short English
     titles like "Ceramic Membrane Filter" or species names.)
  4. The abstract isn't English according to lingua (catches Ukrainian/Korean/French
     abstracts and OCR garbage behind English titles).

Tested on the 24,953-paper corpus: removed ~900, spot checks almost all non-English.
"""

import re
from collections import Counter

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

EN_FUNCTION_WORDS = set("""the of and in on for with to a an from by at as its their between
under during into is are how what why towards toward via among within over after before
through""".split())

# Deliberately left out: short words that are also English or chemical symbols
# (do, i, u, la, al, il, na, cu, im).
FOREIGN_FUNCTION_WORDS = set("""dan di pada yang dengan terhadap dalam untuk dari ke sebagai
melalui oleh atau de da dos das em para com uma um el los las del en y por con una le les
des du et au aux une pour dans sur der die das und von mit für zur zum eine einer della
delle nel per gli ve bir ile için și în pentru za od""".split())

# Languages actually seen in OpenAlex abstracts. Leaving out Latin/Esperanto/etc. stops
# lingua from calling scientific English ("Coralliophilinae ...") Latin.
_L = Language
LANGUAGES = [_L.ENGLISH, _L.INDONESIAN, _L.MALAY, _L.SPANISH, _L.PORTUGUESE, _L.FRENCH,
             _L.GERMAN, _L.ITALIAN, _L.DUTCH, _L.POLISH, _L.TURKISH, _L.CROATIAN, _L.SERBIAN,
             _L.BOSNIAN, _L.SLOVENE, _L.FINNISH, _L.HUNGARIAN, _L.CZECH, _L.SLOVAK,
             _L.ROMANIAN, _L.RUSSIAN, _L.UKRAINIAN, _L.SWEDISH, _L.BOKMAL, _L.DANISH,
             _L.CATALAN, _L.LITHUANIAN, _L.LATVIAN, _L.ESTONIAN, _L.VIETNAMESE, _L.ARABIC,
             _L.PERSIAN, _L.CHINESE, _L.JAPANESE, _L.KOREAN, _L.GREEK, _L.THAI]

WORD = re.compile(r"[^\W\d_]+")          # runs of letters, any alphabet
MIN_ENGLISH_CONFIDENCE = 0.5
MIN_VOCAB_SHARE = 0.5
VOCAB_MIN_DOCS = 20                       # a word is "English" if in >= 20 English abstracts


def non_latin_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(ord(c) > 0x24F for c in letters) / max(1, len(letters))


class LanguageFilter:
    def __init__(self):
        self.detector = (LanguageDetectorBuilder.from_languages(*LANGUAGES)
                         .with_preloaded_language_models().build())

    def english_confidence(self, texts):
        return self.detector.compute_language_confidence_in_parallel(list(texts), Language.ENGLISH)

    def reasons(self, df):
        """One reason string per paper ('' = keep). Needs 'title' and 'abstract' columns."""
        abs_en = self.english_confidence(a[:800] for a in df["abstract"])
        title_en = self.english_confidence(t.lower() for t in df["title"])

        english_abstracts = [a for a, c in zip(df["abstract"], abs_en) if c > 0.9]
        doc_freq = Counter(w for a in english_abstracts for w in set(WORD.findall(a.lower())))
        vocab = {w for w, n in doc_freq.items() if n >= VOCAB_MIN_DOCS}

        out = []
        for title, t_en, a_en in zip(df["title"], title_en, abs_en):
            words = WORD.findall(title.lower())
            n_en = sum(w in EN_FUNCTION_WORDS for w in words)
            n_foreign = sum(w in FOREIGN_FUNCTION_WORDS for w in words)
            vocab_share = sum(w in vocab for w in words) / len(words) if words else 1.0
            if non_latin_share(title) > 0.3:
                out.append("title: non-Latin script")
            elif n_foreign > n_en:
                out.append("title: foreign function words")
            elif (n_en == 0 and len(words) >= 3 and t_en < MIN_ENGLISH_CONFIDENCE
                  and vocab_share < MIN_VOCAB_SHARE):
                out.append("title: not English (detector + vocabulary)")
            elif a_en < MIN_ENGLISH_CONFIDENCE:
                out.append("abstract: not English")
            else:
                out.append("")
        return pd.Series(out, index=df.index)
