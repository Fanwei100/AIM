"""Fixed lexical operators of Phase-2 feature extraction.

Every field of the structured baseline output is expanded by a small set of fixed operators:
list fields such as target nouns are expanded into their length and leading elements, and
lexical cues such as hedge terms and generic priors are matched into binary flags and
counts. This module defines those operators once, deterministically, with no
model and no LLM call:

* :func:`terms` — content terms: lower-cased alphanumeric tokens of length >= 3 that are not
  in :data:`STOP_WORDS` (which includes the question words), with a light plural strip.
  Terms are used for target nouns, matched nouns, coverage and overlap features.
* :func:`find_phrases` — whole-word phrase matching on the raw lower-cased token sequence
  (longest match first, non-overlapping). Every lexicon (hedges, generic priors, evidence
  citation, relation / spatial / temporal cues, question categories, demand flags) is matched
  this way, never on :func:`terms`, so that function words such as "how many", "under" or
  "before" are not lost.
* :func:`target_nouns`, :func:`question_categories`, :func:`demand_flags`,
  :func:`relation_cues`, :func:`relation_cue_count`, :func:`hedge_terms`, :func:`prior_terms`,
  :func:`cites_evidence` and :func:`jaccard`.

All lexicons are module-level tuples (natural spelling; they are normalised exactly like the
text before matching).
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from aim.config import FAMILIES
from aim.feature_groups import DEMAND_FLAGS

# ---------------------------------------------------------------------------
# Tokenisation and content terms
# ---------------------------------------------------------------------------

#: Built-in English stop-word list (the NLTK English list, alphanumeric entries only, plus the
#: modal verbs could/would/might/must/shall/may and "also").
ENGLISH_STOP_WORDS: Tuple[str, ...] = (
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself",
    "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as",
    "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should",
    "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn",
    "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren", "won",
    "wouldn", "could", "would", "might", "must", "shall", "may", "also",
)
#: Question words (interrogatives, plus the quantifiers of "how many" / "how much").
QUESTION_WORDS: Tuple[str, ...] = ("what", "which", "who", "whom", "whose", "when", "where", "why", "how",
                                   "many", "much")
STOP_WORDS: FrozenSet[str] = frozenset(ENGLISH_STOP_WORDS + QUESTION_WORDS)

#: Minimum term length (characters).
MIN_TERM_LENGTH = 3
#: Words ending in "s" that are kept as they are by the light plural strip.
PLURAL_EXCEPTIONS: Tuple[str, ...] = (
    "always", "perhaps", "news", "series", "species", "lens", "gas", "atlas", "canvas", "christmas",
    "chaos", "pants", "jeans", "shorts", "trousers", "scissors", "glasses", "sunglasses", "goggles",
    "binoculars", "clothes", "headphones", "earphones", "pajamas", "pyjamas", "tongs", "pliers",
    "tweezers", "physics", "mathematics", "economics", "politics", "athletics", "gymnastics", "aerobics",
    "means", "headquarters", "whereas", "yes", "thanks", "texas", "paris", "kansas", "arkansas",
    "mars", "venus", "hippopotamus", "rhinoceros", "bias", "alias", "corps", "biceps", "triceps",
)
#: Endings that are never plural suffixes (glass, bus, tennis, ...).
PLURAL_KEEP_SUFFIXES: Tuple[str, ...] = ("ss", "us", "is")

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_PLURAL_EXCEPTIONS = frozenset(PLURAL_EXCEPTIONS)


def tokens(text) -> List[str]:
    """Lower-cased alphanumeric tokens of ``text`` (punctuation and underscores split tokens)."""
    if text is None:
        return []
    return _TOKEN.findall(str(text).lower())


def normalize_text(text) -> str:
    """``text`` as a single space-separated string of :func:`tokens`."""
    return " ".join(tokens(text))


def strip_plural(token: str) -> str:
    """Light plural strip: drop one trailing "s" from tokens longer than 3 characters unless the
    token is in :data:`PLURAL_EXCEPTIONS` or ends in one of :data:`PLURAL_KEEP_SUFFIXES`."""
    if (len(token) > 3 and token.endswith("s") and token not in _PLURAL_EXCEPTIONS
            and not token.endswith(PLURAL_KEEP_SUFFIXES)):
        return token[:-1]
    return token


def terms(text) -> List[str]:
    """Content terms of ``text`` in order of first appearance (each term once).

    terms(s) = lower-cased alphanumeric tokens with length >= 3 that are not stop words or
    question words, after the light plural strip (:func:`strip_plural`).
    """
    out: List[str] = []
    seen: Set[str] = set()
    for tok in tokens(text):
        if len(tok) < MIN_TERM_LENGTH or tok in STOP_WORDS:
            continue
        term = strip_plural(tok)
        if len(term) < MIN_TERM_LENGTH or term in STOP_WORDS or term in seen:
            continue
        seen.add(term)
        out.append(term)
    return out


def term_set(*texts) -> Set[str]:
    """Union of :func:`terms` over several texts."""
    out: Set[str] = set()
    for text in texts:
        out.update(terms(text))
    return out


def target_nouns(question, options: Optional[Sequence[str]] = None) -> List[str]:
    """Key nouns / entities of the question and options: the terms of the
    question followed by the new terms of each option, in order of first appearance."""
    out = terms(question)
    seen = set(out)
    for option in options or []:
        for term in terms(option):
            if term not in seen:
                seen.add(term)
                out.append(term)
    return out


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """|a ∩ b| / |a ∪ b| (0.0 when both sets are empty)."""
    sa, sb = set(a), set(b)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Phrase matching
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _compile(lexicon: Tuple[str, ...]) -> Dict[str, List[Tuple[Tuple[str, ...], str]]]:
    """First token -> [(phrase tokens, canonical phrase)], longest phrases first."""
    table: Dict[str, List[Tuple[Tuple[str, ...], str]]] = {}
    for entry in lexicon:
        toks = tuple(tokens(entry))
        if not toks:
            raise ValueError(f"Empty lexicon entry {entry!r}")
        table.setdefault(toks[0], []).append((toks, " ".join(toks)))
    for options in table.values():
        options.sort(key=lambda item: -len(item[0]))
    return table


def find_phrases(text, lexicon: Tuple[str, ...]) -> List[str]:
    """Occurrences of lexicon phrases in ``text`` (whole-word, longest match first, non-overlapping),
    in order of appearance, as normalised phrases (repeats included)."""
    table = _compile(tuple(lexicon))
    toks = tokens(text)
    found: List[str] = []
    i = 0
    while i < len(toks):
        for phrase, canonical in table.get(toks[i], ()):
            if tuple(toks[i:i + len(phrase)]) == phrase:
                found.append(canonical)
                i += len(phrase)
                break
        else:
            i += 1
    return found


def unique_phrases(text, lexicon: Tuple[str, ...]) -> List[str]:
    """Distinct phrases of ``lexicon`` found in ``text``, in order of first appearance."""
    return list(dict.fromkeys(find_phrases(text, lexicon)))


def has_phrase(text, lexicon: Tuple[str, ...]) -> bool:
    return bool(find_phrases(text, lexicon))


# ---------------------------------------------------------------------------
# Lexicons: uncertainty cues
# ---------------------------------------------------------------------------

#: Hedge terms.
HEDGE_TERMS: Tuple[str, ...] = (
    "maybe", "perhaps", "possibly", "possible", "probably", "probable", "likely", "unlikely", "might",
    "may", "could", "seem", "seems", "seemed", "seemingly", "appear to", "appears to", "apparently",
    "unclear", "uncertain", "not sure", "unsure", "not certain", "not clear", "hard to tell",
    "difficult to tell", "hard to say", "difficult to determine", "cannot determine", "cannot tell",
    "can't tell", "cannot be sure", "ambiguous", "presumably", "suggests", "suggest", "guess", "roughly",
    "approximately", "somewhat", "potentially", "i think", "i believe", "assume", "assuming",
    "it is possible",
)

#: Generic-prior terms.
PRIOR_TERMS: Tuple[str, ...] = (
    "usually", "typically", "generally", "commonly", "often", "normally", "in general", "tend to",
    "tends to", "tended to", "common", "typical", "standard", "conventional", "customary",
    "traditionally", "frequently", "mostly", "most people", "most often", "in most cases", "as a rule",
    "by default", "known for", "is known", "are known", "stereotypically", "generally speaking",
    "it is common", "most commonly",
)

#: Family-specific terms by which the reasoning cites modality evidence
#: (``text_signals_cites_visual_evidence``: "Whether visual / modality-specific evidence is cited").
EVIDENCE_CITATION_TERMS: Dict[str, Tuple[str, ...]] = {
    "vqa": (
        "image", "picture", "photo", "photograph", "visible", "visibly", "shown", "shows", "showing",
        "depicted", "depicts", "pictured", "seen", "see", "seeing", "observed", "observe", "appears",
        "foreground", "background", "region", "crop", "left side", "right side", "top left", "top right",
        "bottom left", "bottom right", "in the scene",
    ),
    "audio": (
        "audio", "recording", "recorded", "clip", "hear", "heard", "hearing", "audible", "sound",
        "sounds", "listen", "listening", "noise", "noises", "voice", "voices", "segment", "second",
        "seconds", "timestamp", "beginning", "loud", "quiet", "pitch",
    ),
    "video": (
        "video", "clip", "frame", "frames", "footage", "scene", "shown", "visible", "seen", "see",
        "watch", "watching", "observed", "second", "seconds", "timestamp", "beginning", "moment",
        "camera", "on screen", "screen",
    ),
}

# ---------------------------------------------------------------------------
# Lexicons: relation, spatial and temporal cues
# ---------------------------------------------------------------------------

SPATIAL_CUES: Tuple[str, ...] = (
    "left", "right", "above", "below", "behind", "in front of", "front", "next to", "near", "nearest",
    "nearby", "close to", "closest", "closer", "far", "farthest", "beside", "between", "under",
    "underneath", "beneath", "on top of", "top", "bottom", "inside", "outside", "across", "around",
    "over", "middle", "center", "centre", "corner", "adjacent", "facing", "opposite", "along", "within",
    "against", "surrounding", "toward", "towards", "away from",
)
TEMPORAL_CUES: Tuple[str, ...] = (
    "before", "after", "first", "last", "then", "next", "while", "during", "when", "until", "since",
    "begin", "begins", "beginning", "start", "starts", "started", "end", "ends", "ending", "finally",
    "later", "earlier", "afterwards", "followed by", "follows", "sequence", "order", "simultaneous",
    "simultaneously", "at the same time", "duration", "how long", "repeated", "repeatedly", "continuous",
    "continuously", "throughout", "meanwhile", "prior to", "eventually", "initially", "at the end",
    "at the beginning",
)
INTERACTION_CUES: Tuple[str, ...] = (
    "holding", "holds", "held", "touching", "touches", "wearing", "wears", "riding", "rides", "carrying",
    "carries", "using", "uses", "pushing", "pulling", "hugging", "feeding", "playing with", "looking at",
    "talking to", "sitting on", "standing on", "leaning on", "attached to", "connected to",
    "hanging from", "eating", "drinking", "throwing", "catching", "hitting", "kicking",
)
COMPARISON_CUES: Tuple[str, ...] = (
    "larger", "smaller", "bigger", "taller", "shorter", "longer", "wider", "higher", "lower", "older",
    "younger", "same", "different", "more", "fewer", "less", "than", "both", "compared", "similar",
    "equal", "most", "least",
)
AUDIO_RELATION_CUES: Tuple[str, ...] = (
    "louder", "softer", "quieter", "higher", "lower", "faster", "slower", "same", "different", "more",
    "fewer", "less", "than", "together", "along with", "accompanied by", "overlapping", "overlaps",
    "interrupts", "interrupted", "responds", "in response to", "both", "compared", "similar",
)
CAUSAL_CUES: Tuple[str, ...] = (
    "because", "causes", "caused", "leads to", "led to", "results in", "resulted in", "due to",
    "so that", "in order to",
)


def _merge(*lexicons: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(entry for lex in lexicons for entry in lex))


#: Relation cue lexicon per family: relation and spatial cues for VQA; relation, spatial and
#: temporal cues for Audio-QA and Video-QA.
RELATION_CUES: Dict[str, Tuple[str, ...]] = {
    "vqa": _merge(SPATIAL_CUES, INTERACTION_CUES, COMPARISON_CUES),
    "audio": _merge(SPATIAL_CUES, TEMPORAL_CUES, AUDIO_RELATION_CUES),
    "video": _merge(SPATIAL_CUES, TEMPORAL_CUES, INTERACTION_CUES, COMPARISON_CUES, CAUSAL_CUES, ("together",)),
}

# ---------------------------------------------------------------------------
# Lexicons: question categories
# ---------------------------------------------------------------------------

#: Question categories per family, in priority order.
QUESTION_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "vqa": ("object", "attribute", "spatial", "counting", "action", "knowledge", "causal"),
    "audio": ("counting", "attribute", "temporal", "environment", "source"),
    "video": ("action", "scene", "temporal", "spatial", "causal"),
}
#: Fixed priority: a question receives every category whose cues it contains, listed in this
#: order; the first one is its primary category. When no cue matches, the question receives
#: the default category of :data:`DEFAULT_CATEGORY` (object / source / action).
CATEGORY_PRIORITY: Dict[str, Tuple[str, ...]] = {
    "vqa": ("counting", "causal", "knowledge", "attribute", "action", "spatial", "object"),
    "audio": ("counting", "temporal", "environment", "source", "attribute"),
    "video": ("causal", "temporal", "spatial", "scene", "action"),
}
DEFAULT_CATEGORY: Dict[str, str] = {"vqa": "object", "audio": "source", "video": "action"}

COUNTING_CUES: Tuple[str, ...] = ("how many", "number of", "count", "counted", "counting", "how much",
                                  "total", "amount of", "how often")
COLOR_TERMS: Tuple[str, ...] = (
    "color", "colour", "colors", "colours", "colored", "coloured", "red", "orange", "yellow", "green",
    "blue", "purple", "pink", "brown", "black", "white", "gray", "grey", "silver", "gold", "golden",
    "beige", "tan",
)

CATEGORY_CUES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "vqa": {
        "counting": COUNTING_CUES,
        "causal": ("why", "because", "reason", "cause", "caused", "causes", "what will happen",
                   "what happened", "what would happen", "how come", "in order to", "so that", "result of",
                   "due to"),
        "knowledge": ("what sport", "which sport", "used for", "use for", "brand", "company", "manufacturer",
                      "invented", "famous", "known for", "country", "city", "capital", "year", "century",
                      "decade", "season", "holiday", "breed", "species", "genre", "occupation", "profession",
                      "job", "nationality", "language", "religion", "cuisine", "dish", "recipe", "ingredient",
                      "calories", "vitamin", "price", "cost", "name of", "named after", "called", "purpose",
                      "history", "origin", "originate", "native", "habitat", "diet", "lifespan"),
        "attribute": ("color", "colour", "colors", "colored", "shape", "size", "material", "made of",
                      "texture", "pattern", "kind of", "type of", "style", "what kind", "what type"),
        "action": ("doing", "action", "activity", "playing", "holding", "eating", "drinking", "riding",
                   "walking", "running", "sitting", "standing", "throwing", "catching", "carrying", "cutting",
                   "flying", "swimming", "jumping", "looking at", "watching", "using", "pose", "posture",
                   "motion", "moving"),
        "spatial": SPATIAL_CUES + ("where", "located", "location", "position", "positioned", "placed",
                                   "relative to", "distance"),
        "object": (),
    },
    "audio": {
        "counting": COUNTING_CUES,
        "temporal": TEMPORAL_CUES,
        "environment": ("where", "environment", "place", "location", "setting", "scene", "indoor", "indoors",
                        "outdoor", "outdoors", "inside", "outside", "room", "street", "city", "urban", "rural",
                        "park", "forest", "beach", "office", "kitchen", "weather", "rain", "raining", "wind",
                        "windy", "nature", "ambient", "ambience", "surroundings", "taking place"),
        "source": ("what is making", "what makes", "what made", "what produces", "what is producing",
                   "making the sound", "making this sound", "source of", "who", "what animal", "which animal",
                   "what kind of animal", "what type of animal", "what instrument", "which instrument",
                   "what kind of sound", "what type of sound", "what sound", "what vehicle", "what machine",
                   "what object", "identify"),
        "attribute": ("loud", "louder", "loudly", "loudness", "quiet", "quieter", "quietly", "soft", "softer",
                      "softly", "volume", "pitch", "high pitched", "low pitched", "tone", "timbre", "emotion",
                      "emotional", "mood", "feel", "feeling", "happy", "sad", "angry", "calm", "tempo", "fast",
                      "slow", "rhythm", "melody", "genre", "style", "musical", "intensity", "frequency",
                      "sharp", "harsh", "pleasant", "noisy"),
    },
    "video": {
        "causal": ("why", "because", "reason", "cause", "caused", "purpose", "intend", "intends", "intention",
                   "intent", "motivation", "motive", "so that", "in order to", "how come", "result", "results in",
                   "lead to", "leads to", "what made"),
        "temporal": TEMPORAL_CUES,
        "spatial": ("left", "right", "above", "below", "behind", "in front of", "next to", "near", "beside",
                    "between", "under", "on top of", "across", "around", "relative to", "closest", "farthest",
                    "position", "how many", "number of", "count"),
        "scene": ("where", "place", "location", "setting", "scene", "room", "indoor", "outdoor", "inside",
                  "outside", "weather", "environment", "wearing", "wear", "dressed", "look like", "looks like",
                  "appearance", "feel", "feeling", "mood", "emotion", "emotional", "expression", "happy", "sad",
                  "angry", "excited", "scared", "surprised", "calm") + COLOR_TERMS,
        "action": ("doing", "do", "does", "did", "action", "activity", "react", "reaction", "respond",
                   "behave", "behavior", "behaviour", "play", "playing", "perform", "move", "moving", "happen",
                   "happening", "happened"),
    },
}

# ---------------------------------------------------------------------------
# Lexicons: demand flags
# ---------------------------------------------------------------------------

OCR_CUES: Tuple[str, ...] = (
    "read", "reads", "written", "writing", "write", "text", "word", "words", "letter", "letters", "say",
    "says", "sign", "signs", "label", "labels", "logo", "brand", "printed", "title", "number on",
    "license plate", "jersey number", "caption", "digits", "spell", "spelled", "font",
)
TEXTURE_TERMS: Tuple[str, ...] = (
    "texture", "textured", "material", "made of", "pattern", "patterned", "striped", "stripes", "plaid",
    "checkered", "spotted", "polka dot", "floral", "wooden", "wood", "metal", "metallic", "glass",
    "plastic", "leather", "fabric", "rubber", "furry", "fluffy", "shiny", "matte", "rough", "smooth",
)

DEMAND_CUES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "vqa": {
        "localization": ("where", "which one", "which side", "locate", "located", "location", "position",
                         "positioned", "find", "region", "area", "corner", "placed", "point to", "spot"),
        "interaction": INTERACTION_CUES + ("hold", "touch", "ride", "carry", "use", "push", "pull", "hug",
                                           "feed", "play with", "look at", "eat", "drink", "throw", "catch",
                                           "hit", "kick", "interact", "interacting", "interaction"),
        "spatial_reasoning": SPATIAL_CUES,
        "color_or_texture": COLOR_TERMS + TEXTURE_TERMS,
        "ocr": OCR_CUES,
        "counting": COUNTING_CUES,
    },
    "audio": {
        "speech_content": ("say", "says", "said", "saying", "speech", "speak", "speaks", "speaking", "spoken",
                           "word", "words", "talk", "talks", "talking", "conversation", "dialogue", "dialog",
                           "language", "announce", "announcement", "lyrics", "tell", "tells", "telling", "ask",
                           "asks", "asking", "reply", "transcribe", "transcript", "pronounce", "phrase",
                           "sentence", "narrate", "narration", "discuss", "discussing"),
        "sound_identification": ("sound", "sounds", "noise", "noises", "instrument", "instruments", "hear",
                                 "heard", "hearing", "audible", "identify", "source", "making", "produce",
                                 "produces", "producing", "produced", "emit", "emits", "emitting", "animal",
                                 "bird", "dog", "engine", "vehicle", "machine", "music", "musical", "tool"),
        "temporal_reasoning": TEMPORAL_CUES,
        "emotion_or_tone": ("emotion", "emotions", "emotional", "mood", "tone", "feel", "feels", "feeling",
                            "happy", "sad", "angry", "calm", "excited", "exciting", "scared", "fear", "afraid",
                            "nervous", "relaxed", "relaxing", "tense", "cheerful", "melancholy", "melancholic",
                            "upbeat", "peaceful", "aggressive", "frustrated", "surprised", "sentiment",
                            "atmosphere", "joyful", "gloomy", "soothing", "anxious", "playful"),
        "speaker_identification": ("who", "whose", "speaker", "speakers", "voice", "voices", "male", "female",
                                   "gender", "narrator", "announcer", "singer", "vocalist", "person speaking",
                                   "man speaking", "woman speaking", "accent"),
        "counting": COUNTING_CUES,
    },
    "video": {
        "action_recognition": ("doing", "do", "does", "did", "action", "actions", "activity", "activities",
                               "perform", "performs", "performing", "play", "plays", "playing", "behave",
                               "behavior", "behaviour", "react", "reacts", "reacting", "reaction", "move",
                               "moves", "moving", "movement", "motion", "gesture", "happen", "happens",
                               "happened", "happening"),
        "temporal_reasoning": TEMPORAL_CUES,
        "spatial_reasoning": SPATIAL_CUES,
        "appearance_recognition": COLOR_TERMS + ("wear", "wears", "wearing", "wore", "dressed", "dress",
                                                 "clothes", "clothing", "shirt", "hat", "hair", "look like",
                                                 "looks like", "appearance", "shape", "size", "tall", "short",
                                                 "big", "small", "expression", "face"),
        "ocr": OCR_CUES,
        "counting": COUNTING_CUES,
    },
}


def _check_family(family: str) -> None:
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")


def question_categories(question, family: str) -> List[str]:
    """Multi-label question categories of ``question`` (keyword rules), ordered by
    :data:`CATEGORY_PRIORITY`; the default category is returned when no rule fires."""
    _check_family(family)
    cues = CATEGORY_CUES[family]
    found = [cat for cat in CATEGORY_PRIORITY[family] if cues[cat] and has_phrase(question, cues[cat])]
    return found or [DEFAULT_CATEGORY[family]]


def primary_question_category(question, family: str) -> str:
    """Highest-priority category of ``question`` (used to group questions by type)."""
    return question_categories(question, family)[0]


def demand_flags(question, missing_evidence, family: str) -> Dict[str, int]:
    """The six task-family demand flags (0/1): a flag is set when one of its cue phrases occurs in
    the question or in the missing-evidence statement."""
    _check_family(family)
    rules = DEMAND_CUES[family]
    return {flag: int(has_phrase(question, rules[flag]) or has_phrase(missing_evidence, rules[flag]))
            for flag in DEMAND_FLAGS[family]}


def relation_cues(text, family: str) -> List[str]:
    """Distinct relation cue phrases of the family lexicon in ``text`` (order of first appearance)."""
    _check_family(family)
    return unique_phrases(text, RELATION_CUES[family])


def relation_cue_count(text, family: str) -> int:
    """Number of relation cue occurrences in ``text`` (``demand_relation_cue_count``)."""
    _check_family(family)
    return len(find_phrases(text, RELATION_CUES[family]))


def hedge_terms(text) -> List[str]:
    """Distinct hedge terms in ``text`` (order of first appearance)."""
    return unique_phrases(text, HEDGE_TERMS)


def prior_terms(text) -> List[str]:
    """Distinct generic-prior terms in ``text`` (order of first appearance)."""
    return unique_phrases(text, PRIOR_TERMS)


def cites_evidence(text, family: str) -> bool:
    """True if ``text`` contains a term of the family's evidence-citation lexicon."""
    _check_family(family)
    return has_phrase(text, EVIDENCE_CITATION_TERMS[family])


def _validate_lexicons() -> None:
    """Fail at import if a lexicon entry normalises to nothing or a family table is incomplete."""
    for family in FAMILIES:
        if set(CATEGORY_CUES[family]) != set(QUESTION_CATEGORIES[family]) or \
                set(CATEGORY_PRIORITY[family]) != set(QUESTION_CATEGORIES[family]):
            raise RuntimeError(f"Category tables of {family} are inconsistent")
        if DEFAULT_CATEGORY[family] not in QUESTION_CATEGORIES[family]:
            raise RuntimeError(f"Default category of {family} is not one of its categories")
        if tuple(DEMAND_CUES[family]) != DEMAND_FLAGS[family]:
            raise RuntimeError(f"Demand flag rules of {family} do not match feature_groups.DEMAND_FLAGS")
    lexicons = [HEDGE_TERMS, PRIOR_TERMS, *EVIDENCE_CITATION_TERMS.values(), *RELATION_CUES.values()]
    lexicons += [cues for fam in CATEGORY_CUES.values() for cues in fam.values() if cues]
    lexicons += [cues for fam in DEMAND_CUES.values() for cues in fam.values()]
    for lexicon in lexicons:
        _compile(tuple(lexicon))


_validate_lexicons()
