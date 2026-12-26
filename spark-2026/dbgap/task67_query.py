"""
Task 67 query cleaning: turn a dbGaP variable (name + description) into the text that retrieval and the neural scorers see.

General rules only (measured on the 465,836 variables of the real index, not on any one row):

* The variable NAME is dropped when the description has at least two content words: names are study-specific codes
  ("SYST04", "OCEA37L", "WBTOT_BMC") that never appear in a terminology. With no usable description, the name is split
  into words ("MaritalStatus" -> "marital status") and tokens with digits are dropped. A code-like name (with a digit
  or underscore) echoed inside the description is removed there too; a plain-word name ("AGE") is left in place.
* Visit / time-point numbers are dropped ("at year 4", "Visit 2", "exam 5", "baseline visit"): a terminology concept
  never encodes the study's visit schedule (about 42k real descriptions carry one).
* Population qualifiers in parentheses are dropped ("(participants with a genetic specimen)", "(African American
  participants)", "(ALL PARTICIPANTS)"), as is a trailing "for/among/in participants ..." clause. Sample-type
  parentheses such as "(Sample type: EDTA plasma)" are KEPT: the specimen matters for LOINC.
* A parenthesis that only repeats the variable name or is a bare number ("(OCEA37L)", "(2)") is dropped.
* Administrative words in a trailing [bracket] form label are dropped ("[EA Demographics Form]" -> "EA Demographics");
  the rest of the label is kept because it can carry meaning ("[Family History Interview Form]").
* Ordinary quantifier / pronoun words ("all", "any", "each", "this", ...) are dropped, so the word "all" can never match
  the leukemia abbreviation ALL. A word written in CAPITALS inside mixed-case text ("T-ALL", "ALL relapse") is kept as
  an abbreviation; in an all-caps description capitals carry no signal, so the word is treated as ordinary.
* Meaningful words are never removed by these rules ("sitting", "fasting", "systolic", units, sample types).

If cleaning would leave nothing, the original text is used, so a variable is never turned into an empty query.
"""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d+")
_TIME_UNITS = r"(?:year|yr|visit|wave|exam|examination|round|cycle|session|time ?point|follow[- ]?up|month|week|day)"
_VISIT_NUMBER_RE = re.compile(
    rf"(?i)\b(?:(?:at|during|from|of|in|on|for)\s+)?(?:the\s+)?{_TIME_UNITS}\s*(?:#|no\.?|number)?\s*\d+\b"
)
_VISIT_ORDINAL_RE = re.compile(
    r"(?i)\b(?:(?:at|during|from|of|in|on|for)\s+)?(?:the\s+)?"
    r"(?:first|second|third|fourth|fifth|sixth|baseline|initial|final|last|\d+(?:st|nd|rd|th))\s+"
    r"(?:visit|exam|examination|wave|follow[- ]?up|clinic visit)\b"
)
_POPULATION_WORDS = r"(?:participants?|subjects?|individuals?|respondents?|patients?|persons?|people|cohort members?)"
_POPULATION_PAREN_RE = re.compile(rf"(?i)\([^()]*\b{_POPULATION_WORDS}\b[^()]*\)")
_POPULATION_CLAUSE_RE = re.compile(rf"(?i)[,;]?\s*\b(?:among|for|in)\s+(?:all\s+)?{_POPULATION_WORDS}\b[^.;]*$")
_NUMBER_PAREN_RE = re.compile(r"\(\s*\d+\s*\)")
_BRACKET_RE = re.compile(r"(?<![A-Za-z0-9])\[([^\[\]]*)\]")  # stand-alone label, not an inline "seizure[s]"
_ADMIN_WORDS = frozenset("form forms questionnaire questionnaires assessment interview worksheet crf section module page".split())
# Quantifiers and pronouns with no clinical meaning that collide with abbreviations once case is folded (ALL, US, IT...).
# Negations (no, not, non) are deliberately absent: they change meaning.
COMMON_WORDS = frozenset(
    "all any each every other others some most it its us we our they them their this that these those who whom whose "
    "which what".split()
)
_CONTENT_STOP = frozenset("the a an of and or for in on at to with by from is was were are as total number".split())


def _split_name(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " ", str(name or ""))
    return re.findall(r"[A-Za-z]+|\d+", spaced.replace("_", " "))


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text) if w.lower() not in _CONTENT_STOP and w.lower() not in COMMON_WORDS and not w.isdigit()]


def _drop_common_words(text: str) -> str:
    all_caps_text = text.upper() == text
    def keep(m: re.Match[str]) -> str:
        word = m.group(0)
        if word.lower() not in COMMON_WORDS:
            return word
        if word.isupper() and len(word) > 1 and not all_caps_text:
            return word  # "ALL" / "US" written as an abbreviation in mixed-case text
        return " "
    return re.sub(r"(?<![A-Za-z0-9])[A-Za-z]+(?![A-Za-z0-9])", keep, text)


def _clean_bracket(m: re.Match[str]) -> str:
    kept = [w for w in re.findall(r"\S+", m.group(1)) if w.strip(".,:;").lower() not in _ADMIN_WORDS]
    return " " + " ".join(kept) + " " if kept else " "


def clean_description(description: str, variable_name: str = "") -> str:
    """The description without visit numbers, population qualifiers, code echoes, form-label words and common words."""
    t = str(description or "")
    # Only a code-like name (digit or underscore: "OCEA37L", "BMI_V3") is an echo to remove. A plain-word name ("AGE",
    # "Basophils") repeated in the description is the content itself.
    if variable_name and re.search(r"[0-9_]", variable_name):
        t = re.sub(rf"(?i)\(\s*{re.escape(variable_name)}\s*\)", " ", t)  # "(OCEA37L)"
        t = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(variable_name)}(?![A-Za-z0-9])", " ", t)
    t = _POPULATION_PAREN_RE.sub(" ", t)
    t = _POPULATION_CLAUSE_RE.sub(" ", t)
    t = _VISIT_ORDINAL_RE.sub(" ", t)
    t = _VISIT_NUMBER_RE.sub(" ", t)
    t = _NUMBER_PAREN_RE.sub(" ", t)
    t = _BRACKET_RE.sub(_clean_bracket, t)
    t = _drop_common_words(t)
    t = re.sub(r"\(\s*\)|\[\s*\]", " ", t)
    t = re.sub(r"\s+([,.;:)\]])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    t = re.sub(r"(?:^|\s)[,.;:\-]+(?=\s|$)", " ", t)
    return " ".join(t.split()).strip(" ,;:-.")


def clean_variable_query(name: str, description: str) -> str:
    """Retrieval / reranking text for one variable (see module docstring). Never empty when the input is not."""
    desc = clean_description(description, name)
    if len(_content_words(desc)) >= 2:
        out = desc
    else:
        # digit tokens and single letters are code fragments ("X123" -> nothing usable, so the fallback below applies)
        name_words = [w for w in _split_name(name) if len(w) > 1 and not any(ch.isdigit() for ch in w)]
        name_text = _drop_common_words(" ".join(name_words))
        out = " ".join(x for x in (name_text, desc) if x)
    out = " ".join(out.split())
    return out or " ".join(f"{name or ''} {description or ''}".split())
