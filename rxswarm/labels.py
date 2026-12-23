"""Label store: sentence retrieval over the bundled openFDA extracts."""
import functools
import json
import pathlib
import re

PATH = pathlib.Path(__file__).parent.parent / "data" / "labels.json"
MIN_QUOTE, MAX_QUOTE = 20, 420  # shorter than this is a heading or cross-reference
# A sentence reporting that nothing happened must not be used as a warning.
NEGATED = re.compile(
    r"\b(did not|does not|do not (?:appear|affect|alter)|had no|has no|have no|not (?:clinically|significantly)|"
    r"no (?:clinically|significant|statistically|dose|dosage|effect|pharmacokinetic|evidence|information|interaction|relevant|meaningful))\b", re.I)


@functools.lru_cache
def load():
    return json.loads(PATH.read_text())


@functools.lru_cache(maxsize=None)
def sentences(drug, section):
    text = load()[drug]["sections"].get(section, "")
    return tuple(s for s in re.split(r"(?<=[.;\]])(?<!\bSt\.)\s+(?=[A-Z(\[]|\d+\.\d+\s+[A-Z])|\s*•\s*", text) if s.strip())


def window(sentence, match):
    """Trim a run-on sentence (flattened tables, mostly) to a verbatim span around the match."""
    if len(sentence) <= MAX_QUOTE:
        return sentence
    start = max(0, match.start() - MAX_QUOTE // 2)
    end = min(len(sentence), start + MAX_QUOTE)
    if start:
        start = sentence.find(" ", start) + 1
    if end < len(sentence):
        end = sentence.rfind(" ", start, end)
    return sentence[start:end]


def search(drug, sections, pattern):
    """Yield (section, verbatim quote) for every non-negated sentence matching the pattern."""
    for section in sections:
        for s in sentences(drug, section):
            m = pattern.search(s)
            if m:
                quote = window(s, m)
                if len(quote) >= MIN_QUOTE and not NEGATED.search(quote):
                    yield section, quote
