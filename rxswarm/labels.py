"""Label store: sentence retrieval over the bundled openFDA extracts."""
import functools
import json
import pathlib
import re

PATH = pathlib.Path(__file__).parent.parent / "data" / "labels.json"
MIN_QUOTE, MAX_QUOTE = 20, 420  # shorter than this is a heading or cross-reference
# A sentence reporting that nothing happened, or telling the reader to keep giving the drug, must not be used as a warning.
# "Should not be stopped abruptly" is a real warning, so it is left out.
NEGATED = re.compile(
    r"\b(did not|does not|do not (?:appear|affect|alter)|had no|has no|have no|ha(?:s|ve) not been reported|should not be (?:discontinued|withheld|stopped)(?! abruptly| suddenly)|not (?:clinically|significantly)|"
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


def negated(drug, section, quote):
    """Does the quote, or the label sentence it was cut from, report no effect? "No interaction was observed
    with X" must not pass once the "No" is trimmed off."""
    text = load()[drug]["sections"][section]
    start, pos = text.find(quote), 0
    end = start + len(quote)
    for s in sentences(drug, section):
        at = text.find(s, pos)
        pos = at + len(s)
        if at < end and pos > start:  # this sentence overlaps the quote
            # A long run-on is a flattened table with unrelated rows, so there only a "no" touching the quote counts.
            if any(len(s) <= MAX_QUOTE or start - 2 <= at + m.end() and at + m.start() < end for m in NEGATED.finditer(s)):
                return True
    return False


# Label highlights run many short warnings together, each ending in a cross-reference: "... ( 5.7 ) Exacerbation of ...".
_CLAUSE_END = re.compile(r"\(\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*\s*\)\s+(?=[A-Z])")


def clause(quote, pattern):
    """The part of a run-together quote that holds the match, still verbatim, so that "not recommended" about one thing
    is not read as advice about the next."""
    m = pattern.search(quote)
    if not m:
        return quote
    ends = [e.end() for e in _CLAUSE_END.finditer(quote)]
    part = quote[max([e for e in ends if e <= m.start()], default=0):min([e for e in ends if e >= m.end()], default=len(quote))].strip()
    return part if len(part) >= MIN_QUOTE else quote


def search(drug, sections, pattern):
    """Yield (section, verbatim quote) for every non-negated sentence matching the pattern."""
    for section in sections:
        for s in sentences(drug, section):
            m = pattern.search(s)
            if m:
                quote = window(s, m)
                if len(quote) >= MIN_QUOTE and not NEGATED.search(quote):
                    yield section, quote
