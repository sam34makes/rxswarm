"""The specialist agents, the verifier and the coordinator that runs them."""
import math
import re
from dataclasses import asdict, dataclass, field
from itertools import combinations, permutations

from . import labels
from .knowledge import ADDITIVE, CLASS_TERMS, CLASSES, CONDITIONS, OTHER_INGREDIENTS, THERAPEUTIC, terms_for

NOTE = "Research and education only. Not for patient care. No finding does not mean safe."
SEVERITY = ["info", "monitor", "adjust", "avoid", "contraindicated"]
RISK_SECTIONS = ["contraindications", "boxed_warning", "drug_interactions", "warnings_and_cautions", "warnings"]
ALLERGY = re.compile(r"hypersensitiv|allerg|anaphyla|urticaria|asthma", re.I)


@dataclass
class Case:
    drugs: list
    conditions: list = field(default_factory=list)
    allergies: list = field(default_factory=list)
    egfr: float | None = None
    pregnant: bool = False
    repeated: list = field(init=False, default_factory=list)  # drugs entered more than once

    def __post_init__(self):
        names = [d.lower().strip() for d in self.drugs]
        self.drugs = list(dict.fromkeys(names))
        self.repeated = [d for d in self.drugs if names.count(d) > 1]
        self.conditions = [c.lower().strip() for c in self.conditions]
        self.allergies = [a.lower().strip() for a in self.allergies]
        if self.pregnant and "pregnancy" not in self.conditions:
            self.conditions.append("pregnancy")
        # An unrecognised input must stop the check; skipping it would look like an all-clear.
        for kind, given, known in (("drug", self.drugs, labels.load()), ("condition", self.conditions, CONDITIONS),
                                   ("allergy", self.allergies, {*labels.load(), *CLASS_TERMS})):
            unknown = [x for x in given if x not in known]
            if unknown:
                raise ValueError(f"unknown {kind}: {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
        # Every comparison with NaN is false, so it would pass each kidney limit unnoticed.
        if self.egfr is not None and not (math.isfinite(self.egfr) and self.egfr >= 0):
            raise ValueError(f"eGFR must be a number of 0 or more, not {self.egfr}")


@dataclass
class Finding:
    agent: str
    kind: str
    subjects: tuple          # sorted, so the same problem found twice has the same key
    severity: str
    label_drug: str = ""     # whose label the quote is from
    section: str = ""
    quote: str = ""
    matched: str = ""        # the drug name, class or condition the quote mentions
    note: str = ""           # set by review(), never by an agent: why the quote may not fit this patient

    @property
    def key(self):
        return (self.kind, *self.subjects)

    def to_dict(self):
        return asdict(self)


def severity(section, quote):
    if section not in ("contraindications", "boxed_warning") and quote[-1:] not in ".;:)]":
        return "monitor"  # a cut from a flattened table, where the wording may belong to the next row
    main = re.sub(r"\([^)]*\)", "", quote)  # "(citalopram is contraindicated with pimozide)" is an aside about another drug
    if section == "contraindications" or re.search(r"\bcontraindicated\b|do not (?:co-?administer|use|take)", main, re.I):
        return "contraindicated"
    if section == "boxed_warning" or re.search(r"\bavoid\b|not recommended|should not be", quote, re.I):
        return "avoid"
    if re.search(r"(?:reduc|decreas|adjust|lower|limit)\w* (?:the )?(?:\w+ ){0,3}dos|dos\w+ (?:reduction|adjustment)|do not exceed", quote, re.I):
        return "adjust"
    return "monitor"


def _best(findings):
    return max(findings, key=lambda f: (SEVERITY.index(f.severity), f.matched in f.subjects, -len(f.quote)), default=None)


def interaction_agent(case, use_classes=True):
    for a, b in combinations(sorted(case.drugs), 2):
        hits = []
        for owner, other in permutations((a, b)):
            for name, pattern in terms_for(other, use_classes):
                if name in CLASSES.get(owner, []) and name not in ADDITIVE:
                    continue  # a label discussing its own class; duplicate_agent covers this
                for section, quote in labels.search(owner, RISK_SECTIONS, pattern):
                    if ALLERGY.search(quote):
                        continue  # "asthma after taking aspirin" is an allergy, not an interaction
                    hits.append(Finding("interaction", "interaction", (a, b), severity(section, quote),
                                        owner, section, quote, name))
        if hits:
            yield _best(hits)


# Outside the contraindications and boxed warning, a label also names a condition to reassure or to describe
# trial patients, so only sentences that tell the reader not to use the drug, or that it harms a fetus, count.
ADVICE = re.compile(r"\bavoid(?:ed)?\b|not recommended|should not be used|contraindicated|fetal harm|"
                    r"harm when administered to a pregnant|discontinue[^.;]{0,40} when pregnancy", re.I)
ADVICE_SECTIONS = ["warnings_and_cautions", "warnings", "pregnancy", "dosage_and_administration"]
# The LLM agent may also quote softer warnings ("can cause", "monitor", a lower dose), so the verifier needs a wider list.
# A sentence with none of these words only mentions the condition, for example as the disease the drug treats.
WARNS = re.compile(
    r"risk|hazard|caution|harm|toxic|fatal|lethal|death|\bdied\b|surviv|mortality|morbidity|injur|serious|severe|life-threatening|"
    r"miscarriage|abortion|defect|malformation|abnormalit|deformit|teratogen|adverse|reactions?\b|symptoms|signs of|complication|"
    r"avoid|contraindicat|should(?:,? in general,)? not\b|\bnot (?:recommended|receive|indicated|been studied)|only if|unknown|preferable|hospital|"
    r"monitor|\bmeasure\b|\bobserve|\bevaluate (?:patients|renal)|recogni[sz]e|reported|reports? of|incidence|excess|may require|"
    r"worsen|exacerbat|precipitat|aggravat|provok|induce|\bcaus(?:e[ds]?|ing)\b|result(?:s|ed|ing)? in|lead(?:s|ing)? to|led to|may produce|"
    r"increase|\bdevelop(?:s|ed)?\b|occur|associat|discontinu|withh[eo]ld|\bstop|reduc|decrease|adjust|lower|\blimit |careful|closely|consider|"
    r"withdrawal|suscept|mask|prolong|torsade|\brate of\b|may present with|do not clear|\bis limited\b|"
    r"\d mg\b[^;]*hepatic impairment|hepatic impairment[^;]*(?:\d mg\b|\bhalf\b)", re.I)
# Reassurance, missing data and study or registry descriptions, which may still contain a word such as "risk".
NO_WARNING = re.compile(
    r"not (?:been )?observed|have not confirmed|not been conducted|no adequate|not report a clear|not detected|insufficient (?:to|for)|"
    r"exposure registry|\benroll\b|well tolerated|no (?:increase|difference)|start(?:ing|ed)? at \d[^;]* and increase", re.I)


def _warns(section, quote, condition):
    """Does the part of the quote about this condition warn, or only mention it?"""
    if section in ("contraindications", "boxed_warning"):
        return True
    part = labels.clause(quote, condition)
    return section in RISK_SECTIONS + ADVICE_SECTIONS and bool(
        ADVICE.search(part) or WARNS.search(part) and not NO_WARNING.search(part))


def _other_ingredient(drug, section, quote):
    """Is this only about another ingredient of the combination product? Reads the whole sentence, so cutting the name
    off the quote does not hide it."""
    if drug not in OTHER_INGREDIENTS:
        return False
    text = next((s for s in labels.sentences(drug, section) if quote in s and len(s) <= labels.MAX_QUOTE), quote)
    return bool(OTHER_INGREDIENTS[drug].search(text)) and not re.search(rf"\b{drug}\b", text, re.I)


def condition_agent(case):
    for drug in case.drugs:
        for c in case.conditions:
            quotes = [*labels.search(drug, ["contraindications", "boxed_warning"], CONDITIONS[c]),
                      *((s, labels.clause(q, CONDITIONS[c])) for s, q in labels.search(drug, ADVICE_SECTIONS, CONDITIONS[c])
                        if ADVICE.search(q))]
            quotes = [(s, q) for s, q in quotes if not _other_ingredient(drug, s, q)]
            if quotes:
                yield _best([Finding("condition", "condition", tuple(sorted((drug, c))), severity(s, q), drug, s, q, c)
                             for s, q in quotes])


def _allergy_quote(allergy, quote):
    """Does the quote name this allergy? A class only counts after the allergy word: "macrolides ... hypersensitivity
    to simvastatin" is not about a macrolide allergy."""
    word = ALLERGY.search(quote)
    if allergy in CLASS_TERMS:
        return bool(word and CLASS_TERMS[allergy].search(quote))
    (_, name), *classes = terms_for(allergy)
    return bool(word and (name.search(quote) or any(p.search(quote, word.end()) for _, p in classes)))


def allergy_agent(case):
    for drug in case.drugs:
        for allergy in case.allergies:
            subjects = tuple(sorted({drug, allergy}))
            hits = [Finding("allergy", "allergy", subjects, "monitor" if re.search(r"\bcaution should", q, re.I) else "contraindicated",
                            drug, s, q, allergy)
                    for pattern in ([CLASS_TERMS[allergy]] if allergy in CLASS_TERMS else [p for _, p in terms_for(allergy)])
                    for s, q in labels.search(drug, ["contraindications"], pattern) if _allergy_quote(allergy, q)]
            if hits:
                yield _best(hits)
            elif allergy == drug or allergy in CLASSES.get(drug, []):
                # Some labels say only "hypersensitivity to any component", and aspirin has no label here.
                yield Finding("allergy", "allergy", subjects, "avoid", matched=allergy)


_KIDNEY = r"(?:\be?GFR|glomerular filtration rate|creatinine clearance|\bCrCl|\bCL ?(?:cr(?:of)?|er))"
THRESHOLD = re.compile(_KIDNEY + r"[^.;]{0,60}?(below|less than|under|<|≤)\s*(or equal to\s*)?(\d{2,3})", re.I)
# "15 to 29 mL/min". The lookahead skips a clarithromycin row that applies only with certain HIV medicines.
RANGE = re.compile(r"\b(\d{1,2})\s*(?:to|and|-|–)\s*(\d{2}) mL/min(?!\) taking concomitant)", re.I)
# Words instead of a number. FDA counts "severe" as below 30 mL/min (Table 1, https://www.fda.gov/media/78573/download).
# Only NSAID labels here say "advanced", with no number. Advanced CKD commonly means below 30
# (Hazzan 2016, https://doi.org/10.1053/j.ackd.2016.04.005), and KDIGO 2012 says to avoid NSAIDs below 30
# (Table 32, page 103, https://kdigo.org/wp-content/uploads/2017/02/KDIGO_2012_CKD_GL.pdf).
WORDING = re.compile(r"\b(?:severe|advanced) (?:renal|kidney) (?:impairment|insufficiency|dysfunction|disease|failure)", re.I)


def kidney_number(quote, egfr):
    """Does the quote give a kidney-function number that this eGFR falls under? Below a range still counts, because
    dropping a warning for "30 to 50" at eGFR 10 would look like an all-clear. range_note() says so."""
    return _under_threshold(quote, egfr) or any(egfr < int(top) + 1 for _, top in RANGE.findall(quote))


def _under_threshold(quote, egfr):
    return any(egfr < int(n) or (egfr == int(n) and (sign == "≤" or equal)) for sign, equal, n in THRESHOLD.findall(quote))


def range_note(quote, egfr):
    """A sentence for the reader when the quote's kidney advice is only for higher eGFR values than this one."""
    ranges = sorted((int(low), int(top)) for low, top in RANGE.findall(quote) if egfr < int(top) + 1)
    if not ranges or egfr >= ranges[0][0] or _under_threshold(quote, egfr):
        return ""
    low, top = ranges[0]
    return (f"This label text covers {low} to {top} mL/min. eGFR {egfr:g} is below that, "
            "so do not use its dose for this patient. Check the full label.")


def kidney_wording(quote, egfr):
    return egfr < 30 and bool(WORDING.search(quote))


def renal_agent(case):
    if case.egfr is None:
        return
    pattern = re.compile("|".join(p.pattern for p in (THRESHOLD, RANGE, WORDING)), re.I)
    for drug in case.drugs:
        hits = []
        for s, q in labels.search(drug, ["contraindications", "boxed_warning", "dosage_and_administration",
                                         "warnings_and_cautions", "warnings"], pattern):
            part = labels.clause(q, pattern)
            if s not in ("contraindications", "boxed_warning") and (kidney_number(part, case.egfr) or kidney_wording(part, case.egfr)):
                q = part
            number = kidney_number(q, case.egfr)
            if number or kidney_wording(q, case.egfr):
                sev = severity(s, q)
                hits.append(Finding("renal", "renal", (drug,), "adjust" if number and sev == "monitor" else sev,
                                    drug, s, q, "renal function"))
        if hits:  # advice that covers this patient comes first, and a number is clearer evidence than a word
            yield max(hits, key=lambda f: (SEVERITY.index(f.severity), not range_note(f.quote, case.egfr),
                                           kidney_number(f.quote, case.egfr), -len(f.quote)))


def duplicate_agent(case):
    for d in case.repeated:
        yield Finding("duplicate", "duplicate", (d,), "avoid", matched=d)
    for a, b in combinations(sorted(case.drugs), 2):
        for c in sorted(THERAPEUTIC & set(CLASSES.get(a, [])) & set(CLASSES.get(b, []))):
            yield Finding("duplicate", "duplicate", (a, b), "avoid", matched=c)


def route(case):
    """Call only the specialists this case needs, as MDAgents does by complexity."""
    team = []
    if len(case.drugs) > 1:
        team.append(interaction_agent)
    if len(case.drugs) > 1 or case.repeated:
        team.append(duplicate_agent)
    if case.conditions:
        team.append(condition_agent)
    if case.allergies:
        team.append(allergy_agent)
    if case.egfr is not None:
        team.append(renal_agent)
    return team


def verify(finding, case=None):
    """Return a rejection reason, or None. Trusts nothing the proposing agent said."""
    f = finding
    if f.kind == "duplicate" and len(f.subjects) == 1:
        return None if case and f.subjects[0] in case.repeated and f.matched == f.subjects[0] else "drug is not listed twice"
    if f.kind == "duplicate":
        shared = set(CLASSES.get(f.subjects[0], [])) & set(CLASSES.get(f.subjects[-1], []))
        return None if f.matched in shared else "drugs do not share that class"
    if f.kind == "allergy" and not f.quote:  # rests on the class table, like a duplicate
        same = any({d, f.matched} == set(f.subjects) and f.matched in (d, *CLASSES.get(d, [])) for d in f.subjects)
        return None if same else "drug is not in that class"
    if f.label_drug not in f.subjects:
        return "quote is not from the label of a drug in this finding"
    if len(f.quote) < labels.MIN_QUOTE or f.quote not in labels.load()[f.label_drug]["sections"].get(f.section, ""):
        return "quote is not in the cited label section"
    if labels.negated(f.label_drug, f.section, f.quote):
        return "quote reports no effect or says to keep taking the drug"
    others = [s for s in f.subjects if s != f.label_drug] or [f.label_drug]
    if f.kind == "renal":
        if case is None or case.egfr is None:
            return "no eGFR was given"
        ok = kidney_number(f.quote, case.egfr) or kidney_wording(f.quote, case.egfr)
        return None if ok else "quote gives no kidney limit that this eGFR falls under"
    if f.kind == "interaction":
        ok = any(p.search(f.quote) for o in others for _, p in terms_for(o))
    elif f.kind == "allergy":
        ok = any(_allergy_quote(o, f.quote) for o in others)
    else:
        if _other_ingredient(f.label_drug, f.section, f.quote):
            return "quote is about another ingredient of the combination product"
        named = [CONDITIONS[o] for o in others if o in CONDITIONS and CONDITIONS[o].search(f.quote)]
        if named and not any(_warns(f.section, f.quote, c) for c in named):
            return "quote mentions the condition but does not warn about it"
        ok = bool(named)
    return None if ok else "quote does not mention the other drug, class or condition"


def _nothing_found(case, keys):
    """Every label search that ended without a finding, so that silence about one drug is visible next to a warning about
    another. Duplicates are not listed: they come from the class table, not from a label."""
    asked = [(f"{a} + {b} interaction", ("interaction", a, b)) for a, b in combinations(sorted(case.drugs), 2)]
    for d in case.drugs:
        asked += [(f"{d} + {c}", ("condition", *sorted((d, c)))) for c in case.conditions]
        asked += [(f"{d} + {a} allergy", ("allergy", *sorted({d, a}))) for a in case.allergies]
        if case.egfr is not None:
            asked.append((f"{d} + eGFR {case.egfr:g}", ("renal", d)))
    return [name for name, key in asked if key not in keys]


def review(case, llm=None):
    """Run the swarm. `llm` is an optional extra agent: a callable taking a Case, returning Findings."""
    team = route(case)
    proposals = [f for agent in team for f in agent(case)]
    if llm:
        proposals += llm(case)
    accepted, rejected = {}, []
    for f in proposals:
        reason = verify(f, case)
        if reason:
            rejected.append({**f.to_dict(), "reason": reason})
        elif f.key not in accepted or SEVERITY.index(f.severity) > SEVERITY.index(accepted[f.key].severity):
            accepted[f.key] = f
    for f in accepted.values():
        f.note = range_note(f.quote, case.egfr) if f.kind == "renal" else ""
    findings = sorted(accepted.values(), key=lambda f: -SEVERITY.index(f.severity))
    return {"agents": [a.__name__ for a in team] + (["llm_agent"] if llm else []),
            "findings": findings, "rejected": rejected,
            "nothing_found": _nothing_found(case, set(accepted)), "note": NOTE,
            "no_label": [d for d in case.drugs if not labels.load()[d]["sections"]]}
