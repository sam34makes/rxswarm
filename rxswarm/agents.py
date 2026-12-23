"""The specialist agents, the verifier and the coordinator that runs them."""
import re
from dataclasses import asdict, dataclass, field
from itertools import combinations, permutations

from . import labels
from .knowledge import CLASS_TERMS, CLASSES, CONDITIONS, THERAPEUTIC, terms_for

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

    def __post_init__(self):
        self.drugs = list(dict.fromkeys(d.lower().strip() for d in self.drugs))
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

    @property
    def key(self):
        return (self.kind, *self.subjects)

    def to_dict(self):
        return asdict(self)


def severity(section, quote):
    if section not in ("contraindications", "boxed_warning") and quote[-1] not in ".;:)]":
        return "monitor"  # a cut from a flattened table, where the wording may belong to the next row
    if section == "contraindications" or re.search(r"\bcontraindicated\b|do not (?:co-?administer|use|take)", quote, re.I):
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
                if name in CLASSES.get(owner, []):
                    continue  # a label discussing its own class; duplicate_agent covers this
                for section, quote in labels.search(owner, RISK_SECTIONS, pattern):
                    if ALLERGY.search(quote):
                        continue  # "asthma after taking aspirin" is an allergy, not an interaction
                    hits.append(Finding("interaction", "interaction", (a, b), severity(section, quote),
                                        owner, section, quote, name))
        if hits:
            yield _best(hits)


def condition_agent(case):
    for drug in case.drugs:
        for c in case.conditions:
            hits = [Finding("condition", "condition", tuple(sorted((drug, c))), severity(s, q), drug, s, q, c)
                    for s, q in labels.search(drug, ["contraindications", "boxed_warning"], CONDITIONS[c])]
            if hits:
                yield _best(hits)


def allergy_agent(case):
    for drug in case.drugs:
        for allergy in case.allergies:
            pattern = CLASS_TERMS.get(allergy) or re.compile(rf"\b{re.escape(allergy)}\b", re.I)
            hits = [Finding("allergy", "allergy", tuple(sorted({drug, allergy})), "contraindicated", drug, s, q, allergy)
                    for s, q in labels.search(drug, ["contraindications"], pattern) if ALLERGY.search(q)]
            if hits:
                yield _best(hits)


THRESHOLD = re.compile(r"(?:eGFR|glomerular filtration rate|creatinine clearance|CrCl|CLcr)[^.;]{0,60}?"
                       r"(?:below|less than|under|<|≤)\s*(?:or equal to\s*)?(\d{2,3})", re.I)


def renal_agent(case):
    if case.egfr is None:
        return
    for drug in case.drugs:
        hits = []
        for s, q in labels.search(drug, ["contraindications", "boxed_warning", "dosage_and_administration",
                                         "warnings_and_cautions", "warnings"], THRESHOLD):
            limits = [int(m.group(1)) for m in THRESHOLD.finditer(q)]
            if any(case.egfr < n for n in limits):
                sev = severity(s, q)
                hits.append(Finding("renal", "renal", (drug,), "adjust" if sev == "monitor" else sev, drug, s, q, "renal function"))
        if hits:
            yield _best(hits)


def duplicate_agent(case):
    for a, b in combinations(sorted(case.drugs), 2):
        for c in sorted(THERAPEUTIC & set(CLASSES.get(a, [])) & set(CLASSES.get(b, []))):
            yield Finding("duplicate", "duplicate", (a, b), "avoid", matched=c)


def route(case):
    """Call only the specialists this case needs, as MDAgents does by complexity."""
    team = []
    if len(case.drugs) > 1:
        team += [interaction_agent, duplicate_agent]
    if case.conditions:
        team.append(condition_agent)
    if case.allergies:
        team.append(allergy_agent)
    if case.egfr is not None:
        team.append(renal_agent)
    return team


def verify(finding):
    """Return a rejection reason, or None. Trusts nothing the proposing agent said."""
    f = finding
    if f.kind == "duplicate":
        shared = set(CLASSES.get(f.subjects[0], [])) & set(CLASSES.get(f.subjects[-1], []))
        return None if f.matched in shared else "drugs do not share that class"
    if f.label_drug not in f.subjects:
        return "quote is not from the label of a drug in this finding"
    if len(f.quote) < labels.MIN_QUOTE or f.quote not in labels.load()[f.label_drug]["sections"].get(f.section, ""):
        return "quote is not in the cited label section"
    if labels.NEGATED.search(f.quote):
        return "quote reports no effect"
    others = [s for s in f.subjects if s != f.label_drug] or [f.label_drug]
    if f.kind == "renal":
        ok = THRESHOLD.search(f.quote)
    elif f.kind == "interaction":
        ok = any(p.search(f.quote) for o in others for _, p in terms_for(o))
    else:
        ok = any((CONDITIONS.get(o) or CLASS_TERMS.get(o) or re.compile(re.escape(o), re.I)).search(f.quote) for o in others)
    return None if ok else "quote does not mention the other drug, class or condition"


def review(case, llm=None):
    """Run the swarm. `llm` is an optional extra agent: a callable taking a Case, returning Findings."""
    team = route(case)
    proposals = [f for agent in team for f in agent(case)]
    if llm:
        proposals += llm(case)
    accepted, rejected = {}, []
    for f in proposals:
        reason = verify(f)
        if reason:
            rejected.append({**f.to_dict(), "reason": reason})
        elif f.key not in accepted or SEVERITY.index(f.severity) > SEVERITY.index(accepted[f.key].severity):
            accepted[f.key] = f
    findings = sorted(accepted.values(), key=lambda f: -SEVERITY.index(f.severity))
    return {"agents": [a.__name__ for a in team] + (["llm_agent"] if llm else []),
            "findings": findings, "rejected": rejected,
            "no_label": [d for d in case.drugs if not labels.load()[d]["sections"]]}
