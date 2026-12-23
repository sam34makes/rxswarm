"""Score the agents on data/cases.json."""
import json
import pathlib

from .agents import Case, interaction_agent, review

CASES = pathlib.Path(__file__).parent.parent / "data" / "cases.json"


def evaluate(split, llm=None):
    rows = [c for c in json.loads(CASES.read_text()) if c["split"] == split]
    found = total = clean = false_alarms = name_found = pairs = 0
    misses = []
    for c in rows:
        case = Case(c["drugs"], c.get("conditions", []), c.get("allergies", []), c.get("egfr"), c.get("pregnant", False))
        got = {f.key for f in review(case, llm)["findings"]}
        want = {tuple(e) for e in c["expect"]}
        if not want:
            clean += 1
            false_alarms += bool(got)
            if got:
                misses.append((c["id"], "false alarm", sorted(got)))
            continue
        total += len(want)
        found += len(want & got)
        if want - got:
            misses.append((c["id"], "missed", sorted(want - got)))
        wanted = {w for w in want if w[0] == "interaction"}
        pairs += len(wanted)
        name_found += len(wanted & {f.key for f in interaction_agent(case, use_classes=False)})
    return {"problems_found": f"{found}/{total}", "false_alarms_on_clean_cases": f"{false_alarms}/{clean}",
            "interactions_found_by_drug_name_only": f"{name_found}/{pairs}", "errors": misses}
