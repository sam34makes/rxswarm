import argparse
import json

from .agents import Case, review


def main():
    p = argparse.ArgumentParser(prog="rxswarm")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check a medication list")
    c.add_argument("drugs", nargs="+")
    c.add_argument("--condition", action="append", default=[])
    c.add_argument("--allergy", action="append", default=[])
    c.add_argument("--egfr", type=float)
    c.add_argument("--pregnant", action="store_true")
    c.add_argument("--llm", action="store_true", help="add the Claude agent (sends the case to the Claude API)")
    c.add_argument("--json", action="store_true")
    s = sub.add_parser("swarm", help="run the swarm learning experiment")
    s.add_argument("--rounds", type=int, default=15)
    e = sub.add_parser("export", help="write fine-tuning JSONL")
    e.add_argument("out")
    v = sub.add_parser("eval", help="score the agents on the test cases")
    v.add_argument("--split", choices=["dev", "test", "holdout"], default="holdout")
    v.add_argument("--llm", action="store_true")
    a = p.parse_args()

    if a.cmd == "swarm":
        from .swarm import experiment
        return print(json.dumps(experiment(a.rounds), indent=2))
    if a.cmd == "export":
        from .export import export
        return print(json.dumps(export(a.out), indent=2))
    llm = None
    if a.llm:
        from .llm import llm_agent as llm
    if a.cmd == "eval":
        from .evaluate import evaluate
        return print(json.dumps(evaluate(a.split, llm), indent=2))
    try:
        case = Case(a.drugs, a.condition, a.allergy, a.egfr, a.pregnant)
    except ValueError as err:
        p.error(str(err))
    result = review(case, llm)
    if a.json:
        return print(json.dumps({**result, "findings": [f.to_dict() for f in result["findings"]]}, indent=2))
    print("Agents used:", ", ".join(result["agents"]) or "none")
    for f in result["findings"]:
        print(f"\n[{f.severity.upper()}] {f.kind}: {' + '.join(f.subjects)}")
        basis = "same drug" if f.matched in f.subjects and len(f.subjects) == 1 else "same class"
        print(f'  {f.label_drug} label, {f.section}: "{f.quote}"' if f.quote else f"  {basis}: {f.matched}")
        if f.note:
            print(f"  Note: {f.note}")
    if result["no_label"]:
        print("\nNo usable label for:", ", ".join(result["no_label"]) + ". Only the other drugs' labels were searched.")
    if not result["agents"]:
        print("\nNothing was checked. Give at least two drugs, or add --condition, --allergy, --egfr or --pregnant.")
    if result["nothing_found"]:
        print("\nNo label evidence found for:", "; ".join(result["nothing_found"]) + ". This does not mean they are safe.")
    if result["rejected"]:
        print(f"\n{len(result['rejected'])} proposal(s) rejected by the verifier (use --json to see them).")
    print("\n" + result["note"])


if __name__ == "__main__":
    main()
