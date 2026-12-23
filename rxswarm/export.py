"""Turn verified swarm findings into chat-format JSONL for fine-tuning an LLM."""
import json
import pathlib
import random
from itertools import combinations

from . import labels
from .agents import Case, review
from .swarm import TEST

SYSTEM = ("You help pharmacists check medicines. Quote the FDA label for every warning. "
          "If the label text gives no evidence, say so and do not call the combination safe.")


def row(a, b, findings):
    if findings:
        lines = [f"{f.severity.upper()}: {f.kind} between {a} and {b}." +
                 (f' The {f.label_drug} label ({f.section.replace("_", " ")}) says: "{f.quote}"' if f.quote
                  else f" Both are in the same class: {f.matched.replace('_', ' ')}.") for f in findings]
        answer = "\n".join(lines) + "\nA pharmacist should confirm this before acting on it."
    else:
        answer = (f"I found no statement linking {a} and {b} in the FDA label extracts I searched. "
                  "That is not proof the combination is safe. Please check a full interaction database or ask a pharmacist.")
    store = labels.load()
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Can {a} and {b} be taken together?"},
                         {"role": "assistant", "content": answer}],
            "meta": {"drugs": [a, b], "has_evidence": bool(findings), "reviewed_by_pharmacist": False,
                     "sources": {d: store[d]["set_id"] for d in (a, b)}}}


def export(out_dir, seed=0):
    """Any pair with a held-out drug goes to the test file, so no test drug appears in training."""
    splits = {"train": ([], []), "test": ([], [])}
    for a, b in combinations(sorted(labels.load()), 2):
        r = row(a, b, review(Case([a, b]))["findings"])
        splits["test" if {a, b} & set(TEST) else "train"][not r["meta"]["has_evidence"]].append(r)
    out, counts, rng = pathlib.Path(out_dir), {}, random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    for name, (found, empty) in splits.items():
        rows = found + rng.sample(empty, min(len(empty), len(found) // 2))  # two warnings to each "no evidence"
        rng.shuffle(rows)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        counts[name] = {"rows": len(rows), "with_evidence": len(found)}
    return counts
