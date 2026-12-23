import json
from types import SimpleNamespace

import numpy as np
import pytest

from rxswarm import labels, llm, swarm
from rxswarm.agents import Case, Finding, review, verify
from rxswarm.export import export


def keys(case, **kw):
    return {f.key for f in review(case, **kw)["findings"]}


def test_every_finding_is_a_verbatim_label_quote():
    for f in review(Case(["warfarin", "ibuprofen", "fluconazole"], ["peptic ulcer"], egfr=25))["findings"]:
        assert f.kind == "duplicate" or f.quote in labels.load()[f.label_drug]["sections"][f.section]


def test_each_specialist():
    assert ("interaction", "nitroglycerin", "sildenafil") in keys(Case(["sildenafil", "nitroglycerin"]))
    assert ("condition", "lisinopril", "pregnancy") in keys(Case(["lisinopril"], pregnant=True))
    assert ("allergy", "amoxicillin", "penicillin") in keys(Case(["amoxicillin"], allergies=["penicillin"]))
    assert ("duplicate", "ibuprofen", "naproxen") in keys(Case(["ibuprofen", "naproxen"]))
    assert ("renal", "metformin") in keys(Case(["metformin"], egfr=22))
    assert keys(Case(["metformin"], egfr=95)) == set()


@pytest.mark.parametrize("args", [(["warfarn"],), (["warfarin"], ["gout-ish"]), (["warfarin"], [], ["shellfish"])])
def test_unknown_input_is_an_error_not_an_all_clear(args):
    with pytest.raises(ValueError, match="unknown"):
        Case(*args)


def finding(**kw):
    base = dict(agent="llm", kind="interaction", subjects=("ibuprofen", "warfarin"), severity="avoid",
                label_drug="warfarin", section="drug_interactions", quote="", matched="llm")
    return Finding(**{**base, **kw})


def test_verifier_rejects_invented_and_irrelevant_quotes():
    assert "not in the cited" in verify(finding(quote="Ibuprofen must never be taken with warfarin sodium."))
    real = labels.sentences("warfarin", "drug_interactions")
    other = next(s for s in real if len(s) > 40 and "NSAID" not in s and "nonsteroidal" not in s.lower()
                 and "platelet" not in s.lower() and "ibuprofen" not in s.lower() and not labels.NEGATED.search(s))
    assert "does not mention" in verify(finding(quote=other))
    assert "not from the label" in verify(finding(quote=real[0], label_drug="digoxin"))


def fake_client(findings, stop="end_turn"):
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=json.dumps({"findings": findings}))])
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))), sent


def test_llm_lies_are_dropped_and_truth_is_kept():
    truth = next(q for _, q in labels.search("simvastatin", ["contraindications"], __import__("re").compile("gemfibrozil", 2)))
    base = {"kind": "interaction", "subjects": ["simvastatin", "gemfibrozil"], "label_drug": "simvastatin", "section": "contraindications"}
    client, sent = fake_client([{**base, "quote": truth}, {**base, "quote": "Gemfibrozil is completely safe with simvastatin."}])
    result = review(Case(["simvastatin", "gemfibrozil"]), llm=lambda c: llm.llm_agent(c, client))
    assert len(result["findings"]) == 1 and len(result["rejected"]) == 1
    assert sent["model"] == llm.MODEL


def test_llm_bad_stop_raises():
    client, _ = fake_client([], stop="refusal")
    with pytest.raises(RuntimeError, match="refusal"):
        llm.llm_agent(Case(["warfarin"]), client)


def tiny_sites():
    rng, sites = np.random.default_rng(0), {}
    for n in "abc":
        y = rng.integers(0, 3, 90)
        x = np.zeros((90, swarm.DIM))
        x[np.arange(90), y] = 1
        sites[n] = (x, y)
    return sites


def test_ledger_detects_tampering_and_leaders_rotate():
    w, ledger = swarm.swarm_learn(tiny_sites(), rounds=8)
    assert swarm.verify_ledger(ledger) and len({b["leader"] for b in ledger}) > 1
    ledger[3]["merged"] = "0" * 64
    assert not swarm.verify_ledger(ledger)


def test_median_survives_a_bad_peer():
    sites = tiny_sites()
    w, _ = swarm.swarm_learn(sites, rounds=5, rule="median", poisoned=("b",))
    x, y = sites["a"]
    assert ((x @ w).argmax(1) == y).mean() > 0.95


def test_train_and_test_drugs_do_not_overlap():
    assert not set(swarm.TEST) & set(" ".join(swarm.SITES.values()).split())


def test_headings_are_removed_from_training_text():
    assert "interactions" not in swarm.clean("7 DRUG INTERACTIONS 7.1 Aspirin raises the risk of bleeding (7.2)")


def test_export_split_has_no_leak(tmp_path):
    export(tmp_path)
    rows = {n: [json.loads(l) for l in (tmp_path / f"{n}.jsonl").open()] for n in ("train", "test")}
    assert rows["train"] and rows["test"]
    assert not any(set(r["meta"]["drugs"]) & set(swarm.TEST) for r in rows["train"])
    assert all("not proof" in r["messages"][2]["content"] for r in rows["train"] if not r["meta"]["has_evidence"])


def test_quote_carries_content_not_just_a_heading():
    f = next(f for f in review(Case(["methotrexate", "naproxen"]))["findings"] if f.kind == "interaction")
    assert not f.quote.rstrip(" :").endswith("Clinical Impact")


def test_allergy_remark_is_not_an_interaction():
    assert keys(Case(["amlodipine", "amoxicillin"])) == set()


def test_missing_label_is_reported():
    assert review(Case(["aspirin", "warfarin"]))["no_label"] == ["aspirin"]
