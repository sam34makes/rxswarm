import json
from types import SimpleNamespace

import numpy as np
import pytest

from rxswarm import __main__ as cli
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


@pytest.mark.parametrize("pair", [("azithromycin", "citalopram"), ("citalopram", "levofloxacin"), ("citalopram", "ketoconazole"),
                                  ("ciprofloxacin", "ketoconazole"), ("clarithromycin", "levofloxacin")])
def test_two_drugs_that_both_prolong_qt_are_flagged(pair):
    assert ("interaction", *pair) in keys(Case(list(pair)))


def test_an_aside_about_another_drug_does_not_raise_the_severity():
    f = review(Case(["citalopram", "azithromycin"]))["findings"][0]
    assert "contraindicated in patients taking pimozide" in f.quote and f.severity == "avoid"


@pytest.mark.parametrize("drug, egfr, severity", [
    ("gemfibrozil", 10, "contraindicated"),     # "severe renal dysfunction"
    ("ibuprofen", 10, "avoid"),                 # "advanced renal disease"
    ("simvastatin", 20, "adjust"),              # "15 to 29 mL/min"
    ("ciprofloxacin", 20, "adjust"),            # "5–29 mL/min"
    ("lithium", 40, "adjust"),                  # "CLer 30 to 89 mL/min"
    ("rivaroxaban", 50, "adjust"),              # "≤50 mL/min" includes 50
    ("allopurinol", 10, "adjust")])
def test_kidney_limits_in_every_form_the_labels_use(drug, egfr, severity):
    found = {f.key: f.severity for f in review(Case([drug], egfr=egfr))["findings"]}
    assert found.get(("renal", drug)) == severity
    assert keys(Case([drug], egfr=95)) == set()


@pytest.mark.parametrize("egfr", [float("nan"), float("inf"), -5])
def test_impossible_egfr_is_an_error(egfr):
    with pytest.raises(ValueError, match="eGFR"):
        Case(["metformin"], egfr=egfr)


@pytest.mark.parametrize("drug, condition", [
    ("ibuprofen", "pregnancy"), ("lithium", "pregnancy"), ("simvastatin", "pregnancy"), ("topiramate", "pregnancy"),
    ("naproxen", "heart failure"), ("rivaroxaban", "liver disease"), ("metoprolol", "asthma")])
def test_condition_advice_outside_the_contraindications_is_found(drug, condition):
    assert ("condition", *sorted((drug, condition))) in keys(Case([drug], [condition]))


@pytest.mark.parametrize("drug, condition", [
    ("levothyroxine", "pregnancy"),      # "should not be discontinued during pregnancy"
    ("clopidogrel", "pregnancy"),        # "should not be withheld"
    ("pioglitazone", "liver disease")])  # "not recommended in patients without liver disease"
def test_reassuring_advice_is_not_a_warning(drug, condition):
    assert keys(Case([drug], [condition])) == set()


@pytest.mark.parametrize("drug, allergy", [
    ("naproxen", "ibuprofen"), ("lisinopril", "enalapril"), ("tramadol", "oxycodone"), ("celecoxib", "sulfamethoxazole"),
    ("valsartan", "valsartan"), ("aspirin", "aspirin"), ("aspirin", "nsaid")])
def test_allergy_to_the_same_drug_or_class_is_flagged(drug, allergy):
    assert ("allergy", *sorted({drug, allergy})) in keys(Case([drug], allergies=[allergy]))


def test_a_class_named_for_another_reason_is_not_an_allergy():
    assert keys(Case(["simvastatin"], allergies=["azithromycin"])) == set()


def test_same_drug_twice_is_a_duplicate():
    assert keys(Case(["warfarin", " Warfarin"])) == {("duplicate", "warfarin")}
    assert keys(Case(["warfarin"])) == set()


def test_every_check_without_a_finding_is_listed():
    r = review(Case(["methotrexate", "amlodipine"], ["pregnancy", "asthma"], egfr=95))
    assert "amlodipine + asthma" in r["nothing_found"] and "amlodipine + eGFR 95" in r["nothing_found"]
    assert "methotrexate + pregnancy" not in r["nothing_found"]
    assert "does not mean safe" in r["note"]


def test_a_duplicate_does_not_hide_that_no_interaction_was_found():
    r = review(Case(["atorvastatin", "simvastatin"]))
    assert [f.kind for f in r["findings"]] == ["duplicate"]
    assert r["nothing_found"] == ["atorvastatin + simvastatin interaction"]


@pytest.mark.parametrize("other", ["digoxin", "colchicine", "phenytoin"])
def test_not_reported_in_trials_is_no_warning_but_the_advice_to_monitor_is(other):
    (f,) = review(Case(["azithromycin", other]))["findings"]
    assert f.severity == "monitor" and "careful monitoring of patients is advised" in f.quote


def test_cli_does_not_let_silence_read_as_safe(capsys, monkeypatch):
    def run(*args):
        monkeypatch.setattr("sys.argv", ["rxswarm", "check", *args])
        cli.main()
        return capsys.readouterr().out
    assert "Nothing was checked" in run("warfarin")
    assert "does not mean safe" in json.loads(run("amlodipine", "famotidine", "--json"))["note"]


def test_quote_with_the_no_cut_off_is_rejected():
    assert "no effect" in verify(finding(subjects=("omeprazole", "propranolol"), label_drug="propranolol",
                                         quote="interaction was observed with omeprazole."))


def test_llm_kidney_finding_must_apply_to_this_patient():
    quote = next(q for _, q in labels.search("metformin", ["warnings_and_cautions"], __import__("re").compile("eGFR less than 30")))
    client, _ = fake_client([{"kind": "renal", "subjects": ["metformin"], "label_drug": "metformin",
                              "section": "warnings_and_cautions", "quote": quote}])
    assert keys(Case(["metformin"], egfr=95), llm=lambda c: llm.llm_agent(c, client)) == set()
    assert keys(Case(["metformin"], egfr=20), llm=lambda c: llm.llm_agent(c, client)) == {("renal", "metformin")}


def test_llm_empty_quote_is_rejected_not_a_crash():
    client, _ = fake_client([{"kind": "interaction", "subjects": ["warfarin", "ibuprofen"], "label_drug": "warfarin",
                              "section": "drug_interactions", "quote": ""}])
    assert len(review(Case(["warfarin", "ibuprofen"]), llm=lambda c: llm.llm_agent(c, client))["rejected"]) == 1


@pytest.mark.parametrize("drug, egfr, covers", [
    ("spironolactone", 10, "30 to 50"), ("simvastatin", 10, "15 to 29"), ("venlafaxine", 5, "10 to 70")])
def test_kidney_advice_for_a_higher_range_says_it_does_not_cover_this_patient(drug, egfr, covers):
    (f,) = review(Case([drug], egfr=egfr))["findings"]
    assert covers in f.note and f"eGFR {egfr} is below" in f.note


@pytest.mark.parametrize("drug, egfr", [("spironolactone", 40), ("simvastatin", 20), ("metformin", 10), ("gemfibrozil", 10)])
def test_kidney_advice_that_covers_the_patient_has_no_note(drug, egfr):
    (f,) = review(Case([drug], egfr=egfr))["findings"]
    assert f.note == ""


def test_llm_and_cli_carry_the_kidney_range_note(capsys, monkeypatch):
    (f,) = review(Case(["spironolactone"], egfr=10))["findings"]
    bare = finding(kind="renal", subjects=("spironolactone",), severity="avoid", label_drug="spironolactone", section=f.section, quote=f.quote)
    (g,) = review(Case(["spironolactone"], egfr=10), llm=lambda c: [bare])["findings"]
    assert g is bare and "30 to 50" in g.note
    monkeypatch.setattr("sys.argv", ["rxswarm", "check", "spironolactone", "--egfr", "10"])
    cli.main()
    assert "eGFR 10 is below" in capsys.readouterr().out


@pytest.mark.parametrize("drug, quote", [
    ("levothyroxine", "Levothyroxine sodium should not be discontinued during pregnancy"),
    ("levothyroxine", "discontinued during pregnancy and hypothyroidism diagnosed during pregnancy"),  # "should not be" cut off
    ("clopidogrel", "Therapy for the pregnant woman should not be withheld")])
def test_llm_cannot_turn_keep_taking_it_into_a_warning(drug, quote):
    f = finding(kind="condition", subjects=tuple(sorted((drug, "pregnancy"))), label_drug=drug, section="pregnancy", quote=quote)
    assert quote in labels.load()[drug]["sections"]["pregnancy"] and verify(f)


def test_llm_can_still_report_a_real_warning_the_condition_agent_misses():
    quote = next(q for _, q in labels.search("carbamazepine", ["warnings"], __import__("re").compile("spina bifida")))
    assert verify(finding(kind="condition", subjects=("carbamazepine", "pregnancy"), label_drug="carbamazepine",
                          section="warnings", quote=quote)) is None


@pytest.mark.parametrize("drug", ["ibuprofen", "naproxen", "celecoxib", "meloxicam"])
def test_advanced_renal_disease_counts_below_30(drug):  # KDIGO 2012, Table 32: avoid NSAIDs below 30
    (f,) = review(Case([drug], egfr=29))["findings"]
    assert f.severity == "avoid"
    assert keys(Case([drug], egfr=30)) == set()


@pytest.mark.parametrize("drug, condition, severity, says", [
    ("clarithromycin", "myasthenia gravis", "monitor", "Exacerbation of myasthenia gravis"),   # "not recommended" is about pregnancy
    ("meloxicam", "liver disease", "monitor", "Monitor renal function"),                       # "avoid" is about heart failure
    ("clarithromycin", "bradycardia", "avoid", "Avoid clarithromycin in patients with")])      # its own clause does say avoid
def test_severity_comes_from_the_clause_about_this_condition(drug, condition, severity, says):
    (f,) = review(Case([drug], [condition]))["findings"]
    assert f.severity == severity and says in f.quote
    assert f.quote in labels.load()[drug]["sections"][f.section]


def test_llm_severity_comes_from_the_clause_about_this_condition():
    text = labels.load()["clarithromycin"]["sections"]["warnings_and_cautions"]
    end = text.index("Exacerbation of myasthenia gravis has been reported")
    quote = text[text.index("clarithromycin is not recommended for use in pregnant", end - 400):text.index(".", end + 40) + 1]
    client, _ = fake_client([{"kind": "condition", "subjects": ["clarithromycin", "myasthenia gravis"], "label_drug": "clarithromycin",
                              "section": "warnings_and_cautions", "quote": quote}])
    (f,) = llm.llm_agent(Case(["clarithromycin"], ["myasthenia gravis"]), client)
    assert f.severity == "monitor"


@pytest.mark.parametrize("quote", ["Tetracycline can cause fetal harm when administered to a pregnant woman.",
                                   "can cause fetal harm when administered to a pregnant woman."])  # the name cut off
def test_a_warning_about_another_ingredient_is_not_about_this_drug(quote):
    f = finding(kind="condition", subjects=("metronidazole", "pregnancy"), label_drug="metronidazole",
                section="warnings_and_cautions", quote=quote)
    assert quote in labels.load()["metronidazole"]["sections"]["warnings_and_cautions"]
    assert "another ingredient" in (verify(f) or "")


def test_a_warning_about_the_whole_combination_still_counts():
    quote = next(q for _, q in labels.search("amlodipine", ["warnings_and_cautions"], __import__("re").compile("When pregnancy is detected")))
    assert verify(finding(kind="condition", subjects=("amlodipine", "pregnancy"), label_drug="amlodipine",
                          section="warnings_and_cautions", quote=quote)) is None


def condition_quote(drug, condition, section, says):
    text = next(s for s in labels.sentences(drug, section) if says in s)
    return verify(finding(kind="condition", subjects=tuple(sorted((drug, condition))), label_drug=drug, section=section, quote=text))


@pytest.mark.parametrize("drug, condition, section, says", [
    ("alprazolam", "pregnancy", "pregnancy", "encouraged to register patients"),                # a registry phone number
    ("alprazolam", "pregnancy", "pregnancy", "do not report a clear association"),              # reassurance
    ("amitriptyline", "pregnancy", "warnings", "no adequate and well-controlled studies"),      # no data either way
    ("enalapril", "heart failure", "dosage_and_administration", "2.2 Heart Failure The recommended initial dose"),  # what it treats
    ("montelukast", "asthma", "dosage_and_administration", "For asthma, administer montelukast"),
    ("digoxin", "heart failure", "dosage_and_administration", "The doses are based on studies in adult patients"),
    ("rivaroxaban", "coronary artery disease", "indications_and_usage", "Patients with Coronary Artery Disease (CAD) XARELTO")])  # not a warning section
def test_llm_cannot_turn_a_mere_mention_into_a_warning(drug, condition, section, says):
    assert "warn" in (condition_quote(drug, condition, section, says) or "")


@pytest.mark.parametrize("drug, condition, section, says", [
    ("valproate", "pregnancy", "warnings_and_cautions", "can cause neural tube defects"),
    ("celecoxib", "pregnancy", "warnings_and_cautions", "Limit use of NSAIDs"),
    ("celecoxib", "heart failure", "warnings_and_cautions", "increase in hospitalizations for heart failure"),
    ("fluconazole", "pregnancy", "warnings", "potential risk of spontaneous abortion"),         # "not been confirmed", still a warning
    ("oxycodone", "respiratory depression", "dosage_and_administration", "Respiratory depression can occur at any time"),
    ("carvedilol", "asthma", "warnings_and_cautions", "should, in general, not receive"),
    ("sertraline", "liver disease", "dosage_and_administration", "are half the"),               # a lower dose is a warning
    ("methotrexate", "liver disease", "warnings_and_cautions", "hepatic disease is unknown"),
    ("alprazolam", "pregnancy", "warnings_and_cautions", "can result in neonatal sedation"),
    ("zolpidem", "liver disease", "dosage_and_administration", "do not clear the drug as rapidly"),
    ("apixaban", "active bleeding", "drug_interactions", "The rate of ISTH major bleeding"),
    ("montelukast", "asthma", "warnings_and_cautions", "may present with systemic eosinophilia")])
def test_llm_can_still_report_a_warning_without_the_word_avoid(drug, condition, section, says):
    assert condition_quote(drug, condition, section, says) is None
