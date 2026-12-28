"""Optional LLM agent. It may propose findings; the same verifier decides whether they stand."""
import json

from . import labels
from .agents import RISK_SECTIONS, Finding, severity
from .knowledge import CONDITIONS

MODEL = "claude-opus-5-6"
SECTIONS = RISK_SECTIONS + ["dosage_and_administration"]
SYSTEM = """You review a medication list against FDA label text for a pharmacist.
Report interactions, conditions that rule a drug out, and kidney-function limits, including risks the \
labels only imply through a drug class or enzyme. Skip duplicate therapy and allergies; other agents cover them.
Every finding needs a quote copied character for character from one supplied section, and the quote must \
name the other drug, its class, or the condition. A finding without such a quote is discarded.
For an interaction, subjects are the two drugs; for a condition, the drug and the condition as given; \
for renal, the drug alone. Return an empty list when the labels support nothing."""
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["findings"],
    "properties": {"findings": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["kind", "subjects", "label_drug", "section", "quote"],
        "properties": {
            "kind": {"type": "string", "enum": ["interaction", "condition", "renal"]},
            "subjects": {"type": "array", "items": {"type": "string"}},
            "label_drug": {"type": "string"},
            "section": {"type": "string", "enum": SECTIONS},
            "quote": {"type": "string"}}}}}}


def _severity(f):
    about = [CONDITIONS[s] for s in f["subjects"] if s in CONDITIONS] if f["kind"] == "condition" else []
    return severity(f["section"], labels.clause(f["quote"], about[0]) if about else f["quote"])


def llm_agent(case, client=None):
    if client is None:
        import anthropic  # imported here so the rest of the package runs without the SDK
        client = anthropic.Anthropic()
    store = labels.load()
    excerpts = {d: {s: store[d]["sections"][s] for s in SECTIONS if s in store[d]["sections"]} for d in case.drugs}
    patient = {"drugs": case.drugs, "conditions": case.conditions, "egfr": case.egfr}
    response = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM,
        # If a safety classifier declines the request, the API retries it on another model.
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": json.dumps({"patient": patient, "labels": excerpts})}])
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"LLM agent returned no usable output: {response.stop_reason}")
    text = next(b.text for b in reversed(response.content) if b.type == "text")
    known = {*case.drugs, *case.conditions}
    return [Finding("llm", f["kind"], tuple(sorted(f["subjects"])), _severity(f),
                    f["label_drug"], f["section"], f["quote"], "llm")
            for f in json.loads(text)["findings"] if f["subjects"] and set(f["subjects"]) <= known]
