# RxSwarm

A team of small agents checks a medication list. Every label-based warning must quote the FDA label it came from, and a separate verifier throws out any quote that isn't really there.

The repo also has a swarm learning simulation, where pharmacies train a shared model without sharing records, and an exporter that turns verified findings into LLM training data.

> **Research and education only.** No pharmacist has reviewed this. Do not use it for patient care, and do not enter real patient data.

## Try it

```bash
git clone https://github.com/sam34makes/rxswarm && cd rxswarm
pip install -e .
python -m rxswarm check simvastatin clarithromycin --egfr 40
```

```
Agents used: interaction_agent, duplicate_agent, renal_agent

[CONTRAINDICATED] interaction: clarithromycin + simvastatin
  clarithromycin label, warnings_and_cautions: "The use of clarithromycin with lomitapide, simvastatin, ..."
```

Other options: `--condition asthma`, `--allergy penicillin`, `--pregnant`, `--json`. It covers 74 common drugs. A name it doesn't know is an error, never a silent pass.

## How it works

```
case → router → interaction, condition, allergy, kidney, duplicate agents ─┐
                (optional) LLM agent ──────────────────────────────────────┤
                                                                           ▼
                                                  verifier → findings with quotes
```

- **Router:** calls only the agents a case needs.
- **Agents:** search label text for the other drug's name, its class, or the enzyme it affects.
- **Verifier:** checks that the quote is in the cited section, names the right thing, and doesn't say "no effect". Duplicate-therapy warnings have no quote; they are checked against the class table.
- **LLM agent:** can suggest more findings, but goes through the same verifier.

[docs/RESEARCH.md](docs/RESEARCH.md) explains the papers behind these choices.

## Results

### Agents

| Case set | Problems found | False alarms on clean cases |
|---|---|---|
| dev (used for tuning) | 10/10 | 0/3 |
| test (read during an audit, then bugs fixed) | 24/24 | 0/8 |
| holdout (written after those fixes) | 20/20 | 0/11 |

Read these as a sanity check, not as accuracy. The cases are well-known textbook problems written by the AI that built the tool. On the holdout, searching by drug name alone found 11 of 13 interactions; adding classes found all 13.

The agents flag 836 of the 2,701 possible drug pairs (31%). Many of those are weak class-level matches, which would mean too many alerts in practice.

### Swarm learning

Four simulated pharmacies, each with different drugs, learn to tell which label section a sentence came from. Scores are macro-F1 on 18 drugs none of them saw.

| Training | Score |
|---|---|
| Each pharmacy alone | 0.61 to 0.76 |
| **Swarm (weights shared, records not)** | **0.77** |
| All data pooled | 0.84 |
| Swarm with one sabotaged peer, averaging | 0.15 |
| Swarm with one sabotaged peer, median | 0.69 |

The swarm helped three pharmacies a lot and barely beat the best one. It did not match pooling the data. One bad peer ruins plain averaging; the median limits the damage but doesn't remove it.

## Reproduce

```bash
python -m rxswarm eval --split holdout
python -m rxswarm swarm
python -m rxswarm export out/
pip install -e ".[dev]" && python -m pytest
python scripts/fetch_labels.py   # refresh the labels from openFDA; results may change
```

## Training data

`data/sft/` holds 763 training and 490 test conversations in chat format. No test drug appears in the training file. About a third of rows teach the model to say it found no evidence, without calling the combination safe.

The rows are machine-made, and each is marked `"reviewed_by_pharmacist": false`. Have a pharmacist review them before training anything that matters.

## Optional LLM agent

```bash
pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m rxswarm check tramadol fluoxetine --llm
```

This sends the case to the Claude API, which costs money and retains data for 30 days with the default model. It is tested with a fake client only; it has not been run against the live API, so there is no evidence yet that it improves results.

## Known limits

- One label per drug, US only. Labels leave out many interactions.
- Tables in the labels are flattened, so quotes from them can mix rows. Those are rated "monitor" at most unless they come from a contraindication or boxed warning.
- Aspirin has no usable label here, so only the other drug's label is searched. The tool says so.
- The kidney agent treats eGFR and creatinine clearance as the same number. They are not.
- The drug class table was written by hand and needs expert review.
- The swarm runs in one process. It has no networking, access control or encryption, and shared weights can still leak information about training data.

## License

Code is MIT. Label text is from [openFDA](https://open.fda.gov/license/) (CC0). FDA does not endorse this project.
