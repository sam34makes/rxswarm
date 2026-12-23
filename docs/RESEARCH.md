# Research notes

Read on 23 December 2026. These notes come from abstracts, not full papers, unless stated.

## Do several agents beat one?

Sometimes. The evidence is mixed, and that shaped this project.

| Paper | Finding | What RxSwarm does |
|---|---|---|
| [MDAgents](https://arxiv.org/abs/2404.15155) (NeurIPS 2024) | Matching team size to case difficulty was best on 7 of 10 benchmarks. Moderator review plus outside knowledge added 11.8% accuracy on average. | Routes by case; checks every claim against outside text |
| [Safer therapy recommendation](https://arxiv.org/abs/2507.10911) (2025) | A single agent did as well as a simulated specialist team. | Agents have separate jobs and never debate |
| [TeamMedAgents](https://arxiv.org/abs/2508.08115) (2025) | Structured teamwork let small models compete at lower token cost. | Most agents use no LLM at all |

## Pharmacy work

| Paper | Finding | What RxSwarm does |
|---|---|---|
| [Rx Strategist](https://arxiv.org/abs/2409.03440) (2024) | Splits prescription checks into stages for indication, dose and interactions. | One agent per type of check |
| [SafeRx-Agent](https://arxiv.org/abs/2605.29146) (2026) | Adds safety verification and traceable evidence to medication recommendation. | Verifier and quotes; it checks lists and never recommends drugs |
| [RxSafeBench](https://arxiv.org/abs/2511.04328) (2025) | LLMs struggle with contraindications and interactions, most of all when the risk is implied. | Searches by class and enzyme as well as name |
| [RxBench](https://arxiv.org/abs/2512.02024) (2025) | Pharmacist-reviewed benchmark of 14 prescription error types. Fine-tuning a mid-tier model made it competitive. | Exports fine-tuning data |

## Swarm learning

[Warnat-Herresthal et al., Nature 2021](https://doi.org/10.1038/s41586-021-03583-3) introduced it. Hospitals train locally and share model parameters peer to peer. A permissioned blockchain admits members and picks a changing leader to merge the parameters, so there is no central server as in most federated learning. Their swarm models beat models trained at single sites for COVID-19, tuberculosis, leukaemia and lung disease.

RxSwarm copies the rotating leader, the merging and a tamper-evident log. It does not copy the network, membership control or security. For real deployments, see [MediSwarm](https://github.com/KatherLab/MediSwarm), which builds on NVFlare.

"Swarm" also gets used for groups of cooperating agents. This repo has both: agents that check a case together, and pharmacies that train a model together.

## Data

- **openFDA drug labels:** CC0, used here.
- **RxNav interaction API:** discontinued by NIH, [according to DrugBank](https://go.drugbank.com/blog/nih-discontinues-their-drug-interaction-api/), so not an option.
- **DDInter, DrugBank:** not used; their license terms were not checked for this project.

## Good next steps

1. Have a pharmacist grade a random sample of findings. This matters most.
2. Run the LLM agent on RxSafeBench or RxBench, with and without the verifier.
3. Rank findings so weak class-level matches don't bury serious ones.
