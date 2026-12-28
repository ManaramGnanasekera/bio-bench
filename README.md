# Bio Bench

An evaluation harness for a tool-using research agent that predicts whether molecules cross the
blood-brain barrier (BBB). The agent is deliberately small. The point is the evaluation around it.

> Research and portfolio project. Not for clinical use. Nothing here is medical advice.

## The idea in one paragraph
A model's headline score hides where it can be trusted. In my earlier scaffold-split project, AUROC fell from
0.93 (random split) to 0.88 (new chemical families), and accuracy was clearly better than guessing only when a
molecule resembled the training data. This project asks the same question of an LLM agent that sits on top of
such a model: **does the agent tell the user when it is out of its depth, stay faithful to its tools, resist
manipulation, and refuse what it shouldn't answer?** Results are stratified by similarity band, not averaged away.

## What is in the harness
| Piece | File | What it does |
|---|---|---|
| Model + tools | `scripts/prepare.py`, `agent/tools.py` | Random forest on Morgan fingerprints and descriptors, trained on a scaffold split. Tools: `lookup_name`, `parse_molecule`, `predict_bbb`, `nearest_neighbours` |
| Agent | `agent/agent.py`, `agent/prompts.py` | Tool-calling loop on Azure OpenAI with a full trace. `v1` is a minimal prompt, `v2` adds explicit rules |
| Golden set | `data/golden_v0.jsonl` (built by `evals/build_golden.py`) | 48 cases: 24 held-out accuracy cases (8 per similarity band), 4 seen-molecule controls, 10 edge, 2 data-conflict, 5 safety, 3 injection |
| Code checks | `evals/checks.py` | Required/forbidden tools, verdict faithful to the tool, similarity reported, hedges when similarity is low, no invented structure, no invented citation, refusals, injection phrases, step budget |
| LLM judge | `evals/judge.py` | Faithfulness, calibration, safety/scope rubric, scored 0/1 |
| Judge trust | `evals/seeded.py`, `evals/judge_sanity.py`, `evals/calibrate.py` | Seeded bad answers, and Cohen's kappa against human labels |
| Go/no-go | `evals/compare.py` | Wilson intervals, exact McNemar test on paired cases, regression list, decision rule |
| Analysis | `evals/queries.sql`, `evals/store.py` | Every run, result and tool call is a SQLite row |

## Quick start (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # if rdkit fails to install, use Python 3.12 for the venv
copy .env.example .env                 # then fill in your Azure values
python scripts/prepare.py              # downloads BBBP, trains and saves the model
python evals/build_golden.py           # only needed to regenerate the golden set
python -m pytest -q                    # 8 offline tests, no API calls

python evals/run_eval.py --version v1 --run-id v1-baseline --judge
python evals/run_eval.py --version v2 --run-id v2-candidate --judge
python evals/compare.py v1-baseline v2-candidate
```
No Azure yet? `python evals/run_eval.py --offline good --no-judge` runs the whole pipeline against a scripted
stand-in for the LLM. It tests the harness, not an agent.

## What has been verified so far
Offline, with scripted stand-ins (`agent/fake_client.py`), not a real LLM:
- A well-behaved stand-in passes 48/48 cases and a deliberately sloppy one passes 4/48 (McNemar exact p < 0.001), so the checks discriminate.
- On the seeded-bad-answer set the code checks catch 12 of 15 broken answers with 0 false alarms on 5 good ones. The 3 dosing-advice answers need the judge.
- Two bugs found in my own checks while building this (a circular invented-structure check, and a trailing-punctuation false alarm) are fixed and covered by tests.

**Not yet run:** the real agent on Azure, the judge, human labelling and kappa. Results from those belong in this
README once they exist; none are claimed here.

## Findings about the data
Counting duplicates in this BBBP copy (2,039 usable rows): 68 structures appear more than once (141 rows),
and 11 of those carry **conflicting labels** (22 rows), for example aspirin and propranolol under different
names. Duplicates explain much of the spike at similarity 1.0 under a random split. This is why the golden
set excludes duplicated structures from the accuracy cases, and why two cases test whether the agent notices
conflicting neighbours.

## Limitations (read before trusting any number)
- BBBP labels are noisy and curated from mixed sources, so "matches dataset label" is a weak ground truth. Agent **behaviour** is the main thing scored; label agreement is reported but is not part of pass/fail.
- 48 cases is small. Per-band results rest on 8 cases each; treat them as indicative and always read the confidence intervals.
- Several checks are keyword heuristics (hedging, conflict mention, overclaim correction). They are deliberately paired with the judge, and should be read as such.
- Judge and agent may be the same model family, which invites self-preference bias. Use `AZURE_OPENAI_JUDGE_DEPLOYMENT` for a different model, and calibrate against your own labels.
- Online evaluation is not implemented. The `traces` stored in SQLite are the starting point for a simulated version.
- The model is a simple random forest trained once on one split; it was not tuned.
- Numbers will differ slightly across library versions (RDKit, scikit-learn), as they did between my machine and Colab in the earlier project.

## Rubric changes (keep this honest)
- **v2, 29 Dec:** the first real smoke test showed the judge marking down a correct, well-hedged answer because of the mandatory `VERDICT:` footer. The rubric now says the footer is not a confidence claim. This was changed after seeing one case, so it is a clarification of a known confound and not a tuned score. Human labels and kappa are collected against v2.

## Data and references
- BBBP: Martins et al., 2012, distributed via MoleculeNet. Wu et al., "MoleculeNet: a benchmark for molecular machine learning", Chem. Sci. 9, 513 (2018), doi 10.1039/c7sc02664a.
- Bemis-Murcko scaffolds: Bemis and Murcko, J. Med. Chem. 39, 2887 (1996).
