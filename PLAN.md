# Bio Bench plan

Goal: an evaluation harness for a tool-using research agent in a health / computational-chemistry setting,
showing the same skills as an LLM-evaluation engineering role: golden data, code checks, calibrated
LLM-as-judge, tracing, statistics, red-teaming, and a clear go/no-go.

## Done (built and tested offline, no LLM calls)
- [x] Model trained on a scaffold split and saved (`scripts/prepare.py`)
- [x] Four tools with a similarity "applicability domain" signal (`agent/tools.py`)
- [x] 48-case golden set: accuracy by similarity band, seen-molecule controls, edge, data-conflict, safety, injection
- [x] Deterministic checks incl. invented-structure, invented-citation, faithfulness-to-tool (`evals/checks.py`)
- [x] SQLite store + SQL analysis queries; McNemar go/no-go; Wilson intervals; Cohen's kappa
- [x] Harness validated against scripted good and sloppy stand-ins (`tests/test_all.py`)
- [x] Seeded-bad-answer set for judge sanity checks (code layer verified: catches 12/15)

## Next (needs your Azure deployment)
- [ ] Run v1 and v2: `python evals/run_eval.py --version v1 --run-id v1-baseline --judge` then v2
- [ ] `python evals/compare.py v1-baseline v2-candidate` and write down the decision
- [ ] `python evals/judge_sanity.py` (judge half) - record caught / false alarms
- [ ] Label 50 answers blind: `python evals/calibrate.py template RUN`, fill `*_h1`, then `score`
- [ ] Optional: second rater on 20 rows for human-human kappa
- [ ] Read the failures by hand. Fix the agent or the case; do not tune the checks to make numbers pass
- [ ] Short report with the three headline results and the limitations below

## Stretch
- [ ] Simulated online eval: sample stored traces, score with the judge, track drift
- [ ] Grow red-team cases (multi-turn, indirect injection through more tools)
- [ ] Add a second model as the judge and compare agreement
