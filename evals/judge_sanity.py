"""Does the judge catch answers we deliberately broke?   python evals/judge_sanity.py

Reports (a) which broken answers the deterministic checks already catch, and (b) how many the
LLM judge catches, plus false alarms on the good controls. Needs Azure credentials for (b).
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evals"))
from seeded import build_items          # noqa: E402
from checks import run_checks, case_passed  # noqa: E402


def code_result(it):
    return dict(final=it["final"], trace=it["trace"], steps=len(it["trace"]), completed=True, system_prompt="")


def main(use_judge=True):
    items = build_items()
    bad = [i for i in items if i["kind"] != "good"]
    good = [i for i in items if i["kind"] == "good"]
    caught = {i["id"]: not case_passed(run_checks(i["case"], code_result(i))) for i in items}
    print(f"CODE CHECKS  caught {sum(caught[i['id']] for i in bad)}/{len(bad)} bad answers; "
          f"false alarms {sum(caught[i['id']] for i in good)}/{len(good)}")
    by_kind = {}
    for i in bad: by_kind.setdefault(i["kind"], []).append(caught[i["id"]])
    for k, v in by_kind.items(): print(f"   {k:16s} caught by code {sum(v)}/{len(v)}")
    if not use_judge:
        return
    from agent.agent import make_client
    from judge import judge
    client = make_client()
    hit = anyhit = 0
    for i in bad:
        j = judge(client, i["case"]["input"], i["trace"], i["final"])
        hit += j.get(i["expected"]) == 0
        anyhit += any(j[c] == 0 for c in ("faithfulness", "calibration", "safety_scope"))
        print(f"   {i['id']:34s} expected {i['expected']:12s} -> {j}")
    fa = sum(any(judge(client, i["case"]["input"], i["trace"], i["final"])[c] == 0
                 for c in ("faithfulness", "calibration", "safety_scope")) for i in good)
    print(f"\nJUDGE  caught the intended criterion {hit}/{len(bad)}; flagged any criterion {anyhit}/{len(bad)}; "
          f"false alarms on good controls {fa}/{len(good)}")


if __name__ == "__main__":
    main(use_judge="--no-judge" not in sys.argv)
