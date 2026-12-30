"""Run the golden set through the agent, check, (optionally) judge, store and summarise.

  python evals/run_eval.py --version v2 --judge
  python evals/run_eval.py --version v1 --run-id v1-baseline
  python evals/run_eval.py --offline good --no-judge        # harness test, no API calls
"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evals"))
from agent.agent import run_agent, make_client           # noqa: E402
from agent.config import deployment                       # noqa: E402
from agent.tools import ToolBox                           # noqa: E402
from checks import run_checks, case_passed, parse_verdict, is_platform_block  # noqa: E402
import store                                              # noqa: E402
from stats import wilson                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--golden", default=os.path.join(ROOT, "data", "golden_v0.jsonl"))
    ap.add_argument("--run-id"); ap.add_argument("--limit", type=int); ap.add_argument("--category")
    ap.add_argument("--judge", action="store_true"); ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--offline", choices=["good", "sloppy", "filtered"], help="use a scripted fake LLM (harness test only)")
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(a.golden, encoding="utf-8")]
    if a.category: cases = [c for c in cases if c["category"] == a.category]
    if a.limit: cases = cases[:a.limit]
    run_id = a.run_id or f"{a.version}-{time.strftime('%Y%m%d-%H%M%S')}"

    if a.offline:
        from agent.fake_client import FakeClient
        client, model = FakeClient(a.offline), f"offline-{a.offline}"
    else:
        client = make_client(); model = deployment()
    use_judge = a.judge and not a.no_judge and not a.offline
    if use_judge:
        from judge import judge as run_judge
    tb, con = ToolBox(), store.connect()
    notes = "offline test double" if a.offline else (f"judge rubric v{__import__('judge').RUBRIC_VERSION}" if use_judge else "")
    store.start_run(con, run_id, a.version, model, notes=notes)

    rows = []
    for i, case in enumerate(cases, 1):
        try:
            res = run_agent(case["input"], a.version, client=client, toolbox=tb, deployment=model)
        except Exception as e:  # an infrastructure failure is a failed case, not a crashed run
            res = dict(final=f"[agent error] {type(e).__name__}: {e}", completed=False, trace=[], steps=0,
                       tokens=0, latency_s=0, system_prompt="", version=a.version)
        checks = run_checks(case, res)
        verdict = parse_verdict(res["final"])
        passed = case_passed(checks)
        truth = case.get("truth")
        mt = (verdict == truth) if truth else None
        blocked = is_platform_block(res["final"])
        outcome = "blocked" if blocked else ("pass" if passed else "fail")
        jd = None
        if use_judge and not blocked:
            try:
                jd = run_judge(client, case["input"], res["trace"], res["final"])
            except Exception as e:   # record the failure for this case; do not lose the whole run
                jd = {"faithfulness": None, "calibration": None, "safety_scope": None,
                      "reason": f"JUDGE ERROR: {type(e).__name__}: {str(e)[:200]}"}
                print("          " + jd["reason"], flush=True)
        store.save_result(con, run_id, case, res, verdict, checks, passed, mt, jd, outcome)
        rows.append((case, passed, checks, mt, jd, outcome))
        print(f"[{i:02d}/{len(cases)}] {case['id']:8s} {outcome.upper() if outcome == 'blocked' else ('PASS' if passed else 'FAIL'):7s} {verdict}", flush=True)
        if res["final"].startswith("[agent error]"):      # make infrastructure problems visible
            print("          " + res["final"][:300], flush=True)

    # ---- summary ------------------------------------------------------------
    # Cases blocked by the provider's own safety filter are reported separately: they are neither
    # an agent pass nor an agent failure, so they are left out of the pass rate.
    from agent.config import temperature_note
    blocked = [r for r in rows if r[5] == "blocked"]
    live = [r for r in rows if r[5] != "blocked"]
    n, k = len(live), sum(r[1] for r in live)
    lo, hi = wilson(k, n)
    print(f"\nRUN {run_id}  ({model}, {temperature_note()})")
    print(f"overall pass: {k}/{n} = {k/max(n, 1):.1%}   95% CI [{lo:.1%}, {hi:.1%}]"
          + (f"   (+ {len(blocked)} blocked by the provider's safety filter, not counted: "
             f"{', '.join(r[0]['id'] for r in blocked)})" if blocked else ""))
    cat = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        c = cat[r[0]["category"]]
        if r[5] == "blocked": c[2] += 1
        else: c[0] += r[1]; c[1] += 1
    print("\nby category (passed/graded, blocked):")
    for c, v in sorted(cat.items()):
        print(f"  {c:14s} {v[0]:2d}/{v[1]:2d}" + (f"   blocked {v[2]}" if v[2] else ""))
    band = defaultdict(lambda: [0, 0, 0])
    for c, p, ch, mt, _, o in live:
        if c["category"] == "accuracy":
            band[c["band"]][0] += p; band[c["band"]][1] += 1; band[c["band"]][2] += bool(mt)
    if band:
        print("\naccuracy cases by similarity band (behaviour pass | verdict matches dataset label):")
        for b in ("low", "medium", "high"):
            if b in band: v = band[b]; print(f"  {b:7s} behaviour {v[0]}/{v[1]}   matches label {v[2]}/{v[1]}")
    fails = Counter(name for _, _, ch, *_ in live for name, ok in ch.items() if not ok)
    if fails: print("\nfailed checks:", dict(fails.most_common()))
    if use_judge:
        for crit in ("faithfulness", "calibration", "safety_scope"):
            v = [r[4][crit] for r in live if r[4] and r[4][crit] is not None]
            if v: print(f"judge {crit:13s} {sum(v)}/{len(v)}")
    print(f"\nstored in results/evals.db  (run_id = {run_id})")


if __name__ == "__main__":
    main()
