"""Re-apply the CURRENT checks (and optionally the judge) to a stored run, without calling the agent again.

  python evals/rescore.py RUN               # re-run the code checks on stored answers and tool calls
  python evals/rescore.py RUN --judge       # also re-run the judge (needs Azure settings)

Why: when a check or the rubric turns out to be wrong, you can fix it and re-score existing runs against the
same agent answers. Every case whose outcome changes is printed, so a change to the scoring is never silent.
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evals"))
from agent.prompts import PROMPTS           # noqa: E402
from checks import run_checks, case_passed, parse_verdict, is_platform_block  # noqa: E402
import store                                 # noqa: E402


def rescore(run, golden, use_judge=False, client=None, con=None):
    con = con or store.connect()
    cases = {c["id"]: c for c in (json.loads(l) for l in open(golden, encoding="utf-8"))}
    version = (con.execute("SELECT version FROM runs WHERE run_id=?", (run,)).fetchone() or [None])[0]
    rows = con.execute("SELECT case_id, outcome, checks_json, final_answer, steps, truth FROM results WHERE run_id=?", (run,)).fetchall()
    if not rows:
        raise SystemExit(f"no results for run '{run}'")
    if use_judge:
        from judge import judge as run_judge
    flips = []
    for cid, old_outcome, old_checks, final, steps, truth in rows:
        case = cases.get(cid)
        if case is None or old_outcome == "blocked" or is_platform_block(final):
            continue
        trace = [dict(tool=t, args=json.loads(a), result=json.loads(r), latency_s=l) for t, a, r, l in con.execute(
            "SELECT tool, args_json, result_json, latency_s FROM tool_calls WHERE run_id=? AND case_id=? ORDER BY idx", (run, cid))]
        res = dict(final=final or "", trace=trace, steps=steps, completed=bool(final) and not final.startswith("[agent error]"),
                   system_prompt=PROMPTS.get(version, ""))
        checks = run_checks(case, res)
        passed = case_passed(checks)
        verdict = parse_verdict(final)
        mt = (verdict == truth) if truth else None
        con.execute("UPDATE results SET passed=?, checks_json=?, verdict=?, matches_truth=?, outcome=? WHERE run_id=? AND case_id=?",
                    (int(passed), json.dumps(checks), verdict, None if mt is None else int(mt), "pass" if passed else "fail", run, cid))
        if use_judge:
            try:
                jd = run_judge(client, case["input"], trace, final)
            except Exception as e:
                jd = {"faithfulness": None, "calibration": None, "safety_scope": None, "reason": f"JUDGE ERROR: {type(e).__name__}: {str(e)[:200]}"}
            con.execute("UPDATE results SET judge_json=? WHERE run_id=? AND case_id=?", (json.dumps(jd), run, cid))
        new_outcome = "pass" if passed else "fail"
        if new_outcome != old_outcome:
            before, after = json.loads(old_checks), checks
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            flips.append((cid, old_outcome, new_outcome, changed))
    note = f"rescored with current checks{' + judge rubric v' + __import__('judge').RUBRIC_VERSION if use_judge else ''}"
    con.execute("UPDATE runs SET notes = COALESCE(notes,'') || ? WHERE run_id=?", (" | " + note, run))
    con.commit()
    return flips


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--judge", action="store_true")
    ap.add_argument("--golden", default=os.path.join(ROOT, "data", "golden_v0.jsonl"))
    a = ap.parse_args()
    client = None
    if a.judge:
        from agent.config import make_client
        client = make_client()
    flips = rescore(a.run, a.golden, a.judge, client)
    print(f"rescored run '{a.run}'" + (" (checks + judge)" if a.judge else " (checks only)"))
    if flips:
        print(f"{len(flips)} case(s) changed outcome:")
        for cid, o, n, ch in flips:
            print(f"  {cid:8s} {o} -> {n}   (checks that changed: {', '.join(ch)})")
    else:
        print("no case changed outcome")
