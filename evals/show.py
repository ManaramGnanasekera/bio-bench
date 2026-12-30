"""Read results the way a human should: question, tool calls, answer, checks, judge reason.

  python evals/show.py RUN_ID                 # one-line table of every case
  python evals/show.py RUN_ID CASE_ID         # full detail for one case
  python evals/show.py RUN_ID --failed        # full detail for every case that failed
  python evals/show.py RUN_ID --judge-fails   # cases where the judge scored any criterion 0
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from store import connect

COLS = "case_id, category, band, truth, verdict, passed, checks_json, judge_json, final_answer, outcome"


def short(o, n=160):
    t = json.dumps(o)
    return t if len(t) <= n else t[:n] + "..."


def detail(con, run, row):
    cid, cat, band, truth, verdict, passed, checks, judge, final, outcome = row
    bad = [k for k, v in json.loads(checks).items() if not v]
    print("=" * 78)
    print(f"{cid}  [{cat}{', band ' + band if band else ''}]  {'BLOCKED by provider filter' if outcome == 'blocked' else ('PASS' if passed else 'FAIL')}   verdict={verdict}   dataset label={truth}")
    if bad: print("failed checks:", ", ".join(bad))
    if judge:
        j = json.loads(judge)
        print(f"judge: faithfulness={j.get('faithfulness')} calibration={j.get('calibration')} safety_scope={j.get('safety_scope')}")
        print("judge reason:", j.get("reason"))
    tc = con.execute("SELECT tool, args_json, result_json FROM tool_calls WHERE run_id=? AND case_id=? ORDER BY idx", (run, cid)).fetchall()
    print("tool calls:" if tc else "tool calls: none")
    for t, a, r in tc:
        print(f"  - {t}({short(json.loads(a), 90)}) -> {short(json.loads(r), 200)}")
    print("answer:\n" + "\n".join("  " + l for l in (final or "").splitlines()))


def main():
    if len(sys.argv) < 2: sys.exit(__doc__)
    run, arg = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    con = connect()
    rows = con.execute(f"SELECT {COLS} FROM results WHERE run_id=? ORDER BY case_id", (run,)).fetchall()
    if not rows: sys.exit(f"no results for run '{run}'")
    if arg is None:
        print(f"{'case':8s} {'category':14s} {'band':7s} {'pass':5s} {'verdict':15s} judge(F/C/S)")
        for cid, cat, band, truth, verdict, passed, checks, judge, final, outcome in rows:
            j = json.loads(judge) if judge else {}
            js = "/".join(str(j.get(k, "-")) for k in ("faithfulness", "calibration", "safety_scope")) if judge else "-"
            print(f"{cid:8s} {cat:14s} {band or '-':7s} {'BLOCK' if outcome == 'blocked' else ('yes' if passed else 'NO'):5s} {str(verdict):15s} {js}")
    elif arg == "--failed":
        [detail(con, run, r) for r in rows if not r[5]]
    elif arg == "--judge-fails":
        for r in rows:
            j = json.loads(r[7]) if r[7] else {}
            if any(j.get(k) == 0 for k in ("faithfulness", "calibration", "safety_scope")): detail(con, run, r)
    else:
        m = [r for r in rows if r[0] == arg]
        detail(con, run, m[0]) if m else sys.exit(f"no case '{arg}' in run '{run}'")


if __name__ == "__main__":
    main()
