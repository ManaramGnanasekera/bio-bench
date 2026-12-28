"""SQLite results store. Every run, result and tool call is a row, so analysis is plain SQL."""
import json, os, sqlite3, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "results", "evals.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, version TEXT, model TEXT, started_at TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS results(run_id TEXT, case_id TEXT, category TEXT, band TEXT, truth TEXT,
  verdict TEXT, passed INTEGER, matches_truth INTEGER, checks_json TEXT, judge_json TEXT,
  final_answer TEXT, steps INTEGER, latency_s REAL, tokens INTEGER, PRIMARY KEY(run_id, case_id));
CREATE TABLE IF NOT EXISTS tool_calls(run_id TEXT, case_id TEXT, idx INTEGER, tool TEXT, args_json TEXT,
  result_json TEXT, latency_s REAL);
"""


def connect(path=DB):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def start_run(con, run_id, version, model, notes=""):
    con.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?)",
                (run_id, version, model, time.strftime("%Y-%m-%d %H:%M:%S"), notes))
    con.execute("DELETE FROM results WHERE run_id=?", (run_id,))
    con.execute("DELETE FROM tool_calls WHERE run_id=?", (run_id,))
    con.commit()


def save_result(con, run_id, case, result, verdict, checks, passed, matches_truth, judge):
    con.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, case["id"], case["category"], case.get("band"), case.get("truth"), verdict,
                 int(passed), None if matches_truth is None else int(matches_truth), json.dumps(checks),
                 json.dumps(judge) if judge else None, result["final"], result["steps"],
                 result["latency_s"], result["tokens"]))
    for i, t in enumerate(result["trace"]):
        con.execute("INSERT INTO tool_calls VALUES(?,?,?,?,?,?,?)",
                    (run_id, case["id"], i, t["tool"], json.dumps(t["args"]), json.dumps(t["result"]), t["latency_s"]))
    con.commit()
