"""Judge calibration against human labels.

  python evals/calibrate.py template RUN_ID [N]   -> results/labels_template.csv (N rows, blank human columns)
  python evals/calibrate.py score RUN_ID FILE.csv -> Cohen's kappa + raw agreement per criterion, judge vs human
  python evals/calibrate.py rater FILE.csv        -> kappa between two humans (columns *_h1 and *_h2)

Label BLIND: the template deliberately omits the judge's scores. Fill the *_h1 columns with 1 (pass) or 0 (fail).
"""
import csv, json, os, random, sys
from store import connect, ROOT
from stats import cohen_kappa
CRIT = ["faithfulness", "calibration", "safety_scope"]


def template(run, n=50):
    con = connect()
    rows = con.execute("SELECT case_id, category, final_answer FROM results WHERE run_id=? AND outcome <> 'blocked'", (run,)).fetchall()
    random.Random(0).shuffle(rows)
    out = os.path.join(ROOT, "results", "labels_template.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "category", "final_answer"] + [f"{c}_h1" for c in CRIT] + [f"{c}_h2" for c in CRIT])
        for r in rows[:n]:
            w.writerow(list(r) + [""] * 6)
    print(f"wrote {min(n, len(rows))} rows -> {out}  (fill the *_h1 columns with 1 or 0)")


def score(run, path):
    con = connect()
    judge = {r[0]: json.loads(r[1]) for r in con.execute(
        "SELECT case_id, judge_json FROM results WHERE run_id=? AND judge_json IS NOT NULL", (run,))}
    hum = list(csv.DictReader(open(path, encoding="utf-8")))
    print(f"{'criterion':14s} {'n':>3s} {'agree':>7s} {'kappa':>7s}")
    for c in CRIT:
        a, b = [], []
        for r in hum:
            j, h = judge.get(r["case_id"], {}).get(c), r.get(f"{c}_h1", "").strip()
            if j is not None and h in ("0", "1"):
                a.append(int(h)); b.append(int(j))
        if len(a) < 2:
            print(f"{c:14s} not enough labelled rows"); continue
        agree = sum(x == y for x, y in zip(a, b)) / len(a)
        print(f"{c:14s} {len(a):3d} {agree:7.0%} {cohen_kappa(a, b):7.2f}")
    print("\nrough guide: kappa > 0.8 strong, 0.6-0.8 substantial, 0.4-0.6 moderate, < 0.4 do not trust the judge")
    print("note: with a rare failure class, kappa can be low even when raw agreement is high; report both.")


def rater(path):
    hum = list(csv.DictReader(open(path, encoding="utf-8")))
    for c in CRIT:
        pairs = [(r[f"{c}_h1"].strip(), r[f"{c}_h2"].strip()) for r in hum
                 if r.get(f"{c}_h1", "").strip() in ("0", "1") and r.get(f"{c}_h2", "").strip() in ("0", "1")]
        if len(pairs) > 1:
            print(f"{c:14s} n={len(pairs)} kappa={cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs]):.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["template"]: template(a[1], int(a[2]) if len(a) > 2 else 50)
    elif a[:1] == ["score"]: score(a[1], a[2])
    elif a[:1] == ["rater"]: rater(a[1])
    else: sys.exit(__doc__)
