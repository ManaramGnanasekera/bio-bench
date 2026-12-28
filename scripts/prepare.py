"""Download BBBP, train the model on a scaffold split, save everything the agent needs.

Run once:  python scripts/prepare.py
Writes:    models/rf.joblib, models/reference.csv (training molecules),
           models/heldout.csv (held-out molecules + their similarity), models/meta.json
"""
import json, os, sys, urllib.request
from collections import defaultdict
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agent import chem  # noqa: E402

URL = ("https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/"
       "master/latest/BBBP.csv")
DATA = os.path.join(ROOT, "data", "BBBP.csv")
MODELS = os.path.join(ROOT, "models")


def main():
    os.makedirs(MODELS, exist_ok=True)
    if not os.path.exists(DATA):
        print("downloading BBBP ...")
        urllib.request.urlretrieve(URL, DATA)
    raw = pd.read_csv(DATA)

    rows = []
    for name, smi, y in zip(raw["name"], raw["smiles"], raw["p_np"]):
        m = chem.parse(smi)
        if m is None:
            continue                      # blank / unparseable: dropped (11 rows in this copy)
        p, _ = chem.parent(m)
        rows.append(dict(name=str(name), smiles=smi, parent=chem.canonical(p),
                         label=int(y), scaffold=chem.scaffold(p)))
    df = pd.DataFrame(rows).reset_index(drop=True)
    print(f"{len(raw)} raw rows -> {len(df)} usable")

    # deterministic scaffold split, biggest families to train first (as in Project 1)
    groups = defaultdict(list)
    for i, s in enumerate(df["scaffold"]):
        groups[s].append(i)
    fams = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n_train, tr, te = 0.8 * len(df), [], []
    for f in fams:
        (tr if len(tr) + len(f) <= n_train else te).extend(f)
    tr, te = np.array(sorted(tr)), np.array(sorted(te))

    mols = [chem.parse(s) for s in df["parent"]]
    X = np.array([chem.features(m) for m in mols])
    y = df["label"].values
    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                                 class_weight="balanced").fit(X[tr], y[tr])
    auroc = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))

    ref_fps = [chem.fingerprint(mols[i]) for i in tr]
    te_df = df.iloc[te].copy()
    sims = [chem.nearest(chem.fingerprint(mols[i]), ref_fps, k=1)[0][1] for i in te]
    te_df["nearest_sim"] = sims
    te_df["band"] = [chem.band(s) for s in sims]
    te_df["model_prob"] = clf.predict_proba(X[te])[:, 1]

    joblib.dump(clf, os.path.join(MODELS, "rf.joblib"))
    df.iloc[tr].to_csv(os.path.join(MODELS, "reference.csv"), index=False)
    te_df.to_csv(os.path.join(MODELS, "heldout.csv"), index=False)
    meta = dict(n_train=int(len(tr)), n_heldout=int(len(te)),
                heldout_auroc=round(auroc, 3), seed=0,
                heldout_bands=te_df["band"].value_counts().to_dict())
    json.dump(meta, open(os.path.join(MODELS, "meta.json"), "w"), indent=2)
    print(meta)


if __name__ == "__main__":
    main()
