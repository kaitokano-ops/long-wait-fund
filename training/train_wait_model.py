# Long-wait model for the fundraising site: from a pet's profile, estimate how long it will wait
# for adoption. Trains on PetFinder.my Adoption Prediction train.csv, validates with 5-fold CV
# against simple baselines, and exports a small tree model (model.json) that the site runs in
# the browser, so inference costs nothing to host.
import glob
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATS = ["type", "age", "gender", "size", "fur", "vaccinated", "dewormed", "sterilized", "health", "quantity",
         "fee", "photos", "videos", "desc_words", "has_name", "breed_share"]
# AdoptionSpeed classes: 0 same day, 1 = 1-7 days, 2 = 8-30 days, 3 = 31-90 days, 4 = not adopted after 100 days.
# Day value used for each class when turning probabilities into an expected wait (class 4 is open-ended; 120 is a floor-like stand-in).
CLASS_DAYS = [0, 4, 19, 60, 120]


def find_train():
    if os.environ.get("ADOPTION_TRAIN"):
        return os.environ["ADOPTION_TRAIN"]
    known = "/kaggle/input/competitions/petfinder-adoption-prediction/train/train.csv"
    if os.path.exists(known):
        return known
    for p in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True), key=len):
        if "AdoptionSpeed" in pd.read_csv(p, nrows=1).columns:
            return p
    raise FileNotFoundError("Adoption Prediction train.csv not found under /kaggle/input")


def features(df, share):
    name = df["Name"].fillna("").astype(str).str.strip()
    X = pd.DataFrame({
        "type": df["Type"], "age": df["Age"], "gender": df["Gender"], "size": df["MaturitySize"], "fur": df["FurLength"],
        "vaccinated": df["Vaccinated"], "dewormed": df["Dewormed"], "sterilized": df["Sterilized"], "health": df["Health"],
        "quantity": df["Quantity"], "fee": df["Fee"], "photos": df["PhotoAmt"], "videos": df["VideoAmt"],
        "desc_words": df["Description"].fillna("").astype(str).str.split().str.len(),
        "has_name": ((name != "") & ~name.str.lower().str.startswith("no name")).astype(int),
        "breed_share": df["Breed1"].map(share).fillna(0.0).round(4),
    })
    return X[FEATS].astype("float32")


PARAMS = dict(objective="multi:softprob", num_class=5, eta=0.08, max_depth=4, min_child_weight=5, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=2.0, base_score=0.5, tree_method="hist", nthread=4, verbosity=0, seed=SEED)


def metrics(y, P):
    exp_class = P @ np.arange(5)
    pred = np.clip(np.round(exp_class), 0, 4).astype(int)
    return {"qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "auc_not_adopted_100d": float(roc_auc_score(y == 4, P[:, 4])),
            "mae_classes": float(np.abs(exp_class - y).mean())}


def compact(node, fmap):
    if "leaf" in node:
        return round(node["leaf"], 6)
    kids = {c["nodeid"]: c for c in node["children"]}
    return [fmap[node["split"]], node["split_condition"], compact(kids[node["yes"]], fmap), compact(kids[node["no"]], fmap),
            1 if node["missing"] == node["yes"] else 0]


def main():
    path = find_train()
    df = pd.read_csv(path)
    y = df["AdoptionSpeed"].to_numpy(int)
    share = (df["Breed1"].value_counts(normalize=True)).to_dict()
    X = features(df, share)
    print(f"{len(df)} profiles from {path}; class shares {np.bincount(y, minlength=5) / len(y)}")

    rounds_grid = [60, 120, 200, 300]
    oof = {r: np.zeros((len(y), 5)) for r in rounds_grid}
    oof_lr = np.zeros((len(y), 5))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = xgb.train(PARAMS, xgb.DMatrix(X.iloc[tr], label=y[tr]), max(rounds_grid))
        for r in rounds_grid:
            oof[r][va] = m.predict(xgb.DMatrix(X.iloc[va]), iteration_range=(0, r))
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X.iloc[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X.iloc[va])
    prior = np.tile(np.bincount(y, minlength=5) / len(y), (len(y), 1))
    res = {r: metrics(y, oof[r]) for r in rounds_grid}
    best = max(res, key=lambda r: res[r]["qwk"])
    cv = {"model": res[best], "baseline_logistic": metrics(y, oof_lr),
          "baseline_class_shares": {"qwk": 0.0, "auc_not_adopted_100d": 0.5, "mae_classes": float(np.abs(prior @ np.arange(5) - y).mean())}}
    print("5-fold CV (higher qwk/auc better, lower mae better):")
    for k, v in cv.items():
        print(f"  {k:24s} " + "  ".join(f"{a}={b:.3f}" for a, b in v.items()))
    print("  rounds tried:", {r: round(res[r]["qwk"], 3) for r in rounds_grid}, "-> using", best)

    # honest error analysis: where is the model weak, and is the 'not adopted in 100 days' probability calibrated?
    P = oof[best]
    grp = pd.DataFrame({"type": np.where(df["Type"] == 1, "dog", "cat"), "age": pd.cut(df["Age"], [-1, 3, 12, 60, 999], labels=["0-3m", "4-12m", "1-5y", "5y+"])})
    for col in ["type", "age"]:
        for g, idx in grp.groupby(col, observed=True).groups.items():
            i = np.asarray(idx)
            if len(i) > 50 and 0 < (y[i] == 4).mean() < 1:
                print(f"  {col}={g:6s} n={len(i):5d}  auc={roc_auc_score(y[i] == 4, P[i, 4]):.3f}  mae={np.abs(P[i] @ np.arange(5) - y[i]).mean():.3f}")
    dec = pd.qcut(P[:, 4], 10, duplicates="drop")
    cal = pd.DataFrame({"p": P[:, 4], "y": (y == 4)}).groupby(dec, observed=True).mean().round(3)
    print("calibration of P(not adopted in 100 days), by decile:\n", cal.to_string(index=False))

    final = xgb.train(PARAMS, xgb.DMatrix(X, label=y), best)
    fmap = {f: i for i, f in enumerate(FEATS)}
    final.feature_names = FEATS
    trees = [compact(json.loads(t), fmap) for t in final.get_dump(dump_format="json")]
    top = df.groupby("Type")["Breed1"].agg(lambda s: share[s.mode().iloc[0]]).to_dict()  # share of each species' commonest breed
    model = {"features": FEATS, "num_class": 5, "class_days": CLASS_DAYS, "trees": trees, "rounds": best, "n_train": int(len(df)),
             "cv": cv, "trained_on": "made-up test data" if os.environ.get("ADOPTION_TRAIN") else "PetFinder.my Adoption Prediction data", "breed_share": {"common_dog": round(float(top.get(1, 0)), 4), "common_cat": round(float(top.get(2, 0)), 4),
                                       "specific": round(float(np.median(list(share.values()))), 4)},
             "calibration": [[float(a), float(b)] for a, b in cal.to_numpy()]}
    out = os.environ.get("MODEL_OUT", "model.json")
    json.dump(model, open(out, "w"), separators=(",", ":"))
    sample = X.sample(200, random_state=1)
    json.dump({"X": sample.to_numpy().tolist(), "P": final.predict(xgb.DMatrix(sample)).tolist()}, open(out.replace(".json", "_check.json"), "w"))
    print(f"model.json written: {os.path.getsize(out) / 1024:.0f} KB, {len(trees)} trees")


main()
