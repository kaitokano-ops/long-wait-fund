# Fits the "genuine visit" score used by the free-help feature and writes bot_filter.json.
# There is no real traffic yet, so the sessions here are SIMULATED from stated assumptions.
# A live deployment would refit the same five weights on logged visits and check them on a server.
import json
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(7)
FEATURES = ["log_seconds_on_card", "log_pointer_moves", "robotic_pointer", "answer_correct", "automation_flag"]


def rows(dwell, moves, cv, correct, web):
    steady = (moves >= 5) & (cv < 0.15)
    return np.c_[np.log(np.maximum(0.01, dwell)), np.log1p(moves), steady, correct, web].astype(float)


def humans(n):  # 60% on phones (few pointer moves), reading time around 9 seconds, 90% answer correctly
    touch = rng.random(n) < 0.6
    dwell = np.exp(rng.normal(np.log(9), 0.6, n)).clip(1.5, 120)
    moves = np.where(touch, rng.poisson(4, n), rng.poisson(60, n) + 5)
    cv = np.where(moves >= 3, rng.normal(0.9, 0.3, n).clip(0.15, 2.5), 0)
    return rows(dwell, moves, cv, rng.random(n) < 0.9, np.zeros(n))


def bots(n):  # 0 instant script guessing, 1 headless browser that reads the page, 2 slower script with straight pointer moves
    kind = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    dwell = np.where(kind == 0, rng.uniform(0.02, 0.8, n), np.where(kind == 1, rng.uniform(0.2, 2.5, n), rng.uniform(2, 6, n)))
    moves = np.where(kind == 2, rng.integers(5, 40, n), 0)
    cv = np.where(kind == 2, rng.normal(0.03, 0.02, n).clip(0, 0.12), 0)
    correct = np.where(kind == 0, rng.random(n) < 0.34, True)
    web = np.where(kind == 1, rng.random(n) < 0.8, rng.random(n) < 0.1)
    return rows(dwell, moves, cv, correct, web)


def data(n):
    X = np.r_[humans(n), bots(n)]
    return X, np.r_[np.ones(n), np.zeros(n)]


Xtr, ytr = data(4000)
Xte, yte = data(4000)
clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
p = clf.predict_proba(Xte)[:, 1]
thr = 0.5
counted = (p >= thr) & (Xte[:, 3] == 1)
out = {"features": FEATURES, "w": [round(float(v), 4) for v in clf.coef_[0]], "b": round(float(clf.intercept_[0]), 4), "threshold": thr,
       "trained_on": "simulated sessions (4,000 human-like, 4,000 scripted); no real traffic yet",
       "holdout": {"auc": round(float(roc_auc_score(yte, p)), 3), "humans_counted": round(float(counted[yte == 1].mean()), 3),
                   "scripts_counted": round(float(counted[yte == 0].mean()), 3)},
       "per_visit": 0.5, "pool": 200, "daily_cap": 5}
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
print(json.dumps(out, indent=0)[:900])
