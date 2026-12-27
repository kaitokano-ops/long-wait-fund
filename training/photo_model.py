# Photo appeal model for the fundraising site: from a pet photo, estimate its Pawpularity
# (PetFinder.my's 1-100 score built from how much attention a pet's page got), so rescuers can
# pick their best photo before a pet turns into a long-wait pet.
# Design for zero hosting cost: a frozen MobileNetV2 turns the photo into 1,280 numbers (the same
# network runs in the browser with TensorFlow.js), and only a small linear layer is trained here.
# Validated with 5-fold CV against the average-score baseline and against the hand-labelled flags.
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

SEED = 42
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
STATS = ["brightness", "contrast", "saturation", "sharpness", "megapixels", "aspect"]


def find_photos():
    if os.environ.get("PAWP_TRAIN"):
        return os.environ["PAWP_TRAIN"]
    known = "/kaggle/input/competitions/petfinder-pawpularity-score/train.csv"
    if os.path.exists(known):
        return known
    for p in sorted(glob.glob("/kaggle/input/*/*/train.csv") + glob.glob("/kaggle/input/*/train.csv"), key=len):
        if "Pawpularity" in pd.read_csv(p, nrows=1).columns:
            return p
    raise FileNotFoundError("Pawpularity train.csv not found under /kaggle/input")


def embed(paths):
    import tensorflow as tf
    weights = None if os.environ.get("PHOTO_WEIGHTS") == "none" else "imagenet"
    net = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, pooling="avg", weights=weights)

    def load(p):
        img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
        shape = tf.shape(img)[:2]
        return tf.image.resize(img, (224, 224), antialias=True), shape

    ds = tf.data.Dataset.from_tensor_slices(paths).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(2)
    embs, stats, t0 = [], [], time.time()
    for i, (imgs, shapes) in enumerate(ds):
        x = imgs.numpy()                                   # 0..255, 224x224
        embs.append(net(x / 127.5 - 1.0, training=False).numpy())
        g = x.mean(-1)
        lap = 4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]
        hw = shapes.numpy().astype("float64")
        stats.append(np.stack([g.mean((1, 2)), g.std((1, 2)), (x.max(-1) - x.min(-1)).mean((1, 2)), lap.var((1, 2)),
                               hw[:, 0] * hw[:, 1] / 1e6, hw[:, 1] / hw[:, 0]], 1))
        if i % 40 == 0:
            print(f"  photos embedded: {min((i + 1) * 64, len(paths))}/{len(paths)} in {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(embs).astype("float64"), np.concatenate(stats)


def cv_ridge(X, y, alphas):
    """5-fold out-of-fold predictions for each alpha; X standardised inside each fold."""
    oof = {a: np.zeros(len(y)) for a in alphas}
    base = np.zeros(len(y))
    for tr, va in KFold(5, shuffle=True, random_state=SEED).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[va] - mu) / sd
        base[va] = y[tr].mean()
        for a in alphas:
            oof[a][va] = Ridge(alpha=a).fit(A, y[tr]).predict(B)
    return oof, base


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main():
    path = find_photos()
    df = pd.read_csv(path)
    if os.environ.get("PHOTO_LIMIT"):
        df = df.head(int(os.environ["PHOTO_LIMIT"]))
    y = df["Pawpularity"].to_numpy(float)
    paths = [os.path.join(os.path.dirname(path), "train", f"{i}.jpg") for i in df["Id"]]
    print(f"{len(df)} photos from {path}; Pawpularity mean {y.mean():.1f}, sd {y.std():.1f}")
    try:
        E, S = embed(paths)
    except ImportError as e:
        print("PHOTO MODEL SKIPPED: TensorFlow is not available here:", e)
        return

    alphas = [300.0, 1000.0, 3000.0, 10000.0, 30000.0]
    oof, base = cv_ridge(E, y, alphas)
    res = {a: rmse(y, oof[a]) for a in alphas}
    best = min(res, key=res.get)
    P = np.clip(oof[best], 1, 100)
    flags, _ = cv_ridge(df[FLAGS].to_numpy(float), y, [10.0])
    cv = {"model": {"rmse": rmse(y, P), "spearman": float(spearmanr(y, P)[0])},
          "baseline_average_score": {"rmse": rmse(y, base), "spearman": 0.0},
          "baseline_hand_labelled_flags": {"rmse": rmse(y, flags[10.0]), "spearman": float(spearmanr(y, flags[10.0])[0])}}
    print("5-fold CV (lower rmse better, higher spearman better):")
    for k, v in cv.items():
        print(f"  {k:30s} rmse={v['rmse']:.2f}  spearman={v['spearman']:.3f}")
    print("  ridge penalties tried:", {int(a): round(r, 2) for a, r in res.items()}, "-> using", int(best))

    # honest check: do photos the model scores higher really have higher Pawpularity?
    dec = pd.qcut(P, 10, duplicates="drop")
    cal = pd.DataFrame({"predicted": P, "actual": y}).groupby(dec, observed=True).mean().round(1)
    print("actual Pawpularity by decile of predicted score:\n", cal.to_string(index=False))
    top = y[P >= np.quantile(P, 0.8)]
    bot = y[P <= np.quantile(P, 0.2)]
    print(f"  top fifth by predicted score: actual mean {top.mean():.1f}; bottom fifth: {bot.mean():.1f}")

    # simple photo measurements, for tips shown as associations (not causes)
    print("associations with actual Pawpularity and with predicted score (Spearman):")
    assoc = {}
    for j, name in enumerate(STATS):
        assoc[name] = [round(float(spearmanr(S[:, j], y)[0]), 3), round(float(spearmanr(S[:, j], P)[0]), 3)]
        print(f"  {name:11s} actual {assoc[name][0]:+.3f}  predicted {assoc[name][1]:+.3f}")
    for name in FLAGS:
        v = df[name].to_numpy(float)
        if 0 < v.mean() < 1:
            assoc[name] = [round(float(y[v == 1].mean() - y[v == 0].mean()), 2), round(float(P[v == 1].mean() - P[v == 0].mean()), 2)]
            print(f"  flag {name:13s} share {v.mean():.2f}  actual score gap {assoc[name][0]:+.2f}  predicted gap {assoc[name][1]:+.2f}")

    mu, sd = E.mean(0), E.std(0) + 1e-6
    final = Ridge(alpha=best).fit((E - mu) / sd, y)
    w = final.coef_ / sd
    b = float(final.intercept_ - (w * mu).sum())
    head = {"network": "MobileNetV2 1.0 224, ImageNet weights, global average pooled (1280 numbers), input scaled to -1..1",
            "w": [float(f"{v:.5g}") for v in w], "b": round(b, 4), "ridge_penalty": best, "n_train": int(len(df)), "cv": cv,
            "score_percentiles": [round(float(q), 1) for q in np.quantile(P, np.linspace(0, 1, 21))],
            "calibration": [[float(a), float(c)] for a, c in cal.to_numpy()], "associations": assoc,
            "stat_medians": {n: round(float(np.median(S[:, j])), 3) for j, n in enumerate(STATS)}}
    out = os.environ.get("PHOTO_OUT", "photo_head.json")
    json.dump(head, open(out, "w"), separators=(",", ":"))
    print(f"photo_head.json written: {os.path.getsize(out) / 1024:.0f} KB")


main()
