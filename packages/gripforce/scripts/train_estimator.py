"""Fit the touch -> log(f_min) estimator used by the lift-probe controller, and save it.

usage: python scripts/train_estimator.py --data ../../data/tacsim-fragile-visiononly --out results/fmin_estimator.pkl
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from gripforce.features import CATS, dataset_table
from sklearn.ensemble import HistGradientBoostingRegressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/fmin_estimator.pkl")
    a = ap.parse_args()
    d = dataset_table(a.data)
    cat = pd.DataFrame({f"cat_{c}": (d.inst_category == c).astype(float) for c in CATS})
    feats = [c for c in d.columns if c.startswith(("close_", "lift_", "dshear")) or c == "friction_use"]
    X = pd.concat([cat, d[feats]], axis=1)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, d.log_fmin)
    with open(a.out, "wb") as f:
        pickle.dump(dict(model=model, cols=list(X.columns), data=a.data, n=len(d)), f)
    res = d.log_fmin - model.predict(X)
    print(f"saved {a.out}: n={len(d)}, train RMSE(log f_min)={np.sqrt(np.mean(res ** 2)):.3f}")


if __name__ == "__main__":
    main()
