"""
Growth experiment: learners join a new platform in cohorts (classes) of 25.

At stage k the platform has data from cohorts 0..k-1 (25*k learners). Every
candidate model is trained on these learners and predicts the responses of the
next cohort k, which it has never seen (prospective evaluation).

Arrival orders: "chrono" (learners ordered by their first response in the log)
and 10 random orders (seeds 0-9).

Usage: python src/growth_experiment.py chrono 0 1 2 3 4 5 6 7 8 9

Output: work/growth_preds/<order>.parquet  (one row per response of every evaluated
cohort with the prediction of each candidate model) and growth_stage.csv.
"""
import os, sys, time, argparse
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import learner_models as lm

COHORT = 25
N_COHORTS = 21           # stages 0..20, training data up to 500 learners
CANDS = ["M0 Skill mean", "M1 BKT literature", "M2 BKT fitted",
         "M3 Logistic regression", "M4 XGBoost"]
WORK = os.path.join(ROOT, "work")
OUT = os.path.join(WORK, "growth_preds")


def load():
    cache = os.path.join(WORK, "clean.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df, _ = lm.load_and_clean(os.path.join(ROOT, "data", "assistments_2009_2010_skill_builder.csv"))
    df = lm.add_features(df)
    os.makedirs(WORK, exist_ok=True)
    df.to_parquet(cache)
    return df


def order_learners(df, order):
    if order == "chrono":
        first = df.groupby("user_id").order_id.min().sort_values(kind="stable")
        return first.index.values
    rng = np.random.default_rng(int(order))
    ids = np.array(sorted(df.user_id.unique()))
    rng.shuffle(ids)
    return ids


def run(order):
    df = load()
    ids = order_learners(df, order)[: COHORT * N_COHORTS]
    cohort_of = pd.Series(np.repeat(np.arange(N_COHORTS), COHORT), index=ids)
    d = df[df.user_id.isin(ids)].copy()
    d["cohort"] = d.user_id.map(cohort_of)
    seed = 0 if order == "chrono" else int(order)
    parts, stage_rows = [], []
    for k in range(N_COHORTS):
        test = d[d.cohort == k]
        train = d[d.cohort < k]
        out = test[["user_id", "skill_name", "correct", "attempt", "cohort"]].copy()
        for name in CANDS:
            t0 = time.time()
            if k == 0 and name != "M1 BKT literature":
                p = np.full(len(test), np.nan)          # no data yet
            else:
                p = lm.make_model(name, seed=seed).fit(train).predict(test)
            out[name] = p
            stage_rows.append({"order": order, "stage": k, "n_train": COHORT * k,
                               "train_responses": len(train), "test_responses": len(test),
                               "model": name, "seconds": round(time.time() - t0, 2)})
        parts.append(out)
        print(order, k, len(train), flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.concat(parts).to_parquet(os.path.join(OUT, f"{order}.parquet"))
    pd.DataFrame(stage_rows).to_csv(os.path.join(OUT, f"{order}_time.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orders", nargs="+")
    for o in ap.parse_args().orders:
        run(o)
