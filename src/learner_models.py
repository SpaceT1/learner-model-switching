"""
Learner models under limited data: BKT, logistic regression and XGBoost.

This module contains everything the experiment needs:

1. load_and_clean()      read the ASSISTments 2009-2010 file and clean it
2. add_features()        compute history features for every response
3. split_learners()      fixed 80/20 split of learners into training pool and test set
4. Five learner models   M0 baseline, M1 BKT with literature parameters,
                         M2 fitted BKT, M3 logistic regression, M4 XGBoost
5. evaluate()            AUC, RMSE and expected calibration error (ECE)

Every feature of a response is computed only from the same learner's EARLIER
responses, so no information from the future leaks into a prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack, csr_matrix
import xgboost as xgb

# Literature-based BKT parameters used before any data exist (model M1).
# P(L0) prior knowledge, P(T) learning, P(S) slip, P(G) guess.
LITERATURE_PARAMS = {"L0": 0.10, "T": 0.25, "S": 0.10, "G": 0.20}

# Bounds for fitting BKT (model M2). Slip and guess are capped at 0.30 so that
# the model cannot reach a degenerate solution in which a learner who knows a
# skill is more likely to answer wrongly than one who does not.
BKT_BOUNDS = [(0.001, 0.999), (0.001, 0.999), (0.001, 0.30), (0.001, 0.30)]

MIN_LEARNERS_PER_SKILL = 50
EPS = 1e-6


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def load_and_clean(path: str, min_learners: int = MIN_LEARNERS_PER_SKILL):
    """Read the raw CSV and return (clean data frame, cleaning log)."""
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
    log = {"raw_rows": len(raw), "raw_learners": raw.user_id.nunique()}

    df = raw[raw.skill_name.notna()]                       # responses with a skill tag
    log["after_skill_tag"] = len(df)
    df = df[df.original == 1]                              # main problems, no scaffolding
    log["after_main_problems"] = len(df)
    df = df.drop_duplicates(["order_id", "skill_name"])    # one row per response and skill
    log["after_duplicates"] = len(df)

    learners_per_skill = df.groupby("skill_name").user_id.nunique()
    keep = learners_per_skill[learners_per_skill >= min_learners].index
    df = df[df.skill_name.isin(keep)]
    log["after_skill_threshold"] = len(df)

    df = df[["user_id", "skill_name", "problem_id", "order_id", "correct"]].copy()
    df["correct"] = df["correct"].astype(int)
    df = df.sort_values(["user_id", "order_id", "skill_name"]).reset_index(drop=True)

    log["learners"] = df.user_id.nunique()
    log["skills"] = df.skill_name.nunique()
    log["responses"] = len(df)
    log["mean_correct"] = float(df.correct.mean())
    return df, log


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add history features. Rows must be sorted by learner and time."""
    df = df.copy()
    g_skill = df.groupby(["user_id", "skill_name"]).correct
    df["prior_correct"] = g_skill.cumsum() - df.correct          # earlier correct on this skill
    df["attempt"] = g_skill.cumcount()                           # earlier attempts on this skill
    df["prior_wrong"] = df["attempt"] - df["prior_correct"]
    for k in (1, 2, 3):                                          # last three answers on the skill
        df[f"last{k}"] = g_skill.shift(k)
    g_user = df.groupby("user_id").correct
    df["user_prior_total"] = g_user.cumcount()                   # earlier answers on all skills
    prior_sum = g_user.cumsum() - df.correct
    df["user_prior_rate"] = np.where(df.user_prior_total > 0,
                                     prior_sum / df.user_prior_total.clip(lower=1), np.nan)
    return df


def split_learners(df: pd.DataFrame, test_share: float = 0.2, seed: int = 42):
    """Split learner ids into a training pool and a fixed test set."""
    rng = np.random.default_rng(seed)
    learners = np.array(sorted(df.user_id.unique()))
    rng.shuffle(learners)
    n_test = int(round(test_share * len(learners)))
    return np.sort(learners[n_test:]), np.sort(learners[:n_test])


def sample_learners(pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Random sample of n learners from the training pool."""
    if n >= len(pool):
        return pool
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=n, replace=False))


# ----------------------------------------------------------------------------
# 2. Bayesian Knowledge Tracing
# ----------------------------------------------------------------------------
def _sequences(skill_rows: pd.DataFrame):
    """Turn one skill's rows into a padded matrix, longest sequences first.

    Returns Y (learners x steps, 0/1), lengths, and the row index of every cell
    so that predictions can be written back to the original data frame.
    """
    groups = [g for _, g in skill_rows.groupby("user_id", sort=False)]
    groups.sort(key=len, reverse=True)
    lengths = np.array([len(g) for g in groups])
    Y = np.zeros((len(groups), lengths[0]), dtype=np.int8)
    IDX = np.full((len(groups), lengths[0]), -1, dtype=np.int64)
    for i, g in enumerate(groups):
        Y[i, : len(g)] = g.correct.values
        IDX[i, : len(g)] = g.index.values
    return Y, lengths, IDX


def bkt_forward(params, Y, lengths, return_pred=False):
    """BKT forward pass.

    For each step it predicts P(correct) from the current mastery estimate,
    then updates the estimate with Bayes' rule and the learning step.
    Returns the log-likelihood (and the predictions if return_pred=True).
    """
    L0, T, S, G = params
    n, steps = Y.shape
    pL = np.full(n, L0)
    pred = np.zeros(Y.shape) if return_pred else None
    ll = 0.0
    for t in range(steps):
        # sequences are sorted longest first, so the first `a` rows are still active
        a = int(np.searchsorted(-lengths, -t, side="left"))   # learners with length > t
        if a == 0:
            break
        p = pL[:a]
        y = Y[:a, t]
        pc = np.clip(p * (1 - S) + (1 - p) * G, EPS, 1 - EPS)          # P(correct)
        if return_pred:
            pred[:a, t] = pc
        ll += np.sum(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        post = np.where(y == 1, p * (1 - S) / pc, p * S / (1 - pc))   # Bayes' rule
        pL[:a] = post + (1 - post) * T                                 # learning step
    return (ll, pred) if return_pred else ll


def fit_bkt_skill(Y, lengths, start=None):
    """Maximum-likelihood BKT parameters for one skill (bounded L-BFGS-B)."""
    x0 = np.array(start or [LITERATURE_PARAMS[k] for k in ("L0", "T", "S", "G")])
    res = minimize(lambda p: -bkt_forward(p, Y, lengths), x0,
                   method="L-BFGS-B", bounds=BKT_BOUNDS)
    return res.x


class BKTModel:
    """One BKT model per skill. fit=False gives model M1 (literature parameters)."""

    def __init__(self, fit: bool = True):
        self.fit_params = fit
        self.params = {}

    def fit(self, train: pd.DataFrame):
        if self.fit_params:
            for skill, rows in train.groupby("skill_name"):
                Y, lengths, _ = _sequences(rows)
                self.params[skill] = fit_bkt_skill(Y, lengths)
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        out = pd.Series(np.nan, index=test.index)
        default = np.array([LITERATURE_PARAMS[k] for k in ("L0", "T", "S", "G")])
        for skill, rows in test.groupby("skill_name"):
            params = self.params.get(skill, default)   # unseen skill -> literature values
            Y, lengths, IDX = _sequences(rows)
            _, pred = bkt_forward(params, Y, lengths, return_pred=True)
            mask = IDX >= 0
            out.loc[IDX[mask]] = pred[mask]
        return out.values


# ----------------------------------------------------------------------------
# 3. Baseline, logistic regression and XGBoost
# ----------------------------------------------------------------------------
class SkillMeanModel:
    """M0: predicts the mean correctness of the skill in the training sample."""

    def fit(self, train):
        self.means = train.groupby("skill_name").correct.mean()
        self.global_mean = train.correct.mean()
        return self

    def predict(self, test):
        return test.skill_name.map(self.means).fillna(self.global_mean).values


class LogisticModel:
    """M3: logistic regression on the skill and counts of earlier correct and
    incorrect answers on that skill (a simplified performance factors analysis
    with weights shared across skills)."""

    def fit(self, train):
        self.enc = OneHotEncoder(handle_unknown="ignore").fit(train[["skill_name"]])
        self.clf = LogisticRegression(C=1.0, max_iter=1000).fit(self._X(train), train.correct)
        return self

    def _X(self, d):
        counts = np.log1p(d[["prior_correct", "prior_wrong"]].values)
        return hstack([self.enc.transform(d[["skill_name"]]), csr_matrix(counts)]).tocsr()

    def predict(self, test):
        return self.clf.predict_proba(self._X(test))[:, 1]


XGB_FEATURES = ["skill", "prior_correct", "prior_wrong", "last1", "last2", "last3",
                "user_prior_total", "user_prior_rate"]


class XGBModel:
    """M4: gradient-boosted trees on all history features.

    Tree depth is chosen from {3, 5} and the number of trees (up to 500) by early
    stopping on a validation group of 20% of the training learners.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def _X(self, d):
        X = d[XGB_FEATURES[1:]].copy()
        X.insert(0, "skill", pd.Categorical(d.skill_name, categories=self.skills))
        return X

    def fit(self, train):
        self.skills = sorted(train.skill_name.unique())
        learners = np.array(sorted(train.user_id.unique()))
        rng = np.random.default_rng(self.seed)
        val_ids = rng.choice(learners, size=max(1, int(round(0.2 * len(learners)))), replace=False)
        is_val = train.user_id.isin(val_ids)
        tr, va = train[~is_val], train[is_val]
        best = None
        for depth in (3, 5):
            m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=depth,
                                  tree_method="hist", enable_categorical=True,
                                  eval_metric="logloss", early_stopping_rounds=30,
                                  random_state=self.seed, n_jobs=2, verbosity=0)
            m.fit(self._X(tr), tr.correct, eval_set=[(self._X(va), va.correct)], verbose=False)
            score = m.best_score
            if best is None or score < best[0]:
                best = (score, depth, m.best_iteration + 1)
        _, self.depth, self.n_trees = best
        self.model = xgb.XGBClassifier(n_estimators=self.n_trees, learning_rate=0.1,
                                       max_depth=self.depth, tree_method="hist",
                                       enable_categorical=True, random_state=self.seed,
                                       n_jobs=2, verbosity=0)
        self.model.fit(self._X(train), train.correct)
        return self

    def predict(self, test):
        return self.model.predict_proba(self._X(test))[:, 1]


def make_model(name: str, seed: int = 0):
    return {"M0 Skill mean": SkillMeanModel,
            "M1 BKT literature": lambda: BKTModel(fit=False),
            "M2 BKT fitted": lambda: BKTModel(fit=True),
            "M3 Logistic regression": LogisticModel,
            "M4 XGBoost": lambda: XGBModel(seed=seed)}[name]()


MODEL_NAMES = ["M0 Skill mean", "M1 BKT literature", "M2 BKT fitted",
               "M3 Logistic regression", "M4 XGBoost"]


# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Weighted mean gap between predicted and observed correctness in 10 bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def evaluate(y, p, first_attempts_mask=None) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    out = {"auc": roc_auc_score(y, p),
           "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
           "ece": expected_calibration_error(y, p)}
    if first_attempts_mask is not None:
        m = np.asarray(first_attempts_mask)
        out["auc_first3"] = roc_auc_score(y[m], p[m])
    return out


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Mean prediction and observed correctness per probability bin."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    d = pd.DataFrame({"bin": idx, "y": y, "p": p})
    t = d.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    t["bin_low"] = edges[t.index]
    return t.reset_index()
