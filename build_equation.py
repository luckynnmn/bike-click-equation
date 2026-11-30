"""
Build a simple, explainable "click equation" for bicycle search ads.

Model: Linear Probability Model (OLS on a 0/1 click outcome),
solved with the Normal Equation:  beta = (X'X)^-1 X'y

The goal is NOT to forecast sales. The goal is to show, in plain numbers,
which campaign choices are associated with a higher or lower chance of a click,
so a marketer can decide where to test budget first.

Run:
    python build_equation.py              # simple 3-driver story model (default)
    python build_equation.py --model full # all 8 usable attributes, for comparison

Outputs are written to ./outputs/
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"

TARGET = "click"

# Reference (baseline) level for each variable. Every coefficient is read as
# "percentage points different from this baseline ad".
# Baselines are the most common, "typical" ad so the intercept is meaningful.
REFERENCE = {
    "Targeting Category": "Target queries",
    "Device Type": "Desktop",
    "Age": "35-44",
    "Format": "Graphic",
    "Gender": "Male",
    "Brand Mentions": "Not specified",
    "Purchasing Power Level": "Other",
    "Group": "Bike Buy",
}

MODELS = {
    # Three levers a marketer actually controls, and the ones with the clearest signal.
    "simple": ["Targeting Category", "Device Type", "Age"],
    # Everything usable (Platform Type is constant, Format.1 duplicates Format).
    "full": ["Targeting Category", "Device Type", "Age", "Format", "Gender",
             "Brand Mentions", "Purchasing Power Level", "Group"],
}


# --------------------------------------------------------------------------
# 1. Load and clean
# --------------------------------------------------------------------------
def load_data():
    train = pd.read_csv(DATA / "train_bike_english_final_english.csv")
    test = pd.read_csv(DATA / "test_bike_english_final_english.csv")

    drop = ["Unnamed: 0", "Unnamed: 0.1", "Format.1", "Platform Type"]
    train = train.drop(columns=[c for c in drop if c in train.columns])
    test = test.drop(columns=[c for c in drop if c in test.columns])

    # The column is called "wCTR (%)" but it only takes values 0 and 1:
    # it is a click / no-click flag per ad, not a rate.
    train = train.rename(columns={"wCTR (%)": TARGET})
    return train, test


# --------------------------------------------------------------------------
# 2. Design matrix (one-hot with an explicit baseline)
# --------------------------------------------------------------------------
def design_matrix(df, features, levels=None):
    """Return X (with intercept) and the list of column names.
    `levels` fixes the category set so test data gets identical columns."""
    if levels is None:
        levels = {f: sorted(df[f].unique()) for f in features}
    cols, names = [np.ones(len(df))], ["Intercept"]
    for f in features:
        ref = REFERENCE[f]
        for lvl in levels[f]:
            if lvl == ref:
                continue
            cols.append((df[f] == lvl).astype(float).to_numpy())
            names.append(f"{f} = {lvl}")
    return np.column_stack(cols), names, levels


# --------------------------------------------------------------------------
# 3. Normal Equation + robust (HC3) standard errors
# --------------------------------------------------------------------------
def normal_equation(X, y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    return beta, XtX_inv


def hc3_se(X, y, beta, XtX_inv):
    """Heteroskedasticity-robust SEs. Needed because a 0/1 outcome is
    heteroskedastic by construction."""
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)  # leverage
    w = (resid / (1 - h)) ** 2
    meat = (X * w[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(cov))


def p_value(z):
    return math.erfc(abs(z) / math.sqrt(2))


# --------------------------------------------------------------------------
# 4. Simple evaluation helpers (no sklearn needed)
# --------------------------------------------------------------------------
def auc(y, score):
    """ROC-AUC via the rank formula, with ties handled."""
    r = pd.Series(score).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def decile_table(y, score):
    df = pd.DataFrame({"y": y, "score": score})
    # rank first so ties don't break qcut
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), 10,
                           labels=range(1, 11))
    t = df.groupby("decile", observed=True).agg(ads=("y", "size"),
                                                clicks=("y", "sum"),
                                                avg_score=("score", "mean"))
    t["click_rate"] = t["clicks"] / t["ads"]
    t["lift"] = t["click_rate"] / df["y"].mean()
    t["cum_share_of_clicks"] = t["clicks"].cumsum() / t["clicks"].sum()
    return t


def stratified_split(y, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx_val = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        idx_val.extend(idx[: int(round(len(idx) * test_frac))])
    mask = np.zeros(len(y), bool)
    mask[idx_val] = True
    return ~mask, mask


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="simple")
    args = ap.parse_args()
    features = MODELS[args.model]
    OUT.mkdir(exist_ok=True)
    tag = args.model

    train, test = load_data()
    y_all = train[TARGET].to_numpy(float)
    base_rate = y_all.mean()

    # ---- honest out-of-sample check: 80/20 stratified split ----
    tr, va = stratified_split(y_all)
    X_tr, names, levels = design_matrix(train[tr], features)
    X_va, _, _ = design_matrix(train[va], features, levels)
    b_tr, _ = normal_equation(X_tr, y_all[tr])
    s_va = X_va @ b_tr
    val_auc = auc(y_all[va], s_va)
    val_rmse = float(np.sqrt(np.mean((y_all[va] - s_va) ** 2)))
    base_rmse = float(np.sqrt(np.mean((y_all[va] - y_all[tr].mean()) ** 2)))
    deciles = decile_table(y_all[va], s_va)

    # ---- 5-fold CV AUC: shows how much one split can move the number ----
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(y_all)) % 5
    cv_aucs = []
    for k in range(5):
        a, b = fold != k, fold == k
        Xa, _, lv = design_matrix(train[a], features)
        Xb, _, _ = design_matrix(train[b], features, lv)
        bk, _ = normal_equation(Xa, y_all[a])
        cv_aucs.append(auc(y_all[b], Xb @ bk))

    # ---- final equation: fit on all labelled data ----
    X, names, levels = design_matrix(train, features)
    beta, XtX_inv = normal_equation(X, y_all)
    se = hc3_se(X, y_all, beta, XtX_inv)
    fitted = X @ beta
    r2 = 1 - np.sum((y_all - fitted) ** 2) / np.sum((y_all - base_rate) ** 2)

    coef = pd.DataFrame({
        "term": names,
        "coef": beta,
        "pct_points": beta * 100,
        "robust_se": se,
        "p_value": [p_value(b / s) if s > 0 else np.nan for b, s in zip(beta, se)],
    })
    # how many ads sit behind each term (small groups = shaky estimates)
    counts = [len(train)]
    for n in names[1:]:
        f, lvl = n.split(" = ", 1)
        counts.append(int((train[f] == lvl).sum()))
    coef["n_ads"] = counts
    coef["significant_5pct"] = coef["p_value"] < 0.05
    coef.to_csv(OUT / f"coefficients_{tag}.csv", index=False)

    # ---- the equation, written for humans ----
    lines = []
    lines.append(f"CLICK EQUATION ({tag} model)  -  Linear Probability Model, Normal Equation")
    lines.append("=" * 78)
    lines.append("P(click) = intercept + sum of the adjustments that apply to the ad")
    lines.append("")
    base_desc = ", ".join(f"{f}: {REFERENCE[f]}" for f in features)
    lines.append(f"Baseline ad  ->  {base_desc}")
    lines.append(f"Intercept     =  {beta[0]*100:6.2f}%   (predicted click chance of the baseline ad)")
    lines.append("")
    for f in features:
        lines.append(f"{f}")
        sub = coef[coef["term"].str.startswith(f + " = ")].sort_values("coef", ascending=False)
        for _, r in sub.iterrows():
            lvl = r["term"].split(" = ", 1)[1]
            star = "*" if r["significant_5pct"] else " "
            warn = "   (small group, read with care)" if r["n_ads"] < 100 else ""
            lines.append(f"   {lvl:<34} {r['pct_points']:+6.2f} pts {star}  n={r['n_ads']}{warn}")
        lines.append("")
    lines.append("* = significant at 5% using robust (HC3) standard errors")
    lines.append("")
    lines.append("HOW GOOD IS IT? (validation set, 20% hold-out)")
    lines.append(f"   Overall click rate          : {base_rate*100:.1f}%")
    lines.append(f"   R-squared (all data)        : {r2:.3f}   -> explains very little of WHO clicks")
    lines.append(f"   RMSE  model vs. mean-only   : {val_rmse:.4f} vs {base_rmse:.4f}")
    lines.append(f"   ROC-AUC                     : {val_auc:.3f}   -> but ranks ads better than chance (0.5)")
    lines.append(f"   5-fold CV ROC-AUC           : {np.mean(cv_aucs):.3f} +/- {np.std(cv_aucs):.3f}")
    top, bottom = deciles.iloc[0], deciles.iloc[-1]
    lines.append(f"   Top 10% of ads by score     : {top['click_rate']*100:.1f}% click rate "
                 f"({top['lift']:.2f}x the average)")
    lines.append(f"   Bottom 10% of ads by score  : {bottom['click_rate']*100:.1f}% click rate "
                 f"({bottom['lift']:.2f}x the average)")
    lines.append(f"   Out-of-range predictions    : {(fitted < 0).mean()*100:.1f}% below 0, "
                 f"{(fitted > 1).mean()*100:.1f}% above 1")
    lines.append("")
    lines.append("READ IT AS: a scorecard for prioritising budget tests, not a sales forecast.")
    text = "\n".join(lines)
    (OUT / f"equation_{tag}.txt").write_text(text, encoding="utf-8")
    print(text)

    deciles.to_csv(OUT / f"decile_lift_{tag}.csv")

    # ---- every combination the model can see, ranked (the "playbook") ----
    seg = (train.groupby(features).agg(ads=(TARGET, "size"), actual_click_rate=(TARGET, "mean"))
           .reset_index())
    Xs, _, _ = design_matrix(seg, features, levels)
    seg["predicted_click_rate"] = Xs @ beta
    seg = seg.sort_values("predicted_click_rate", ascending=False)
    seg.to_csv(OUT / f"segment_ranking_{tag}.csv", index=False)

    # ---- score the unlabelled Kaggle test ads ----
    Xt, _, _ = design_matrix(test, features, levels)
    out_test = test.copy()
    out_test["predicted_click_score"] = Xt @ beta
    out_test["priority_rank"] = out_test["predicted_click_score"].rank(ascending=False, method="first").astype(int)
    out_test.sort_values("priority_rank").to_csv(OUT / f"test_scored_{tag}.csv", index=False)

    # ---- charts ----
    plot_coefficients(coef, features, tag)
    plot_lift(deciles, base_rate, tag)
    print(f"\nFiles written to {OUT}")


def plot_coefficients(coef, features, tag):
    sub = coef[coef["term"] != "Intercept"].copy()
    sub = sub.sort_values("pct_points")
    ci = 1.96 * sub["robust_se"] * 100
    colors = ["#c0392b" if v < 0 else "#2471a3" for v in sub["pct_points"]]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(sub) + 1.5))
    ax.barh(sub["term"], sub["pct_points"], xerr=ci, color=colors, alpha=0.85,
            error_kw=dict(ecolor="#555", lw=0.8, capsize=2))
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Change in click probability vs. baseline ad (percentage points)")
    ax.set_title("What moves the chance of a click", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f"chart_coefficients_{tag}.png", dpi=200)
    plt.close(fig)


def plot_lift(deciles, base_rate, tag):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, 11)
    ax.bar(x, deciles["click_rate"] * 100, color="#2471a3", alpha=0.85)
    ax.axhline(base_rate * 100, color="#c0392b", ls="--", lw=1)
    ax.text(0.5, base_rate * 100 + 0.4, f"average {base_rate*100:.1f}%", va="bottom", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xlabel("Ads grouped by model score (1 = top 10%)")
    ax.set_ylabel("Actual click rate (%)")
    ax.set_title(f"Actual click rate by model-score decile ({tag} model)",
                 loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f"chart_lift_{tag}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
