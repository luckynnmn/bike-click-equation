"""
Robustness checks for the click equation (numbers used in the paper).

Run after (or instead of) build_equation.py:
    python robustness_checks.py

Checks
  1. Estimator      : Normal Equation vs. an independent least-squares solver
  2. Controls       : nested specifications M1-M5 (5-fold CV and profile-grouped CV)
  3. Model family   : linear regression vs. logistic regression vs. random forest
  4. Sample size    : clicks per coefficient + learning curve
  5. Importance     : leave-one-feature-out
  6. Thresholds     : what happens at 0.5 and at the average click rate

Needs scikit-learn (only for check 3 and the grouped folds).
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from build_equation import (load_data, design_matrix, normal_equation, auc,
                            stratified_split, MODELS, TARGET, OUT)

ALL = MODELS["full"]
SPECS = {
    "M1 Targeting only": ["Targeting Category"],
    "M2 + Device, Age (simple model)": ["Targeting Category", "Device Type", "Age"],
    "M3 + Format": ["Targeting Category", "Device Type", "Age", "Format"],
    "M4 + Gender, Brand, Purchasing power": ["Targeting Category", "Device Type", "Age",
                                             "Format", "Gender", "Brand Mentions",
                                             "Purchasing Power Level"],
    "M5 + Ad group (full model)": ALL,
}


def lpm_scores(train_df, test_df, y_train, features):
    Xa, _, lv = design_matrix(train_df, features)
    Xb, _, _ = design_matrix(test_df, features, lv)
    b, _ = normal_equation(Xa, y_train)
    return Xb @ b, Xa.shape[1]


def cv_auc(df, y, features, folds):
    out = []
    for tr, te in folds:
        s, _ = lpm_scores(df.iloc[tr], df.iloc[te], y[tr], features)
        out.append(auc(y[te], s))
    return np.mean(out), np.std(out)


def main():
    OUT.mkdir(exist_ok=True)
    train, _ = load_data()
    y = train[TARGET].to_numpy(float)
    X_only = train.drop(columns=[TARGET])

    # same 5 folds as build_equation.py, so CV numbers match across scripts
    fold = np.random.default_rng(0).permutation(len(y)) % 5
    skf = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    profile = X_only[ALL].astype(str).agg("|".join, axis=1)
    gkf = list(GroupKFold(5).split(X_only, y, groups=profile))

    tr_mask, va_mask = stratified_split(y)
    tr_df, va_df = train[tr_mask], train[va_mask]
    y_tr, y_va = y[tr_mask], y[va_mask]
    report = []

    # 1. Estimator --------------------------------------------------------
    X, _, _ = design_matrix(train, ALL)
    b_ne, _ = normal_equation(X, y)
    b_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    diff = float(np.max(np.abs(X @ b_ne - X @ b_ls)))
    report.append(f"1. Estimator: max |prediction difference| Normal Equation vs lstsq = {diff:.1e}")

    # 2. Nested specifications -------------------------------------------
    rows = []
    for name, f in SPECS.items():
        s, k = lpm_scores(tr_df, va_df, y_tr, f)
        m, sd = cv_auc(train, y, f, skf)
        gm, _ = cv_auc(train, y, f, gkf)
        rows.append({"specification": name, "coefficients": k - 1,
                     "clicks_per_coef": round(y_tr.sum() / (k - 1), 1),
                     "val_rmse": round(float(np.sqrt(np.mean((y_va - s) ** 2))), 4),
                     "val_auc": round(auc(y_va, s), 3),
                     "cv_auc": round(m, 3), "cv_sd": round(sd, 3),
                     "grouped_cv_auc": round(gm, 3)})
    specs = pd.DataFrame(rows)
    specs.to_csv(OUT / "robust_specifications.csv", index=False)
    report.append("2. Nested specifications\n" + specs.to_string(index=False))

    # 3. Model families ----------------------------------------------------
    rows = []
    for label, f in [("simple", MODELS["simple"]), ("full", ALL)]:
        D = pd.get_dummies(X_only[f], drop_first=True).astype(float)
        res = {"features": label}
        res["linear_regression"] = cv_auc(train, y, f, skf)[0]
        for name, mdl in [("logistic_regression", LogisticRegression(max_iter=5000, C=1e6)),
                          ("random_forest", RandomForestClassifier(
                              300, min_samples_leaf=20, random_state=0, n_jobs=-1))]:
            a = []
            for tr, te in skf:
                mdl.fit(D.iloc[tr], y[tr])
                a.append(auc(y[te], mdl.predict_proba(D.iloc[te])[:, 1]))
            res[name] = np.mean(a)
        rows.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})
    fam = pd.DataFrame(rows)
    fam.to_csv(OUT / "robust_model_families.csv", index=False)
    report.append("3. Model families (5-fold CV AUC)\n" + fam.to_string(index=False))

    # 4. Learning curve ----------------------------------------------------
    rng = np.random.default_rng(1)
    order = rng.permutation(np.where(tr_mask)[0])
    rows = []
    for frac in [0.05, 0.10, 0.20, 0.50, 0.80, 1.00]:
        idx = order[: int(len(order) * frac)]
        sub = train.iloc[idx]
        Xa, _, lv = design_matrix(sub, ALL, levels={f: sorted(train[f].unique()) for f in ALL})
        Xb, _, _ = design_matrix(va_df, ALL, lv)
        b, _ = normal_equation(Xa, y[idx])
        rows.append({"training_ads": len(idx),
                     "train_rmse": round(float(np.sqrt(np.mean((y[idx] - Xa @ b) ** 2))), 4),
                     "val_rmse": round(float(np.sqrt(np.mean((y_va - Xb @ b) ** 2))), 4),
                     "val_auc": round(auc(y_va, Xb @ b), 3)})
    lc = pd.DataFrame(rows)
    lc.to_csv(OUT / "robust_learning_curve.csv", index=False)
    report.append("4. Learning curve (full model)\n" + lc.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lc["training_ads"], lc["train_rmse"], "o-", label="Training RMSE", color="#2471a3")
    ax.plot(lc["training_ads"], lc["val_rmse"], "o-", label="Validation RMSE", color="#c0392b")
    ax.set_xlabel("Number of training ads")
    ax.set_ylabel("RMSE")
    ax.set_title("Learning curve: more rows add little after ~1,500 ads", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "chart_learning_curve.png", dpi=200)
    plt.close(fig)

    # 5. Leave-one-feature-out --------------------------------------------
    base = cv_auc(train, y, ALL, skf)[0]
    rows = []
    for f in ALL:
        m, _ = cv_auc(train, y, [g for g in ALL if g != f], skf)
        rows.append({"dropped_feature": f, "cv_auc": round(m, 3), "change": round(m - base, 3)})
    lofo = pd.DataFrame(rows).sort_values("change")
    lofo.to_csv(OUT / "robust_leave_one_out.csv", index=False)
    report.append(f"5. Leave-one-feature-out (full model CV AUC {base:.3f})\n" + lofo.to_string(index=False))

    # 6. Thresholds --------------------------------------------------------
    s_va, _ = lpm_scores(tr_df, va_df, y_tr, ALL)
    rows = []
    for t in [0.5, float(y_tr.mean())]:
        pred = s_va >= t
        tp = (pred & (y_va == 1)).sum()
        rows.append({"threshold": round(t, 3), "ads_flagged": f"{pred.mean()*100:.0f}%",
                     "accuracy": round(float((pred == (y_va == 1)).mean()), 3),
                     "precision": round(tp / pred.sum(), 3) if pred.sum() else 0.0,
                     "recall": round(tp / (y_va == 1).sum(), 3)})
    th = pd.DataFrame(rows)
    th.to_csv(OUT / "robust_thresholds.csv", index=False)
    report.append("6. Thresholds (full model, validation set)\n" + th.to_string(index=False))
    report.append(f"   Validation predictions below 0: {(s_va < 0).mean()*100:.1f}% (min {s_va.min():.3f})")

    # 7. Out-of-fold deciles on all 9,661 ads (more stable than one split) --
    rows, curves = [], {}
    for label, f in [("simple", MODELS["simple"]), ("full", ALL)]:
        oof = np.zeros(len(y))
        for tr, te in skf:
            oof[te], _ = lpm_scores(train.iloc[tr], train.iloc[te], y[tr], f)
        d = pd.DataFrame({"y": y, "s": oof})
        d["decile"] = pd.qcut(d["s"].rank(method="first", ascending=False), 10, labels=range(1, 11))
        t = d.groupby("decile", observed=True)["y"].agg(ads="size", clicks="sum").reset_index()
        t["click_rate"] = (t["clicks"] / t["ads"] * 100).round(1)
        t["share_of_clicks"] = (t["clicks"] / t["clicks"].sum() * 100).round(1)
        t.insert(0, "model", label)
        rows.append(t)
        curves[label] = t
    oof_t = pd.concat(rows)
    oof_t.to_csv(OUT / "robust_oof_deciles.csv", index=False)
    report.append("7. Out-of-fold deciles (all ads)\n" + oof_t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(1, 11)
    ax.bar(x - 0.2, curves["simple"]["click_rate"], 0.4, label="Simple model (3 variables)", color="#7fb3d5")
    ax.bar(x + 0.2, curves["full"]["click_rate"], 0.4, label="Full model (8 variables)", color="#1f618d")
    ax.axhline(y.mean() * 100, color="#c0392b", ls="--", lw=1)
    ax.text(7.6, y.mean() * 100 + 0.4, f"average {y.mean()*100:.1f}%", color="#c0392b", va="bottom")
    ax.set_xticks(x)
    ax.set_xlabel("Ads sorted by out-of-fold score (1 = top 10%, 10 = bottom 10%)")
    ax.set_ylabel("Actual click rate (%)")
    ax.set_title("Both models find the weakest ads; only the full model finds the best ones",
                 loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "chart_oof_deciles.png", dpi=200)
    plt.close(fig)

    # EDA numbers used in the paper ---------------------------------------
    eda = []
    for f in ["Targeting Category", "Age", "Device Type", "Group"]:
        t = train.groupby(f)[TARGET].agg(ads="size", click_rate="mean").reset_index()
        t.insert(0, "variable", f)
        t = t.rename(columns={f: "level"})
        eda.append(t)
    eda = pd.concat(eda)
    eda["click_rate"] = (eda["click_rate"] * 100).round(1)
    eda.to_csv(OUT / "eda_click_rates.csv", index=False)
    plot_eda(eda)

    text = "\n\n".join(report)
    (OUT / "robustness_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def plot_eda(eda):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [7, 7, 3]})
    for ax, f in zip(axes, ["Targeting Category", "Age", "Device Type"]):
        t = eda[eda["variable"] == f].sort_values("click_rate", ascending=False)
        ax.bar(t["level"], t["click_rate"], color="#2471a3", alpha=0.85)
        ax.axhline(12.3, color="#c0392b", ls="--", lw=1)
        ax.set_title(f, loc="left", fontweight="bold", fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Click rate (%)")
    fig.suptitle("Click rate by targeting, age and device (dashed line = 12.3% average)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "chart_eda.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
