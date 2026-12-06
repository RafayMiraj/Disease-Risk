"""Train, compare, tune, evaluate and save the Disease Risk models.   Run:  python train.py"""
import json, time, warnings
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import loguniform, randint
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from preprocessing import *

warnings.filterwarnings("ignore")
SEED = 42
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ---------------------------------------------------------------- 1. data processing
df = load_and_clean(verbose=True)
outl = detect_outliers_iqr(df); print("\nOutlier report (IQR):\n", outl.to_string(index=False))
outl.to_csv("reports/outlier_report.csv", index=False)
X, y = df[RAW_FEATURES], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"\nTrain {X_tr.shape}, Test {X_te.shape}, disease rate train={y_tr.mean():.2f} test={y_te.mean():.2f}")

def make(est): return Pipeline([("prep", build_preprocessor()), ("model", est)])

# ---------------------------------------------------------------- 2/3. models + tuning
# (estimator, search type, param space)
SPECS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED), "grid",
        {"model__C": [0.01, 0.1, 1, 10, 100], "model__penalty": ["l2"], "model__class_weight": [None, "balanced"]}),
    "K-Nearest Neighbors": (KNeighborsClassifier(), "grid",
        {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21], "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
    "SVM (RBF)": (SVC(probability=True, random_state=SEED), "random",
        {"model__C": loguniform(1e-2, 1e2), "model__gamma": loguniform(1e-3, 1e0), "model__kernel": ["rbf", "linear"]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED), "random",
        {"model__n_estimators": randint(100, 500), "model__max_depth": [None, 3, 5, 8, 12],
         "model__min_samples_leaf": randint(1, 8), "model__max_features": ["sqrt", "log2", 0.5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), "random",
        {"model__n_estimators": randint(50, 300), "model__learning_rate": loguniform(0.01, 0.3),
         "model__max_depth": [1, 2, 3, 4], "model__subsample": [0.6, 0.8, 1.0]}),
}

def evaluate(model, name, stage):
    p = model.predict_proba(X_te)[:, 1]; pred = (p >= 0.5).astype(int)
    return {"Model": name, "Stage": stage, "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred), "ROC-AUC": roc_auc_score(y_te, p)}

rows, tuned, best_params = [], {}, {}
for name, (est, kind, space) in SPECS.items():
    t0 = time.time()
    base = make(est).fit(X_tr, y_tr)
    cv_base = cross_val_score(make(est), X_tr, y_tr, cv=CV, scoring="roc_auc").mean()
    r = evaluate(base, name, "Before tuning"); r["CV ROC-AUC"] = cv_base; rows.append(r)

    if kind == "grid":
        s = GridSearchCV(make(est), space, cv=CV, scoring="roc_auc", n_jobs=-1)
    else:
        s = RandomizedSearchCV(make(est), space, n_iter=40, cv=CV, scoring="roc_auc", n_jobs=-1, random_state=SEED)
    s.fit(X_tr, y_tr)
    r = evaluate(s.best_estimator_, name, "After tuning"); r["CV ROC-AUC"] = s.best_score_; rows.append(r)
    tuned[name] = s.best_estimator_
    best_params[name] = {"search": "GridSearchCV" if kind == "grid" else "RandomizedSearchCV",
                         "params": {k.replace("model__", ""): (float(v) if isinstance(v, (np.floating, float)) else
                                    int(v) if isinstance(v, (np.integer,)) else v) for k, v in s.best_params_.items()}}
    print(f"{name:22s} {kind:6s} CV AUC {cv_base:.3f} -> {s.best_score_:.3f}   ({time.time()-t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv("reports/model_comparison.csv", index=False)
print("\n", res.round(3).to_string(index=False))

# ---------------------------------------------------------------- model selection (on CV, NOT on test)
after = res[res.Stage == "After tuning"].set_index("Model")
best_name = after["CV ROC-AUC"].idxmax()
best = tuned[best_name]
print(f"\nBEST MODEL (highest 5-fold CV ROC-AUC): {best_name}")

# ---------------------------------------------------------------- reports / plots
sns.set_theme(style="whitegrid")
# before vs after tuning
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(data=res, x="Model", y="CV ROC-AUC", hue="Stage", ax=ax); ax.set_ylim(0.7, 1)
ax.set_title("5-fold CV ROC-AUC: before vs after hyper-parameter tuning"); plt.xticks(rotation=15)
plt.tight_layout(); plt.savefig("reports/tuning_comparison.png", dpi=130); plt.close()
# ROC curves
fig, ax = plt.subplots(figsize=(6, 5))
for n, m in tuned.items():
    fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1]); ax.plot(fpr, tpr, label=f"{n} ({after.loc[n,'ROC-AUC']:.2f})")
ax.plot([0, 1], [0, 1], "k--"); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set, tuned)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("reports/roc_curves.png", dpi=130); plt.close()
# confusion matrices for every tuned model
cms = {}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
for ax, (n, m) in zip(axes, tuned.items()):
    cm = confusion_matrix(y_te, m.predict(X_te)); cms[n] = cm.tolist()
    ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"]).plot(ax=ax, colorbar=False, cmap="Blues"); ax.set_title(n, fontsize=9)
plt.tight_layout(); plt.savefig("reports/confusion_matrices.png", dpi=130); plt.close()

# feature importance (permutation on raw features -> model-agnostic, works for the whole pipeline)
imp_all = {}
for n, m in tuned.items():
    pi = permutation_importance(m, X_te, y_te, n_repeats=30, random_state=SEED, scoring="roc_auc")
    imp_all[n] = dict(zip(RAW_FEATURES, pi.importances_mean.round(4).tolist()))
imp = pd.Series(imp_all[best_name]).sort_values()
fig, ax = plt.subplots(figsize=(7, 5)); imp.rename(LABELS).plot.barh(ax=ax, color="#c0392b")
ax.set_title(f"Permutation importance – {best_name}"); ax.set_xlabel("Drop in ROC-AUC when feature shuffled")
plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 4. saving
joblib.dump(best, "models/best_model.joblib")
joblib.dump(tuned, "models/all_models.joblib")
meta = {"best_model": best_name, "best_params": best_params, "n_train": len(X_tr), "n_test": len(X_te),
        "test_metrics": {n: after.loc[n, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].astype(float).round(4).to_dict() for n in after.index},
        "confusion_matrices": cms, "feature_importance": imp_all,
        "feature_defaults": {c: float(X[c].median()) for c in NUMERIC_BASE}}
json.dump(meta, open("models/metadata.json", "w"), indent=2)
df.to_csv("data/heart_clean.csv", index=False)
print("\nSaved models/best_model.joblib, all_models.joblib, metadata.json + reports/*")
