"""
Airline Passenger Satisfaction Prediction - complete ML pipeline
-----------------------------------------------------------------
Same workflow as ML_Project.ipynb, as a runnable script:
  load -> EDA figures -> feature engineering -> stratified 70/30 split ->
  preprocessing pipeline (fit on TRAIN only) -> baseline + 6-7 models ->
  hyperparameter tuning (RandomizedSearchCV) -> evaluation -> interpretation ->
  save best model for the Streamlit app.

Run:   python train_model.py
Needs: Dataset/train.csv and Dataset/test.csv (Kaggle: teejmahal20/airline-passenger-satisfaction)
"""
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                       # no display needed: figures are saved to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:                          # XGBoost is optional
    HAS_XGB = False

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# ----------------------------------------------------------------------------- settings
BASE = Path(__file__).resolve().parent
MODEL_DIR, REPORT_DIR = BASE / "models", BASE / "reports"
FIG_DIR = REPORT_DIR / "figures"
for d in (MODEL_DIR, REPORT_DIR, FIG_DIR):          # (old version crashed: 'reports' folder was never created)
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "satisfaction"
TEST_SIZE = 0.30                                    # required 70/30 split
TUNE_SAMPLE = 30000                                 # rows used during the hyper-parameter search (speed)
CV_FOLDS = int(os.environ.get("CV_FOLDS", 5))      # folds for the CV-F1 column (use 3 on slow PCs)
N_ITER = 10                                         # random-search iterations per model

RATING_COLS = ['Inflight wifi service', 'Departure/Arrival time convenient', 'Ease of Online booking',
               'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
               'Inflight entertainment', 'On-board service', 'Leg room service', 'Baggage handling',
               'Checkin service', 'Inflight service', 'Cleanliness']
CAT_COLS = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
NUM_COLS = ['Age', 'Flight Distance']
DELAY_COLS = ['Departure Delay in Minutes', 'Arrival Delay in Minutes']
ENGINEERED = ['Avg_Service_Rating', 'Delay_Diff']


def log(msg):
    print(msg, flush=True)


def find_data_dir():
    for c in [BASE / "data", BASE / "Dataset", BASE.parent / "Dataset", Path("Dataset"), Path("data")]:
        if (c / "train.csv").exists() and (c / "test.csv").exists():
            return c
    raise FileNotFoundError("train.csv / test.csv not found. Put them in ../Dataset or ./data "
                            "(download: https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)")


def load_data():
    d = find_data_dir()
    # The Kaggle release is split in two files; we merge them and make our own stratified 70/30 split.
    df = pd.concat([pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in ["Unnamed: 0", "id"] if c in df.columns])   # identifiers, not predictors
    df[TARGET] = df[TARGET].map({"satisfied": 1, "neutral or dissatisfied": 0})
    return df


def add_features(data):
    """Row-wise feature engineering (uses only the row itself -> no leakage). Also used by app.py."""
    out = data.copy()
    out["Avg_Service_Rating"] = out[RATING_COLS].replace(0, np.nan).mean(axis=1)   # 0 = 'not applicable'
    out["Delay_Diff"] = out["Arrival Delay in Minutes"] - out["Departure Delay in Minutes"]
    return out


# ----------------------------------------------------------------------------- EDA figures
def eda_figures(df):
    log("Creating EDA figures ...")
    # 1. target distribution
    c = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Neutral/Dissatisfied", "Satisfied"], c.values, color=["#E07A5F", "#3D9970"])
    for i, v in enumerate(c.values):
        ax.text(i, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom")
    ax.set_title("Target distribution"); ax.set_ylim(0, c.max() * 1.2)
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_target.png", dpi=150); plt.close()

    # 2. satisfaction rate by category
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col in zip(axes, ["Class", "Type of Travel", "Customer Type"]):
        r = (df.groupby(col)[TARGET].mean() * 100).sort_values()
        ax.barh(r.index, r.values, color="#2A6F97")
        for i, v in enumerate(r.values):
            ax.text(v + 1, i, f"{v:.0f}%", va="center")
        ax.set_title(f"% satisfied by {col}"); ax.set_xlim(0, 100)
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_categorical.png", dpi=150); plt.close()

    # 3. rating gap
    m = df.groupby(TARGET)[RATING_COLS].mean().T
    m.columns = ["Neutral/Dissatisfied", "Satisfied"]
    m["Gap"] = m["Satisfied"] - m["Neutral/Dissatisfied"]
    m = m.sort_values("Gap")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    m[["Neutral/Dissatisfied", "Satisfied"]].plot(kind="barh", ax=ax, color=["#E07A5F", "#3D9970"])
    ax.set_title("Average service rating by satisfaction"); ax.set_xlabel("Average rating (0-5)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_ratings.png", dpi=150); plt.close()
    m.sort_values("Gap", ascending=False).round(3).to_csv(REPORT_DIR / "rating_gaps.csv")

    # 4. correlation heatmap
    cols = NUM_COLS + DELAY_COLS + RATING_COLS + [TARGET]
    plt.figure(figsize=(11, 9))
    sns.heatmap(df[cols].corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f", annot_kws={"size": 6})
    plt.title("Correlation heatmap"); plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_correlation.png", dpi=150); plt.close()

    # 5. distributions (delays are heavily skewed)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    sns.histplot(df["Age"], bins=40, ax=axes[0], color="#2A6F97")
    sns.histplot(df["Flight Distance"], bins=40, ax=axes[1], color="#2A6F97")
    sns.histplot(df["Departure Delay in Minutes"].clip(upper=300), bins=40, ax=axes[2], color="#2A6F97")
    axes[2].set_title("Departure delay (clipped at 300 for display)")
    axes[0].set_title("Age"); axes[1].set_title("Flight Distance")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_distributions.png", dpi=150); plt.close()

    return {"rows": int(len(df)), "n_features": int(len(df.columns) - 1),
            "missing": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
            "duplicates": int(df.duplicated().sum()),
            "pct_satisfied": float(df[TARGET].mean() * 100),
            "corr_delays": float(df[DELAY_COLS[0]].corr(df[DELAY_COLS[1]])),
            "pct_satisfied_by": {col: (df.groupby(col)[TARGET].mean() * 100).round(1).to_dict()
                                 for col in CAT_COLS}}


# ----------------------------------------------------------------------------- preprocessing
def build_preprocessor():
    # fitted on TRAIN data only (inside Pipeline) -> no data leakage
    delay_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # tame skew/outliers
                           ("scale", StandardScaler())])
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
    return ColumnTransformer([("delay", delay_pipe, DELAY_COLS),
                              ("num", numeric_pipe, NUM_COLS + RATING_COLS + ENGINEERED),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
                             verbose_feature_names_out=False)


def make_pipe(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def get_models():
    m = {"Dummy (Baseline)": DummyClassifier(strategy="most_frequent"),
         "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
         "Decision Tree": DecisionTreeClassifier(random_state=SEED),
         "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
         "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
         "Naive Bayes": GaussianNB(),
         "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED)}
    if HAS_XGB:
        m["XGBoost"] = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                                     eval_metric="logloss", n_jobs=-1, random_state=SEED)
    return m


def get_param_grids():
    g = {"Decision Tree": {"model__max_depth": [5, 8, 10, 15, 20, None],
                           "model__min_samples_leaf": [1, 5, 10, 20],
                           "model__criterion": ["gini", "entropy"]},
         "Random Forest": {"model__n_estimators": [100, 200, 300],
                           "model__max_depth": [10, 20, 30, None],
                           "model__min_samples_leaf": [1, 2, 5],
                           "model__max_features": ["sqrt", "log2", 0.5]}}
    if HAS_XGB:
        g["XGBoost"] = {"model__n_estimators": [200, 400, 600], "model__max_depth": [4, 6, 8],
                        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                        "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.7, 0.9, 1.0]}
    else:
        g["Gradient Boosting"] = {"model__max_iter": [100, 200, 400], "model__max_depth": [None, 6, 10],
                                  "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                                  "model__l2_regularization": [0.0, 0.1, 1.0]}
    return g


def clean(v):
    return v.item() if hasattr(v, "item") else v


# ----------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    df = load_data()
    log(f"Loaded {df.shape[0]:,} rows x {df.shape[1] - 1} features (+ target)")
    eda_info = eda_figures(df)

    df = add_features(df).drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    log(f"Train {X_train.shape} | Test {X_test.shape}")

    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    results, preds, probs, fitted = [], {}, {}, {}

    def evaluate(name, pipe, run_cv=True):
        t0 = time.time()
        pipe.fit(X_train, y_train)
        fit_time = time.time() - t0
        yp, pr = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, yp).ravel()
        row = {"Model": name, "Accuracy": accuracy_score(y_test, yp),
               "Precision": precision_score(y_test, yp, zero_division=0), "Recall": recall_score(y_test, yp),
               "Specificity": tn / (tn + fp), "F1-Score": f1_score(y_test, yp),
               "ROC-AUC": roc_auc_score(y_test, pr), "PR-AUC": average_precision_score(y_test, pr),
               "Fit time (s)": fit_time, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
        # CV F1 on the training set (KNN skipped: very slow, prediction cost grows with data size)
        row["CV F1 (mean)"] = (cross_val_score(clone(pipe), X_train, y_train, cv=cv, scoring="f1").mean()
                               if run_cv and name != "KNN" else np.nan)
        results.append(row); preds[name], probs[name], fitted[name] = yp, pr, pipe
        log(f"  {name:<28} acc={row['Accuracy']:.4f} f1={row['F1-Score']:.4f} auc={row['ROC-AUC']:.4f} ({time.time() - t0:.0f}s)")

    log("\n== Default models =="); models = get_models()
    for n, m in models.items():
        evaluate(n, make_pipe(m), run_cv=(n != "Dummy (Baseline)"))

    log("\n== Hyper-parameter tuning (RandomizedSearchCV, 3-fold, F1) ==")
    idx = X_train.sample(n=min(TUNE_SAMPLE, len(X_train)), random_state=SEED).index
    tuning, best_params = [], {}
    for name, grid in get_param_grids().items():
        s = RandomizedSearchCV(make_pipe(clone(models[name])), grid, n_iter=N_ITER, scoring="f1",
                               cv=StratifiedKFold(3, shuffle=True, random_state=SEED), random_state=SEED,
                               n_jobs=-1, refit=False)
        s.fit(X_train.loc[idx], y_train.loc[idx])
        best_params[name] = s.best_params_
        tuning.append({"Model": name, "Best CV F1 (subset)": round(s.best_score_, 4),
                       "Best parameters": {k.replace("model__", ""): clean(v) for k, v in s.best_params_.items()}})
        log(f"  tuned {name}: cv f1={s.best_score_:.4f}  {s.best_params_}")
    for name, p in best_params.items():
        evaluate(f"{name} (Tuned)", make_pipe(clone(models[name])).set_params(**p))

    res = pd.DataFrame(results).set_index("Model").sort_values("F1-Score", ascending=False)
    res.round(4).to_csv(REPORT_DIR / "model_comparison.csv")
    with open(REPORT_DIR / "tuning_results.json", "w") as f:
        json.dump(tuning, f, indent=2, default=str)
    log("\n" + res.drop(columns=["TN", "FP", "FN", "TP"]).round(4).to_string())

    # ---------------- figures: comparison, confusion matrices, ROC, PR
    best_name = res.index[0]
    ax = res[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(kind="bar", figsize=(13, 5.5), width=.85)
    ax.set_ylim(0, 1.05); ax.set_title("Model performance comparison (test set)")
    plt.xticks(rotation=35, ha="right"); plt.legend(loc="lower right", ncol=5); plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=150); plt.close()

    top = res.index[:3]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for a, n in zip(axes, top):
        ConfusionMatrixDisplay.from_predictions(y_test, preds[n], display_labels=["Neutral/Dissat.", "Satisfied"],
                                                cmap="Blues", ax=a, colorbar=False)
        a.set_title(n, fontsize=10)
    plt.tight_layout(); plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for n in res.index:
        if n.startswith("Dummy"):
            continue
        RocCurveDisplay.from_predictions(y_test, probs[n], name=n, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, probs[n], name=n, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", label="Baseline"); axes[0].set_title("ROC curves"); axes[0].legend(fontsize=7)
    axes[1].set_title("Precision-Recall curves"); axes[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "roc_pr_curves.png", dpi=150); plt.close()

    # ---------------- interpretation
    log("\n== Feature importance ==")
    best_pipe = fitted[best_name]
    samp = X_test.sample(n=min(5000, len(X_test)), random_state=SEED)
    perm = permutation_importance(best_pipe, samp, y_test.loc[samp.index], scoring="f1",
                                  n_repeats=5, random_state=SEED, n_jobs=-1)
    perm_imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    perm_imp.to_csv(REPORT_DIR / "permutation_importance.csv", header=["mean_f1_drop"])

    rf = fitted["Random Forest (Tuned)"]
    rf_imp = pd.Series(rf.named_steps["model"].feature_importances_,
                       index=rf.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    rf_imp.to_csv(REPORT_DIR / "rf_feature_importance.csv", header=["importance"])

    lr = fitted["Logistic Regression"]
    coef = pd.Series(lr.named_steps["model"].coef_[0],
                     index=lr.named_steps["prep"].get_feature_names_out()).sort_values()
    coef.to_csv(REPORT_DIR / "logreg_coefficients.csv", header=["coef"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    perm_imp.head(12).iloc[::-1].plot(kind="barh", ax=axes[0], color="#E9A23B")
    axes[0].set_title(f"Permutation importance ({best_name})"); axes[0].set_xlabel("Mean drop in F1")
    rf_imp.head(12).iloc[::-1].plot(kind="barh", ax=axes[1], color="#2A9D8F")
    axes[1].set_title("Random Forest (tuned) importance")
    plt.tight_layout(); plt.savefig(FIG_DIR / "feature_importance.png", dpi=150); plt.close()
    log("  Top permutation features: " + ", ".join(perm_imp.head(6).index))

    # ---------------- error analysis
    err = X_test.copy()
    err["error"] = (y_test.values != preds[best_name]).astype(int)
    err["FP"] = ((y_test.values == 0) & (preds[best_name] == 1)).astype(int)
    err["FN"] = ((y_test.values == 1) & (preds[best_name] == 0)).astype(int)
    err_tables = {c: (err.groupby(c)[["error", "FP", "FN"]].mean() * 100).round(2).to_dict("index")
                  for c in ["Class", "Type of Travel", "Customer Type"]}
    err["Delay group"] = pd.cut(err["Departure Delay in Minutes"], [-1, 0, 15, 60, np.inf],
                                labels=["No delay", "1-15 min", "16-60 min", ">60 min"])
    err_tables["Delay group"] = {str(k): v for k, v in (err.groupby("Delay group")["error"].mean() * 100).round(2).items()}
    log("  error rate by Class: " + str({k: v["error"] for k, v in err_tables["Class"].items()}))

    # ---------------- save best model + info for the Streamlit app
    # (The saved pipeline expects the 22 raw columns + the 2 engineered ones created by add_features().)
    joblib.dump(best_pipe, MODEL_DIR / "best_model.pkl", compress=3)
    size_mb = (MODEL_DIR / "best_model.pkl").stat().st_size / 1e6
    raw_cols = [c for c in X.columns if c not in ENGINEERED]
    with open(MODEL_DIR / "model_info.json", "w") as f:
        json.dump({"best_model": best_name, "target": TARGET, "positive_class": "satisfied",
                   "feature_columns": raw_cols, "engineered_columns": ENGINEERED,
                   "categorical_columns": CAT_COLS,
                   "numeric_columns": [c for c in raw_cols if c not in CAT_COLS],
                   "test_metrics": {k: round(float(v), 4) for k, v in res.loc[best_name][
                       ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "PR-AUC"]].items()}},
                  f, indent=2)

    summary = {"eda": eda_info, "train_size": int(len(X_train)), "test_size": int(len(X_test)),
               "best_model": best_name, "model_size_mb": round(size_mb, 1), "tuning": tuning,
               "top_permutation": perm_imp.head(10).round(4).to_dict(),
               "top_rf": rf_imp.head(10).round(4).to_dict(),
               "logreg_top_pos": coef.tail(6).round(3).to_dict(), "logreg_top_neg": coef.head(6).round(3).to_dict(),
               "error_analysis": err_tables,
               "report_best": classification_report(y_test, preds[best_name], output_dict=True),
               "python_env": {"sklearn": __import__("sklearn").__version__, "pandas": pd.__version__,
                              "numpy": np.__version__, "xgboost": HAS_XGB}}
    with open(REPORT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    log(f"\nBest model: {best_name}  (saved models/best_model.pkl, {size_mb:.1f} MB)")
    log(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
