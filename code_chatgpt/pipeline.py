"""
pipeline.py - Diabetes screening modelling pipeline

Usage:
    python pipeline.py --data MLNN_assignment_data_2026A.xlsx

Outputs:
    outputs/cleaned.csv
    outputs/tables/
    outputs/figures/

Python packages:
    pip install pandas numpy openpyxl matplotlib seaborn scipy scikit-learn "xgboost>=2.0"

Methodology:
    * No predictor-based patient deletion.
    * Explicit cleaning and cleaning audit.
    * Stratified 90/10, 67/33 and 50/50 splits.
    * Five independent random seeds per split.
    * Median and KNN imputation compared within training CV.
    * Successive halving uses estimator complexity, not sample count.
    * XGBoost early stopping uses training-only validation data.
    * Nested out-of-fold predictions determine screening thresholds.
    * Test data are reserved for final evaluation.
"""

import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.experimental import enable_halving_search_cv  # noqa: F401

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    HalvingRandomSearchCV,
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from sklearn.inspection import permutation_importance

from scipy.stats import randint, loguniform, uniform

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [42, 123, 2025, 2026, 7]

TEST_SIZES = [0.10, 0.33, 0.50]

MIN_SENSITIVITY = 0.85

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigree",
    "Age",
]

LABELS = [
    "Pregnancies",
    "Glucose (mg/dL)",
    "Blood Pressure (mmHg)",
    "Skin Thickness",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes Pedigree Function",
    "Age (years)",
]

METRICS = [
    "Sensitivity",
    "Specificity",
    "Precision",
    "NPV",
    "ROC_AUC",
    "Average_Precision",
    "Brier_Score",
]

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure figures remain readable at 16 cm page width.
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    "savefig.dpi": 300,
})


# ============================================================
# GENERAL UTILITIES
# ============================================================

def save_fig(fig, filename):
    """Save a compact, publication-quality figure."""
    fig.savefig(
        f"outputs/figures/{filename}",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_imputer(name):
    """Construct an imputer."""
    if name == "median":
        return SimpleImputer(strategy="median")

    if name == "knn":
        return KNNImputer(
            n_neighbors=5,
            weights="distance",
        )

    raise ValueError(name)


def parse_number(value):
    """
    Recover numeric data from malformed spreadsheet cells.

    Examples:
        '"2"'       -> 2
        '115 mg/dL' -> 115
        '74 mmHg'   -> 74
        '24,2'      -> 24.2
        'zero'      -> 0
        '?'         -> NaN

    Zero is deliberately retained here. Its interpretation depends
    on the measurement column.
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().strip("'\"").strip()

    if text in {
        "", "?", "n/a", "na", "none", "null",
        "missing", "nan", "unknown",
    }:
        return np.nan

    if text == "zero":
        return 0.0

    # Recover decimal-comma representations.
    if re.fullmatch(r"[+-]?\d+,\d+", text):
        text = text.replace(",", ".")

    match = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*"
        r"(?:mg/dl|mmhg|kg/m2|kg/m²)?",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return np.nan

    return np.nan


def parse_target(value):
    """Recover binary outcome labels."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().strip("'\"")

    positive = {"1", "true", "positive", "pos", "yes"}
    negative = {"0", "false", "negative", "neg", "no"}

    if text in positive:
        return 1

    if text in negative:
        return 0

    return np.nan


# ============================================================
# A. DATA CLEANING
# ============================================================

def load_and_clean(filepath):
    """Load the original workbook, clean it and generate an audit."""

    print("\nA. DATA CLEANING")
    print("=" * 65)

    raw = pd.read_excel(
        filepath,
        skiprows=1,
        engine="openpyxl",
    )

    if raw.shape[1] != 9:
        raise ValueError(
            f"Expected 9 columns, found {raw.shape[1]}"
        )

    # Remove accidental surrounding spaces from headers.
    raw.columns = [str(c).strip() for c in raw.columns]

    aliases = {
        "Pregnancies": "Pregnancies",
        "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "BloodPressure",
        "SKIN_THICKNESS": "SkinThickness",
        "Insulin (mu U/ml)": "Insulin",
        "BMI": "BMI",
        "Diabetes_Pedigree_Func": "DiabetesPedigree",
        "Age": "Age",
        "Outcome / Target": "Outcome",
    }

    normalized = {
        str(c).strip().lower(): c for c in raw.columns
    }

    expected = {
        "pregnancies": "Pregnancies",
        "glucose_level (mg/dl)": "Glucose",
        "blood pressure": "BloodPressure",
        "skin_thickness": "SkinThickness",
        "insulin (mu u/ml)": "Insulin",
        "bmi": "BMI",
        "diabetes_pedigree_func": "DiabetesPedigree",
        "age": "Age",
        "outcome / target": "Outcome",
    }

    rename = {}

    for old, new in expected.items():
        if old not in normalized:
            raise ValueError(f"Missing workbook column: {old}")
        rename[normalized[old]] = new

    raw = raw.rename(columns=rename)

    if len(raw) != 776:
        print(f"WARNING: Expected 776 rows, found {len(raw)}")

    original = raw.copy()
    cleaned = raw.copy()

    audit_rows = []

    for feature in FEATURES:

        parsed = original[feature].apply(parse_number)

        original_nonmissing = original[feature].notna()

        recovered = (
            original_nonmissing
            & original[feature].apply(
                lambda x: isinstance(x, str)
            )
            & parsed.notna()
        )

        unparseable = (
            original_nonmissing
            & parsed.isna()
        )

        cleaned[feature] = parsed

        # Column-specific validity checks.
        #
        # Zero pregnancies is valid.
        # Zero clinical measurements are treated as unrecorded
        # according to the conventions of this dataset.

        bounds = {
            "Pregnancies": (0, 30),
            "Glucose": (20, 600),
            "BloodPressure": (1, 300),
            "SkinThickness": (0.1, 150),
            "Insulin": (0.1, 3000),
            "BMI": (1, 100),
            "DiabetesPedigree": (0.000001, 10),
            "Age": (1, 120),
        }

        lower, upper = bounds[feature]

        before_validation = cleaned[feature].notna()

        invalid = (
            before_validation
            & (
                (cleaned[feature] < lower)
                | (cleaned[feature] > upper)
            )
        )

        cleaned.loc[invalid, feature] = np.nan

        newly_invalid = int(invalid.sum())

        # Explicitly identify zero-as-missing measurements.
        zero_missing = 0

        if feature in {
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        }:
            zero_mask = cleaned[feature] == 0
            zero_missing = int(zero_mask.sum())
            cleaned.loc[zero_mask, feature] = np.nan

        final_missing = int(cleaned[feature].isna().sum())

        audit_rows.append({
            "Column": feature,
            "Original_nonmissing": int(original_nonmissing.sum()),
            "Recovered_text_values": int(recovered.sum()),
            "Unparseable_values": int(unparseable.sum()),
            "Physiologically_invalid": newly_invalid,
            "Zero_as_missing": zero_missing,
            "Final_missing": final_missing,
        })

    # Outcome is treated separately; no outcome value is imputed.
    cleaned["Outcome"] = original["Outcome"].apply(parse_target)

    target_recovered = (
        original["Outcome"].notna()
        & original["Outcome"].apply(
            lambda x: isinstance(x, str)
        )
        & cleaned["Outcome"].notna()
    )

    invalid_target = cleaned["Outcome"].isna()

    audit_rows.append({
        "Column": "Outcome",
        "Original_nonmissing": int(original["Outcome"].notna().sum()),
        "Recovered_text_values": int(target_recovered.sum()),
        "Unparseable_values": int(invalid_target.sum()),
        "Physiologically_invalid": 0,
        "Zero_as_missing": 0,
        "Final_missing": int(invalid_target.sum()),
    })

    # Remove only patients whose target cannot be recovered.
    excluded = int(invalid_target.sum())

    cleaned = cleaned.dropna(subset=["Outcome"]).copy()
    cleaned["Outcome"] = cleaned["Outcome"].astype(int)

    if cleaned["Outcome"].nunique() != 2:
        raise ValueError("Both outcome classes are required.")

    audit = pd.DataFrame(audit_rows)

    audit.to_csv(
        "outputs/tables/cleaning_audit.csv",
        index=False,
    )

    cleaned.to_csv(
        "outputs/cleaned.csv",
        index=False,
    )

    print(audit.to_string(index=False))

    print("\nCleaning summary")
    print(f"Original patients: {len(original)}")
    print(f"Retained patients: {len(cleaned)}")
    print(f"Unrecoverable outcomes: {excluded}")
    print(
        "Missing predictors:",
        int(cleaned[FEATURES].isna().sum().sum()),
    )

    print("Saved outputs/cleaned.csv")

    return cleaned


# ============================================================
# B. EXPLORATORY DATA ANALYSIS
# ============================================================

def plot_ecdf(df):
    """Plot empirical cumulative distributions by outcome."""

    fig, axes = plt.subplots(
        4, 2,
        figsize=(6.2, 8.0),
    )

    axes = axes.ravel()

    for ax, feature, label in zip(axes, FEATURES, LABELS):

        for outcome, name in [
            (0, "Non-diabetic"),
            (1, "Diabetic"),
        ]:

            values = (
                df.loc[df["Outcome"] == outcome, feature]
                .dropna()
                .sort_values()
                .to_numpy()
            )

            if len(values) == 0:
                continue

            y = np.arange(1, len(values) + 1) / len(values)

            ax.step(
                values,
                y,
                where="post",
                linewidth=1.5,
                label=name,
            )

        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("Cumulative probability")
        ax.legend(loc="best")

    fig.suptitle(
        "Empirical cumulative distributions by outcome"
    )

    fig.tight_layout()
    save_fig(fig, "01_ecdf.png")


def plot_missing(df):
    """Plot missing measurements."""

    missing = df[FEATURES].isna().sum()

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    bars = ax.barh(LABELS, missing.values)

    for bar, value in zip(bars, missing.values):
        ax.text(
            value + 2,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
        )

    ax.set_title("Missing measurements by predictor")
    ax.set_xlabel("Number of patients")
    ax.set_ylabel("Predictor")

    fig.tight_layout()
    save_fig(fig, "02_missing_data.png")


def plot_balance(df):
    """Plot class balance."""

    counts = df["Outcome"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    bars = ax.bar(
        ["Non-diabetic", "Diabetic"],
        counts.values,
    )

    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value} ({value / counts.sum():.1%})",
            ha="center",
        )

    ax.set_title("Diabetes outcome class balance")
    ax.set_ylabel("Number of patients")

    fig.tight_layout()
    save_fig(fig, "03_class_balance.png")


def plot_correlations(df):
    """Plot Pearson correlation heatmap."""

    corr = df[FEATURES + ["Outcome"]].corr()

    fig, ax = plt.subplots(figsize=(6.2, 5.5))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        annot_kws={"size": 8},
        ax=ax,
    )

    ax.set_title("Predictor and outcome correlation heatmap")

    fig.tight_layout()
    save_fig(fig, "04_correlation_heatmap.png")


def run_eda(df):
    """Generate all four required exploratory figures."""

    print("\nB. EXPLORATORY ANALYSIS")

    plot_ecdf(df)
    plot_missing(df)
    plot_balance(df)
    plot_correlations(df)


# ============================================================
# C AND E. MODEL DEFINITIONS AND SUCCESSIVE HALVING
# ============================================================

def make_pipeline(model_name, imputer_name, seed):
    """Create a complete imputation and classifier pipeline."""

    if model_name == "RF":

        classifier = RandomForestClassifier(
            n_estimators=50,
            random_state=seed,
            n_jobs=1,
            class_weight="balanced",
            bootstrap=True,
            oob_score=True,
        )

    else:

        classifier = XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=2,
            reg_lambda=2,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )

    return Pipeline([
        ("imputer", make_imputer(imputer_name)),
        ("model", classifier),
    ])


def search_space(model_name):
    """Return compact hyperparameter distributions."""

    if model_name == "RF":

        return {
            "model__max_depth": [None, 4, 8, 12],
            "model__min_samples_split": randint(2, 10),
            "model__min_samples_leaf": randint(1, 6),
            "model__max_features": ["sqrt", "log2", 0.8],
        }

    return {
        "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(0.02, 0.15),
        "model__subsample": uniform(0.7, 0.3),
        "model__colsample_bytree": uniform(0.7, 0.3),
        "model__min_child_weight": randint(1, 7),
        "model__reg_lambda": loguniform(0.5, 8),
    }


def tune_one(model_name, imputer_name, X, y, seed):
    """
    Tune one model/imputer combination.

    Successive halving increases estimator complexity rather than
    reducing patient sample size. Every CV fold therefore retains
    its full available patient sample.
    """

    estimator = make_pipeline(
        model_name,
        imputer_name,
        seed,
    )

    cv = StratifiedKFold(
        n_splits=2,
        shuffle=True,
        random_state=seed,
    )

    search = HalvingRandomSearchCV(
        estimator=estimator,
        param_distributions=search_space(model_name),
        resource="model__n_estimators",
        min_resources=50,
        max_resources=150,
        factor=3,
        n_candidates=3,
        cv=cv,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )

    search.fit(X, y)

    return search


def select_imputer_and_model(model_name, X, y, seed):
    """Compare median and KNN imputation using training CV."""

    searches = {}

    for imputer in ["median", "knn"]:

        search = tune_one(
            model_name,
            imputer,
            X,
            y,
            seed,
        )

        searches[imputer] = search

        print(
            f"    {model_name} | {imputer:6s} | "
            f"CV ROC-AUC={search.best_score_:.4f}"
        )

    selected = max(
        searches,
        key=lambda name: searches[name].best_score_,
    )

    return selected, searches[selected]


# ============================================================
# E. XGBOOST EARLY STOPPING
# ============================================================

def fit_final_xgb(X, y, imputer_name, params, seed):
    """
    Determine XGBoost boosting rounds using a validation subset
    drawn exclusively from the training data.

    The imputer is fitted only on the early-stopping training
    subset. The final imputer is subsequently fitted on the
    complete outer training partition.
    """

    X_sub, X_val, y_sub, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )

    imputer = make_imputer(imputer_name)

    X_sub_imp = imputer.fit_transform(X_sub)
    X_val_imp = imputer.transform(X_val)

    model_params = {
        key.replace("model__", ""): value
        for key, value in params.items()
        if key.startswith("model__")
        and key != "model__n_estimators"
    }

    model = XGBClassifier(
        **model_params,
        n_estimators=300,
        objective="binary:logistic",
        eval_metric=["logloss", "auc"],
        early_stopping_rounds=20,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )

    model.fit(
        X_sub_imp,
        y_sub,
        eval_set=[
            (X_sub_imp, y_sub),
            (X_val_imp, y_val),
        ],
        verbose=False,
    )

    rounds = max(1, model.best_iteration + 1)

    history = model.evals_result()

    # Refit preprocessing on the complete outer training partition.
    final_imputer = make_imputer(imputer_name)

    X_full_imp = final_imputer.fit_transform(X)

    final_model = XGBClassifier(
        **model_params,
        n_estimators=rounds,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )

    final_model.fit(X_full_imp, y)

    pipeline = Pipeline([
        ("imputer", final_imputer),
        ("model", final_model),
    ])

    return pipeline, rounds, history


# ============================================================
# F. NESTED OOF PREDICTIONS AND SCREENING THRESHOLD
# ============================================================

# Restored by hand, unchanged, from the previous ChatGPT version: the last edit had deleted this
# function, so the script stopped with NameError. No other line was altered.
def select_threshold(y, probabilities):
    """
    Select the largest-specificity cutoff satisfying at least
    85% sensitivity on training-only nested OOF predictions.
    """

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    candidates = np.unique(
        np.concatenate(([0.0], probabilities))
    )

    valid = []

    for threshold in candidates:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1],
        ).ravel()

        sensitivity = (
            tp / (tp + fn)
            if tp + fn else 0
        )

        specificity = (
            tn / (tn + fp)
            if tn + fp else 0
        )

        if sensitivity >= MIN_SENSITIVITY:

            valid.append((
                threshold,
                specificity,
                sensitivity,
            ))

    if not valid:
        return 0.0

    return float(
        max(valid, key=lambda x: (x[1], x[0]))[0]
    )


def nested_oof_predictions(model_name, X, y, seed):
    """
    Generate nested out-of-fold predictions.

    Each outer validation fold is excluded from imputer comparison,
    hyperparameter selection, early-stopping validation, and model
    fitting. XGBoost uses the same early-stopping/refit procedure here
    as it does for the final model, so the screening threshold is
    calibrated on probabilities from a comparable fitting procedure.
    """

    outer_cv = StratifiedKFold(
        n_splits=2,
        shuffle=True,
        random_state=seed + 100,
    )

    oof = np.full(len(y), np.nan)

    for fold, (train_idx, val_idx) in enumerate(
        outer_cv.split(X, y)
    ):
        X_outer_train = X.iloc[train_idx]
        X_outer_val = X.iloc[val_idx]
        y_outer_train = y.iloc[train_idx]

        selected_imputer, search = select_imputer_and_model(
            model_name,
            X_outer_train,
            y_outer_train,
            seed + fold + 1,
        )

        if model_name == "XGB":
            # Crucial: do not use search.best_estimator_ here.
            # It has the halving-search tree budget (50/150), whereas
            # the final XGB model is refitted using early-stopped rounds.
            estimator, _, _ = fit_final_xgb(
                X_outer_train,
                y_outer_train,
                selected_imputer,
                search.best_params_,
                seed + fold + 1,
            )
        else:
            estimator = search.best_estimator_

        oof[val_idx] = estimator.predict_proba(
            X_outer_val
        )[:, 1]

    if np.isnan(oof).any():
        raise RuntimeError("Some OOF predictions are missing.")

    return oof




# ============================================================
# F. METRICS
# ============================================================

def calculate_metrics(y, probabilities, threshold):
    """Calculate all requested screening metrics."""

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "Precision": tp / (tp + fp) if tp + fp else 0,
        "NPV": tn / (tn + fn) if tn + fn else 0,
        "ROC_AUC": roc_auc_score(y, probabilities),
        "Average_Precision": average_precision_score(
            y, probabilities
        ),
        "Brier_Score": brier_score_loss(y, probabilities),
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


# ============================================================
# MODEL FITTING AND EVALUATION
# ============================================================

def train_and_evaluate(model_name, X_train, y_train,
                       X_test, y_test, seed):
    """
    Tune on training data, obtain nested OOF predictions,
    choose a screening threshold, then evaluate on test data.
    """

    print(f"\n  Training {model_name}")

    # Threshold predictions are generated independently using
    # nested CV, before fitting the final model.
    oof = nested_oof_predictions(
        model_name,
        X_train,
        y_train,
        seed,
    )

    threshold = select_threshold(y_train, oof)

    # Independently select the final imputer and hyperparameters.
    selected_imputer, search = select_imputer_and_model(
        model_name,
        X_train,
        y_train,
        seed,
    )

    if model_name == "XGB":

        estimator, rounds, history = fit_final_xgb(
            X_train,
            y_train,
            selected_imputer,
            search.best_params_,
            seed,
        )

    else:

        estimator = search.best_estimator_
        rounds = None
        history = None

    # No test information has entered fitting or threshold selection.
    probabilities = estimator.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold,
    )

    metrics["OOF_Sensitivity"] = calculate_metrics(
        y_train,
        oof,
        threshold,
    )["Sensitivity"]

    metrics["OOF_ROC_AUC"] = roc_auc_score(
        y_train,
        oof,
    )

    metrics["CV_ROC_AUC"] = search.best_score_
    metrics["Imputer"] = selected_imputer
    metrics["Best_XGB_Rounds"] = rounds

    print(
        f"    Imputer: {selected_imputer}; "
        f"threshold: {threshold:.4f}"
    )

    print(
        f"    Test sensitivity: {metrics['Sensitivity']:.3f}; "
        f"specificity: {metrics['Specificity']:.3f}; "
        f"ROC-AUC: {metrics['ROC_AUC']:.3f}"
    )

    return {
        "estimator": estimator,
        "metrics": metrics,
        "probabilities": probabilities,
        "oof": oof,
        "history": history,
        "rounds": rounds,
        "imputer": selected_imputer,
    }


# ============================================================
# G. DIAGNOSTIC FIGURES
# ============================================================

def plot_confusion(y, probabilities, threshold, name):
    """Plot a confusion matrix."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(5.2, 4.6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        annot_kws={"size": 11},
        ax=ax,
    )

    ax.set_title(
        f"{name} confusion matrix (cutoff={threshold:.3f})"
    )
    ax.set_xlabel("Predicted outcome")
    ax.set_ylabel("Actual outcome")

    fig.tight_layout()
    save_fig(fig, f"90_10_{name.lower()}_confusion.png")


def plot_roc_pr(results, y):
    """Plot ROC and precision-recall curves."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.2, 3.5),
    )

    for name, probabilities in results.items():

        fpr, tpr, _ = roc_curve(y, probabilities)

        precision, recall, _ = precision_recall_curve(
            y, probabilities
        )

        auc_value = roc_auc_score(y, probabilities)
        ap_value = average_precision_score(y, probabilities)

        axes[0].plot(
            fpr,
            tpr,
            linewidth=1.7,
            label=f"{name} AUC={auc_value:.3f}",
        )

        axes[1].plot(
            recall,
            precision,
            linewidth=1.7,
            label=f"{name} AP={ap_value:.3f}",
        )

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)

    axes[0].set_title("ROC curves")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("Sensitivity")

    axes[1].set_title("Precision-recall curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    for ax in axes:
        ax.legend(loc="best")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    save_fig(fig, "90_10_roc_pr.png")


def plot_thresholds(results, y):
    """Plot test sensitivity and specificity against cutoff."""

    thresholds = np.linspace(0, 1, 201)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.2, 3.5),
    )

    for name, probabilities in results.items():

        sensitivity_values = []
        specificity_values = []

        for threshold in thresholds:

            pred = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y,
                pred,
                labels=[0, 1],
            ).ravel()

            sensitivity_values.append(
                tp / (tp + fn) if tp + fn else 0
            )

            specificity_values.append(
                tn / (tn + fp) if tn + fp else 0
            )

        axes[0].plot(
            thresholds,
            sensitivity_values,
            label=name,
        )

        axes[1].plot(
            thresholds,
            specificity_values,
            label=name,
        )

    axes[0].axhline(
        MIN_SENSITIVITY,
        linestyle="--",
        color="black",
        label="85% target",
    )

    axes[0].set_title("Sensitivity vs cutoff")
    axes[1].set_title("Specificity vs cutoff")

    for ax in axes:
        ax.set_xlabel("Probability cutoff")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="best")

    fig.tight_layout()
    save_fig(fig, "90_10_threshold_curves.png")


def plot_xgb_history(history):
    """Plot XGBoost training and validation learning curves."""

    if history is None:
        return

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.2, 3.5),
    )

    for dataset, label in [
        ("validation_0", "Training"),
        ("validation_1", "Validation"),
    ]:

        if dataset not in history:
            continue

        axes[0].plot(
            history[dataset]["logloss"],
            label=label,
        )

        axes[1].plot(
            history[dataset]["auc"],
            label=label,
        )

    axes[0].set_title("XGBoost log-loss")
    axes[0].set_xlabel("Boosting round")
    axes[0].set_ylabel("Log-loss")

    axes[1].set_title("XGBoost ROC-AUC")
    axes[1].set_xlabel("Boosting round")
    axes[1].set_ylabel("ROC-AUC")

    for ax in axes:
        ax.legend(loc="best")

    fig.tight_layout()
    save_fig(fig, "90_10_xgb_learning_curves.png")


def plot_rf_oob(X, y, seed, imputer_name):
    """Plot random forest OOB error against tree count."""

    imputer = make_imputer(imputer_name)

    X_imp = imputer.fit_transform(X)

    forest = RandomForestClassifier(
        n_estimators=50,
        warm_start=True,
        bootstrap=True,
        oob_score=True,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )

    counts = list(range(50, 301, 50))
    errors = []

    for n_trees in counts:

        forest.set_params(n_estimators=n_trees)

        forest.fit(X_imp, y)

        errors.append(1 - forest.oob_score_)

    fig, ax = plt.subplots(figsize=(5.5, 4))

    ax.plot(
        counts,
        errors,
        marker="o",
        linewidth=1.6,
    )

    ax.set_title("Random forest OOB error")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("OOB classification error")

    fig.tight_layout()
    save_fig(fig, "90_10_rf_oob_error.png")


def plot_permutation(estimator, X_train, y_train, seed):
    """
    Calculate permutation importance using a validation subset
    taken from the training partition, never the test partition.
    """

    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        stratify=y_train,
        random_state=seed + 500,
    )

    # Fit an independent diagnostic model on training-only data.
    # This avoids using the held-out test set to interpret features.
    diagnostic = Pipeline([
        ("imputer", clone_imputer(estimator)),
        ("model", clone_classifier(estimator)),
    ])

    diagnostic.fit(X_fit, y_fit)

    result = permutation_importance(
        diagnostic,
        X_validation,
        y_validation,
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": result.importances_mean,
        "Std": result.importances_std,
    }).sort_values("Importance")

    fig, ax = plt.subplots(figsize=(6.2, 4.8))

    ax.barh(
        [LABELS[FEATURES.index(x)] for x in importance["Feature"]],
        importance["Importance"],
        xerr=importance["Std"],
        capsize=3,
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title("XGBoost permutation importance")
    ax.set_xlabel("Decrease in validation ROC-AUC")

    fig.tight_layout()
    save_fig(fig, "90_10_xgb_permutation_importance.png")

    importance.to_csv(
        "outputs/tables/permutation_importance.csv",
        index=False,
    )


def clone_imputer(estimator):
    """Create a fresh imputer matching the fitted pipeline."""
    name = (
        "knn"
        if isinstance(estimator.named_steps["imputer"], KNNImputer)
        else "median"
    )
    return make_imputer(name)


def clone_classifier(estimator):
    """Clone model hyperparameters without carrying fitted state."""
    from sklearn.base import clone
    return clone(estimator.named_steps["model"])


# ============================================================
# D. REPEATED STRATIFIED EXPERIMENTS
# ============================================================

def run_experiments(df):
    """Run all requested train/test ratios and five seeds."""

    X = df[FEATURES].copy()
    y = df["Outcome"].copy()

    records = []
    first_split = None

    for test_size in TEST_SIZES:

        train_pct = round((1 - test_size) * 100)
        test_pct = round(test_size * 100)

        print("\n" + "=" * 65)
        print(f"STRATIFIED {train_pct}/{test_pct}")
        print("=" * 65)

        for seed in SEEDS:

            print(f"\nSeed: {seed}")

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                stratify=y,
                random_state=seed,
            )

            model_results = {}

            for model_name in ["RF", "XGB"]:

                fitted = train_and_evaluate(
                    model_name,
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    seed,
                )

                model_results[model_name] = fitted

                records.append({
                    "Train_Percentage": train_pct,
                    "Test_Percentage": test_pct,
                    "Seed": seed,
                    "Model": model_name,
                    **fitted["metrics"],
                })

            # Diagnostic plots use only the first 90/10 split.
            if test_size == 0.10 and seed == SEEDS[0]:

                first_split = {
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "models": model_results,
                }

    return pd.DataFrame(records), first_split


# ============================================================
# D. SUMMARY STATISTICS
# ============================================================

def summarize(results):
    """Report mean and standard deviation over five seeds."""

    summary = (
        results.groupby(
            ["Train_Percentage", "Test_Percentage", "Model"]
        )[METRICS]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        "outputs/tables/repeated_split_summary.csv",
        index=False,
    )

    results.to_csv(
        "outputs/tables/all_experiment_results.csv",
        index=False,
    )

    print("\nREPEATED SPLIT RESULTS: MEAN AND STANDARD DEVIATION")
    print("=" * 65)
    print(summary.round(4).to_string(index=False))

    return summary


# ============================================================
# H. CLINIC RECOMMENDATION
# ============================================================

def recommend(results):
    """
    Identify a potential screening candidate using repeated
    90/10 test results.

    A candidate must achieve:
        - mean test sensitivity >= 85%;
        - sensitivity >= 85% in at least four of five seeds.

    This is a research selection rule, not clinical validation.
    """

    data = results[
        results["Test_Percentage"] == 10
    ].copy()

    grouped = data.groupby("Model")
    required_seed_count = int(np.ceil(0.8 * len(SEEDS)))

    rows = []

    for name, group in grouped:

        mean_sensitivity = group["Sensitivity"].mean()

        successful_seeds = int(
            (group["Sensitivity"] >= MIN_SENSITIVITY).sum()
        )

        rows.append({
            "Model": name,
            "Mean_Sensitivity": mean_sensitivity,
            "Sensitivity_SD": group["Sensitivity"].std(),
            "Seeds_meeting_85_percent": successful_seeds,
            "Mean_Specificity": group["Specificity"].mean(),
            "Mean_ROC_AUC": group["ROC_AUC"].mean(),
            "Mean_AP": group["Average_Precision"].mean(),
            "Mean_Brier": group["Brier_Score"].mean(),
        })

    table = pd.DataFrame(rows)

    table.to_csv(
        "outputs/tables/clinic_recommendation.csv",
        index=False,
    )

    print("\nH. CLINIC SCREENING ASSESSMENT")
    print("=" * 65)
    print(table.round(4).to_string(index=False))

    eligible = table[
        (
            table["Mean_Sensitivity"] >= MIN_SENSITIVITY
        )
        & (
            table["Seeds_meeting_85_percent"] >= required_seed_count
        )
    ]

    if eligible.empty:

        print(
            "\nNO MODEL SATISFIES THE PREDEFINED "
            "SCREENING SELECTION CRITERIA."
        )

        print(
            "Do not recommend either model for clinic deployment. "
            "Investigate threshold stability, obtain more data "
            "and perform independent external validation."
        )

        return

    # Among eligible models, prioritize specificity, then ROC-AUC.
    eligible = eligible.sort_values(
        ["Mean_Specificity", "Mean_ROC_AUC", "Mean_Brier"],
        ascending=[False, False, True],
    )

    selected = eligible.iloc[0]

    print(f"\nSCREENING CANDIDATE: {selected['Model']}")

    print(
        "Reason: It meets the predefined mean sensitivity "
        "requirement and achieves at least 85% sensitivity "
        f"in at least {required_seed_count} of {len(SEEDS)} independent random splits. "
        "Specificity, ROC-AUC and Brier score provide "
        "additional comparative evidence."
    )

    print(
        "\nThis is a candidate for further validation, "
        "not a clinically approved model. Independent "
        "external validation, calibration, subgroup fairness "
        "and prospective clinical assessment are necessary."
    )


# ============================================================
# MAIN
# ============================================================

def main():
    """Execute the complete diabetes screening workflow."""

    parser = argparse.ArgumentParser(
        description="Diabetes screening modelling pipeline"
    )

    parser.add_argument(
        "--data",
        required=True,
        help="Original Excel workbook",
    )

    args = parser.parse_args()

    print("\nDIABETES SCREENING PIPELINE")
    print("=" * 65)

    # A. Clean data.
    df = load_and_clean(args.data)

    # B. Exploratory figures.
    run_eda(df)

    # C-F. Modelling, repeated splits, nested OOF thresholds.
    results, first_split = run_experiments(df)

    # D. Summary statistics.
    summarize(results)

    # G. Diagnostic figures for the first 90/10 split.
    if first_split is not None:

        print("\nG. GENERATING DIAGNOSTIC FIGURES")

        y_test = first_split["y_test"]

        probabilities = {}

        for name in ["RF", "XGB"]:

            fitted = first_split["models"][name]

            probabilities[name] = fitted["probabilities"]

            plot_confusion(
                y_test,
                fitted["probabilities"],
                fitted["metrics"]["Threshold"],
                name,
            )

        plot_roc_pr(probabilities, y_test)

        plot_thresholds(probabilities, y_test)

        xgb = first_split["models"]["XGB"]

        plot_xgb_history(xgb["history"])

        rf = first_split["models"]["RF"]

        plot_rf_oob(
            first_split["X_train"],
            first_split["y_train"],
            SEEDS[0],
            rf["imputer"],
        )

        plot_permutation(
            xgb["estimator"],
            first_split["X_train"],
            first_split["y_train"],
            SEEDS[0],
        )

    # H. Final recommendation.
    recommend(results)

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETED")
    print("=" * 65)
    print("Cleaned data: outputs/cleaned.csv")
    print("Figures: outputs/figures/")
    print("Tables: outputs/tables/")


if __name__ == "__main__":
    main()
