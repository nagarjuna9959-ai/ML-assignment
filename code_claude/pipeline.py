#!/usr/bin/env python
"""
pipeline.py - diabetes screening model (Random Forest vs XGBoost), revision 2.

Usage
-----
    python pipeline.py --data MLNN_assignment_data_2026A.xlsx

Everything is written to ./outputs (cleaned.csv, cleaning_report.csv,
results_per_run.csv, summary.csv, fitting_check.csv and figures fig01-fig11).

Sections follow the brief:
    A cleaning, B exploration, C/D/E modelling with repeated stratified splits,
    F screening cut-off at >= 85 % sensitivity, G diagnostic plots, H recommendation.

Changes from revision 1 (after reviewing its console output):
  * cells are read exactly as typed (pandas no longer turns 'N/A' etc. into NaN
    before our parser sees them), so the cleaning report is correct;
  * placeholder codes such as -999 are treated as missing, not as numbers;
  * the halving search starts from >= 1/3 of the training rows, so ROC-AUC is
    defined in every fold (rev. 1 produced 48 undefined AUCs);
  * the cut-off has a safety margin: the 90 % lower Wilson bound of
    out-of-fold sensitivity must reach 85 %;
  * imputer comparison and cut-off use folds different from the tuning folds;
  * training / out-of-fold / test AUC are reported to check over-fitting;
  * the recommendation uses practical margins and a corrected standard error;
  * every figure is checked for size, font size, overlap and clipping.

Requires: pandas>=2.0, openpyxl, scikit-learn>=1.3, xgboost>=2.0,
          matplotlib>=3.7, scipy.
"""

import argparse
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no display needed; figures go straight to files
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import loguniform, norm, uniform

from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (activates HalvingRandomSearchCV)
from sklearn.model_selection import (HalvingRandomSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "dpf", "age"]
TARGET = "outcome"

LABELS = {  # axis labels with units
    "pregnancies": "Pregnancies (count)", "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Diastolic BP (mmHg)", "skin_thickness": "Triceps skinfold (mm)",
    "insulin": "Insulin (µU/mL)", "bmi": "BMI (kg/m²)",
    "dpf": "Diabetes pedigree function", "age": "Age (years)",
}
SHORT = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
         "skin_thickness": "Skinfold", "insulin": "Insulin", "bmi": "BMI",
         "dpf": "Pedigree", "age": "Age", "outcome": "Outcome"}

# Header text -> canonical name. Checked in order; 'age' last so it cannot
# capture another header by accident.
COLUMN_KEYS = [("preg", "pregnancies"), ("gluc", "glucose"), ("blood", "blood_pressure"),
               ("skin", "skin_thickness"), ("insulin", "insulin"), ("bmi", "bmi"),
               ("pedigree", "dpf"), ("outcome", "outcome"), ("target", "outcome"),
               ("age", "age")]

# Text meaning "no value was recorded".
MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "missing", "-", "--",
                  "unknown", "#n/a"}
# Numeric placeholder codes for "not recorded". No column has real values near
# these: the largest genuine value anywhere is insulin 846.
SENTINEL_CODES = {-999.0, -99.0, 999.0, 9999.0, -9999.0}
# Numbers that were spelt out ('zero' appears 16 times in Insulin).
WORD_NUMBERS = {"zero": 0.0}
# Units typed after the number, e.g. '115 mg/dL', '74 mmHg', '34.2 kg/m2'.
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2|kg/m\^2|kg/m²|mu\s?u/ml|µu/ml|mm|years?|yrs?)\s*$")
DECIMAL_COMMA_RE = re.compile(r"[-+]?\d+,\d+")   # '24,2' or '0,258' -> decimal comma
NUMBER_RE = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)")

OUTCOME_MAP = {"0": 0, "1": 1, "0.0": 0, "1.0": 1, "false": 0, "true": 1,
               "negative": 0, "positive": 1, "neg": 0, "pos": 1, "no": 0, "yes": 1}

# Plausible range for each input: (lowest, highest, must be whole number).
# A value outside the range is IMPOSSIBLE and is set to missing (later imputed
# inside the training folds), so the patient is kept. Why:
#   pregnancies    0 is a real answer (never pregnant); > 20 is not credible; fractions impossible.
#   glucose        a 2-h OGTT glucose of 0 mg/dL is incompatible with life -> 0 means 'not recorded'.
#   blood_pressure a diastolic pressure of 0 mmHg is impossible in a walking outpatient.
#   skin_thickness a triceps skinfold cannot be 0 mm; 230 zeros = 'not measured'.
#                  99 mm is extreme but physically possible, so it is kept.
#   insulin        2-h serum insulin of exactly 0 is the dataset's 'not measured' code
#                  (353 zeros); the text 'zero' is the same code spelt out.
#                  846 µU/mL is high but seen in insulin resistance, so it is kept.
#   bmi            BMI 0 is impossible; < 10 or > 80 is not compatible with an outpatient.
#   dpf            the pedigree score is strictly positive; the observed 0.078-2.42 is fine.
#   age            -25 and 500 are impossible. We do NOT guess a typo (-25 -> 25? 500 -> 50?)
#                  because the correction is not unique; those cells become missing.
RULES = {
    "pregnancies": (0, 20, True),
    "glucose": (20, 600, False),
    "blood_pressure": (20, 180, False),
    "skin_thickness": (3, 100, False),
    "insulin": (1, 1000, False),
    "bmi": (10, 80, False),
    "dpf": (0.01, 3.0, False),
    "age": (18, 100, False),
}
MISSING, SENTINEL, UNREADABLE, IMPOSSIBLE = ("missing marker", "missing code",
                                             "unreadable text", "impossible value")
# A patient is kept if at least half of the 8 inputs are observed. With fewer,
# an imputed row would be mostly invented. (Revision 1 dropped nobody this way.)
MIN_OBSERVED = 4

SPLITS = [("90/10", 0.10), ("67/33", 0.33), ("50/50", 0.50)]
MODEL_NAMES = ["Random Forest", "XGBoost"]
SEARCH_RF_TREES = 150      # fewer trees during the search (speed); ranking is stable
FINAL_RF_TREES = 300
SEARCH_XGB_ROUNDS = 300    # fixed during the search; real number set by early stopping
MAX_XGB_ROUNDS = 2000
EARLY_STOP_PATIENCE = 50
# Smallest differences the clinic would care about (used in section H).
MARGINS = {"specificity": 0.03, "roc_auc": 0.02, "brier": 0.01}

FIG_W = 16 / 2.54          # 16 cm in inches: figures are saved at exactly this width
MIN_PT = 8                 # smallest font allowed at that width
COLORS = {"No diabetes": "#4477AA", "Diabetes": "#EE6677",
          "Random Forest": "#228833", "XGBoost": "#AA3377"}
ABBR = {"Random Forest": "RF", "XGBoost": "XGB"}
FIGURE_ISSUES = []         # filled by audit_figure(); printed at the end


# --------------------------------------------------------------------------
# Command line and plotting style
# --------------------------------------------------------------------------
def parse_args():
    """Read command-line options."""
    ap = argparse.ArgumentParser(description="Diabetes screening pipeline")
    ap.add_argument("--data", required=True, help="Excel workbook")
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--seeds", type=int, default=5, help="repeats per split")
    ap.add_argument("--target-sens", type=float, default=0.85, help="required sensitivity")
    ap.add_argument("--confidence", type=float, default=0.90,
                    help="one-sided confidence that OOF sensitivity >= target "
                         "(0.5 = no safety margin, as in revision 1)")
    ap.add_argument("--candidates", type=int, default=30, help="halving-search candidates")
    ap.add_argument("--n-jobs", type=int, default=-1, help="CPU cores (-1 = all)")
    return ap.parse_args()


def set_style():
    """Font sizes chosen for a 16 cm wide figure: nothing smaller than 8 pt."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.titlesize": 10, "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def visible_texts(fig, renderer):
    """All drawn, non-empty text artists of a figure. Tick labels are kept only
    if their tick lies inside the axes (matplotlib keeps hidden spare ticks)."""
    tick_ids, texts = set(), []
    for ax in fig.axes:
        ab = ax.get_window_extent(renderer)
        for axis, horiz in ((ax.xaxis, True), (ax.yaxis, False)):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_ids.update({id(tick.label1), id(tick.label2)})
            for lab in axis.get_ticklabels():
                if not (lab.get_visible() and lab.get_text().strip()):
                    continue
                bb = lab.get_window_extent(renderer)
                c = (bb.x0 + bb.x1) / 2 if horiz else (bb.y0 + bb.y1) / 2
                lo, hi = (ab.x0, ab.x1) if horiz else (ab.y0, ab.y1)
                if lo - 1 <= c <= hi + 1:
                    texts.append(lab)
    for t in fig.findobj(mtext.Text):
        if id(t) not in tick_ids and t.get_visible() and t.get_text().strip():
            texts.append(t)
    return texts


def audit_figure(fig, name):
    """Check the readability rule: width 16 cm, every text >= 8 pt, no text
    clipped by the figure edge, no two texts overlapping. Returns problems."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    if abs(fig.get_figwidth() - FIG_W) > 0.01:
        issues.append(f"width {fig.get_figwidth() * 2.54:.1f} cm, not 16 cm")
    fb, boxes = fig.bbox, []
    for t in visible_texts(fig, r):
        bb = t.get_window_extent(r)
        label = t.get_text().strip().replace("\n", " ")[:30]
        if t.get_fontsize() < MIN_PT:
            issues.append(f"'{label}' is {t.get_fontsize():.1f} pt")
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            issues.append(f"'{label}' is clipped by the figure edge")
        boxes.append((label, Bbox.from_extents(bb.x0 + 1, bb.y0 + 1, bb.x1 - 1, bb.y1 - 1)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                issues.append(f"'{boxes[i][0]}' overlaps '{boxes[j][0]}'")
    FIGURE_ISSUES.extend(f"{name}: {s}" for s in issues)
    return issues


def save_fig(fig, out, name):
    """Audit, then save at the true 16 cm width. No bbox='tight', which would
    change the width and so the printed font size."""
    issues = audit_figure(fig, name)
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}  [{'readability OK' if not issues else f'{len(issues)} issue(s)'}]")


# --------------------------------------------------------------------------
# A. Loading and cleaning
# --------------------------------------------------------------------------
def canonical_name(header):
    """Map a messy header such as ' Age ' or 'Outcome / Target' to a short name."""
    s = str(header).strip().lower()
    for key, name in COLUMN_KEYS:
        if key in s:
            return name
    raise ValueError(f"Unrecognised column header: {header!r}")


def load_raw(path):
    """Read every cell exactly as typed. keep_default_na=False stops pandas from
    silently turning 'N/A', 'null', 'None', 'NA' into NaN, so our own parser
    sees and counts them. Truly blank cells ('') become NaN so that the empty
    row above the header can be removed."""
    grid = pd.read_excel(path, header=None, dtype=object, keep_default_na=False, na_values=[])
    grid = grid.replace("", np.nan)
    grid = grid.dropna(how="all").dropna(axis=1, how="all")
    header, data = grid.iloc[0], grid.iloc[1:].reset_index(drop=True)
    data.columns = [canonical_name(h) for h in header]
    print(f"Loaded {len(data)} data rows x {data.shape[1]} columns from {path}")
    return data


def as_number(x, status):
    """Return (value, status), turning placeholder codes such as -999 into missing."""
    return (np.nan, SENTINEL) if x in SENTINEL_CODES else (x, status)


def parse_cell(v):
    """Turn one raw cell into (float value, status).

    status is 'numeric' (already a number), 'recovered' (a number that was
    written badly: quotes, units, decimal comma, a word, stray spaces),
    MISSING (missing-value text or blank cell), SENTINEL (a code like -999)
    or UNREADABLE."""
    if isinstance(v, bool):
        return float(v), "recovered"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return (np.nan, MISSING) if pd.isna(v) else as_number(float(v), "numeric")
    if not isinstance(v, str):
        return np.nan, UNREADABLE
    s = v.strip().strip("\"'").strip().lower()          # ' "2" ' -> '2'
    if s in MISSING_TOKENS:
        return np.nan, MISSING
    if s in WORD_NUMBERS:
        return WORD_NUMBERS[s], "recovered"
    s = UNIT_RE.sub("", s).replace(" ", "")              # '115 mg/dl' -> '115'
    # Decimal comma: '24,2' -> 24.2. No column has values >= 1000, so a comma
    # can never be a thousands separator here.
    if DECIMAL_COMMA_RE.fullmatch(s):
        s = s.replace(",", ".")
    if NUMBER_RE.fullmatch(s):
        return as_number(float(s), "recovered")
    return np.nan, UNREADABLE


def recovered_examples(raw, status, n=4):
    """A few distinct 'raw -> value' examples for the printed report."""
    out, seen = [], set()
    for v in raw[status == "recovered"]:
        if repr(v) not in seen:
            seen.add(repr(v))
            out.append(f"{v!r}->{parse_cell(v)[0]:g}")
        if len(out) == n:
            break
    return out


def clean_feature(raw, col):
    """Clean one input column. Returns values, per-cell reason for missingness,
    a stats dict, recovered examples and unreadable examples."""
    parsed = [parse_cell(v) for v in raw]
    vals = pd.Series([p[0] for p in parsed], index=raw.index, dtype=float)
    status = pd.Series([p[1] for p in parsed], index=raw.index)
    reason = pd.Series("", index=raw.index, dtype=object)
    reason[status.isin([MISSING, SENTINEL])] = MISSING     # both = 'not recorded'
    reason[status == UNREADABLE] = UNREADABLE

    low, high, whole = RULES[col]
    bad = vals.notna() & ((vals < low) | (vals > high))
    if whole:
        bad |= vals.notna() & (vals % 1 != 0)
    n_zero = int((bad & (vals == 0)).sum())
    vals[bad] = np.nan
    reason[bad] = IMPOSSIBLE

    stats = {"column": col,
             "numeric_cells": int(raw.map(lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
                                          and not pd.isna(v)).sum()),
             "text_cells": int(raw.map(lambda v: isinstance(v, str)).sum()),
             "recovered_from_text": int((status == "recovered").sum()),
             "missing_markers": int((status == MISSING).sum()),
             "missing_codes_-999": int((status == SENTINEL).sum()),
             "unreadable_text": int((status == UNREADABLE).sum()),
             "impossible_to_missing": int(bad.sum()),
             "of_which_zero": n_zero,
             "missing_after": int(vals.isna().sum())}
    unreadable = sorted({repr(v) for v in raw[status == UNREADABLE]})[:5]
    return vals, reason, stats, recovered_examples(raw, status), unreadable


def outcome_value(v):
    """Map one outcome cell to 0/1, or NaN if it cannot be read."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v) if v in (0, 1) else np.nan
    if isinstance(v, str):
        return float(OUTCOME_MAP.get(v.strip().strip("\"'").strip().lower(), np.nan))
    return np.nan


def clean_outcome(raw):
    """Clean the label column. Every spelling (0/1, true/false, Pos/Neg, Yes/No) is
    recovered; anything unmappable stays NaN and that row is dropped later."""
    vals = raw.map(outcome_value).astype(float)
    is_text = raw.map(lambda v: isinstance(v, str))
    stats = {"column": TARGET,
             "numeric_cells": int((~is_text & raw.notna()).sum()),
             "text_cells": int(is_text.sum()),
             "recovered_from_text": int((is_text & vals.notna()).sum()),
             "missing_markers": int(raw.isna().sum()),
             "missing_codes_-999": 0,
             "unreadable_text": int((is_text & vals.isna()).sum()),
             "impossible_to_missing": int((~is_text & raw.notna() & vals.isna()).sum()),
             "of_which_zero": 0, "missing_after": int(vals.isna().sum())}
    return vals, stats


def drop_rows(df, reasons):
    """Row-level decisions, each printed:
    1. no readable outcome -> drop (it can be neither trained on nor scored);
    2. exact duplicates after cleaning -> drop BEFORE any split. A repeated
       patient could land in both train and test and inflate the scores;
    3. fewer than MIN_OBSERVED inputs -> drop (mostly invented after imputation)."""
    log = []
    keep = df[TARGET].notna()
    log.append(f"dropped {int((~keep).sum())} rows with no readable outcome")
    df, reasons = df[keep], reasons[keep]
    dup = df.duplicated(keep="first")
    log.append(f"dropped {int(dup.sum())} exact duplicate rows (first copy kept)")
    df, reasons = df[~dup], reasons[~dup]
    sparse = df[FEATURES].notna().sum(axis=1) < MIN_OBSERVED
    log.append(f"dropped {int(sparse.sum())} rows with fewer than {MIN_OBSERVED} of 8 inputs observed")
    df, reasons = df[~sparse], reasons[~sparse]
    df = df.astype({TARGET: int}).reset_index(drop=True)
    log.append(f"kept {len(df)} patients")
    return df, reasons.reset_index(drop=True), log


def clean_data(raw):
    """Run the cleaning steps; return cleaned frame, reasons frame, report
    table, examples, unreadable examples and the row log."""
    df, reasons = pd.DataFrame(index=raw.index), pd.DataFrame(index=raw.index)
    stats, examples, unreadable = [], {}, {}
    for col in FEATURES:
        df[col], reasons[col], st, examples[col], unreadable[col] = clean_feature(raw[col], col)
        stats.append(st)
    df[TARGET], st = clean_outcome(raw[TARGET])
    stats.append(st)
    df, reasons, row_log = drop_rows(df, reasons)
    return df, reasons, pd.DataFrame(stats), examples, unreadable, row_log


def print_cleaning_report(report, examples, unreadable, row_log):
    """Print what changed, column by column, then row by row."""
    print("\n=== A. CLEANING: cell counts per column (before row removal) ===")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(report.to_string(index=False))
    print("\nValues recovered from badly written text (examples):")
    for col, ex in examples.items():
        if ex:
            print(f"  {col:15s} " + ", ".join(ex))
    bad = {c: u for c, u in unreadable.items() if u}
    if bad:
        print("\nText that could not be read (set missing) - extend MISSING_TOKENS/UNIT_RE if valid:")
        for col, u in bad.items():
            print(f"  {col:15s} " + ", ".join(u))
    print("\nRow-level changes:")
    for line in row_log:
        print("  " + line)


# --------------------------------------------------------------------------
# B. Exploration figures (descriptive only - nothing here feeds the models)
# --------------------------------------------------------------------------
def plot_ecdfs(df, out):
    """Empirical cumulative distribution of each input, split by outcome."""
    fig, axes = plt.subplots(4, 2, figsize=(FIG_W, 8.6), layout="constrained")
    for i, (ax, col) in enumerate(zip(axes.flat, FEATURES)):
        for cls, lab in [(0, "No diabetes"), (1, "Diabetes")]:
            v = np.sort(df.loc[df[TARGET] == cls, col].dropna().to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
                    color=COLORS[lab], label=lab, lw=1.4)
        ax.set_xlabel(LABELS[col])
        if i % 2 == 0:
            ax.set_ylabel("Cumulative fraction")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2)
    fig.suptitle("Empirical cumulative distributions by outcome (observed values only)")
    save_fig(fig, out, "fig01_ecdf_by_outcome")


def plot_missing(reasons, out):
    """Share of patients missing each input, coloured by why it is missing."""
    cats = [(MISSING, "#BBBBBB", "Not recorded ('?', 'N/A', -999, blank)"),
            (UNREADABLE, "#CCBB44", "Unreadable text"),
            (IMPOSSIBLE, "#EE6677", "Impossible value (e.g. 0) set missing")]
    pct = pd.DataFrame({c: (reasons[FEATURES] == c).mean() * 100 for c, _, _ in cats})
    pct = pct.loc[pct.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6), layout="constrained")
    left = np.zeros(len(pct))
    for c, colr, lab in cats:
        ax.barh([SHORT[i] for i in pct.index], pct[c], left=left, color=colr, label=lab)
        left += pct[c].to_numpy()
    for y, total in enumerate(left):
        ax.text(total + 0.8, y, f"{total:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(left.max() * 1.15, 5))
    ax.set_xlabel("Patients with the value missing (%)")
    ax.set_title("Missing data after cleaning, by reason")
    fig.legend(loc="outside lower center", ncol=2)
    save_fig(fig, out, "fig02_missing_data")


def plot_class_balance(df, out):
    """Count and share of each outcome class."""
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0), layout="constrained")
    names = ["No diabetes", "Diabetes"]
    ax.bar(names, counts.values, color=[COLORS[n] for n in names], width=0.55)
    for x, n in enumerate(counts.values):
        ax.text(x, n + counts.max() * 0.02, f"{n} ({n / counts.sum():.1%})",
                ha="center", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_ylabel("Patients")
    ax.set_title(f"Class balance (n = {counts.sum()})")
    save_fig(fig, out, "fig03_class_balance")


def plot_correlation(df, out):
    """Spearman correlation heatmap (pairwise complete observations)."""
    cols = FEATURES + [TARGET]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(FIG_W, 5.6), layout="constrained")
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [SHORT[c] for c in cols], rotation=45,
                  ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(cols)), [SHORT[c] for c in cols])
    for i in range(len(cols)):
        for j in range(len(cols)):
            r = corr.iloc[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(r) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Spearman ρ", shrink=0.85)
    ax.set_title("Correlation between inputs and outcome")
    save_fig(fig, out, "fig04_correlation_heatmap")


# --------------------------------------------------------------------------
# C/E. Models, tuning, imputation comparison, early stopping
# --------------------------------------------------------------------------
def make_imputer(kind):
    """'median' or 'knn' imputer. KNN works on standardised inputs (scaler runs first)."""
    if kind == "median":
        return SimpleImputer(strategy="median")
    return KNNImputer(n_neighbors=5, weights="distance")


def imputer_kind(imp):
    """Name of an imputer object."""
    return "median" if isinstance(imp, SimpleImputer) else "knn"


def make_pipeline(name, seed):
    """scaler -> imputer -> model. Everything is fitted inside each training fold,
    so nothing (imputation statistics included) is learned from held-out rows."""
    if name == "Random Forest":
        model = RandomForestClassifier(n_estimators=SEARCH_RF_TREES, n_jobs=1, random_state=seed)
    else:
        model = XGBClassifier(n_estimators=SEARCH_XGB_ROUNDS, tree_method="hist",
                              eval_metric="logloss", n_jobs=1, random_state=seed)
    return Pipeline([("scale", StandardScaler()), ("impute", make_imputer("median")),
                     ("model", model)])


def search_space(name):
    """Hyper-parameter distributions (the imputer is searched too, then
    re-checked head to head in compare_imputers)."""
    imputers = [make_imputer("median"), make_imputer("knn")]
    if name == "Random Forest":
        return {"impute": imputers,
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 4, 8, 16],
                "model__max_features": ["sqrt", 0.33, 0.5, 0.8],
                "model__class_weight": [None, "balanced", "balanced_subsample"]}
    return {"impute": imputers,
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__learning_rate": loguniform(0.02, 0.3),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__min_child_weight": [1, 2, 5, 10],
            "model__reg_lambda": loguniform(0.1, 10),
            "model__gamma": [0, 0.5, 1, 2]}


def tune(name, X, y, cv, seed, args):
    """HalvingRandomSearchCV on ROC-AUC (training rows only).

    Revision 1 let the first round use ~1/9 of the rows: test folds of ~8
    unstratified patients, sometimes with no diabetic patient, so ROC-AUC was
    undefined and candidates were dropped on noise. Now round 1 scores all
    candidates on >= 1/3 of the rows (test folds of >= ~25 patients) and
    round 2 scores the best third on all rows."""
    search = HalvingRandomSearchCV(
        make_pipeline(name, seed), search_space(name), n_candidates=args.candidates,
        factor=3, resource="n_samples", min_resources=max(len(y) // 3, 100),
        cv=cv, scoring="roc_auc", refit=False, random_state=seed, n_jobs=args.n_jobs)
    search.fit(X, y)
    return make_pipeline(name, seed).set_params(**search.best_params_)


def compare_imputers(pipe, X, y, cv, n_jobs):
    """Median vs KNN with identical tuned settings and identical CV folds
    (folds differ from the tuning folds, to limit selection optimism).
    Returns the winner and {kind: (out-of-fold AUC, out-of-fold probabilities)}.
    A tie goes to median (simpler)."""
    res = {}
    for kind in ("median", "knn"):
        p = clone(pipe).set_params(impute=make_imputer(kind))
        oof = cross_val_predict(p, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
        res[kind] = (roc_auc_score(y, oof), oof)
    best = max(res, key=lambda k: res[k][0])
    return best, res


def xgb_early_stopping(pipe, X, y, seed):
    """Choose XGBoost's number of rounds by early stopping on a stratified 20 %
    validation part of the TRAINING data. The preprocessing is fitted on the
    other 80 % only. Stops when validation log-loss (the last metric listed)
    has not improved for EARLY_STOP_PATIENCE rounds. The final model is refitted
    on all training rows with this many rounds (slightly conservative)."""
    X_in, X_val, y_in, y_val = train_test_split(X, y, test_size=0.2, stratify=y,
                                                random_state=seed)
    prep = clone(pipe[:-1]).fit(X_in, y_in)
    Xa, Xv = prep.transform(X_in), prep.transform(X_val)
    model = clone(pipe.named_steps["model"]).set_params(
        n_estimators=MAX_XGB_ROUNDS, early_stopping_rounds=EARLY_STOP_PATIENCE,
        eval_metric=["auc", "logloss"])
    model.fit(Xa, y_in, eval_set=[(Xa, y_in), (Xv, y_val)], verbose=False)
    return model.best_iteration + 1, model.evals_result()


# --------------------------------------------------------------------------
# F. Screening cut-off and metrics
# --------------------------------------------------------------------------
def wilson_lower(p, n, z):
    """One-sided Wilson lower confidence bound for a proportion p from n cases."""
    if z <= 0:
        return p
    centre = p + z ** 2 / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return (centre - half) / (1 + z ** 2 / n)


def pick_threshold(y, p, target, confidence):
    """Highest cut-off whose out-of-fold sensitivity is credibly >= target.

    Revision 1 took the highest cut-off with OOF sensitivity >= 85 %. That
    point sits right on the boundary, so on new patients sensitivity fell below
    85 % in 13 of 30 runs. Now the lower `confidence` Wilson bound of the OOF
    sensitivity must reach the target, which buys a safety margin
    (about +3 points with ~240 diabetic training patients) at some cost in
    specificity. Returns (cut-off, OOF sensitivity at that cut-off)."""
    _, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    n_pos = int(np.sum(y))
    z = norm.ppf(confidence) if confidence > 0.5 else 0.0
    ok = wilson_lower(tpr, n_pos, z) >= target
    idx = int(np.argmax(ok)) if ok.any() else len(thr) - 1
    return float(thr[idx]), float(tpr[idx])


def screening_metrics(y, p, thr):
    """Test-set metrics at cut-off thr (positive if p >= thr), plus raw counts
    so that sensitivity can also be pooled across seeds."""
    y = np.asarray(y)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()

    def div(a, b):
        return a / b if b else np.nan

    return {"sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "precision": div(tp, tp + fp), "npv": div(tn, tn + fn),
            "roc_auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp)}


# --------------------------------------------------------------------------
# D. One split = tune + choose imputer + (early stop) + cut-off + test
# --------------------------------------------------------------------------
def fit_model(name, X, y, seed, args):
    """Full training-side procedure for one model on one training set."""
    cv_tune = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_eval = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 1000)
    pipe = tune(name, X, y, cv_tune, seed, args)
    search_imp = imputer_kind(pipe.named_steps["impute"])
    if name == "Random Forest":
        pipe.set_params(model__n_estimators=FINAL_RF_TREES)
    best_kind, comp = compare_imputers(pipe, X, y, cv_eval, args.n_jobs)
    pipe.set_params(impute=make_imputer(best_kind))
    oof, n_rounds, evals = comp[best_kind][1], np.nan, None
    if name == "XGBoost":
        n_rounds, evals = xgb_early_stopping(pipe, X, y, seed)
        pipe.set_params(model__n_estimators=n_rounds)
        oof = cross_val_predict(pipe, X, y, cv=cv_eval, method="predict_proba",
                                n_jobs=args.n_jobs)[:, 1]
    thr, oof_sens = pick_threshold(np.asarray(y), oof, args.target_sens, args.confidence)
    if name == "Random Forest":
        pipe.set_params(model__n_jobs=args.n_jobs)
    pipe.fit(X, y)
    return {"pipe": pipe, "imputer": best_kind, "search_imputer": search_imp,
            "cv_auc_median": comp["median"][0], "cv_auc_knn": comp["knn"][0],
            "threshold": thr, "oof_sens": oof_sens, "oof": oof,
            "oof_auc": roc_auc_score(y, oof),
            "train_auc": roc_auc_score(y, pipe.predict_proba(X)[:, 1]),
            "n_rounds": n_rounds, "evals": evals}


def run_split(X, y, label, test_size, seed, args):
    """Stratified split, fit both models on the training part, score the test part."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                              random_state=seed)
    rows, art = [], {"X_train": X_tr, "y_train": y_tr, "X_test": X_te, "y_test": y_te}
    for name in MODEL_NAMES:
        t = time.time()
        fm = fit_model(name, X_tr, y_tr, seed, args)
        p_te = fm["pipe"].predict_proba(X_te)[:, 1]
        m = screening_metrics(y_te, p_te, fm["threshold"])
        rows.append({"split": label, "seed": seed, "model": name, "n_train": len(y_tr),
                     "n_test": len(y_te), "imputer": fm["imputer"],
                     "search_imputer": fm["search_imputer"],
                     "cv_auc_median": fm["cv_auc_median"], "cv_auc_knn": fm["cv_auc_knn"],
                     "n_rounds": fm["n_rounds"], "threshold": fm["threshold"],
                     "oof_sens": fm["oof_sens"], "train_auc": fm["train_auc"],
                     "oof_auc": fm["oof_auc"], **m,
                     "sens_met": m["sensitivity"] >= args.target_sens,
                     "seconds": time.time() - t})
        art[name] = {**fm, "p_test": p_te}
        print(f"  [{label} seed {seed}] {name:13s} imputer={fm['imputer']:6s} "
              f"cut-off={fm['threshold']:.3f} (OOF sens {fm['oof_sens']:.3f}) "
              f"AUC={m['roc_auc']:.3f} sens={m['sensitivity']:.3f} "
              f"spec={m['specificity']:.3f} ({time.time() - t:.0f}s)")
    return rows, art


def summarise(res, out, target):
    """Mean ± SD over seeds per split and model; pooled sensitivity; imputer
    comparison; over/under-fitting check."""
    metrics = ["sensitivity", "specificity", "precision", "npv", "roc_auc",
               "avg_precision", "brier", "threshold"]
    g = res.groupby(["split", "model"], sort=False)
    mean, sd = g[metrics].mean(), g[metrics].std(ddof=1)
    table = pd.DataFrame({c: [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], sd[c])]
                          for c in metrics}, index=mean.index)
    pd.concat([mean.add_suffix("_mean"), sd.add_suffix("_sd")], axis=1).to_csv(out / "summary.csv")
    print("\n=== D/F. TEST-SET RESULTS: mean ± SD over seeds ===")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string())

    target_tab = pd.DataFrame({
        "runs_meeting_target": g["sens_met"].agg(lambda s: f"{s.sum()}/{len(s)}"),
        "pooled_test_sensitivity": (g["tp"].sum() / (g["tp"].sum() + g["fn"].sum())).round(3)})
    print(f"\nSensitivity rule (>= {target:.0%}) on unseen test patients "
          "(pooled = all test positives of the 5 seeds together, less noisy):")
    print(target_tab.to_string())

    imp = res.groupby("model").agg(cv_auc_median=("cv_auc_median", "mean"),
                                   cv_auc_knn=("cv_auc_knn", "mean"),
                                   knn_chosen=("imputer", lambda s: f"{(s == 'knn').sum()}/{len(s)}"))
    print("\n=== C. IMPUTATION: mean out-of-fold training AUC (inside CV) ===")
    print(imp.round(4).to_string())
    gap = (imp["cv_auc_median"] - imp["cv_auc_knn"]).abs().max()
    print(f"  Largest mean gap {gap:.4f} AUC: "
          + ("noise-level, so the per-run choice is not meaningful in practice."
             if gap < 0.01 else "large enough to matter."))

    fit = g[["train_auc", "oof_auc", "roc_auc"]].mean().rename(columns={"roc_auc": "test_auc"})
    fit["oof_minus_test"] = fit["oof_auc"] - fit["test_auc"]
    fit.round(3).to_csv(out / "fitting_check.csv")
    print("\n=== OVER/UNDER-FITTING CHECK: mean AUC ===")
    print(fit.round(3).to_string())
    print("  Training AUC near 1 is expected for forests (they memorise their own rows).\n"
          "  The check that matters: OOF AUC close to test AUC (gap < ~0.03) means the\n"
          "  tuning did not over-fit the training folds; OOF AUC well below ~0.75\n"
          "  would suggest under-fitting.")
    big = fit[fit["oof_minus_test"].abs() > 0.03]
    if len(big):
        print("  WARNING: OOF and test AUC differ by > 0.03 for:", ", ".join(map(str, big.index)))


# --------------------------------------------------------------------------
# G. Diagnostic figures (90/10 split, first seed)
# --------------------------------------------------------------------------
def plot_confusion(art, out):
    """Confusion matrices at each model's chosen cut-off."""
    y = np.asarray(art["y_test"])
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4), layout="constrained")
    for ax, name in zip(axes, MODEL_NAMES):
        a = art[name]
        yhat = (a["p_test"] >= a["threshold"]).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y, yhat, labels=[0, 1], display_labels=["No diabetes", "Diabetes"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{name} (cut-off {a['threshold']:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle(f"Confusion matrices, 90/10 test part, seed 0 (n = {len(y)})")
    save_fig(fig, out, "fig05_confusion_matrices")


def plot_roc_pr(art, out):
    """ROC and precision-recall curves, with each operating point marked."""
    y = np.asarray(art["y_test"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 3.5), layout="constrained")
    aucs, aps = [], []
    for name in MODEL_NAMES:
        p, thr, c = art[name]["p_test"], art[name]["threshold"], COLORS[name]
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a1.plot(fpr, tpr, color=c, lw=1.5)
        a2.plot(rec, prec, color=c, lw=1.5)
        yhat = p >= thr
        sens, spec = yhat[y == 1].mean(), 1 - yhat[y == 0].mean()
        ppv = y[yhat].mean() if yhat.any() else np.nan
        a1.plot(1 - spec, sens, "o", color=c, mec="black", ms=6)
        a2.plot(sens, ppv, "o", color=c, mec="black", ms=6)
        aucs.append(f"{ABBR[name]} {roc_auc_score(y, p):.2f}")
        aps.append(f"{ABBR[name]} {average_precision_score(y, p):.2f}")
    a1.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    a2.axhline(y.mean(), ls="--", color="grey", lw=1)
    a1.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.02),
           title="ROC curve\nAUC: " + ", ".join(aucs))
    a2.set(xlabel="Recall (sensitivity)", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall curve\nAP: " + ", ".join(aps))
    handles = [Line2D([], [], color=COLORS[n], label=n) for n in MODEL_NAMES] + [
        Line2D([], [], color="grey", ls="--", label="Chance / prevalence"),
        Line2D([], [], marker="o", ls="", color="white", mec="black", label="Chosen cut-off")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    save_fig(fig, out, "fig06_roc_pr_curves")


def plot_cutoff_curves(art, out, target):
    """Sensitivity and specificity against the cut-off: test part (solid) and
    training out-of-fold predictions (dashed), which set the cut-off."""
    grid = np.linspace(0, 1, 201)

    def curves(y, p):
        y = np.asarray(y)
        return ([(p[y == 1] >= t).mean() for t in grid],
                [(p[y == 0] < t).mean() for t in grid])

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4), layout="constrained", sharey=True)
    for ax, name in zip(axes, MODEL_NAMES):
        a = art[name]
        s_te, sp_te = curves(art["y_test"], a["p_test"])
        s_tr, sp_tr = curves(art["y_train"], a["oof"])
        ax.plot(grid, s_te, color=COLORS["Diabetes"], lw=1.5)
        ax.plot(grid, sp_te, color=COLORS["No diabetes"], lw=1.5)
        ax.plot(grid, s_tr, color=COLORS["Diabetes"], lw=1.2, ls="--")
        ax.plot(grid, sp_tr, color=COLORS["No diabetes"], lw=1.2, ls="--")
        ax.axhline(target, color="black", lw=0.8, ls=":")
        ax.axvline(a["threshold"], color="grey", lw=1)
        ax.set(title=f"{name} (cut-off {a['threshold']:.2f})",
               xlabel="Probability cut-off", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_ylabel("Proportion")
    handles = [Line2D([], [], color=COLORS["Diabetes"], label="Sensitivity (test)"),
               Line2D([], [], color=COLORS["No diabetes"], label="Specificity (test)"),
               Line2D([], [], color=COLORS["Diabetes"], ls="--", label="Sensitivity (train OOF)"),
               Line2D([], [], color=COLORS["No diabetes"], ls="--", label="Specificity (train OOF)"),
               Line2D([], [], color="black", ls=":", label=f"{target:.0%} target"),
               Line2D([], [], color="grey", label="Chosen cut-off")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    save_fig(fig, out, "fig07_sens_spec_vs_cutoff")


def plot_xgb_rounds(art, out):
    """XGBoost log-loss and AUC per boosting round, training vs validation part."""
    ev, n = art["XGBoost"]["evals"], art["XGBoost"]["n_rounds"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.2), layout="constrained")
    for ax, metric, lab in zip(axes, ["logloss", "auc"], ["Log-loss", "ROC-AUC"]):
        for key, name, c in [("validation_0", "Training", "#4477AA"),
                             ("validation_1", "Validation", "#EE6677")]:
            vals = ev[key][metric]
            ax.plot(np.arange(1, len(vals) + 1), vals, color=c, lw=1.4, label=name)
        ax.axvline(n, color="grey", ls="--", lw=1, label=f"Chosen rounds ({n})")
        ax.set(xlabel="Boosting round", ylabel=lab, title=f"{lab} per round")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    save_fig(fig, out, "fig08_xgb_learning_curves")


def plot_oob(art, out, seed=0):
    """Random-forest out-of-bag error (1 − OOB accuracy at 0.5) against the
    number of trees. The scaler/imputer is fitted on the training part only."""
    pipe = art["Random Forest"]["pipe"]
    X, y = art["X_train"], art["y_train"]
    Xt = clone(pipe[:-1]).fit(X, y).transform(X)
    rf = clone(pipe.named_steps["model"]).set_params(warm_start=True, oob_score=True,
                                                     n_jobs=-1, random_state=seed)
    grid, errs = list(range(25, 2 * FINAL_RF_TREES + 1, 25)), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # warm_start + balanced class-weight warning
        for n in grid:
            rf.set_params(n_estimators=n).fit(Xt, y)
            errs.append(1 - rf.oob_score_)
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0), layout="constrained")
    ax.plot(grid, errs, marker="o", ms=3, color=COLORS["Random Forest"])
    ax.axvline(FINAL_RF_TREES, color="grey", ls="--", lw=1,
               label=f"Trees used ({FINAL_RF_TREES})")
    ax.set(xlabel="Number of trees", ylabel="Out-of-bag error",
           title="Random forest out-of-bag error (90/10 training part, seed 0)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    save_fig(fig, out, "fig09_rf_oob_error")


def plot_permutation(art, out, seed=0):
    """Permutation importance on the test part: drop in ROC-AUC when one
    input is shuffled (20 repeats). Noisy with ~77 test patients."""
    X, y = art["X_test"], art["y_test"]
    imp = {}
    for name in MODEL_NAMES:
        r = permutation_importance(art[name]["pipe"], X, y, scoring="roc_auc",
                                   n_repeats=20, random_state=seed, n_jobs=1)
        imp[name] = pd.DataFrame({"mean": r.importances_mean, "sd": r.importances_std},
                                 index=X.columns)
    order = imp["Random Forest"]["mean"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.6), layout="constrained", sharey=True)
    for ax, name in zip(axes, MODEL_NAMES):
        d = imp[name].loc[order]
        ax.barh([SHORT[c] for c in order], d["mean"], xerr=d["sd"],
                color=COLORS[name], capsize=2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=name, xlabel="Drop in ROC-AUC when shuffled")
    fig.suptitle(f"Permutation importance, 90/10 test part, seed 0 (n = {len(y)})")
    save_fig(fig, out, "fig10_permutation_importance")


def plot_split_summary(res, out):
    """Extra figure: test ROC-AUC and specificity, mean ± SD, per split and model."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.2), layout="constrained")
    labels = [s for s, _ in SPLITS]
    x = np.arange(len(labels))
    for ax, metric, lab in zip(axes, ["roc_auc", "specificity"],
                               ["Test ROC-AUC", "Test specificity"]):
        for k, name in enumerate(MODEL_NAMES):
            g = res[res.model == name].groupby("split")[metric]
            ax.errorbar(x + (k - 0.5) * 0.15, g.mean()[labels], yerr=g.std()[labels],
                        fmt="o", capsize=3, color=COLORS[name], label=name)
        ax.set_xticks(x, labels)
        ax.set(xlabel="Train/test split", ylabel=lab, title=f"{lab} (mean ± SD, 5 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2)
    save_fig(fig, out, "fig11_split_summary")


def note_on_example_run(res, art):
    """Say how the seed-0 run used for the G figures compares with the 90/10 average."""
    sub = res[res.split == "90/10"]
    parts = []
    for name in MODEL_NAMES:
        auc0 = roc_auc_score(art["y_test"], art[name]["p_test"])
        parts.append(f"{ABBR[name]} {auc0:.3f} vs mean {sub[sub.model == name].roc_auc.mean():.3f}")
    print("  Note: figures 5-10 show ONE run (90/10, seed 0). Its test AUC: " + "; ".join(parts)
          + ".\n  Treat them as an illustration; the tables above are the evidence.")


# --------------------------------------------------------------------------
# H. Recommendation
# --------------------------------------------------------------------------
def corrected_diff(res, metric):
    """Mean paired difference (XGBoost − Random Forest) over the 15 runs and
    its standard error with the Nadeau-Bengio correction. The runs reuse the
    same patients, so the naive SE (used in revision 1) is far too small:
    var * (1/J + n_test/n_train), averaging n_test/n_train over the splits."""
    rf, xg = MODEL_NAMES
    piv = res.pivot_table(index=["split", "seed"], columns="model", values=metric)
    d = (piv[xg] - piv[rf]).to_numpy()
    ratio = (res["n_test"] / res["n_train"]).mean()
    return d.mean(), d.std(ddof=1) * np.sqrt(1 / len(d) + ratio)


def recommend(res, target):
    """Choose the model to give the clinic.
    Order: (1) clearly more reliable at meeting the sensitivity rule;
    (2) a difference in specificity, then ROC-AUC, then Brier score that is
    larger than both a practical margin (MARGINS) and 2 corrected SEs;
    (3) otherwise the models are called equivalent and the tie is broken on
    cut-off stability across resamples (one fixed cut-off will be deployed)."""
    rf, xg = MODEL_NAMES
    g = res.groupby("model")
    agg = pd.DataFrame({
        "target_met": g["sens_met"].mean(),
        "pooled_sens": g["tp"].sum() / (g["tp"].sum() + g["fn"].sum()),
        "specificity": g["specificity"].mean(), "roc_auc": g["roc_auc"].mean(),
        "brier": g["brier"].mean(),
        "cutoff_sd": res.groupby(["model", "split"])["threshold"].std().groupby("model").mean()})
    ev = []
    for metric, margin in MARGINS.items():
        d, se = corrected_diff(res, metric)
        better = xg if (d > 0) == (metric != "brier") else rf
        ev.append({"metric": metric, "xgb_minus_rf": d, "corrected_se": se, "margin": margin,
                   "decisive": abs(d) > margin and abs(d) > 2 * se, "favours": better})
    ev = pd.DataFrame(ev).set_index("metric")

    met_gap = agg.loc[xg, "target_met"] - agg.loc[rf, "target_met"]
    decisive = ev[ev["decisive"]]
    if abs(met_gap) >= 0.2:
        pick = xg if met_gap > 0 else rf
        other = rf if pick == xg else xg
        why = (f"it met the {target:.0%} sensitivity rule on unseen patients in "
               f"{agg.loc[pick, 'target_met']:.0%} of runs vs {agg.loc[other, 'target_met']:.0%}.")
    elif len(decisive):
        m = decisive.index[0]
        pick = decisive.loc[m, "favours"]
        why = (f"its {m} is better by {abs(decisive.loc[m, 'xgb_minus_rf']):.3f}, more than the "
               f"practical margin ({MARGINS[m]}) and 2 corrected SEs "
               f"({2 * decisive.loc[m, 'corrected_se']:.3f}).")
    else:
        pick = agg["cutoff_sd"].idxmin()
        other = rf if pick == xg else xg
        extra = (f", and its probabilities are better calibrated (Brier {agg.loc[pick, 'brier']:.3f} "
                 f"vs {agg.loc[other, 'brier']:.3f})" if agg.loc[pick, "brier"] < agg.loc[other, "brier"] else "")
        why = ("the two models are practically equivalent - no difference in specificity, ROC-AUC "
               "or Brier score exceeds both its practical margin and 2 corrected SEs, so either "
               "would do. Tie-break: its cut-off is more stable across resamples (mean SD "
               f"{agg.loc[pick, 'cutoff_sd']:.3f} vs {agg.loc[other, 'cutoff_sd']:.3f}), which matters "
               f"because the clinic will use one fixed cut-off{extra}.")

    print("\n=== H. RECOMMENDATION ===")
    print(agg.round(3).to_string())
    print("\nPaired differences over all runs (XGBoost − Random Forest):")
    print(ev.round(4).to_string())
    print(f"\nI would give the clinic: {pick}.\nWhy: {why}")
    if agg.loc[pick, "pooled_sens"] < target:
        print(f"WARNING: pooled test sensitivity of {pick} is {agg.loc[pick, 'pooled_sens']:.3f}, "
              f"below the required {target:.0%}. Raise --confidence (e.g. 0.95) and re-run "
              "before deployment.")
    print("Caveats: test sensitivity on a 10 % split moves ~4 points per patient, so judge "
          "the rule on the pooled figure. Re-check the cut-off on local patients before use, "
          "and treat a positive result as a referral for HbA1c/OGTT, not a diagnosis.")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    """Run sections A to H in order."""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    t0 = time.time()

    raw = load_raw(args.data)                                          # A
    df, reasons, report, examples, unreadable, row_log = clean_data(raw)
    print_cleaning_report(report, examples, unreadable, row_log)
    df.to_csv(out / "cleaned.csv", index=False)
    report.to_csv(out / "cleaning_report.csv", index=False)

    print("\n=== B. EXPLORATION FIGURES ===")                          # B
    plot_ecdfs(df, out)
    plot_missing(reasons, out)
    plot_class_balance(df, out)
    plot_correlation(df, out)

    print(f"\n=== C-F. MODELLING (3 splits x {args.seeds} seeds x 2 models; cut-off: "
          f"{args.confidence:.0%} lower bound of OOF sensitivity >= {args.target_sens:.0%}) ===")
    X, y = df[FEATURES], df[TARGET]
    rows, keep = [], None
    for label, test_size in SPLITS:                                    # D
        for seed in range(args.seeds):
            r, art = run_split(X, y, label, test_size, seed, args)
            rows += r
            if label == "90/10" and seed == 0:
                keep = art
    res = pd.DataFrame(rows)
    res.to_csv(out / "results_per_run.csv", index=False)
    summarise(res, out, args.target_sens)

    print("\n=== G. DIAGNOSTIC FIGURES (90/10 split, seed 0) ===")      # G
    plot_confusion(keep, out)
    plot_roc_pr(keep, out)
    plot_cutoff_curves(keep, out, args.target_sens)
    plot_xgb_rounds(keep, out)
    plot_oob(keep, out)
    plot_permutation(keep, out)
    plot_split_summary(res, out)
    note_on_example_run(res, keep)

    print("\n=== FIGURE READABILITY CHECK (16 cm wide, >= 8 pt, no overlap/clipping) ===")
    if FIGURE_ISSUES:
        for issue in FIGURE_ISSUES:
            print("  " + issue)
    else:
        print("  all figures passed")

    recommend(res, args.target_sens)                                   # H
    print(f"\nTotal run time: {(time.time() - t0) / 60:.1f} min. Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()