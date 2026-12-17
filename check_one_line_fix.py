"""Why did ChatGPT's XGBoost stay so small? A one-line experiment.

XGBoost stops early on the LAST name in eval_metric. ChatGPT wrote ["logloss", "auc"], so training
stopped on ROC-AUC. This script runs a temporary copy of code_chatgpt/pipeline.py with only those two
names swapped, then prints the XGBoost results before and after. Run code_chatgpt/pipeline.py first.

    python check_one_line_fix.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
TOOL = ROOT / "code_chatgpt"
DATA = ROOT / "dataset" / "MLNN_assignment_data_2026A.xlsx"
OLD, NEW = 'eval_metric=["logloss", "auc"]', 'eval_metric=["auc", "logloss"]'


def xgboost_rows(folder):
    table = pd.read_csv(folder / "outputs" / "tables" / "all_experiment_results.csv")
    return table[table["Model"] == "XGB"]


def describe(label, rows):
    print(f"{label:<22} rounds: median {rows['Best_XGB_Rounds'].median():.0f}, "
          f"fewest {rows['Best_XGB_Rounds'].min():.0f} | runs meeting 85% sensitivity: "
          f"{(rows['Sensitivity'] >= 0.85).sum()} of {len(rows)} | flag everyone: {(rows['TN'] == 0).sum()} | "
          f"mean specificity {rows['Specificity'].mean():.3f} | mean Brier {rows['Brier_Score'].mean():.3f} | "
          f"mean ROC-AUC {rows['ROC_AUC'].mean():.3f}")


def main():
    source = (TOOL / "pipeline.py").read_text(encoding="utf-8")
    if source.count(OLD) != 1:
        sys.exit(f"expected exactly one '{OLD}' in code_chatgpt/pipeline.py")
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "pipeline.py").write_text(source.replace(OLD, NEW), encoding="utf-8")
        subprocess.run([sys.executable, "pipeline.py", "--data", str(DATA)], cwd=scratch,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        describe("as ChatGPT wrote it", xgboost_rows(TOOL))
        describe("two names swapped", xgboost_rows(scratch))


if __name__ == "__main__":
    main()
