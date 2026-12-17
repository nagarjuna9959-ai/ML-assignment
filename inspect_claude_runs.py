"""What did Claude's tuning choose, and which patients do its models get right and wrong?

Re-runs the 15 train/test splits with the functions in code_claude/pipeline.py (nothing in that file is changed),
keeps the tuned settings and every test patient's prediction, and compares the inputs of diabetic patients who were caught with those
who were missed, and of healthy patients who were cleared with those sent for follow-up.

usage (from the top folder):  python inspect_claude_runs.py
Writes predicted_label_profile.csv and tuned_settings.csv. Takes a few minutes.
"""
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code_claude"))
import pipeline  # noqa: E402  (Claude's script, imported for its functions)

INPUTS = {"Glucose": "glucose", "BMI": "bmi", "Age": "age"}
TUNED = {"Random Forest": ["max_depth", "min_samples_leaf", "max_features", "class_weight"],
         "XGBoost": ["max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight",
                     "reg_lambda", "gamma", "n_estimators"]}
GROUPS = {(1, 1): "diabetic, caught", (1, 0): "diabetic, missed",
          (0, 0): "healthy, cleared", (0, 1): "healthy, sent on"}


def column(frame, wanted):
    """Find a feature column whatever its exact spelling."""
    return next(c for c in frame.columns if wanted in c.lower())


def main():
    sys.argv = ["pipeline.py", "--data", str(HERE / "dataset" / "MLNN_assignment_data_2026A.xlsx")]
    args = pipeline.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        cleaned = pipeline.clean_data(pipeline.load_raw(args.data))[0]
    X, y = cleaned[pipeline.FEATURES], cleaned[pipeline.TARGET]

    records, settings = [], []
    for label, test_size in pipeline.SPLITS:
        for seed in range(args.seeds):
            with contextlib.redirect_stdout(io.StringIO()):
                _, fitted = pipeline.run_split(X, y, label, test_size, seed, args)
            test_x, test_y = fitted["X_test"], fitted["y_test"]
            for model in pipeline.MODEL_NAMES:
                chosen = fitted[model]["pipe"].named_steps["model"].get_params()
                settings.append({"split": label, "seed": seed, "model": model,
                                 **{name: chosen[name] for name in TUNED[model]}})
                predicted = (fitted[model]["p_test"] >= fitted[model]["threshold"]).astype(int)
                frame = test_x.copy()
                frame["split"], frame["seed"], frame["model"] = label, seed, model
                frame["actual"], frame["predicted"] = test_y.to_numpy().astype(int), predicted
                records.append(frame)
            print(f"done {label} seed {seed}", flush=True)

    predictions = pd.concat(records, ignore_index=True)
    predictions["group"] = [GROUPS[pair] for pair in zip(predictions.actual, predictions.predicted)]
    predictions.to_csv(HERE / "predicted_label_profile.csv", index=False)
    tuned = pd.DataFrame(settings)
    tuned.to_csv(HERE / "tuned_settings.csv", index=False)

    print("\nSettings chosen by the search over the 15 runs (median, or counts for categories)")
    for model, names in TUNED.items():
        rows = tuned[tuned.model == model]
        print(f"\n{model}")
        for name in names:
            values = rows[name]
            if name in ("max_depth", "max_features", "class_weight"):
                counts = values.astype(str).value_counts()
                print(f"  {name:18s} " + ", ".join(f"{value} x{count}" for value, count in counts.items()))
            else:
                print(f"  {name:18s} median {float(values.median()):.3g}  "
                      f"range {float(values.min()):.3g} to {float(values.max()):.3g}")

    print("\nMedian inputs by outcome and prediction, over all test sets (a patient can appear more than once)")
    for model, rows in predictions.groupby("model"):
        print(f"\n{model}: sensitivity over all test patients "
              f"{rows.loc[rows.actual == 1, 'predicted'].mean():.3f}")
        for group in GROUPS.values():
            part = rows[rows.group == group]
            medians = "  ".join(f"{name} {part[column(part, key)].median():.1f}" for name, key in INPUTS.items())
            print(f"  {group:18s} n={len(part):4d}  {medians}")


if __name__ == "__main__":
    main()
