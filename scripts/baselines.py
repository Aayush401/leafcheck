"""Evaluate simple feature baselines on the validation split only."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 42


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate simple baselines on the validation split only."
    )
    parser.add_argument(
        "--features",
        default="data/audit/features_hist.npz",
        help="Path to features_hist.npz (default: data/audit/features_hist.npz).",
    )
    parser.add_argument(
        "--manifest",
        default="manifests/splits_v2.csv",
        help="Path to split manifest CSV (default: manifests/splits_v2.csv).",
    )
    parser.add_argument(
        "--out",
        default="data/audit",
        help="Output directory for baselines.json (default: data/audit).",
    )
    return parser.parse_args(argv)


def _evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
    accuracy_score_fn: Any,
    f1_score_fn: Any,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, and the 5 worst classes by validation F1."""
    acc = float(accuracy_score_fn(y_true, y_pred))
    macro_f1 = float(f1_score_fn(y_true, y_pred, labels=class_names, average="macro", zero_division=0))
    per_class_f1 = f1_score_fn(y_true, y_pred, labels=class_names, average=None, zero_division=0)
    support = Counter(y_true.tolist())

    class_scores = [
        {
            "label": cls_name,
            "f1": round(float(score), 4),
            "val_support": int(support[cls_name]),
        }
        for cls_name, score in zip(class_names, per_class_f1, strict=True)
    ]
    worst_5 = sorted(class_scores, key=lambda item: (item["f1"], item["label"]))[:5]
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "worst_5_classes": worst_5,
    }


def main(argv: list[str] | None = None) -> None:
    """Fit baselines on train features and evaluate strictly on the validation split."""
    args = parse_args(argv)

    # Import scikit-learn inside main() because it is not installed in the local runtime venv.
    import numpy as np
    import sklearn
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    with Path(args.manifest).open("r", encoding="utf-8", newline="") as f:
        manifest_by_path = {row["path"]: row for row in csv.DictReader(f)}

    data = np.load(args.features, allow_pickle=False)
    paths = data["paths"].tolist()
    features = data["features"]

    # IMPORTANT: Evaluate ONLY on the validation split. The test split is reserved for Stage 5.
    x_train_idx: list[int] = []
    y_train_list: list[str] = []
    x_val_idx: list[int] = []
    y_val_list: list[str] = []

    for idx, path in enumerate(paths):
        mrow = manifest_by_path.get(path)
        if mrow is None:
            raise RuntimeError(f"Feature path missing from manifest: {path!r}")
        split_name = mrow["split"]
        if split_name == "train":
            x_train_idx.append(idx)
            y_train_list.append(mrow["label"])
        elif split_name == "val":
            x_val_idx.append(idx)
            y_val_list.append(mrow["label"])

    x_train = features[x_train_idx]
    y_train = np.asarray(y_train_list)
    x_val = features[x_val_idx]
    y_val = np.asarray(y_val_list)
    class_names = sorted(set(y_train_list) | set(y_val_list))

    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=300, random_state=SEED)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    results: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_val)
        metrics = _evaluate_predictions(y_val, y_pred, class_names, accuracy_score, f1_score)
        results[name] = metrics
        print(
            f"[{name}] val_accuracy={metrics['accuracy']:.4f} | "
            f"val_macro_f1={metrics['macro_f1']:.4f} | "
            f"worst_5={[(c['label'], c['f1']) for c in metrics['worst_5_classes']]}"
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "baselines.json"
    payload = {
        "seed": SEED,
        "evaluated_split": "val",
        "train_photos": len(y_train),
        "val_photos": len(y_val),
        "num_classes": len(class_names),
        "models": results,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
