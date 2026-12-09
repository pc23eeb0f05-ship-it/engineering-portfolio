from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


@dataclass
class GroupSplit:
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_groups: tuple[str, ...]
    test_groups: tuple[str, ...]
    train_class_recordings: dict[str, int]
    test_class_recordings: dict[str, int]
    train_class_windows: dict[str, int]
    test_class_windows: dict[str, int]


def grouped_holdout_split(
    frame: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> GroupSplit:
    """Split whole recordings while retaining every class in both partitions.

    Group-level stratification selects held-out recordings within each class.
    The requested fraction is approximate because indivisible recordings are
    the sampling unit. It never falls back to a window-level random split.
    """
    required = {"label", "recording_id"}
    if not required.issubset(frame.columns):
        raise ValueError("Grouped evaluation requires 'label' and 'recording_id' columns.")
    try:
        test_fraction = float(test_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("Test size must be between 0.10 and 0.50.") from exc
    if not np.isfinite(test_fraction) or not 0.1 <= test_fraction <= 0.5:
        raise ValueError("Test size must be between 0.10 and 0.50.")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)) or random_state < 0:
        raise ValueError("Random seed must be a non-negative integer.")
    data = frame.reset_index(drop=True)
    if data.empty:
        raise ValueError("There are no feature windows to split.")
    if data["label"].isna().any() or data["recording_id"].isna().any():
        raise ValueError("Every training window must have a label and recording ID.")
    data["recording_id"] = data["recording_id"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip()
    if data["recording_id"].eq("").any() or data["label"].eq("").any():
        raise ValueError("Every training window must have a non-empty label and recording ID.")
    group_label_counts = data.groupby("recording_id", dropna=False)["label"].nunique()
    conflicts = group_label_counts[group_label_counts > 1]
    if not conflicts.empty:
        raise ValueError(
            "A recording ID is associated with multiple fault labels: "
            + ", ".join(conflicts.index.astype(str))
            + ". Assign distinct IDs to unrelated acquisitions or correct the labels."
        )

    group_labels = data[["recording_id", "label"]].drop_duplicates()
    groups_per_class = group_labels.groupby("label")["recording_id"].nunique()
    insufficient = groups_per_class[groups_per_class < 2]
    if not insufficient.empty:
        details = ", ".join(f"{label}: {count} recording(s)" for label, count in insufficient.items())
        raise ValueError(
            "A leakage-safe holdout needs at least two independent recordings per class. "
            f"Insufficient groups: {details}. More windows from one recording do not count."
        )

    rng = np.random.default_rng(int(random_state))
    test_groups: set[str] = set()
    for label in sorted(groups_per_class.index.astype(str)):
        class_groups = group_labels.loc[group_labels["label"] == label, "recording_id"].astype(str).to_numpy()
        shuffled = rng.permutation(class_groups)
        n_test = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * test_fraction))))
        test_groups.update(shuffled[:n_test].tolist())

    all_groups = set(data["recording_id"].unique())
    train_groups = all_groups - test_groups
    if not train_groups or not test_groups or train_groups & test_groups:
        raise ValueError("Could not form a valid recording-disjoint holdout split.")
    train_mask = data["recording_id"].isin(train_groups).to_numpy()
    test_mask = data["recording_id"].isin(test_groups).to_numpy()
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    classes = set(data["label"].unique())
    if set(data.iloc[train_idx]["label"].unique()) != classes or set(data.iloc[test_idx]["label"].unique()) != classes:
        raise ValueError("A class is missing from one partition. Add independent recordings; no window-level fallback is permitted.")

    def group_counts(indices: np.ndarray) -> dict[str, int]:
        return data.iloc[indices][["recording_id", "label"]].drop_duplicates().groupby("label")["recording_id"].nunique().astype(int).to_dict()

    def window_counts(indices: np.ndarray) -> dict[str, int]:
        return data.iloc[indices]["label"].value_counts().astype(int).to_dict()

    return GroupSplit(
        train_indices=train_idx,
        test_indices=test_idx,
        train_groups=tuple(sorted(train_groups)),
        test_groups=tuple(sorted(test_groups)),
        train_class_recordings=group_counts(train_idx),
        test_class_recordings=group_counts(test_idx),
        train_class_windows=window_counts(train_idx),
        test_class_windows=window_counts(test_idx),
    )


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0
        ),
    }
