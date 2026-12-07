"""Read the frozen evaluation and persist artifacts for follow-up stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT
from src.modeling.evaluation import PROTOCOL, experiment_context_id
from src.modeling.final_evaluation import MODEL_PATH, PREDICTIONS_PATH
from src.modeling.split import ModelingSplit, load_modeling_split
from src.modeling.tuning import RESULTS_SUBDIR, USE_MACRO


REPORTS = PROJECT_ROOT / "reports"
TABLES = REPORTS / "tables" / RESULTS_SUBDIR
EXPERIMENTS = REPORTS / "experiments" / RESULTS_SUBDIR
FIGURES = REPORTS / "figures" / RESULTS_SUBDIR
FINDINGS = REPORTS / "findings" / RESULTS_SUBDIR


@dataclass(frozen=True)
class FinalRun:
    """A selected pipeline and the split associated with its saved predictions."""

    model: Pipeline
    selection_id: str
    candidate: str
    classifier: str
    use_macro: bool
    threshold: float
    split: ModelingSplit
    predictions: pd.DataFrame


def load_final_run() -> FinalRun:
    """Read the saved model and verify that predictions belong to its test rows."""
    if not MODEL_PATH.exists() or not PREDICTIONS_PATH.exists():
        raise FileNotFoundError("Run final_evaluation select and test first.")

    artifact = joblib.load(MODEL_PATH)
    if (
        artifact["protocol"] != PROTOCOL
        or artifact["context_id"] != experiment_context_id()
        or artifact["use_macro"] != USE_MACRO
    ):
        raise ValueError("Current modeling settings do not match the saved model.")

    split = load_modeling_split()
    predictions = pd.read_csv(
        PREDICTIONS_PATH, dtype={"selection_id": str}, float_precision="round_trip"
    )
    if (
        len(predictions) != len(split.test.y)
        or not predictions["selection_id"].eq(artifact["selection_id"]).all()
        or not np.array_equal(predictions["row_id"], split.test.X.index)
        or not np.array_equal(predictions["actual"], split.test.y)
        or not np.array_equal(predictions["period"], split.test.period.astype(str))
    ):
        raise ValueError("Saved test predictions do not match the model or split.")

    return FinalRun(
        model=artifact["model"],
        selection_id=artifact["selection_id"],
        candidate=artifact["candidate"],
        classifier=artifact["classifier"],
        use_macro=artifact["use_macro"],
        threshold=artifact["threshold"],
        split=split,
        predictions=predictions,
    )


def write_report(path: Path, content: str) -> None:
    """Write a reproducible artifact without replacing different content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing report differs: {path}") from None


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Persist a stable CSV and preserve existing experiment results."""
    write_report(path, frame.to_csv(index=False, lineterminator="\n"))
