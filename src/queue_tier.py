"""Phase 5 Queue tier: FIFO EmbeddingQueue, ID-aligned feature fusion, and Queue models."""
from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import config
from src.metrics import (
    compute_classification_metrics,
    flatten_metrics_row,
    save_metrics_bundle,
)

logger = logging.getLogger(__name__)


def _normalize_id(value: Any) -> str:
    """Normalize an object ID (int, float, or str) to a canonical string key."""
    if value is None or pd.isna(value):
        raise ValueError("Null or NaN object ID encountered.")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            raise ValueError("NaN object ID encountered.")
        return str(int(value)) if float(value).is_integer() else str(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Invalid object ID: {value!r}")
    return text


def _normalize_id_sequence(ids: Sequence[Any], label: str) -> list[str]:
    """Normalize IDs and reject duplicates or nulls."""
    norm_ids = [_normalize_id(v) for v in ids]
    if len(set(norm_ids)) != len(norm_ids):
        raise ValueError(f"Duplicate object IDs detected in {label}.")
    return norm_ids


def _validate_finite(arr: np.ndarray, label: str) -> None:
    """Raise ValueError if an array contains NaNs or non-finite values."""
    if np.isnan(arr).any() or not np.isfinite(arr).all():
        raise ValueError(f"NaN or non-finite values detected in {label}.")


class EmbeddingQueue:
    """Literal FIFO queue (`collections.deque`) storing `(object_id, embedding)` pairs.

    This is a pipeline/data-flow abstraction that enforces ordered buffering and
    strict 1-to-1 ID alignment when joining light-curve embeddings to tabular rows.
    """

    def __init__(self) -> None:
        self._queue: deque[tuple[str | int, np.ndarray]] = deque()
        self._dim: int | None = None

    def __len__(self) -> int:
        """Return number of items currently in the queue."""
        return len(self._queue)

    def enqueue(self, object_id: str | int, embedding: np.ndarray) -> None:
        """Append one `(object_id, embedding)` item to the tail of the FIFO queue."""
        vec = np.asarray(embedding, dtype=float)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError(f"Embedding must be a non-empty 1D array, got shape {vec.shape}.")
        if self._dim is None:
            self._dim = int(vec.shape[0])
        elif vec.shape[0] != self._dim:
            raise ValueError(f"Expected embedding dim {self._dim}, got {vec.shape[0]}.")
        self._queue.append((object_id, vec.copy()))

    def enqueue_batch(self, ids: Sequence[str | int], embeddings: np.ndarray) -> None:
        """Append a batch of `(object_id, embedding)` items in sequence order."""
        mat = np.asarray(embeddings, dtype=float)
        if mat.ndim != 2:
            raise ValueError(f"Batch embeddings must be 2D, got shape {mat.shape}.")
        if len(ids) != mat.shape[0]:
            raise ValueError(f"Length mismatch: {len(ids)} IDs vs {mat.shape[0]} embeddings.")
        for obj_id, row in zip(ids, mat):
            self.enqueue(obj_id, row)

    def dequeue(self) -> tuple[str | int, np.ndarray]:
        """Pop and return the oldest `(object_id, embedding)` item from the head."""
        if not self._queue:
            raise IndexError("Cannot dequeue from an empty EmbeddingQueue.")
        item = self._queue.popleft()
        if not self._queue:
            self._dim = None
        return item

    def dequeue_all(self) -> tuple[list[str | int], np.ndarray]:
        """Drain all items in FIFO order and return `(ids, embedding_matrix)`."""
        if not self._queue:
            return [], np.empty((0, 0), dtype=float)
        items = list(self._queue)
        self._queue.clear()
        self._dim = None
        ids = [item[0] for item in items]
        matrix = np.vstack([item[1] for item in items]).astype(float, copy=False)
        return ids, matrix

    def join_with_tabular(
        self,
        tabular_df: pd.DataFrame,
        id_col: str,
        emb_cols: list[str] | None = None,
        strict: bool = True,
    ) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        """Dequeue all embeddings and inner-join with `tabular_df` preserving row order."""
        if id_col not in tabular_df.columns:
            raise ValueError(f"ID column {id_col!r} not found in tabular DataFrame.")
        if len(self) == 0:
            raise ValueError("Cannot join an empty EmbeddingQueue with tabular data.")

        q_ids, q_matrix = self.dequeue_all()
        _validate_finite(q_matrix, "dequeued embeddings")
        q_norm = _normalize_id_sequence(q_ids, "EmbeddingQueue")
        tab_norm = _normalize_id_sequence(tabular_df[id_col].tolist(), "tabular_df")

        if strict and set(tab_norm) != set(q_norm):
            missing = sorted(set(tab_norm) - set(q_norm))
            extra = sorted(set(q_norm) - set(tab_norm))
            raise ValueError(f"ID mismatch (missing={missing[:5]}, extra={extra[:5]}).")

        col_names = emb_cols or [f"emb_{i}" for i in range(q_matrix.shape[1])]
        if len(col_names) != q_matrix.shape[1]:
            raise ValueError(f"Expected {q_matrix.shape[1]} emb_cols, got {len(col_names)}.")
        overlap = set(tabular_df.columns) & set(col_names)
        if overlap:
            raise ValueError(f"Column name collision between tabular_df and embeddings: {sorted(overlap)}")

        emb_frame = pd.DataFrame(q_matrix, columns=col_names)
        emb_frame["__norm_id__"] = q_norm
        tab_frame = tabular_df.copy()
        tab_frame["__norm_id__"] = tab_norm

        merged = tab_frame.merge(emb_frame, on="__norm_id__", how="inner", sort=False)
        merged = merged.drop(columns=["__norm_id__"]).reset_index(drop=True)
        if strict and len(merged) != len(tabular_df):
            raise ValueError(f"Row count mismatch after join: {len(merged)} vs {len(tabular_df)}.")
        if merged.isna().any().any():
            raise ValueError("NaN values detected in joined tabular + embedding DataFrame.")

        aligned_emb = merged[col_names].to_numpy(dtype=float)
        return merged, aligned_emb, list(col_names)


def fuse_scaled_with_queue(
    X_tab: np.ndarray,
    tab_ids: Sequence[str | int],
    queue: EmbeddingQueue,
    tab_feature_names: list[str],
    emb_prefix: str = "emb_",
    strict: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Dequeue embeddings, align by ID to `X_tab`, and horizontally concatenate features."""
    X_arr = np.asarray(X_tab, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"X_tab must be 2D, got shape {X_arr.shape}.")
    if len(tab_ids) != X_arr.shape[0]:
        raise ValueError(f"Length mismatch: {len(tab_ids)} IDs vs {X_arr.shape[0]} rows.")
    if len(tab_feature_names) != X_arr.shape[1]:
        raise ValueError(f"Feature name count {len(tab_feature_names)} != {X_arr.shape[1]}.")
    _validate_finite(X_arr, "X_tab")

    if len(queue) == 0:
        raise ValueError("Cannot fuse an empty EmbeddingQueue.")
    q_ids, q_matrix = queue.dequeue_all()
    _validate_finite(q_matrix, "dequeued embeddings")

    tab_norm = _normalize_id_sequence(tab_ids, "tab_ids")
    q_norm = _normalize_id_sequence(q_ids, "EmbeddingQueue")
    q_index = {nid: idx for idx, nid in enumerate(q_norm)}

    missing = [nid for nid in tab_norm if nid not in q_index]
    if missing:
        raise ValueError(f"Missing embeddings for {len(missing)} tabular IDs (e.g., {missing[:5]}).")
    if strict and len(q_index) != len(tab_norm):
        extra = sorted(set(q_norm) - set(tab_norm))
        raise ValueError(f"Unmatched IDs in EmbeddingQueue (e.g., {extra[:5]}).")

    aligned_idx = np.array([q_index[nid] for nid in tab_norm], dtype=int)
    emb_names = [f"{emb_prefix}{i}" for i in range(q_matrix.shape[1])]
    overlap = set(tab_feature_names) & set(emb_names)
    if overlap:
        raise ValueError(f"Feature name collision: {sorted(overlap)}")

    X_fused = np.hstack([X_arr, q_matrix[aligned_idx]])
    _validate_finite(X_fused, "X_fused")
    return X_fused, list(tab_feature_names) + emb_names, aligned_idx


def _resolve_emb_columns(emb_df: pd.DataFrame, id_col: str | None) -> tuple[str, list[str]]:
    """Identify the ID column and ordered `emb_*` columns in an embeddings DataFrame."""
    candidates = [id_col] if id_col else []
    candidates.extend(["object_id", "id", "ID", "kepid", "koi_id"])
    resolved_id = next((c for c in candidates if c and c in emb_df.columns), None)
    if resolved_id is None:
        raise ValueError(f"Could not locate ID column in emb_df columns: {list(emb_df.columns)}")

    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    if not emb_cols:
        raise ValueError("No embedding columns starting with 'emb_' found in emb_df.")
    emb_cols.sort(
        key=lambda c: (0, int(c.split("_", 1)[1])) if c.split("_", 1)[1].isdigit() else (1, c)
    )
    return resolved_id, emb_cols


def _align_split_with_queue(
    X_tab: np.ndarray,
    y: np.ndarray,
    split_ids: Sequence[Any],
    emb_df: pd.DataFrame,
    emb_id_col: str,
    emb_cols: list[str],
    tab_feature_names: list[str],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[Any], np.ndarray, list[str]]:
    """Subset one split to light-curve-matched objects and fuse via `EmbeddingQueue`."""
    tab_norm = _normalize_id_sequence(split_ids, f"{split_name}_ids")
    emb_norm = _normalize_id_sequence(emb_df[emb_id_col].tolist(), "emb_df")

    if "split" in emb_df.columns:
        tab_set = set(tab_norm)
        split_col = emb_df["split"].astype(str).str.lower().tolist()
        leaked = [
            nid for nid, sp in zip(emb_norm, split_col)
            if nid in tab_set and sp != split_name.lower()
        ]
        if leaked:
            raise ValueError(f"Split leakage detected for {split_name}: {leaked[:5]}")

    emb_lookup = {nid: row_idx for row_idx, nid in enumerate(emb_norm)}
    keep_indices = [i for i, nid in enumerate(tab_norm) if nid in emb_lookup]
    if not keep_indices:
        raise ValueError(f"No overlapping IDs between {split_name} tabular rows and emb_df.")

    X_sub = np.asarray(X_tab, dtype=float)[keep_indices]
    y_sub = np.asarray(y, dtype=int)[keep_indices]
    ids_sub = [split_ids[i] for i in keep_indices]
    emb_rows = [emb_lookup[tab_norm[i]] for i in keep_indices]
    emb_mat = emb_df[emb_cols].to_numpy(dtype=float)[emb_rows]

    queue = EmbeddingQueue()
    queue.enqueue_batch(ids_sub, emb_mat)
    X_fused, fused_names, _ = fuse_scaled_with_queue(X_sub, ids_sub, queue, tab_feature_names)
    logger.info("Split %-5s matched=%d/%d, fused_shape=%s", split_name, len(ids_sub), len(split_ids), X_fused.shape)
    return X_sub, y_sub, ids_sub, X_fused, fused_names


def _apply_smote(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE strictly on training data."""
    _, counts = np.unique(y_train, return_counts=True)
    k_neighbors = min(5, int(counts.min()) - 1)
    if k_neighbors < 1:
        raise ValueError("Cannot apply SMOTE when a training class has fewer than 2 samples.")
    smote = SMOTE(random_state=seed, k_neighbors=k_neighbors)
    return smote.fit_resample(X_train, y_train)


def _build_classifier(kind: str, params: dict[str, Any] | None, seed: int, is_queue: bool) -> Any:
    """Instantiate an RF or XGBoost classifier with Phase 3/5 defaults."""
    cfg = dict(params or {})
    cfg.setdefault("random_state", seed)
    cfg.setdefault("n_jobs", -1)
    if kind == "rf":
        cfg.setdefault("n_estimators", 500)
        cfg.setdefault("max_depth", 20)
        return RandomForestClassifier(**cfg)
    if kind == "xgb":
        cfg.setdefault("n_estimators", 300)
        cfg.setdefault("learning_rate", 0.05)
        cfg.setdefault("max_depth", 8)
        cfg.setdefault("eval_metric", "mlogloss")
        return XGBClassifier(**cfg)
    raise ValueError(f"Unsupported model kind ({'queue' if is_queue else 'baseline'}): {kind!r}")


def _evaluate_splits(
    model: Any,
    model_name: str,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    subset_desc: str = "lightcurve_matched",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute summary rows and full metric dicts across val/test splits."""
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for split_name, (X_sp, y_sp) in splits.items():
        y_prob = model.predict_proba(X_sp)
        metrics = compute_classification_metrics(y_sp, y_prob)
        rows.append(flatten_metrics_row(model_name, split_name, metrics, subset_desc=subset_desc))
        details[split_name] = metrics
    return rows, details


def _build_delta_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Queue minus Baseline metric deltas on the same light-curve subset."""
    metric_cols = [
        "accuracy", "precision_macro", "recall_macro", "f1_macro",
        "roc_auc_macro_ovr", "confirmed_precision", "confirmed_recall", "confirmed_f1",
    ]
    pairs = [("RF", "Baseline RF", "Queue-RF"), ("XGBoost", "Baseline XGBoost", "Queue-XGB")]
    delta_rows: list[dict[str, Any]] = []
    for family, base_name, queue_name in pairs:
        for split_name in ("val", "test"):
            base_row = metrics_df[(metrics_df["model"] == base_name) & (metrics_df["split"] == split_name)]
            q_row = metrics_df[(metrics_df["model"] == queue_name) & (metrics_df["split"] == split_name)]
            if base_row.empty or q_row.empty:
                continue
            row: dict[str, Any] = {
                "family": family,
                "split": split_name,
                "n_samples": int(q_row.iloc[0]["n_samples"]),
            }
            for col in metric_cols:
                b_val = float(base_row.iloc[0][col])
                q_val = float(q_row.iloc[0][col])
                row[f"baseline_{col}"] = b_val
                row[f"queue_{col}"] = q_val
                row[f"delta_{col}"] = q_val - b_val
            delta_rows.append(row)
    return pd.DataFrame(delta_rows)


def _train_and_eval_pair(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    names: tuple[str, str],
    rf_params: dict[str, Any] | None,
    xgb_params: dict[str, Any] | None,
    seed: int,
    existing_models: tuple[Any | None, Any | None] = (None, None),
    is_queue: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Train (if not provided) and evaluate an RF + XGBoost pair using train-only SMOTE."""
    need_fit = existing_models[0] is None or existing_models[1] is None
    X_res, y_res = _apply_smote(X_train, y_train, seed) if need_fit else (X_train, y_train)
    specs = [("rf", names[0], rf_params, existing_models[0]), ("xgb", names[1], xgb_params, existing_models[1])]
    models_out: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_details: dict[str, Any] = {}
    for kind, label, params, existing in specs:
        model = existing if existing is not None else _build_classifier(kind, params, seed, is_queue)
        if existing is None:
            model.fit(X_res, y_res)
        rows, details = _evaluate_splits(model, label, splits)
        models_out[label] = model
        all_rows.extend(rows)
        all_details[label] = details
    return models_out, all_rows, all_details


def _assert_disjoint_splits(
    train_ids: Sequence[Any], val_ids: Sequence[Any], test_ids: Sequence[Any]
) -> None:
    """Verify train, val, and test IDs are non-overlapping after normalization."""
    tr_s, va_s, te_s = (
        set(_normalize_id_sequence(ids, name))
        for ids, name in ((train_ids, "train"), (val_ids, "val"), (test_ids, "test"))
    )
    if (tr_s & va_s) or (tr_s & te_s) or (va_s & te_s):
        raise ValueError("Object ID overlap detected across train/val/test splits.")


def _persist_queue_outputs(
    q_models: dict[str, Any],
    rows: list[dict[str, Any]],
    details: dict[str, Any],
    models_dir: Path,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save Queue-tier models, metrics bundle, and baseline-vs-queue delta table."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(q_models["Queue-RF"], models_dir / "queue_rf.joblib")
    joblib.dump(q_models["Queue-XGB"], models_dir / "queue_xgb.joblib")
    metrics_df = save_metrics_bundle(
        rows, details, tables_dir / "phase5_queue.csv", tables_dir / "phase5_queue.json"
    )
    delta_df = _build_delta_table(metrics_df)
    delta_df.to_csv(tables_dir / "phase5_queue_delta.csv", index=False)
    logger.info("Saved Phase 5 delta table -> %s", tables_dir / "phase5_queue_delta.csv")
    return metrics_df, delta_df


def train_and_eval_queue_models(
    X_train_tab: np.ndarray,
    y_train: np.ndarray,
    train_ids: Sequence[str | int],
    X_val_tab: np.ndarray,
    y_val: np.ndarray,
    val_ids: Sequence[str | int],
    X_test_tab: np.ndarray,
    y_test: np.ndarray,
    test_ids: Sequence[str | int],
    emb_df: pd.DataFrame,
    tab_feature_names: list[str],
    baseline_rf_params: dict[str, Any] | None = None,
    baseline_xgb_params: dict[str, Any] | None = None,
    seed: int = config.SEED,
    id_col: str | None = None,
    baseline_rf_model: Any | None = None,
    baseline_xgb_model: Any | None = None,
    output_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 5 Queue tier: split-isolated FIFO fusion, SMOTE, RF/XGB training, and delta comparison."""
    _assert_disjoint_splits(train_ids, val_ids, test_ids)
    emb_id_col, emb_cols = _resolve_emb_columns(emb_df, id_col)
    X_tr_t, y_tr, _, X_tr_f, fused_names = _align_split_with_queue(X_train_tab, y_train, train_ids, emb_df, emb_id_col, emb_cols, tab_feature_names, "train")
    X_va_t, y_va, _, X_va_f, _ = _align_split_with_queue(X_val_tab, y_val, val_ids, emb_df, emb_id_col, emb_cols, tab_feature_names, "val")
    X_te_t, y_te, _, X_te_f, _ = _align_split_with_queue(X_test_tab, y_test, test_ids, emb_df, emb_id_col, emb_cols, tab_feature_names, "test")

    base_models, base_rows, base_details = _train_and_eval_pair(
        X_tr_t, y_tr, {"val": (X_va_t, y_va), "test": (X_te_t, y_te)},
        ("Baseline RF", "Baseline XGBoost"), baseline_rf_params, baseline_xgb_params,
        seed, existing_models=(baseline_rf_model, baseline_xgb_model), is_queue=False,
    )
    q_models, q_rows, q_details = _train_and_eval_pair(
        X_tr_f, y_tr, {"val": (X_va_f, y_va), "test": (X_te_f, y_te)},
        ("Queue-RF", "Queue-XGB"), None, None, seed, is_queue=True,
    )
    details = {**base_details, **q_details}
    metrics_df, delta_df = _persist_queue_outputs(
        q_models, base_rows + q_rows, details, models_dir or config.MODELS_DIR, output_dir or config.TABLES_DIR
    )
    return {
        "models": {**base_models, **q_models},
        "metrics_df": metrics_df,
        "delta_df": delta_df,
        "details": details,
        "fused_feature_names": fused_names,
        "matched_counts": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
    }
