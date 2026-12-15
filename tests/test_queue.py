"""Unit tests for Phase 5 Queue tier (`src/queue_tier.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.queue_tier import EmbeddingQueue, fuse_scaled_with_queue


def test_embedding_queue_fifo_order() -> None:
    """Verify EmbeddingQueue strictly preserves FIFO order on dequeue and dequeue_all."""
    q = EmbeddingQueue()
    assert len(q) == 0

    e1 = np.full(64, 1.0)
    e2 = np.full(64, 2.0)
    e3 = np.full(64, 3.0)
    q.enqueue("KOI-1", e1)
    q.enqueue_batch(["KOI-2", "KOI-3"], np.vstack([e2, e3]))
    assert len(q) == 3

    id1, vec1 = q.dequeue()
    assert id1 == "KOI-1"
    np.testing.assert_allclose(vec1, e1)
    assert len(q) == 2

    rest_ids, rest_mat = q.dequeue_all()
    assert rest_ids == ["KOI-2", "KOI-3"]
    assert rest_mat.shape == (2, 64)
    np.testing.assert_allclose(rest_mat[0], e2)
    np.testing.assert_allclose(rest_mat[1], e3)
    assert len(q) == 0

    with pytest.raises(IndexError):
        q.dequeue()


def test_shuffled_queue_aligns_with_tabular_and_preserves_shape() -> None:
    """Shuffled queue items must align by ID to tabular rows with shape (N, tab_dim + 64) and zero NaNs."""
    rng = np.random.default_rng(42)
    n_rows, tab_dim, emb_dim = 12, 10, 64
    tab_ids = [100 + i for i in range(n_rows)]
    tab_cols = [f"feat_{j}" for j in range(tab_dim)]
    X_tab = rng.normal(size=(n_rows, tab_dim))
    tabular_df = pd.DataFrame(X_tab, columns=tab_cols)
    tabular_df.insert(0, "kepid", tab_ids)

    # Encode row index in embedding vector so alignment is verifiable element-wise.
    true_embs = np.vstack([np.full(emb_dim, float(i)) + rng.normal(0, 1e-4, emb_dim) for i in range(n_rows)])
    perm = rng.permutation(n_rows)

    q_df = EmbeddingQueue()
    q_df.enqueue_batch([str(tab_ids[idx]) for idx in perm], true_embs[perm])
    merged_df, aligned_emb, emb_names = q_df.join_with_tabular(tabular_df, id_col="kepid")

    assert merged_df.shape == (n_rows, 1 + tab_dim + emb_dim)
    assert aligned_emb.shape == (n_rows, emb_dim)
    assert len(emb_names) == emb_dim
    assert not merged_df.isna().any().any()
    assert merged_df["kepid"].tolist() == tab_ids
    np.testing.assert_allclose(aligned_emb, true_embs)

    q_np = EmbeddingQueue()
    q_np.enqueue_batch([tab_ids[idx] for idx in perm], true_embs[perm])
    X_fused, fused_names, aligned_idx = fuse_scaled_with_queue(X_tab, tab_ids, q_np, tab_cols)

    assert X_fused.shape == (n_rows, tab_dim + emb_dim)
    assert not np.isnan(X_fused).any()
    assert fused_names == tab_cols + [f"emb_{i}" for i in range(emb_dim)]
    np.testing.assert_allclose(X_fused[:, :tab_dim], X_tab)
    np.testing.assert_allclose(X_fused[:, tab_dim:], true_embs)
    np.testing.assert_allclose(true_embs[perm][aligned_idx], true_embs)


def test_duplicate_ids_raise_value_error() -> None:
    """Duplicate object IDs in queue or tabular rows must raise ValueError."""
    X_tab = np.ones((2, 4))
    tab_cols = ["f0", "f1", "f2", "f3"]

    q_dup = EmbeddingQueue()
    q_dup.enqueue_batch(["A", "A"], np.ones((2, 64)))
    with pytest.raises(ValueError, match="Duplicate"):
        fuse_scaled_with_queue(X_tab, ["A", "B"], q_dup, tab_cols)

    q_ok = EmbeddingQueue()
    q_ok.enqueue_batch(["A", "B"], np.ones((2, 64)))
    df_dup = pd.DataFrame({"kepid": ["A", "A"], "f0": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Duplicate"):
        q_ok.join_with_tabular(df_dup, id_col="kepid")


def test_nans_raise_value_error() -> None:
    """NaNs in embeddings or tabular features must raise ValueError."""
    X_tab = np.ones((2, 4))
    tab_cols = ["f0", "f1", "f2", "f3"]

    emb_nan = np.ones((2, 64))
    emb_nan[1, 10] = np.nan
    q_nan = EmbeddingQueue()
    q_nan.enqueue_batch(["A", "B"], emb_nan)
    with pytest.raises(ValueError, match="NaN"):
        fuse_scaled_with_queue(X_tab, ["A", "B"], q_nan, tab_cols)

    X_tab_nan = X_tab.copy()
    X_tab_nan[0, 2] = np.nan
    q_ok = EmbeddingQueue()
    q_ok.enqueue_batch(["A", "B"], np.ones((2, 64)))
    with pytest.raises(ValueError, match="NaN"):
        fuse_scaled_with_queue(X_tab_nan, ["A", "B"], q_ok, tab_cols)

    df_nan = pd.DataFrame({"kepid": ["A", "B"], "f0": [1.0, np.nan]})
    q_df = EmbeddingQueue()
    q_df.enqueue_batch(["A", "B"], np.ones((2, 64)))
    with pytest.raises(ValueError, match="NaN"):
        q_df.join_with_tabular(df_nan, id_col="kepid")


def test_missing_ids_raise_value_error() -> None:
    """Missing or mismatched IDs between queue and tabular data must raise ValueError."""
    X_tab = np.ones((3, 4))
    tab_cols = ["f0", "f1", "f2", "f3"]

    q_short = EmbeddingQueue()
    q_short.enqueue_batch(["A", "B"], np.ones((2, 64)))
    with pytest.raises(ValueError, match="Missing"):
        fuse_scaled_with_queue(X_tab, ["A", "B", "C"], q_short, tab_cols)

    df_tab = pd.DataFrame({"kepid": ["A", "B", "C"], "f0": [1.0, 2.0, 3.0]})
    q_mismatch = EmbeddingQueue()
    q_mismatch.enqueue_batch(["A", "B", "D"], np.ones((3, 64)))
    with pytest.raises(ValueError, match="ID mismatch"):
        q_mismatch.join_with_tabular(df_tab, id_col="kepid")
