"""Phase 4: Kepler light-curve download, detrending, phase-folding, 1D CNN, and embeddings."""
from __future__ import annotations

import io
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.time import Time
from scipy.stats import binned_statistic

import config
from src.cnn_model import extract_embeddings, plot_training_curves, train_1d_cnn
from src.metrics import (
    CLASS_NAMES,
    compute_classification_metrics,
    flatten_metrics_row,
    save_metrics_bundle,
)
from src.plotting import plot_confusion_matrices

logger = logging.getLogger(__name__)

STSC_BASE_URL = "https://archive.stsci.edu/pub/kepler/lightcurves"
N_BINS = 201
_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    """Return a thread-local HTTP keep-alive session."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "SQ-HMA-Exoplanet-Pipeline/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def attach_phase2_splits(
    index_df: pd.DataFrame,
    arrays_path: Path | None = None,
) -> pd.DataFrame:
    """Attach exact Phase 2 split ('train'/'val'/'test') and target to `index_df`."""
    npz_path = arrays_path or (config.DATA_PROCESSED / "splits_arrays.npz")
    npz = np.load(npz_path, allow_pickle=False)
    split_map: dict[str, tuple[str, int]] = {}
    for sp in ("train", "val", "test"):
        kepois = npz[f"{sp}_kepoi"]
        ys = npz[f"y_{sp}"]
        for kname, y_val in zip(kepois, ys):
            split_map[str(kname)] = (sp, int(y_val))

    df = index_df.copy()
    keys = df["kepoi_name"].astype(str)
    missing = [k for k in keys if k not in split_map]
    if missing:
        raise ValueError(f"{len(missing)} KOIs missing from Phase 2 splits (e.g., {missing[:5]}).")
    df["split"] = [split_map[k][0] for k in keys]
    df["target"] = [split_map[k][1] for k in keys]
    return df


def _allocate_stratified_counts(
    strata_counts: dict[tuple[str, int], int],
    total_budget: int,
) -> dict[tuple[str, int], int]:
    """Allocate `total_budget` across strata proportionally via largest-remainder."""
    total_avail = sum(strata_counts.values())
    if total_budget <= 0 or total_avail == 0:
        return {k: 0 for k in strata_counts}
    if total_budget >= total_avail:
        return dict(strata_counts)

    exact = {k: (v / total_avail) * total_budget for k, v in strata_counts.items()}
    alloc = {k: min(strata_counts[k], int(np.floor(val))) for k, val in exact.items()}
    rem = total_budget - sum(alloc.values())
    order = sorted(
        strata_counts.keys(),
        key=lambda k: (exact[k] - alloc[k], strata_counts[k] - alloc[k]),
        reverse=True,
    )
    for k in order:
        if rem <= 0:
            break
        if alloc[k] < strata_counts[k]:
            alloc[k] += 1
            rem -= 1
    return alloc


def _sample_stratified(
    df: pd.DataFrame,
    n_target: int,
    seed: int,
) -> pd.DataFrame:
    """Sample `n_target` rows stratified by `(split, target)` deterministically."""
    if n_target >= len(df):
        return df.copy()
    strata = {(str(sp), int(tg)): grp for (sp, tg), grp in df.groupby(["split", "target"], sort=True)}
    counts = {k: len(g) for k, g in strata.items()}
    alloc = _allocate_stratified_counts(counts, n_target)
    parts = [
        strata[k].sample(n=alloc[k], random_state=seed + i)
        for i, k in enumerate(sorted(strata.keys()))
        if alloc[k] > 0
    ]
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()


def select_koi_targets(
    index_df: pd.DataFrame,
    max_objects: int | None = None,
    include_all_confirmed: bool = True,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Filter valid KOIs, optionally subsample keeping Confirmed priority, and group by kepid."""
    df = index_df.copy()
    if "split" not in df.columns:
        df = attach_phase2_splits(df)

    valid = (
        df["kepid"].notna()
        & np.isfinite(df["koi_period"].astype(float))
        & (df["koi_period"].astype(float) > 0.0)
        & np.isfinite(df["koi_time0bk"].astype(float))
    )
    df = df.loc[valid].reset_index(drop=True)

    if max_objects is not None and max_objects < len(df):
        if include_all_confirmed:
            conf_df = df[df["target"] == 0]
            other_df = df[df["target"] != 0]
            if max_objects <= len(conf_df):
                df = _sample_stratified(conf_df, max_objects, seed)
            else:
                rem = max_objects - len(conf_df)
                sampled_other = _sample_stratified(other_df, rem, seed)
                df = pd.concat([conf_df, sampled_other], ignore_index=True)
        else:
            df = _sample_stratified(df, max_objects, seed)

    return df.sort_values(["kepid", "kepoi_name"], kind="mergesort").reset_index(drop=True)


def _request_with_retry(url: str, timeout: float = 20.0, max_retries: int = 3) -> requests.Response:
    """HTTP GET with exponential backoff on transient failures."""
    sess = _get_http_session()
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 404:
                resp.raise_for_status()
            if resp.status_code >= 500 or resp.status_code == 429:
                raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
            resp.raise_for_status()
            return resp
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                raise
            last_exc = exc
        except requests.RequestException as exc:
            last_exc = exc
        if attempt < max_retries - 1:
            time.sleep(1.0 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _list_kepler_fits_urls(kepid: int, max_quarters: int) -> list[str]:
    """List up to `max_quarters` long-cadence FITS URLs for a Kepler ID from STScI."""
    k9 = f"{int(kepid):09d}"
    dir_url = f"{STSC_BASE_URL}/{k9[:4]}/{k9}/"
    resp = _request_with_retry(dir_url, timeout=20.0, max_retries=3)
    files = sorted(set(re.findall(r'href="([^"]+_llc\.fits)"', resp.text)))
    if not files:
        raise FileNotFoundError(f"No _llc.fits files found at {dir_url}")
    return [f"{dir_url}{fname}" for fname in files[:max_quarters]]


def _parse_kepler_fits_bytes(content: bytes) -> Any | None:
    """Parse Kepler LLC FITS bytes in memory into a `KeplerLightCurve`."""
    with fits.open(io.BytesIO(content), memmap=False) as hdul:
        tab = hdul[1].data
        time_arr = np.asarray(tab["TIME"], dtype=float)
        col_names = set(tab.names or [])
        flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in col_names else "SAP_FLUX"
        flux_arr = np.asarray(tab[flux_col], dtype=float)
        if "SAP_QUALITY" in col_names:
            qual_ok = np.asarray(tab["SAP_QUALITY"], dtype=int) == 0
        else:
            qual_ok = np.ones(len(time_arr), dtype=bool)
        mask = qual_ok & np.isfinite(time_arr) & np.isfinite(flux_arr)
        if int(mask.sum()) < 25:
            return None
        return lk.KeplerLightCurve(time=Time(time_arr[mask], format="bkjd"), flux=flux_arr[mask])


def _download_and_stitch_star(kepid: int, max_quarters: int) -> Any:
    """Download star FITS quarters in memory, parse via lightkurve, stitch, and clean."""
    urls = _list_kepler_fits_urls(kepid, max_quarters=max_quarters)
    lcs = []
    for url in urls:
        resp = _request_with_retry(url, timeout=30.0, max_retries=3)
        try:
            lc = _parse_kepler_fits_bytes(resp.content)
            if lc is not None and len(lc) > 0:
                lcs.append(lc)
        except Exception as exc:
            logger.debug("Skipping unreadable FITS %s: %s", url, exc)

    if not lcs:
        raise ValueError(f"No readable light-curve quarters for kepid={kepid}")
    stitched = lk.LightCurveCollection(lcs).stitch() if len(lcs) > 1 else lcs[0].normalize()
    cleaned = stitched.remove_nans().remove_outliers(sigma=5.0)
    if len(cleaned) < 25:
        raise ValueError(f"Too few points ({len(cleaned)}) after cleaning kepid={kepid}")
    return cleaned


def _compute_savgol_window(n_pts: int, dur_days: float) -> int:
    """Choose a valid odd Savitzky-Golay window length for detrending."""
    win = max(101, int(round(max(2.0 * dur_days * 49.0, 101.0))))
    if win >= n_pts:
        win = n_pts - 1 if n_pts % 2 == 0 else n_pts - 2
    if win % 2 == 0:
        win -= 1
    return max(5, win)


def _process_koi_from_star(
    lc_clean: Any,
    period: float,
    epoch: float,
    duration_hr: float,
) -> np.ndarray:
    """Detrend with transit mask, phase-fold, bin to 201 bins, and median-normalize."""
    time_bkjd = np.asarray(lc_clean.time.bkjd, dtype=float)
    dur_days = (
        float(duration_hr) / 24.0
        if (np.isfinite(duration_hr) and duration_hr > 0.0)
        else min(0.05 * period, 0.5)
    )
    phase_dist = ((time_bkjd - epoch) / period + 0.5) % 1.0 - 0.5
    half_width = max(0.01, min(0.25, 0.75 * dur_days / period))
    transit_mask = np.abs(phase_dist) <= half_width

    win = _compute_savgol_window(len(time_bkjd), dur_days)
    use_mask = transit_mask if int((~transit_mask).sum()) >= max(15, win // 2) else None
    try:
        lc_flat = lc_clean.flatten(window_length=win, polyorder=2, mask=use_mask)
    except Exception:
        lc_flat = lc_clean.flatten(window_length=win, polyorder=2)

    folded = lc_flat.fold(period=period, epoch_time=epoch, normalize_phase=True)
    ph = np.asarray(folded.phase.value, dtype=float)
    ph = ((ph + 0.5) % 1.0) - 0.5
    fl = np.asarray(folded.flux.value, dtype=float)
    valid = np.isfinite(ph) & np.isfinite(fl)
    if int(valid.sum()) < 30:
        raise ValueError("Fewer than 30 finite phase-folded points.")

    binned, _, _ = binned_statistic(
        ph[valid], fl[valid], statistic="median", bins=N_BINS, range=(-0.5, 0.5)
    )
    pop = np.isfinite(binned)
    if int(pop.sum()) < 20:
        raise ValueError("Fewer than 20 populated phase bins.")
    if not pop.all():
        x_idx = np.arange(N_BINS, dtype=float)
        binned = np.interp(x_idx, x_idx[pop], binned[pop])

    med = float(np.median(binned))
    if not np.isfinite(med) or med <= 0.0:
        raise ValueError(f"Non-positive or non-finite median flux: {med}")
    flux_201 = (binned / med).astype(np.float32)
    if flux_201.shape != (N_BINS,) or not np.all(np.isfinite(flux_201)):
        raise ValueError("Invalid 201-bin output array.")
    return flux_201


def _split_cached_and_pending(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate already-cached valid KOIs from KOIs needing download/processing."""
    successes: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for row in rows:
        npz_path = cache_dir / f"{row['kepoi_name']}.npz"
        if not force and npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as cached:
                    arr = cached["flux_201"]
                    if arr.shape == (N_BINS,) and np.all(np.isfinite(arr)):
                        successes.append({**row, "cache_path": str(npz_path)})
                        continue
            except Exception:
                pass
        pending.append(row)
    return successes, pending


def _make_failure_record(row: dict[str, Any], kepid: int, reason: str) -> dict[str, Any]:
    """Create a structured failure log entry for a KOI."""
    return {
        "kepoi_name": row["kepoi_name"],
        "kepid": kepid,
        "split": row["split"],
        "target": row["target"],
        "reason": reason,
    }


def _process_kepid_group(
    kepid: int,
    rows: list[dict[str, Any]],
    cache_dir: Path,
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Process all KOIs sharing a `kepid`, reusing cached `.npz` or downloaded quarters."""
    successes, pending = _split_cached_and_pending(rows, cache_dir, force)
    failures: list[dict[str, Any]] = []
    if not pending:
        return successes, failures

    max_p = max(float(r["koi_period"]) for r in pending)
    max_q = 7 if max_p > 120.0 else (4 if max_p > 30.0 else 2)
    try:
        lc_clean = _download_and_stitch_star(kepid, max_quarters=max_q)
    except Exception as exc:
        reason = f"star_download_failed: {exc}"
        return successes, [_make_failure_record(r, kepid, reason) for r in pending]

    for row in pending:
        try:
            flux_201 = _process_koi_from_star(
                lc_clean,
                period=float(row["koi_period"]),
                epoch=float(row["koi_time0bk"]),
                duration_hr=float(row.get("koi_duration", np.nan)),
            )
            npz_path = cache_dir / f"{row['kepoi_name']}.npz"
            np.savez_compressed(
                npz_path, flux_201=flux_201, kepid=np.int64(kepid),
                kepoi_name=str(row["kepoi_name"]), split=str(row["split"]), target=np.int64(row["target"]),
            )
            successes.append({**row, "cache_path": str(npz_path)})
        except Exception as exc:
            failures.append(_make_failure_record(row, kepid, f"koi_fold_failed: {exc}"))
    return successes, failures


def download_and_cache_lightcurves(
    targets_df: pd.DataFrame,
    cache_dir: Path | None = None,
    failures_path: Path | None = None,
    max_workers: int = 4,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, detrend, phase-fold, and cache 201-bin light curves per KOI."""
    out_cache = cache_dir or config.LIGHTCURVE_DIR
    out_cache.mkdir(parents=True, exist_ok=True)
    fail_csv = failures_path or (config.TABLES_DIR / "phase4_lc_failures.csv")
    fail_csv.parent.mkdir(parents=True, exist_ok=True)

    groups: list[tuple[int, list[dict[str, Any]]]] = [
        (int(kepid), grp.to_dict("records"))
        for kepid, grp in targets_df.groupby("kepid", sort=True)
    ]
    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    workers = min(max(1, max_workers), 4)
    logger.info("Processing %d KOIs across %d kepid stars (workers=%d)", len(targets_df), len(groups), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_process_kepid_group, kepid, rows, out_cache, force): kepid
            for kepid, rows in groups
        }
        for done_idx, fut in enumerate(as_completed(future_map), start=1):
            ok_rows, bad_rows = fut.result()
            successes.extend(ok_rows)
            failures.extend(bad_rows)
            if done_idx % 100 == 0 or done_idx == len(future_map):
                logger.info(
                    "Light-curve progress: %d/%d stars | ok=%d | failed=%d",
                    done_idx, len(future_map), len(successes), len(failures),
                )

    manifest_df = (
        pd.DataFrame(successes).sort_values(["split", "kepoi_name"], kind="mergesort").reset_index(drop=True)
        if successes
        else pd.DataFrame(columns=["kepoi_name", "kepid", "split", "target", "cache_path"])
    )
    fail_cols = ["kepoi_name", "kepid", "split", "target", "reason"]
    fail_df = pd.DataFrame(failures, columns=fail_cols)
    fail_df.to_csv(fail_csv, index=False)
    logger.info("Cached %d light curves (%d failures logged to %s)", len(manifest_df), len(fail_df), fail_csv)
    return manifest_df, fail_df


def build_lightcurve_dataset(
    manifest_df: pd.DataFrame,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Load cached `.npz` curves, standardize with train-only stats, and save dataset."""
    if manifest_df.empty:
        raise ValueError("No valid cached light curves available to build dataset.")

    split_arrays: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        sub = manifest_df[manifest_df["split"] == sp].sort_values("kepoi_name", kind="mergesort")
        if sub.empty:
            raise ValueError(f"Split {sp!r} has 0 valid light curves.")
        flux_list = []
        for path_str in sub["cache_path"]:
            with np.load(path_str, allow_pickle=False) as item:
                flux_list.append(item["flux_201"].astype(np.float32))
        raw_2d = np.vstack(flux_list)
        split_arrays[sp] = {
            "raw": raw_2d,
            "y": sub["target"].to_numpy(dtype=np.int64),
            "kepoi": np.asarray(sub["kepoi_name"].astype(str).tolist(), dtype=str),
            "kepid": sub["kepid"].to_numpy(dtype=np.int64),
        }

    centered_tr = split_arrays["train"]["raw"] - 1.0
    lc_mean = float(np.mean(centered_tr))
    lc_std = float(np.std(centered_tr))
    if lc_std <= 1e-8:
        lc_std = 1.0

    payload: dict[str, Any] = {
        "lc_mean": np.float32(lc_mean),
        "lc_std": np.float32(lc_std),
    }
    for sp in ("train", "val", "test"):
        raw = split_arrays[sp]["raw"]
        scaled = ((raw - 1.0) - lc_mean) / lc_std
        payload[f"X_{sp}"] = scaled[:, :, np.newaxis].astype(np.float32)
        payload[f"X_{sp}_raw"] = raw.astype(np.float32)
        payload[f"y_{sp}"] = split_arrays[sp]["y"]
        payload[f"{sp}_kepoi"] = split_arrays[sp]["kepoi"]
        payload[f"{sp}_kepid"] = split_arrays[sp]["kepid"]

    target_path = out_path or (config.DATA_PROCESSED / "lightcurve_dataset.npz")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target_path, **payload)
    logger.info(
        "Saved lightcurve_dataset.npz (train=%d, val=%d, test=%d, mean=%.6f, std=%.6f)",
        len(payload["y_train"]), len(payload["y_val"]), len(payload["y_test"]), lc_mean, lc_std,
    )
    return payload


def _save_embeddings_parquet(
    model: Any,
    lc_data: dict[str, Any],
    batch_size: int,
    out_path: Path,
) -> pd.DataFrame:
    """Extract 64-d penultimate CNN embeddings for all splits and save parquet."""
    frames: list[pd.DataFrame] = []
    for sp in ("train", "val", "test"):
        embs = extract_embeddings(model, lc_data[f"X_{sp}"], batch_size=batch_size)
        emb_cols = [f"emb_{i}" for i in range(embs.shape[1])]
        part = pd.DataFrame(embs.astype(np.float32), columns=emb_cols)
        part.insert(0, "target", lc_data[f"y_{sp}"].astype(int))
        part.insert(0, "split", sp)
        part.insert(0, "kepid", lc_data[f"{sp}_kepid"].astype(int))
        part.insert(0, "kepoi_name", lc_data[f"{sp}_kepoi"].astype(str))
        frames.append(part)

    emb_df = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emb_df.to_parquet(out_path, index=False)
    logger.info("Saved embeddings (%s) -> %s", emb_df.shape, out_path)
    return emb_df


def train_and_eval_phase4_cnn(
    lc_data: dict[str, Any],
    epochs: int = 40,
    batch_size: int = 64,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Train 1D CNN, plot curves & confusion matrix, extract embeddings, and save metrics."""
    model_path = config.MODELS_DIR / "cnn_lightcurve.keras"
    model, history = train_1d_cnn(
        lc_data["X_train"],
        lc_data["y_train"],
        lc_data["X_val"],
        lc_data["y_val"],
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        model_path=model_path,
    )
    plot_training_curves(history, stem="phase4_cnn_training_curves")

    n_total = sum(len(lc_data[f"y_{sp}"]) for sp in ("train", "val", "test"))
    n_confirmed = sum(int((lc_data[f"y_{sp}"] == 0).sum()) for sp in ("train", "val", "test"))
    is_small_sample = (n_total < 500) or (n_confirmed < 100)

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "n_total": n_total,
        "n_confirmed": n_confirmed,
        "small_sample_exploratory": is_small_sample,
        "history": history,
    }
    for sp in ("val", "test"):
        y_prob = model.predict(lc_data[f"X_{sp}"], batch_size=batch_size, verbose=0)
        metrics = compute_classification_metrics(lc_data[f"y_{sp}"], y_prob)
        row = flatten_metrics_row("1D CNN", sp, metrics, subset_desc="lightcurve_matched")
        if is_small_sample:
            row["status"] = "small-sample, exploratory"
        rows.append(row)
        details[sp] = metrics

    test_m = details["test"]
    plot_confusion_matrices(
        np.asarray(test_m["confusion_matrix"], dtype=int),
        np.asarray(test_m["confusion_matrix_normalized"], dtype=float),
        CLASS_NAMES,
        title="1D CNN Light-Curve Classifier (Test)",
        stem="phase4_cnn_confusion_matrix",
    )
    _save_embeddings_parquet(model, lc_data, batch_size, config.EMBED_DIR / "embeddings.parquet")
    return save_metrics_bundle(
        rows, details, config.TABLES_DIR / "phase4_cnn.csv", config.TABLES_DIR / "phase4_cnn.json"
    )


def run_phase4(
    force: bool = False,
    max_objects: int | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    max_workers: int = 4,
    force_download: bool = False,
) -> pd.DataFrame:
    """Execute Phase 4 light-curve download, 1D CNN training, evaluation, and embedding export."""
    config.ensure_dirs()
    config.set_global_seed(config.SEED)

    csv_path = config.TABLES_DIR / "phase4_cnn.csv"
    json_path = config.TABLES_DIR / "phase4_cnn.json"
    model_path = config.MODELS_DIR / "cnn_lightcurve.keras"
    emb_path = config.EMBED_DIR / "embeddings.parquet"
    npz_path = config.DATA_PROCESSED / "lightcurve_dataset.npz"
    required = [csv_path, json_path, model_path, emb_path, npz_path]

    if not force and all(p.exists() for p in required):
        logger.info("Phase 4 outputs already exist; skipping (use --force to regenerate).")
        return pd.read_csv(csv_path)

    index_df = pd.read_parquet(config.DATA_INTERIM / "koi_index.parquet")
    targets_df = select_koi_targets(
        index_df, max_objects=max_objects, include_all_confirmed=True, seed=config.SEED
    )
    manifest_df, _ = download_and_cache_lightcurves(
        targets_df, max_workers=max_workers, force=force_download
    )
    lc_data = build_lightcurve_dataset(manifest_df, out_path=npz_path)
    return train_and_eval_phase4_cnn(lc_data, epochs=epochs, batch_size=batch_size, seed=config.SEED)
