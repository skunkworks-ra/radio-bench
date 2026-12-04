"""Compact summary of a Measurement Set's CORRECTED_DATA: per (scan, field, antenna1, antenna2, data description), per correlation and channel,
the mean over unflagged integrations and how many there were. Small enough to ship with a task; the same summary of the
agent's MS is compared against it cell by cell."""

from __future__ import annotations

import numpy as np

CHUNK = 20_000


def summarize(ms_path: str, fields: list[int]) -> dict[str, np.ndarray]:
    from casatools import table

    tb = table()
    tb.open(ms_path, nomodify=True)
    try:
        if "CORRECTED_DATA" not in tb.colnames():
            raise ValueError("no CORRECTED_DATA column")
        q = tb.query(f"FIELD_ID IN [{','.join(map(str, fields))}] && ANTENNA1 != ANTENNA2")
        try:
            scan, fld, a1, a2, dd = (
                q.getcol(c)
                for c in ("SCAN_NUMBER", "FIELD_ID", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID")
            )
            keys = np.stack([scan, fld, a1, a2, dd], axis=1)
            uk, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
            ncorr, nchan = q.getcell("FLAG", 0).shape
            vsum = np.zeros((len(uk), ncorr, nchan), np.complex128)
            cnt = np.zeros((len(uk), ncorr, nchan), np.int32)
            for start in range(0, q.nrows(), CHUNK):
                n = min(CHUNK, q.nrows() - start)
                d = q.getcol("CORRECTED_DATA", start, n)
                f = q.getcol("FLAG", start, n) | q.getcol("FLAG_ROW", start, n)[None, None, :]
                good = ~f
                idx = inv[start : start + n]
                np.add.at(vsum, idx, np.moveaxis(np.where(good, d, 0), 2, 0))
                np.add.at(cnt, idx, np.moveaxis(good, 2, 0).astype(np.int32))
        finally:
            q.close()
    finally:
        tb.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, vsum / np.maximum(cnt, 1), np.nan).astype(np.complex64)
    return {"keys": uk.astype(np.int32), "mean": mean, "count": cnt}


def save(summary: dict[str, np.ndarray], path: str) -> None:
    np.savez_compressed(path, **summary)


def load(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def align(agent: dict, ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of both summaries with the same (scan, field, ant1, ant2, data description). Returns agent mean, ref mean, keys (ref order)."""
    a = {tuple(k): i for i, k in enumerate(agent["keys"])}
    pairs = [(a[tuple(k)], j) for j, k in enumerate(ref["keys"]) if tuple(k) in a]
    if not pairs:
        z = np.zeros((0,) + ref["mean"].shape[1:], np.complex64)
        return z, z, np.zeros((0, 5), np.int32)
    ia, ir = map(np.array, zip(*pairs, strict=True))
    am = np.where(agent["count"][ia] > 0, agent["mean"][ia], np.nan)
    rm = np.where(ref["count"][ir] > 0, ref["mean"][ir], np.nan)
    return am, rm, ref["keys"][ir]
