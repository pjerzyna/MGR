"""Kalibracja czujników IMU względem kamery, estymacja biasu, ekstrynsek i opóźnienia."""
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .geometry import R_to_rotvec, q2R, qconj, rotvec

# Stałe kalibracyjne zestawu sensorów Prophesee Gen3 (wyłącznie z 10 sekwencji DEV — zero wycieku hold-out)
R_IMU2CAM = np.diag([-1.0, -1.0, 1.0])
GYRO_BIAS = np.array([-0.0300, 0.0153, 0.0185])      # rad/s, w układzie IMU (mediana Kabscha na DEV-10)
LAG_CONST_S = -0.0193                                 # mediana opóźnienia IMU względem GT na DEV-10 (prior/fallback dla Auto-Sync CMax)


def calibrated_gyro(gyro: np.ndarray, R: np.ndarray = R_IMU2CAM, bias: np.ndarray = GYRO_BIAS) -> np.ndarray:
    """Prędkość kątowa kamery [rad/s] z surowego żyroskopu (N, 3): R (omega - b)."""
    return (np.asarray(gyro) - bias) @ np.asarray(R).T


def estimate_static_gyro_bias(
    ts: Optional[np.ndarray],
    raw_gyro: np.ndarray,
    raw_acc: Optional[np.ndarray] = None,
    window_s: float = 1.0,
    min_samples: int = 20,
    max_gyro_std: float = 0.03,
    max_acc_std: float = 0.15,
    max_bias_norm: float = 0.50,
    check_acc: bool = True,
) -> Dict[str, Any]:
    """Estymuje bias surowego żyroskopu IMU z początkowego okna spoczynku (1:1 odpowiednik C++ `calibration.hpp`)."""
    g = np.asarray(raw_gyro, dtype=np.float64)
    n = len(g)
    res: Dict[str, Any] = {
        "valid": False,
        "bias": np.zeros(3, dtype=np.float64),
        "gyro_std": np.zeros(3, dtype=np.float64),
        "acc_norm_std": 0.0,
        "n_samples": 0,
        "span_s": 0.0,
        "reason": "insufficient_samples",
    }
    if n == 0:
        return res
    t_arr = np.asarray(ts, dtype=np.float64) if ts is not None else None
    if t_arr is not None and window_s > 0.0:
        m = int(np.searchsorted(t_arr, t_arr[0] + window_s + 1e-9, side="right"))
    else:
        m = n
    res["n_samples"] = m
    if t_arr is not None and m >= 2:
        res["span_s"] = float(t_arr[m - 1] - t_arr[0])
    if m < min_samples:
        res["reason"] = "insufficient_samples"
        return res
    if t_arr is not None and window_s > 0.0 and res["span_s"] < 0.95 * window_s:
        res["reason"] = "short_window"
        return res

    g_win = g[:m]
    mean_g = g_win.mean(axis=0)
    ddof = 1 if m > 1 else 0
    g_std = g_win.std(axis=0, ddof=ddof)
    res["gyro_std"] = g_std
    if raw_acc is not None:
        a_norm = np.linalg.norm(np.asarray(raw_acc, dtype=np.float64)[:m], axis=1)
        res["acc_norm_std"] = float(a_norm.std(ddof=ddof))

    if float(g_std.max()) > max_gyro_std:
        res["reason"] = "motion_detected"
        return res
    if check_acc and raw_acc is not None and res["acc_norm_std"] > max_acc_std:
        res["reason"] = "motion_detected"
        return res
    if max_bias_norm > 0.0 and float(np.linalg.norm(mean_g)) > max_bias_norm:
        res["reason"] = "excessive_bias"
        return res

    res["valid"] = True
    res["bias"] = mean_g
    res["reason"] = "ok"
    return res


def gt_omega(ts: np.ndarray, q: np.ndarray, step: int, conv: str = "A") -> Tuple[np.ndarray, np.ndarray]:
    """Prędkość kątowa kamery w jej układzie [rad/s] w chwilach pośrednich dla konwencji A lub B."""
    dt = ts[step:] - ts[:-step]
    w = rotvec(q[:-step], q[step:]) if conv == "A" else rotvec(qconj(q[:-step]), qconj(q[step:]))
    ok = dt > 0
    return ((ts[:-step] + ts[step:]) / 2.0)[ok], w[ok] / dt[ok, None]


def kabsch(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dopasowanie macierzy rotacji SO(3) i translacji: Y = R X + c (min. kwadratów)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, ym - R @ xm, S, Yc - Xc @ R.T


def fit_at(tm: np.ndarray, Y: np.ndarray, ts_i: np.ndarray, X_i: np.ndarray, d: float, margin: float = 0.02) -> Dict[str, Any]:
    """Dopasowanie kabsch dla zadanego opóźnienia d: omega_gt(t) = R (omega_imu(t + d) - b)."""
    tq = tm + d
    ok = (tq >= ts_i[0] + margin) & (tq <= ts_i[-1] - margin)
    X = np.column_stack([np.interp(tq[ok], ts_i, X_i[:, k]) for k in range(3)])
    R, c, S, res = kabsch(X, Y[ok])
    Yc = Y[ok] - Y[ok].mean(0)
    rel_res = float(np.sqrt((res ** 2).sum() / (Yc ** 2).sum()))
    return dict(rel=rel_res, R=R, c=c, S=S, ok=ok, X=X)


def best_lag(tm: np.ndarray, Y: np.ndarray, ts_i: np.ndarray, X_i: np.ndarray, max_lag: float = 0.1) -> Tuple[float, np.ndarray, np.ndarray, bool]:
    """Wyszukuje optymalne opóźnienie d minimalizujące residuum dopasowania Kabscha."""
    grid = np.arange(-max_lag, max_lag + 1e-9, 0.001)
    rels = np.array([fit_at(tm, Y, ts_i, X_i, d)["rel"] for d in grid])
    i = int(np.argmin(rels))
    d = grid[i]
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = rels[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            d += 0.5 * (y0 - y2) / den * 0.001
    return d, grid, rels, bool(i in (0, len(grid) - 1))


def bootstrap(tm: np.ndarray, X: np.ndarray, Y: np.ndarray, R_full: np.ndarray, n: int = 200, seed: int = 0, block_s: float = 0.25) -> Optional[Dict[str, Any]]:
    """Oszacowanie niepewności macierzy rotacji R metodą bootstrapu blokowego."""
    ids = np.floor((tm - tm[0]) / block_s).astype(int)
    blocks = [np.where(ids == b)[0] for b in np.unique(ids)]
    if len(blocks) < 4:
        return None
    rng = np.random.default_rng(seed)
    angs, vecs = [], []
    for _ in range(n):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        v = R_to_rotvec(kabsch(X[idx], Y[idx])[0] @ R_full.T)
        vecs.append(np.degrees(v))
        angs.append(np.degrees(np.linalg.norm(v)))
    return dict(axis_std_deg=np.std(vecs, axis=0).tolist(), angle_p95_deg=float(np.percentile(angs, 95)), n_blocks=len(blocks))


def unconstrained_det(X: np.ndarray, Y: np.ndarray) -> float:
    """Wyznacznik macierzy regresji liniowej bez ograniczenia ortogonalności."""
    M = np.linalg.lstsq(X - X.mean(0), Y - Y.mean(0), rcond=None)[0]
    return float(np.linalg.det(M))


def gravity_check(conv: str, ts_gt: np.ndarray, q_unif: np.ndarray, ts_i: np.ndarray, acc: np.ndarray, R: np.ndarray, d: float) -> Tuple[float, float, float]:
    """Test stałości kierunku wektora grawitacji w układzie świata."""
    tg = ts_i - d
    ok = (tg >= ts_gt[0]) & (tg <= ts_gt[-1])
    qi = np.column_stack([np.interp(tg[ok], ts_gt, q_unif[:, k]) for k in range(4)])
    qi /= np.linalg.norm(qi, axis=1, keepdims=True)
    Rs = q2R(qi)
    Rwc = Rs if conv == "A" else np.transpose(Rs, (0, 2, 1))
    a_w = np.einsum("nij,nj->ni", Rwc, acc[ok] @ R.T)
    u = a_w / np.linalg.norm(a_w, axis=1, keepdims=True)
    m = u.mean(0)
    norm_m = float(np.linalg.norm(m))
    cos_dev = np.clip(np.sum(u * (m / norm_m), axis=1), -1.0, 1.0)
    dev_p95 = float(np.degrees(np.arccos(cos_dev)).max())
    a_norm_mean = float(np.linalg.norm(a_w, axis=1).mean())
    return norm_m, dev_p95, a_norm_mean
