"""Kompensacja rotacji zdarzeń na podstawie prędkości kątowej żyroskopu (SO(3), RadTan, IWE)."""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .calibration import GYRO_BIAS, LAG_CONST_S, R_IMU2CAM, calibrated_gyro
from .geometry import I3, UndistortLUT, nlerp, q2R, rodrigues_batch, undistort

W_DEFAULT, H_DEFAULT = 640, 480


class AdaptiveWindowConfig:
    """Konfiguracja adaptacyjnego okienkowania hybrydowego (Bounded Adaptive Windowing).
    
    Opisana w:
      * Gallego et al. (IEEE TPAMI 2022) - 'Event-based Vision: A Survey',
      * Gehrig et al. (IJCV 2020) - 'EKLT: Asynchronous Photometric Feature Tracking using Events and Frames',
      * Rosinol et al. (IEEE RA-L 2018) - 'Ultimate SLAM? Combining Events, Images, and IMU'.
    """
    def __init__(
        self,
        dt_min: float = 0.015,
        dt_max: float = 0.040,
        n_target: int = 60000,
        n_min: int = 5000,
    ):
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.n_target = n_target
        self.n_min = n_min


def generate_adaptive_windows(
    t: np.ndarray,
    t_start_limit: float,
    t_end_limit: float,
    cfg: Optional[AdaptiveWindowConfig] = None,
    max_windows: int = -1
) -> List[Dict[str, Any]]:
    """Generuje asynchroniczne okna zdarzeń według reguły podwójnego wyzwalacza (Dual-Trigger).
    
    Okno zamyka się, gdy:
      (N >= n_target AND dt >= dt_min) OR (dt >= dt_max AND N >= n_min)
    """
    if cfg is None:
        cfg = AdaptiveWindowConfig()
    
    total = len(t)
    if total == 0:
        return []
        
    i0 = int(np.searchsorted(t, t_start_limit))
    windows = []
    
    while i0 < total:
        t0 = float(t[i0])
        if t0 >= t_end_limit:
            break
            
        i1 = i0
        triggered = False
        triggered_by_count = False
        
        while i1 < total:
            ti = float(t[i1])
            if ti > t_end_limit:
                break
            dt = ti - t0
            n = i1 - i0
            
            if n >= cfg.n_target and dt >= cfg.dt_min:
                triggered = True
                triggered_by_count = True
                break
            if dt >= cfg.dt_max:
                if n >= cfg.n_min:
                    triggered = True
                break
            i1 += 1
            
        n = i1 - i0
        if triggered and n >= cfg.n_min:
            t_end = float(t[i1 if i1 < total else total - 1])
            wlen = max(t_end - t0, 1e-4)
            tc = 0.5 * (t0 + t_end)
            windows.append({
                "i0": i0,
                "i1": i1,
                "t_start": t0,
                "t_end": t_end,
                "tc": tc,
                "wlen": wlen,
                "count": n,
                "triggered_by_count": triggered_by_count
            })
            if max_windows > 0 and len(windows) >= max_windows:
                break
            i0 = i1
        else:
            i0 += max(1000, cfg.n_min // 2)
            
    return windows


def integrate_delta_rotation(
    t_prev: float,
    t_curr: float,
    cal_ts: np.ndarray,
    cal_w: np.ndarray,
    lag_s: float = 0.0,
) -> np.ndarray:
    """Macierz obrotu dR = R_wc(t_curr)^T R_wc(t_prev) do kompensacji rotacji między oknami (IMU-CMC / FOE)."""
    dt = float(t_curr - t_prev)
    if dt <= 1e-5 or dt > 0.5 or len(cal_ts) == 0:
        return np.eye(3, dtype=np.float64)
    n_steps = max(2, int(round(dt / 0.002)))
    g = np.linspace(t_prev, t_curr, n_steps + 1)
    mids = 0.5 * (g[:-1] + g[1:]) + lag_s
    om = np.column_stack([np.interp(mids, cal_ts, cal_w[:, c]) for c in range(3)])
    steps = rodrigues_batch(om * np.diff(g)[:, None])
    R_prev_to_curr = np.eye(3, dtype=np.float64)
    for k in range(n_steps):
        R_prev_to_curr = R_prev_to_curr @ steps[k]
    return R_prev_to_curr.T


def generate_fixed_windows(
    t: np.ndarray,
    t_start_limit: float,
    t_end_limit: float,
    wlen: float = 0.040,
    step: float = 0.040,
    max_windows: int = -1,
    n_min: int = 5000
) -> List[Dict[str, Any]]:
    """Tradycyjne okna o stałej długości czasowej."""
    windows = []
    tc = t_start_limit
    while tc <= t_end_limit:
        t_lo = tc - wlen * 0.5
        t_hi = tc + wlen * 0.5
        i0, i1 = np.searchsorted(t, [t_lo, t_hi])
        n = int(i1 - i0)
        if n >= n_min:
            windows.append({
                "i0": int(i0),
                "i1": int(i1),
                "t_start": float(t_lo),
                "t_end": float(t_hi),
                "tc": float(tc),
                "wlen": float(wlen),
                "count": n,
                "triggered_by_count": False
            })
            if max_windows > 0 and len(windows) >= max_windows:
                break
        tc += step
    return windows


def prep_window(
    tc: float,
    wlen: float,
    t: np.ndarray,
    xy: np.ndarray,
    intr: Dict[str, Any],
    lut: Optional[UndistortLUT] = None,
    p: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Przygotowuje okno zdarzeń wokół chwili tc: odwraca dystorsję (opcjonalnie przez LUT O(1)), tworzy promienie i siatkę całkowania."""
    i0, i1 = np.searchsorted(t, [tc - wlen / 2.0, tc + wlen / 2.0])
    te = np.asarray(t[i0:i1], dtype=np.float64)
    pix = np.asarray(xy[i0:i1], dtype=np.float64)
    pe = np.asarray(p[i0:i1], dtype=np.uint8) if p is not None else None
    if lut is not None:
        bx, by = lut.lookup(pix[:, 0], pix[:, 1])
    else:
        bx, by = undistort(pix[:, 0], pix[:, 1], intr)
    nst = max(2, int(round(wlen / 0.001)))
    out = dict(
        tc=tc,
        te=te,
        pix=pix,
        bearing=np.column_stack([bx, by, np.ones(len(te))]),
        grid=np.linspace(tc - wlen / 2.0, tc + wlen / 2.0, nst + 1),
        kref=nst // 2,
        n=len(te),
        intr=intr,
        lut=lut,
    )
    if pe is not None:
        out["pe"] = pe
    return out


def rot_matrices(win: Dict[str, Any], cal_ts: np.ndarray, cal_w: np.ndarray, d: float) -> np.ndarray:
    """Macierze obrotu M_i = R(t_ref)^T R(t_i) (N, 3, 3) z całkowania prędkości kątowej (opóźnienie IMU d)."""
    g, n = win["grid"], len(win["grid"]) - 1
    om = np.column_stack([np.interp(0.5 * (g[:-1] + g[1:]) + d, cal_ts, cal_w[:, k]) for k in range(3)])
    steps = rodrigues_batch(om * np.diff(g)[:, None])

    Rg = np.empty((n + 1, 3, 3))
    Rg[0] = I3
    for k in range(n):
        Rg[k + 1] = Rg[k] @ steps[k]

    ki = np.clip(np.searchsorted(g, win["te"], side="right") - 1, 0, n - 1)
    E = rodrigues_batch(om[ki] * (win["te"] - g[ki])[:, None])
    Ri = np.einsum("nij,njk->nik", Rg[ki], E)                       # R_wc(t_i)
    return np.einsum("ji,njk->nik", Rg[win["kref"]], Ri)            # R_wc(t_ref)^T R_wc(t_i)


def warp(win: Dict[str, Any], cal_ts: np.ndarray, cal_w: np.ndarray, d: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pozycje pikseli zdarzeń po obrocie do chwili środkowej okna; d=None -> bez kompensacji."""
    fx, fy, cx, cy = (float(win["intr"][k]) for k in ("fx", "fy", "cx", "cy"))
    b = win["bearing"]
    if d is None:
        return fx * b[:, 0] + cx, fy * b[:, 1] + cy

    b2 = np.einsum("nij,nj->ni", rot_matrices(win, cal_ts, cal_w, d), b)
    return fx * b2[:, 0] / b2[:, 2] + cx, fy * b2[:, 1] / b2[:, 2] + cy


def iwe(xs: np.ndarray, ys: np.ndarray, W: int = W_DEFAULT, H: int = H_DEFAULT) -> np.ndarray:
    """Tworzy obraz Image of Warped Events (IWE) metodą biliniowej akumulacji (splattingu)."""
    x0, y0 = np.floor(xs), np.floor(ys)
    ax, ay = xs - x0, ys - y0
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    ok = (x0 >= 0) & (x0 < W - 1) & (y0 >= 0) & (y0 < H - 1)
    x0, y0, ax, ay = x0[ok], y0[ok], ax[ok], ay[ok]
    idx = y0 * W + x0
    n = W * H
    img = (
        np.bincount(idx, (1.0 - ax) * (1.0 - ay), n)
        + np.bincount(idx + 1, ax * (1.0 - ay), n)
        + np.bincount(idx + W, (1.0 - ax) * ay, n)
        + np.bincount(idx + W + 1, ax * ay, n)
    )
    return img.reshape(H, W)


def gt_rot_matrices(win: Dict[str, Any], ts_gt: np.ndarray, q_gt: np.ndarray) -> np.ndarray:
    """M_i = R_wc(t_ref)^T R_wc(t_i) z orientacji poz kamery GT (konwencja A: q = R_wc). Tylko do ewaluacji."""
    Ri = q2R(nlerp(ts_gt, q_gt, win["te"]))
    Rr = q2R(nlerp(ts_gt, q_gt, [win["grid"][win["kref"]]]))[0]
    return np.einsum("ji,njk->nik", Rr, Ri)


def gt_warp(win: Dict[str, Any], ts_gt: np.ndarray, q_gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Warping orientacją z poz kamery GT (wzorzec oracle do ewaluacji)."""
    fx, fy, cx, cy = (float(win["intr"][k]) for k in ("fx", "fy", "cx", "cy"))
    b2 = np.einsum("nij,nj->ni", gt_rot_matrices(win, ts_gt, q_gt), win["bearing"])
    return fx * b2[:, 0] / b2[:, 2] + cx, fy * b2[:, 1] / b2[:, 2] + cy


def warp_translation(
    win: Dict[str, Any],
    M: np.ndarray,
    ts_gt: np.ndarray,
    q_gt: np.ndarray,
    p_gt: np.ndarray,
    depth_z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Kompensacja rotacji i translacji (ORACLE: ruch kamery z poz GT, głębia z map GT).

    Punkt statyczny widziany w chwili t_i jako P_i = Z_i * (u, v, 1) (Z - głębia wzdłuż osi optycznej) ma
    w układzie kamery w chwili odniesienia t_ref współrzędne
        P_ref = M_i P_i + R_wc(t_ref)^T (p_c(t_i) - p_c(t_ref)),     M_i = R_wc(t_ref)^T R_wc(t_i),
    gdzie p_c to pozycja kamery w świecie (konwencja A: t z pozy kamery). M może pochodzić z IMU
    (rot_matrices) albo z GT (gt_rot_matrices). depth_z: głębia [m] każdego zdarzenia (N,).
    Obiekty poruszające się niezależnie NIE są dopasowane do tego modelu (to właśnie ich sygnał).
    """
    fx, fy, cx, cy = (float(win["intr"][k]) for k in ("fx", "fy", "cx", "cy"))
    t_ref = win["grid"][win["kref"]]
    Rr = q2R(nlerp(ts_gt, q_gt, [t_ref]))[0]
    p_i = np.column_stack([np.interp(win["te"], ts_gt, p_gt[:, k]) for k in range(3)])
    p_r = np.array([np.interp(t_ref, ts_gt, p_gt[:, k]) for k in range(3)])
    T = (p_i - p_r) @ Rr                                              # R_ref^T (p_i - p_ref)
    P = np.einsum("nij,nj->ni", M, depth_z[:, None] * win["bearing"]) + T
    ok = P[:, 2] > 1e-3
    z = np.where(ok, P[:, 2], 1.0)
    return np.where(ok, fx * P[:, 0] / z + cx, -1e6), np.where(ok, fy * P[:, 1] / z + cy, -1e6)


def _exact_median(vals: np.ndarray) -> float:
    """Deterministyczna mediana 1D (identyczna bitowo z implementacją C++)."""
    s = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(s[n // 2])
    return 0.5 * float(s[n // 2 - 1] + s[n // 2])


def estimate_imu_lag(
    t_ev: np.ndarray,
    xy_ev: np.ndarray,
    p_ev: Optional[np.ndarray],
    cal_ts: np.ndarray,
    cal_w: np.ndarray,
    intr: Dict[str, Any],
    lut: Optional[UndistortLUT] = None,
    lag_min_s: float = -0.050,
    lag_max_s: float = 0.030,
    coarse_step_s: float = 0.004,
    fine_half_s: float = 0.004,
    fine_step_s: float = 0.001,
    wlen_s: float = 0.060,
    max_windows: int = 12,
    min_windows: int = 3,
    min_sep_s: float = 0.10,
    min_events_per_win: int = 4000,
    max_events_per_win: int = 12000,
    min_alpha_rad_s2: float = 2.5,
    min_omega_rad_s: float = 0.30,
    min_contrast_swing: float = 0.03,
    prior_lag_s: float = LAG_CONST_S,
    prior_sigma_s: float = 0.025,
    prior_weight: float = 0.04,
    use_polarity: bool = True,
    W: int = W_DEFAULT,
    H: int = H_DEFAULT,
) -> Dict[str, Any]:
    """Automatyczna synchronizacja czasowa IMU–DVS metodą maksymalizacji kontrastu (CMax, ZERO GT).

    Wyznacza opóźnienie zegara `d` [s] w modelu:
        omega_cam(t) = R_imu2cam * (omega_imu(t + d) - bias),
    łącząc bezpośrednio strumień zdarzeń z żyroskopem (bez udziału Vicona / Ground Truth).

    Wzorowane na SOTA (Gallego CVPR 2018 / TPAMI 2022; Furgale IROS 2013 Kalibr; Mueggler TRO 2018):
      1. Dobór okien o maksymalnej obserwowalności (wysokie przyspieszenie kątowe |d(omega)/dt|,
         informacja Fishera ~ |omega_dot|^2, włącznie ze zwrotami rotacji).
      2. Dwukanałowa maksymalizacja kontrastu IWE z zachowaniem polaryzacji ON/OFF:
         J_k(d) = Var(I_k^+(d)) + Var(I_k^-(d)) — kompensuje także opóźnienie fotoreceptora DVS.
      3. Odporna agregacja medianowa po znormalizowanych krzywych okien (eliminacja outlierów IMO/paralaksy).
      4. Dwuetapowa optymalizacja 1D Coarse-to-Fine (4 ms -> 1 ms + interpolacja paraboliczna sub-ms).
      5. Podwójna bramka obserwowalności (pobudzenie rotacyjne + względna rozpiętość kontrastu)
         z bezpiecznym fallbackiem do wartości nominalnej `prior_lag_s` na sekwencjach statycznych.
    """
    n_ev_tot = len(t_ev)
    n_imu = len(cal_ts)
    fallback = {
        "valid": False,
        "lag_s": float(prior_lag_s),
        "lag_ms": float(prior_lag_s * 1e3),
        "n_windows": 0,
        "max_omega": 0.0,
        "max_alpha": 0.0,
        "contrast_swing": 0.0,
        "coarse_lags_ms": [],
        "coarse_curve": [],
        "reason": "insufficient_data",
    }
    if n_ev_tot < min_events_per_win or n_imu < 10:
        return fallback

    max_abs_lag = max(abs(lag_min_s), abs(lag_max_s))
    margin = max(0.10, 0.5 * wlen_s + max_abs_lag + 0.02)
    t0 = max(float(t_ev[0]), float(cal_ts[0])) + margin
    t1 = min(float(t_ev[-1]), float(cal_ts[-1])) - margin
    if t1 <= t0 + 0.04:
        fallback["reason"] = "short_sequence"
        return fallback

    # 1. Deterministyczne próbkowanie IMU na jednorodnej siatce dt = 10 ms (100% parytetu z C++)
    dt_grid = 0.010
    n_pts = int((t1 - t0) / dt_grid) + 1
    n_pad = n_pts + 8
    ts_pad = t0 + (np.arange(n_pad, dtype=np.float64) - 4.0) * dt_grid
    w_pad = np.column_stack([np.interp(ts_pad, cal_ts, cal_w[:, c]) for c in range(3)])

    # 3-punktowe wygładzenie boxcar (30 ms)
    w_sm = np.zeros_like(w_pad)
    w_sm[1:-1] = (w_pad[:-2] + w_pad[1:-1] + w_pad[2:]) / 3.0

    # Różnica centralna przyspieszenia kątowego (20 ms)
    dw = np.zeros_like(w_pad)
    dw[2:-2] = (w_sm[3:-1] - w_sm[1:-3]) / (2.0 * dt_grid)
    dw_norm = np.linalg.norm(dw, axis=1)
    w_norm = np.linalg.norm(w_sm, axis=1)

    # 5-punktowe uśrednienie po oknie (50 ms) dla k = 0 .. n_pts - 1 (indeks j = k + 4)
    cand_t = t0 + np.arange(n_pts, dtype=np.float64) * dt_grid
    dw_win = np.empty(n_pts, dtype=np.float64)
    w_win = np.empty(n_pts, dtype=np.float64)
    for k in range(n_pts):
        j = k + 4
        dw_win[k] = 0.2 * float(dw_norm[j - 2 : j + 3].sum())
        w_win[k] = 0.2 * float(w_norm[j - 2 : j + 3].sum())

    max_alpha_all = float(dw_win.max()) if n_pts > 0 else 0.0
    max_omega_all = float(w_win.max()) if n_pts > 0 else 0.0
    fallback["max_alpha"] = max_alpha_all
    fallback["max_omega"] = max_omega_all

    # 2. Dobór okien o najwyższym |d(omega)/dt| (obserwowalność Fishera) z separacją min_sep_s
    order = sorted(range(n_pts), key=lambda k: (-dw_win[k], k))
    chosen: List[Tuple[float, float, float]] = []
    for k in order:
        if dw_win[k] < min_alpha_rad_s2:
            break
        tc = float(cand_t[k])
        if any(abs(tc - c[0]) < min_sep_s for c in chosen):
            continue
        i0 = int(np.searchsorted(t_ev, tc - 0.5 * wlen_s))
        i1 = int(np.searchsorted(t_ev, tc + 0.5 * wlen_s))
        if (i1 - i0) < min_events_per_win:
            continue
        chosen.append((tc, float(dw_win[k]), float(w_win[k])))
        if len(chosen) >= max_windows:
            break

    chosen.sort(key=lambda c: c[0])
    if len(chosen) < min_windows or max(c[2] for c in chosen) < min_omega_rad_s:
        fallback["n_windows"] = len(chosen)
        fallback["reason"] = "low_excitation"
        return fallback

    # Przygotowanie okien z deterministycznym równomiernym podpróbkowaniem do max_events_per_win
    wins = []
    for tc, _, _ in chosen:
        win = prep_window(tc, wlen_s, t_ev, xy_ev, intr, lut=lut, p=p_ev)
        if win["n"] < min_events_per_win:
            continue
        if max_events_per_win > 0 and win["n"] > max_events_per_win:
            step = win["n"] // max_events_per_win
            win["te"] = win["te"][::step]
            win["pix"] = win["pix"][::step]
            win["bearing"] = win["bearing"][::step]
            if "pe" in win:
                win["pe"] = win["pe"][::step]
            win["n"] = len(win["te"])
        wins.append(win)

    if len(wins) < min_windows:
        fallback["n_windows"] = len(wins)
        fallback["reason"] = "low_excitation"
        return fallback

    def eval_window_contrast(win: Dict[str, Any], d: float) -> float:
        xs, ys = warp(win, cal_ts, cal_w, d)
        if use_polarity and "pe" in win:
            on = win["pe"] > 0
            ip = iwe(xs[on], ys[on], W=W, H=H)
            im = iwe(xs[~on], ys[~on], W=W, H=H)
            return float(np.var(ip, dtype=np.float64) + np.var(im, dtype=np.float64))
        img = iwe(xs, ys, W=W, H=H)
        return float(np.var(img, dtype=np.float64))

    # 3. Etap 1 (Coarse Grid) + opcjonalna regularyzacja MAP (Bayesowski prior nominalnego opóźnienia)
    def map_penalty(lags_arr: np.ndarray) -> np.ndarray:
        if prior_weight <= 0.0 or prior_sigma_s <= 0.0:
            return np.zeros_like(lags_arr)
        return prior_weight * ((lags_arr - prior_lag_s) / prior_sigma_s) ** 2

    n_coarse = int(round((lag_max_s - lag_min_s) / coarse_step_s)) + 1
    coarse_lags = np.array([lag_min_s + i * coarse_step_s for i in range(n_coarse)], dtype=np.float64)
    n_win = len(wins)
    raw_coarse = np.empty((n_win, n_coarse), dtype=np.float64)
    for m, win in enumerate(wins):
        for i, d in enumerate(coarse_lags):
            raw_coarse[m, i] = eval_window_contrast(win, float(d))

    win_meds = np.array([max(_exact_median(raw_coarse[m]), 1e-12) for m in range(n_win)], dtype=np.float64)
    norm_coarse = raw_coarse / win_meds[:, None]
    med_coarse = np.array([_exact_median(norm_coarse[:, i]) for i in range(n_coarse)], dtype=np.float64)

    swing = float(med_coarse.max() - med_coarse.min())
    if swing < min_contrast_swing:
        return {
            "valid": False,
            "lag_s": float(prior_lag_s),
            "lag_ms": float(prior_lag_s * 1e3),
            "n_windows": n_win,
            "max_omega": float(max(c[2] for c in chosen)),
            "max_alpha": float(max(c[1] for c in chosen)),
            "contrast_swing": swing,
            "coarse_lags_ms": (coarse_lags * 1e3).tolist(),
            "coarse_curve": med_coarse.tolist(),
            "reason": "low_contrast",
        }

    score_coarse = med_coarse - map_penalty(coarse_lags)
    i_best = int(np.argmax(score_coarse))
    d_coarse = float(coarse_lags[i_best])

    # 4. Etap 2 (Fine Grid + interpolacja paraboliczna sub-ms)
    f_lo = max(lag_min_s, d_coarse - fine_half_s)
    f_hi = min(lag_max_s, d_coarse + fine_half_s)
    n_fine = max(1, int(round((f_hi - f_lo) / fine_step_s)) + 1)
    fine_lags = np.array([f_lo + i * fine_step_s for i in range(n_fine)], dtype=np.float64)

    norm_fine = np.empty((n_win, n_fine), dtype=np.float64)
    for m, win in enumerate(wins):
        for i, d in enumerate(fine_lags):
            norm_fine[m, i] = eval_window_contrast(win, float(d)) / win_meds[m]

    med_fine = np.array([_exact_median(norm_fine[:, i]) for i in range(n_fine)], dtype=np.float64)
    score_fine = med_fine - map_penalty(fine_lags)
    j_best = int(np.argmax(score_fine))
    d_opt = float(fine_lags[j_best])
    if 0 < j_best < n_fine - 1:
        y0, y1, y2 = float(score_fine[j_best - 1]), float(score_fine[j_best]), float(score_fine[j_best + 1])
        den = y0 - 2.0 * y1 + y2
        if den < -1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den))
            d_opt += delta * fine_step_s

    return {
        "valid": True,
        "lag_s": float(d_opt),
        "lag_ms": float(d_opt * 1e3),
        "n_windows": n_win,
        "max_omega": float(max(c[2] for c in chosen)),
        "max_alpha": float(max(c[1] for c in chosen)),
        "contrast_swing": swing,
        "coarse_lags_ms": (coarse_lags * 1e3).tolist(),
        "coarse_curve": med_coarse.tolist(),
        "reason": "ok",
    }
