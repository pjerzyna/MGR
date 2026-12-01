"""Moduł geometrii epipolarnej, autonomicznej estymacji FOE i filtracji Normal Flow Cheirality (Moduł II).

W pełni autonomiczna implementacja SOTA bez udziału Ground Truth / Vicon (Ren ECCV 2024; Hua CVPR 2025):
  1. Bramka stacjonarności ZUPT z wbudowanego IMU (ochrona przed object hijacking w spoczynku).
  2. Znormalizowana powierzchnia średniego czasu zdarzeń T_norm = (t - t_c) / wlen w pół-rozdzielczości
     (niezmiennicza względem długości okna adaptacyjnego Dual-Trigger: 10 ms .. 40 ms).
  3. Autonomiczna estymacja kierunku translacji kamery v_hat in S^2 (FOE) metodą równoważonego
     w 48 makrokafelkach głosowania cheiralnego po wektorach przepływu normalnego grad(T_norm).
  4. Filtracja klastrów kandydatów prawem cheiralności przepływu normalnego (odporna na Problem Apertury).
"""
from typing import Any, Dict, Optional, Tuple
import numpy as np

from .detector import CELL, box_blur, label_cc, residual_map


def _build_fibonacci_sphere(n_dirs: int = 320) -> np.ndarray:
    """Generuje równomiernie rozłożoną siatkę kierunków jednostkowych na sferze S^2."""
    i = np.arange(n_dirs, dtype=np.float64)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n_dirs)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)],
        axis=1,
    )


_SPHERE_CANDS = _build_fibonacci_sphere(320)


def imu_is_stationary(
    imu_ts: np.ndarray,
    cal_w: np.ndarray,
    raw_acc: np.ndarray,
    tc: float,
    half_win_s: float = 0.10,
    w_thr: float = 0.04,
    acc_std_thr: float = 0.07,
) -> bool:
    """Bramka stacjonarności ZUPT (Zero-Velocity Update) na podstawie surowych odczytów IMU (bez GT).

    Chroni autonomiczny estymator FOE przed złudzeniem „pociągu na stacji” (object hijacking),
    gdy kamera spoczywa, a duży obiekt IMO wypełnia większość kadru (np. scene15_05).
    """
    m = (imu_ts >= tc - half_win_s) & (imu_ts <= tc + half_win_s)
    if int(m.sum()) < 5:
        return False
    w_mean = float(np.mean(np.linalg.norm(cal_w[m], axis=1)))
    acc_std = float(np.std(np.linalg.norm(raw_acc[m], axis=1)))
    return (w_mean < w_thr) and (acc_std < acc_std_thr)


def build_time_surface(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    tc: float,
    wlen: float = 0.040,
    W: int = 640,
    H: int = 480,
    blur_r: int = 2,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Buduje znormalizowaną powierzchnię średniego czasu zdarzeń (SAE) w pół-rozdzielczości (W/2 x H/2).

    Wartości T_norm = (t - t_c) / wlen leżą w przedziale [-0.5, +0.5], dzięki czemu gradient
    grad(T_norm) jest bezwymiarowy i niezmienniczy względem długości okna adaptacyjnego (10..40 ms).
    """
    if len(xs) < 1000:
        return None
    Ws, Hs = W // 2, H // 2
    inv_wlen = 1.0 / max(float(wlen), 1e-4)
    dt_norm = ((te - tc) * inv_wlen).astype(np.float32)
    xi = np.floor(xs * 0.5).astype(np.int32)
    yi = np.floor(ys * 0.5).astype(np.int32)
    ok = (xi >= 0) & (xi < Ws) & (yi >= 0) & (yi < Hs)
    xi, yi, dt_norm = xi[ok], yi[ok], dt_norm[ok]
    if len(xi) < 1000:
        return None

    cnt = np.zeros((Hs, Ws), dtype=np.float32)
    tsum = np.zeros((Hs, Ws), dtype=np.float32)
    np.add.at(cnt, (yi, xi), 1.0)
    np.add.at(tsum, (yi, xi), dt_norm)

    cnt_s = box_blur(box_blur(cnt, blur_r), blur_r)
    tsum_s = box_blur(box_blur(tsum, blur_r), blur_r)
    valid = cnt_s >= max(1.0 * float(cnt_s.mean()), 0.5)

    T = np.zeros((Hs, Ws), dtype=np.float32)
    T[valid] = tsum_s[valid] / cnt_s[valid]
    return T, valid


def build_polarity_time_surfaces(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    pe: np.ndarray,
    tc: float,
    wlen: float = 0.040,
    W: int = 640,
    H: int = 480,
    blur_r: int = 2,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Buduje parę niezależnych znormalizowanych powierzchni czasu (T_norm^+, T_norm^-) dla zdarzeń ON i OFF.

    Separacja kanałów polaryzacji (Benosman TNNLS 2014; Gallego TPAMI 2022; Hua CVPR 2025)
    eliminuje zakłócanie gradientu czasowego na krawędziach o przeciwnych znakach (leading/trailing),
    poprawiając dokładność estymacji FOE oraz czystość filtru cheiralności Normal Flow.
    """
    on = np.asarray(pe) > 0
    ts_on = build_time_surface(xs[on], ys[on], te[on], tc, wlen=wlen, W=W, H=H, blur_r=blur_r)
    ts_off = build_time_surface(xs[~on], ys[~on], te[~on], tc, wlen=wlen, W=W, H=H, blur_r=blur_r)
    return ts_on, ts_off


def epipolar_direction(
    u: float,
    v: float,
    v_cam: np.ndarray,
    intr: Dict[str, float],
) -> Tuple[np.ndarray, float]:
    """Wyznacza teoretyczny kierunek wektora pozornego ruchu tła na matrycy w punkcie (u, v).

    Wskutek translacji kamery z prędkością liniową v_cam = (vx, vy, vz) w układzie kamery,
    dowolny punkt nieruchomego tła o głębi Z > 0 porusza się zgodnie z wektorem:
        u_dot = fx * (-vx + x * vz) / Z
        v_dot = fy * (-vy + y * vz) / Z
        gdzie x = (u - cx)/fx, y = (v - cy)/fy.

    Zwraca:
        (u_epi_unit, epi_norm): znormalizowany wektor 2D [e_u, e_v] oraz jego długość bez uwzględnienia Z.
    """
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])

    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy

    u_dot = fx * (-float(v_cam[0]) + x_norm * float(v_cam[2]))
    v_dot = fy * (-float(v_cam[1]) + y_norm * float(v_cam[2]))

    epi_norm = float(np.hypot(u_dot, v_dot))
    if epi_norm < 1e-7:
        return np.zeros(2, dtype=np.float32), 0.0

    return np.array([u_dot / epi_norm, v_dot / epi_norm], dtype=np.float32), epi_norm


def _extract_nf_samples(
    T: np.ndarray,
    valid: np.ndarray,
    stride: int,
    min_grad_t: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Ekstrahuje wektory jednostkowe przepływu normalnego z pojedynczej powierzchni czasu T_norm."""
    Hs, Ws = T.shape
    gy, gx = np.meshgrid(np.arange(4, Hs - 4, stride), np.arange(4, Ws - 4, stride), indexing="ij")
    gy, gx = gy.ravel(), gx.ravel()
    v_ok = (
        valid[gy, gx]
        & valid[gy, gx - 1]
        & valid[gy, gx + 1]
        & valid[gy - 1, gx]
        & valid[gy + 1, gx]
    )
    gy, gx = gy[v_ok], gx[v_ok]
    if len(gx) == 0:
        return None

    dTx = (T[gy, gx + 1] - T[gy, gx - 1]) * 0.5
    dTy = (T[gy + 1, gx] - T[gy - 1, gx]) * 0.5
    gnorm = np.hypot(dTx, dTy)
    keep = gnorm > min_grad_t
    if not keep.any():
        return None

    gx_f = (gx[keep].astype(np.float64) + 0.5) * 2.0
    gy_f = (gy[keep].astype(np.float64) + 0.5) * 2.0
    nx = (dTx[keep] / gnorm[keep]).astype(np.float64)
    ny = (dTy[keep] / gnorm[keep]).astype(np.float64)
    return gx_f, gy_f, nx, ny


def estimate_foe_normal_flow(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    tc: float,
    intr: Dict[str, float],
    wlen: float = 0.040,
    W: int = 640,
    H: int = 480,
    blur_r: int = 2,
    stride: int = 4,
    min_grad_t: float = 0.0125,
    min_tile_coverage: float = 0.50,
    min_inlier_frac: float = 0.72,
    time_surface: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    pe: Optional[np.ndarray] = None,
    polarity_time_surfaces: Optional[
        Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]]]
    ] = None,
) -> Dict[str, Any]:
    """Autonomiczna estymacja kierunku translacji kamery v_hat in S^2 (FOE) ze zdarzeń po SO(3).

    W pełni bez udziału Ground Truth / Vicon (SOTA: Ren et al. ECCV 2024; Hua et al. CVPR 2025).
    Gdy podano `polarity_time_surfaces` lub `pe`, łączy czyste wektory Normal Flow z niezależnych
    powierzchni czasu ON i OFF (eliminując interferencję przeciwnych polaryzacji).
    Domyślny bezwymiarowy próg `min_grad_t = 0.0125` [1/px_half] jest znormalizowany względem `wlen`,
    co zapewnia identyczne działanie zarówno dla okna 40 ms, jak i adaptacyjnego 10 ms.
    """
    empty = {
        "v_dir": np.zeros(3, dtype=np.float64),
        "v_dir_raw": np.zeros(3, dtype=np.float64),
        "valid": False,
        "inlier_frac": 0.0,
        "tile_coverage": 0.0,
        "n_vectors": 0,
        "time_surface": time_surface,
        "polarity_time_surfaces": polarity_time_surfaces,
    }

    surfaces = []
    if polarity_time_surfaces is not None:
        pts = polarity_time_surfaces
        for ts in pts:
            if ts is not None:
                surfaces.append(ts)
        empty["polarity_time_surfaces"] = pts
        empty["time_surface"] = pts[0] if pts[0] is not None else pts[1]
    elif pe is not None and time_surface is None:
        pts = build_polarity_time_surfaces(xs, ys, te, pe, tc, wlen=wlen, W=W, H=H, blur_r=blur_r)
        for ts in pts:
            if ts is not None:
                surfaces.append(ts)
        empty["polarity_time_surfaces"] = pts
        empty["time_surface"] = pts[0] if pts[0] is not None else pts[1]
    else:
        ts_res = (
            time_surface
            if time_surface is not None
            else build_time_surface(xs, ys, te, tc, wlen=wlen, W=W, H=H, blur_r=blur_r)
        )
        if ts_res is not None:
            surfaces.append(ts_res)
            empty["time_surface"] = ts_res

    if not surfaces:
        return empty

    gxs, gys, nxs, nys = [], [], [], []
    for T, valid in surfaces:
        ext = _extract_nf_samples(T, valid, stride=stride, min_grad_t=min_grad_t)
        if ext is not None:
            gxs.append(ext[0])
            gys.append(ext[1])
            nxs.append(ext[2])
            nys.append(ext[3])

    if not gxs:
        return empty

    gx_f = np.concatenate(gxs)
    gy_f = np.concatenate(gys)
    nx = np.concatenate(nxs)
    ny = np.concatenate(nys)
    n_vec = len(gx_f)
    if n_vec < 30:
        return empty

    # Równoważenie w 8x6 = 48 makrokafelkach (ochrona przed porwaniem FOE przez gęsty obiekt IMO)
    tile_w = max(W // 8, 1)
    tile_h = max(H // 6, 1)
    tx = np.clip((gx_f // tile_w).astype(np.int32), 0, 7)
    ty = np.clip((gy_f // tile_h).astype(np.int32), 0, 5)
    tid = ty * 8 + tx
    tile_counts = np.bincount(tid, minlength=48)
    active_tiles = int((tile_counts >= 3).sum())
    tile_coverage = active_tiles / 48.0
    w_pt = 1.0 / np.maximum(tile_counts[tid], 1).astype(np.float64)

    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    xn = (gx_f - cx) / fx
    yn = (gy_f - cy) / fy

    def eval_cands(cands: np.ndarray) -> np.ndarray:
        ud = fx * (-cands[:, 0:1] + xn[None, :] * cands[:, 2:3])
        vd = fy * (-cands[:, 1:2] + yn[None, :] * cands[:, 2:3])
        en = np.hypot(ud, vd) + 1e-9
        dots = (ud / en) * nx[None, :] + (vd / en) * ny[None, :]
        score_pt = np.where(dots >= 0.0, dots, 2.0 * np.maximum(dots, -0.5))
        return np.sum(w_pt[None, :] * score_pt, axis=1)

    v_best = _SPHERE_CANDS[int(np.argmax(eval_cands(_SPHERE_CANDS)))].copy()
    step = 0.12
    for _ in range(3):
        ref = np.array([1.0, 0.0, 0.0]) if abs(v_best[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(v_best, ref)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(v_best, t1)
        local = []
        for a in (-step, 0.0, step):
            for b in (-step, 0.0, step):
                vc = v_best + a * t1 + b * t2
                vc /= np.linalg.norm(vc)
                local.append(vc)
        local_arr = np.array(local, dtype=np.float64)
        v_best = local_arr[int(np.argmax(eval_cands(local_arr)))]
        step *= 0.45

    ud = fx * (-v_best[0] + xn * v_best[2])
    vd = fy * (-v_best[1] + yn * v_best[2])
    en = np.hypot(ud, vd) + 1e-9
    dots = (ud / en) * nx + (vd / en) * ny
    inlier_frac = float(np.sum(w_pt * (dots > 0.0)) / np.sum(w_pt))

    is_valid = (tile_coverage >= min_tile_coverage) and (inlier_frac >= min_inlier_frac)
    return {
        "v_dir": v_best if is_valid else np.zeros(3, dtype=np.float64),
        "v_dir_raw": v_best,
        "valid": is_valid,
        "inlier_frac": inlier_frac,
        "tile_coverage": tile_coverage,
        "n_vectors": n_vec,
        "time_surface": empty["time_surface"],
        "polarity_time_surfaces": empty["polarity_time_surfaces"],
    }


def _cluster_cheirality_accum(
    T: np.ndarray,
    valid: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    v_cam: np.ndarray,
    intr: Dict[str, float],
    min_grad_t: float = 0.0125,
    neg_margin: float = -0.05,
) -> Tuple[float, int, int]:
    """Akumuluje (sum_dot, viol_cnt, n_vec) wewnątrz bounding boxa klastra dla jednej powierzchni czasu."""
    Hs, Ws = T.shape
    hx0 = max(1, x0 // 2)
    hx1 = min(Ws - 1, (x1 + 1) // 2)
    hy0 = max(1, y0 // 2)
    hy1 = min(Hs - 1, (y1 + 1) // 2)
    if hx1 <= hx0 + 1 or hy1 <= hy0 + 1:
        return 0.0, 0, 0

    sub_v = (
        valid[hy0:hy1, hx0:hx1]
        & valid[hy0:hy1, hx0 - 1 : hx1 - 1]
        & valid[hy0:hy1, hx0 + 1 : hx1 + 1]
        & valid[hy0 - 1 : hy1 - 1, hx0:hx1]
        & valid[hy0 + 1 : hy1 + 1, hx0:hx1]
    )
    if not sub_v.any():
        return 0.0, 0, 0

    dTx = 0.5 * (T[hy0:hy1, hx0 + 1 : hx1 + 1] - T[hy0:hy1, hx0 - 1 : hx1 - 1])
    dTy = 0.5 * (T[hy0 + 1 : hy1 + 1, hx0:hx1] - T[hy0 - 1 : hy1 - 1, hx0:hx1])
    gn = np.hypot(dTx, dTy)
    m = sub_v & (gn > min_grad_t)
    n_vec = int(m.sum())
    if n_vec == 0:
        return 0.0, 0, 0

    ys_i, xs_i = np.where(m)
    uf = (xs_i.astype(np.float64) + hx0 + 0.5) * 2.0
    vf = (ys_i.astype(np.float64) + hy0 + 0.5) * 2.0
    nx = (dTx[m] / gn[m]).astype(np.float64)
    ny = (dTy[m] / gn[m]).astype(np.float64)

    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    ud = fx * (-float(v_cam[0]) + ((uf - cx) / fx) * float(v_cam[2]))
    vd = fy * (-float(v_cam[1]) + ((vf - cy) / fy) * float(v_cam[2]))
    en = np.hypot(ud, vd) + 1e-9
    dots = (ud / en) * nx + (vd / en) * ny
    return float(np.sum(dots)), int(np.sum(dots < neg_margin)), n_vec


def cluster_normal_flow_cheirality(
    T: np.ndarray,
    valid: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    v_cam: np.ndarray,
    intr: Dict[str, float],
    min_grad_t: float = 0.0125,
    neg_margin: float = -0.05,
) -> Tuple[float, float, int]:
    """Ocenia zgodność przepływu normalnego klastra z prawem cheiralności epipolarnej (Hua CVPR 2025).

    Dla nieruchomego tła o nieznanej głębi Z > 0 każdy wektor przepływu normalnego v_perp musi
    spełniać nierówność cheiralną (odporną na Problem Apertury na prostych krawędziach):
        n_i . u_epi(u_i, v_i) >= 0,  gdzie E[n_i . u_epi] = 2/pi ≈ 0.637.
    """
    sum_dot, viol_cnt, n_vec = _cluster_cheirality_accum(
        T, valid, x0, x1, y0, y1, v_cam, intr, min_grad_t=min_grad_t, neg_margin=neg_margin
    )
    if n_vec == 0:
        return 0.0, 0.0, 0
    return sum_dot / n_vec, viol_cnt / n_vec, n_vec


def filter_clusters_normal_flow(
    clusters: list,
    T: Optional[np.ndarray],
    valid: Optional[np.ndarray],
    v_cam: np.ndarray,
    intr: Dict[str, float],
    min_speed: float = 0.05,
    min_viol_frac: float = 0.15,
    max_mean_dot: float = 0.35,
    min_grad_t: float = 0.0125,
    min_vectors: int = 4,
    T_off: Optional[np.ndarray] = None,
    valid_off: Optional[np.ndarray] = None,
) -> list:
    """SOTA filtr epipolarny oparty bezpośrednio o prawo cheiralności przepływu normalnego (Hua CVPR 2025).

    Obsługuje zarówno pojedynczą powierzchnię czasu (T, valid), jak i tryb Dual-Channel ON/OFF
    (gdy dodatkowo podano T_off, valid_off — łącząc czyste statystyki wektorów z obu kanałów).
    """
    speed = float(np.linalg.norm(v_cam))
    kept_clusters = []

    surfaces = []
    if T is not None and valid is not None:
        surfaces.append((T, valid))
    if T_off is not None and valid_off is not None:
        surfaces.append((T_off, valid_off))

    for c in clusters:
        x0, x1, y0, y1 = c["bbox"]
        if speed < min_speed or not surfaces:
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            c["nf_vectors"] = 0
            c["is_imo"] = True
            kept_clusters.append(c)
            continue

        sum_dot = 0.0
        viol_cnt = 0
        n_vec = 0
        for Ts, vs in surfaces:
            sd, vc, nv = _cluster_cheirality_accum(
                Ts, vs, x0, x1, y0, y1, v_cam, intr, min_grad_t=min_grad_t
            )
            sum_dot += sd
            viol_cnt += vc
            n_vec += nv

        c["nf_vectors"] = n_vec
        if n_vec < min_vectors:
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            is_imo = True
        else:
            mdot = sum_dot / n_vec
            vfrac = viol_cnt / n_vec
            c["nf_mean_dot"] = mdot
            c["nf_viol_frac"] = vfrac
            is_imo = (vfrac >= min_viol_frac) or (mdot < max_mean_dot)

        c["is_imo"] = is_imo
        if is_imo:
            kept_clusters.append(c)

    return kept_clusters


def detect_imo_v2(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    tc: float,
    intr: Dict[str, float],
    wlen: float = 0.040,
    blur: int = 3,
    tau: float = 0.5,
    support: float = 1.0,
    min_cells: int = 8,
    margin: int = 4,
    min_viol_frac: float = 0.15,
    max_mean_dot: float = 0.35,
    imu_ts: Optional[np.ndarray] = None,
    cal_w: Optional[np.ndarray] = None,
    raw_acc: Optional[np.ndarray] = None,
    v_cam_override: Optional[np.ndarray] = None,
    W: int = 640,
    H: int = 480,
    pe: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Kompletny, w pełni autonomiczny potok Modułu II (1:1 odpowiednik silnika C++ `imo_detect --epipolar`).

    Etapy:
      1. Detekcja kandydatów Modułu I (gdy podano `pe`: dwukanałowa mapa D_pol = (|E+-L+|+|E--L-|)/(S+eps); wpp. D=|E-L|/(S+eps)).
      2. Bramka stacjonarności ZUPT z wbudowanego IMU (opcjonalnie, gdy podano imu_ts/cal_w/raw_acc).
      3. Budowa znormalizowanych powierzchni czasu T_norm = (t - t_c) / wlen (Dual-Channel ON/OFF gdy podano `pe`).
      4. Autonomiczna estymacja FOE v_hat in S^2 (chyba że podano v_cam_override).
      5. Filtracja klastrów prawem cheiralności Normal Flow (Hua CVPR 2025 / Ren ECCV 2024).
    """
    n = len(xs)
    pred_v1 = np.zeros(n, dtype=bool)
    pred_v2 = np.zeros(n, dtype=bool)

    rm = residual_map(xs, ys, te, tc, blur, pe=pe)
    if rm is None:
        return {
            "pred_v1": pred_v1,
            "pred_v2": pred_v2,
            "n_clusters_v1": 0,
            "n_clusters_v2": 0,
            "clusters": [],
            "foe": {"valid": False, "v_dir": np.zeros(3), "inlier_frac": 0.0, "tile_coverage": 0.0, "n_vectors": 0},
            "time_surface": None,
            "polarity_time_surfaces": None,
            "stationary": False,
        }

    D, S = rm
    m = (D >= tau) & (S >= support * S.mean())
    g = m.reshape(H // CELL, CELL, W // CELL, CELL).mean(axis=(1, 3)) >= 0.3
    lab, areas = label_cc(g)

    clusters = []
    for cid in range(1, int(lab.max()) + 1):
        if areas[cid] < min_cells:
            continue
        cy_i, cx_i = np.where(lab == cid)
        x0 = max(0, int(cx_i.min()) * CELL - margin)
        x1 = min(W, (int(cx_i.max()) + 1) * CELL + margin)
        y0 = max(0, int(cy_i.min()) * CELL - margin)
        y1 = min(H, (int(cy_i.max()) + 1) * CELL + margin)
        clusters.append({"cid": cid, "bbox": (x0, x1, y0, y1), "area": int(areas[cid])})

    cx = np.floor(xs / CELL).astype(int)
    cy = np.floor(ys / CELL).astype(int)
    ok = (cx >= 0) & (cx < W // CELL) & (cy >= 0) & (cy < H // CELL)

    if clusters:
        v1_ids = [c["cid"] for c in clusters]
        pred_v1[ok] = np.isin(lab, v1_ids)[cy[ok], cx[ok]]

    stationary = False
    if v_cam_override is None and imu_ts is not None and cal_w is not None and raw_acc is not None:
        stationary = imu_is_stationary(imu_ts, cal_w, raw_acc, tc)

    pts = None
    ts_res = None
    if pe is not None:
        pts = build_polarity_time_surfaces(xs, ys, te, pe, tc, wlen=wlen, W=W, H=H, blur_r=2)
        ts_res = pts[0] if pts[0] is not None else pts[1]
        has_ts = (pts[0] is not None) or (pts[1] is not None)
    else:
        ts_res = build_time_surface(xs, ys, te, tc, wlen=wlen, W=W, H=H, blur_r=2)
        has_ts = ts_res is not None

    if v_cam_override is not None:
        v_dir = np.asarray(v_cam_override, dtype=np.float64)
        foe = {
            "v_dir": v_dir,
            "v_dir_raw": v_dir,
            "valid": float(np.linalg.norm(v_dir)) >= 0.05,
            "inlier_frac": 1.0,
            "tile_coverage": 1.0,
            "n_vectors": 0,
            "time_surface": ts_res,
            "polarity_time_surfaces": pts,
        }
    elif stationary or not has_ts:
        foe = {
            "v_dir": np.zeros(3, dtype=np.float64),
            "v_dir_raw": np.zeros(3, dtype=np.float64),
            "valid": False,
            "inlier_frac": 0.0,
            "tile_coverage": 0.0,
            "n_vectors": 0,
            "time_surface": ts_res,
            "polarity_time_surfaces": pts,
        }
    elif pts is not None:
        foe = estimate_foe_normal_flow(
            xs, ys, te, tc, intr, wlen=wlen, W=W, H=H, polarity_time_surfaces=pts
        )
    else:
        foe = estimate_foe_normal_flow(
            xs, ys, te, tc, intr, wlen=wlen, W=W, H=H, time_surface=ts_res
        )

    if foe["valid"] and has_ts and clusters:
        if pts is not None:
            T_on, V_on = pts[0] if pts[0] is not None else (None, None)
            T_off, V_off = pts[1] if pts[1] is not None else (None, None)
            kept = filter_clusters_normal_flow(
                clusters, T_on, V_on, foe["v_dir"], intr,
                min_viol_frac=min_viol_frac, max_mean_dot=max_mean_dot,
                T_off=T_off, valid_off=V_off,
            )
        else:
            kept = filter_clusters_normal_flow(
                clusters, ts_res[0], ts_res[1], foe["v_dir"], intr,
                min_viol_frac=min_viol_frac, max_mean_dot=max_mean_dot,
            )
        if kept:
            pred_v2[ok] = np.isin(lab, [c["cid"] for c in kept])[cy[ok], cx[ok]]
        n_cl_v2 = len(kept)
    else:
        for c in clusters:
            c["is_imo"] = True
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            c["nf_vectors"] = 0
        pred_v2 = pred_v1.copy()
        n_cl_v2 = len(clusters)

    return {
        "pred_v1": pred_v1,
        "pred_v2": pred_v2,
        "n_clusters_v1": len(clusters),
        "n_clusters_v2": n_cl_v2,
        "clusters": clusters,
        "foe": foe,
        "time_surface": ts_res,
        "polarity_time_surfaces": pts,
        "stationary": stationary,
    }
