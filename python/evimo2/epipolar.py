"""Moduł geometrii epipolarnej, autonomicznej estymacji FOE i filtracji Normal Flow Cheirality (Moduł II).

W pełni autonomiczna implementacja bez udziału Ground Truth / Vicon (fundament: Fermüller & Aloimonos IJCV 1995,
Benosman et al. TNNLS 2014; kontekst/inspiracja: Ren et al. ECCV 2024, Hua, Yuan & Fermüller arXiv:2507.14500, 2025):
  1. Bramka stacjonarności ZUPT z wbudowanego IMU (ochrona przed object hijacking w spoczynku).
  2. Znormalizowana powierzchnia średniego czasu zdarzeń T_norm = (t - t_c) / wlen w pół-rozdzielczości
     (niezmiennicza względem długości okna adaptacyjnego Dual-Trigger: 10 ms .. 40 ms).
  3. Autonomiczna estymacja kierunku translacji kamery v_hat in S^2 (FOE) metodą równoważonego
     w 48 makrokafelkach głosowania cheiralnego po wektorach przepływu normalnego grad(T_norm).
  4. Filtracja klastrów kandydatów prawem cheiralności przepływu normalnego (odporna na Problem Apertury).
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from .detector import CELL, adaptive_blur_radius, box_blur, label_cc, residual_map
from .kinematics import dilate
from .rotcomp import integrate_delta_rotation


@dataclass
class BackgroundFlowStats:
    """Zmierzony rozkład statystyczny przepływu normalnego tła w bieżącym oknie (adaptacyjne progi + strefa FOE)."""
    valid: bool = False
    mu_dot: float = 0.6366
    sigma_dot: float = 0.3077
    p_viol: float = 0.05
    foe_unc_deg: float = 8.0


@dataclass
class FoeSmootherParams:
    """Parametry czasowego wygładzania FOE na sferze S^2 z kompensacją obrotu IMU (dR = R_curr^T R_prev)."""
    alpha_min: float = 0.35
    alpha_max: float = 0.75
    inlier_low: float = 0.72
    inlier_high: float = 0.95
    ref_dt_s: float = 0.040
    max_dt_s: float = 0.25
    reset_angle_deg: float = 55.0
    max_coast_windows: int = 0
    coast_min_inlier_frac: float = 0.68
    coast_min_tile_coverage: float = 0.50


@dataclass
class FoePrediction:
    """Predykcja FOE obróconego macierzą dR z IMU do bieżącego układu kamery."""
    has_pred: bool = False
    v_pred: Optional[np.ndarray] = None
    dt: float = 0.0


@dataclass
class TrackPrior:
    """Predykcja potwierdzonego tracka z Modułu III (DVS-SORT) przekazywana do Modułu II (pętla M3 -> M2)."""
    track_id: int
    cx: float
    cy: float
    x0: float
    y0: float
    w: float
    h: float
    hits: int = 0
    epipolar_hits: int = 0
    consec_rescues: int = 0


def slerp_s2(v0: np.ndarray, v1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodezyjna interpolacja sferyczna (SLERP) dwóch wektorów jednostkowych na sferze S^2."""
    u0 = np.asarray(v0, dtype=np.float64)
    u1 = np.asarray(v1, dtype=np.float64)
    c = max(-1.0, min(1.0, float(np.dot(u0, u1))))
    omega = math.acos(c)
    if omega < 1e-6:
        v = u0 * (1.0 - alpha) + u1 * alpha
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-12 else u1.copy()
    sin_o = math.sin(omega)
    s0 = math.sin((1.0 - alpha) * omega) / sin_o
    s1 = math.sin(alpha * omega) / sin_o
    v = u0 * s0 + u1 * s1
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else u1.copy()


def _epipolar_bbox_iou(
    x1: float, y1: float, w1: float, h1: float,
    x2: float, y2: float, w2: float, h2: float,
) -> float:
    xA = max(x1, x2)
    yA = max(y1, y2)
    xB = min(x1 + w1, x2 + w2)
    yB = min(y1 + h1, y2 + h2)
    iw = max(0.0, xB - xA)
    ih = max(0.0, yB - yA)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    uni = w1 * h1 + w2 * h2 - inter
    return inter / max(uni, 1e-9)


class FoeTemporalSmoother:
    """Stanowy filtr czasowy kierunku FOE na sferze S^2 z kompensacją rotacji IMU między oknami.

    100% zgodności numerycznej z `evimo2::FoeTemporalSmoother` w `cpp/include/epipolar.hpp`.
    """

    def __init__(self, params: Optional[FoeSmootherParams] = None):
        self.params = params if params is not None else FoeSmootherParams()
        self._has_state: bool = False
        self._v_smooth: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_t: float = 0.0
        self._coast_count: int = 0

    def reset(self) -> None:
        self._has_state = False
        self._v_smooth = np.zeros(3, dtype=np.float64)
        self._last_t = 0.0
        self._coast_count = 0

    @property
    def has_state(self) -> bool:
        return self._has_state

    @property
    def v_smooth(self) -> np.ndarray:
        return self._v_smooth.copy()

    @property
    def coast_count(self) -> int:
        return self._coast_count

    def predict(
        self,
        t_curr: float,
        cal_ts: Optional[np.ndarray] = None,
        cal_w: Optional[np.ndarray] = None,
        lag_s: float = 0.0,
        dR_override: Optional[np.ndarray] = None,
    ) -> FoePrediction:
        """Przewiduje kierunek FOE w bieżącym układzie kamery: v_pred = normalize(dR * v_prev) (niemutujące)."""
        if not self._has_state:
            return FoePrediction(has_pred=False, v_pred=None, dt=0.0)
        raw_dt = float(t_curr - self._last_t)
        if raw_dt <= 0.0 or raw_dt > self.params.max_dt_s:
            return FoePrediction(has_pred=False, v_pred=None, dt=raw_dt)
        if dR_override is not None:
            dR = np.asarray(dR_override, dtype=np.float64)
        elif cal_ts is not None and cal_w is not None and len(cal_ts) > 0:
            dR = integrate_delta_rotation(self._last_t, t_curr, cal_ts, cal_w, lag_s)
        else:
            dR = np.eye(3, dtype=np.float64)
        vp = dR @ self._v_smooth
        n = float(np.linalg.norm(vp))
        if n <= 1e-12:
            return FoePrediction(has_pred=False, v_pred=None, dt=raw_dt)
        return FoePrediction(has_pred=True, v_pred=vp / n, dt=raw_dt)

    def preview(self, obs: Dict[str, Any], pred: FoePrediction) -> Dict[str, Any]:
        """Podgląd wygładzonego/podtrzymanego FOE bez mutacji stanu (przed 2. przebiegiem JointSeg)."""
        p = self.params
        out = dict(obs)
        out["v_dir"] = np.asarray(obs["v_dir"], dtype=np.float64).copy()
        out["smoothed"] = False
        out["coasted"] = False

        if obs["valid"]:
            if pred.has_pred and pred.v_pred is not None:
                c = max(-1.0, min(1.0, float(np.dot(pred.v_pred, out["v_dir"]))))
                ang_deg = math.acos(c) * (180.0 / math.pi)
                if ang_deg <= p.reset_angle_deg:
                    denom = max(p.inlier_high - p.inlier_low, 1e-6)
                    conf = max(0.0, min(1.0, (float(obs["inlier_frac"]) - p.inlier_low) / denom))
                    alpha_base = p.alpha_min + (p.alpha_max - p.alpha_min) * conf
                    dt_ratio = max(0.1, min(4.0, pred.dt / max(p.ref_dt_s, 1e-4)))
                    alpha = 1.0 - math.pow(1.0 - alpha_base, dt_ratio)
                    out["v_dir"] = slerp_s2(pred.v_pred, out["v_dir"], alpha)
                    out["smoothed"] = True
            return out

        if (
            pred.has_pred
            and pred.v_pred is not None
            and self._coast_count < p.max_coast_windows
            and int(obs.get("n_vectors", 0)) >= 30
            and float(obs.get("tile_coverage", 0.0)) >= p.coast_min_tile_coverage
            and float(obs.get("prior_inlier_frac", 0.0)) >= p.coast_min_inlier_frac
        ):
            out["v_dir"] = pred.v_pred.copy()
            out["valid"] = True
            out["smoothed"] = True
            out["coasted"] = True
            return out

        out["v_dir"] = np.zeros(3, dtype=np.float64)
        out["valid"] = False
        return out

    def update(
        self,
        est: Dict[str, Any],
        t_curr: float,
        pred: FoePrediction,
        is_stationary: bool = False,
    ) -> Dict[str, Any]:
        """Zatwierdza pojedynczą aktualizację stanu na okno czasowe i zwraca zaktualizowany słownik FOE."""
        if is_stationary:
            self.reset()
            out = dict(est)
            out["valid"] = False
            out["v_dir"] = np.zeros(3, dtype=np.float64)
            out["smoothed"] = False
            out["coasted"] = False
            return out

        out = self.preview(est, pred)
        if est["valid"]:
            self._v_smooth = out["v_dir"].copy()
            self._has_state = True
            self._last_t = float(t_curr)
            self._coast_count = 0
        elif out["coasted"]:
            self._v_smooth = out["v_dir"].copy()
            self._has_state = True
            self._last_t = float(t_curr)
            self._coast_count += 1
        else:
            self.reset()
        return out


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
_BORDER_TILE_IDX = np.array([t for t in range(48) if (t // 8 in (0, 5)) or (t % 8 in (0, 7))], dtype=np.int32)


def imu_is_stationary(
    imu_ts: np.ndarray,
    cal_w: np.ndarray,
    raw_acc: np.ndarray,
    tc: float,
    half_win_s: float = 0.10,
    w_thr: float = 0.04,
    acc_std_thr: float = 0.07,
    glrt_gamma: float = 2.5,
) -> bool:
    """Bramka stacjonarności ZUPT oparta o sumę detektorów MV + ARE (Skog et al., IEEE TBME 2010).

    Wyznacza znormalizowaną, odporną na bias i błąd skali grawitacji statystykę MV + ARE:
        T_MV_ARE = (1/W) * sum_k ( ||a_k - a_bar||^2 / sigma_a^2 + ||w_k||^2 / sigma_w^2 ) < gamma
    gdzie sigma_a = acc_std_thr (0.07 m/s^2), sigma_w = w_thr (0.04 rad/s), a próg gamma = 2.5
    wyznaczono na zbiorze DEV-10. W odróżnieniu od SHOE/GLRT (który porównuje a_k z g*a_bar/||a_bar||),
    wariant MV (||a_k - a_bar||^2) nie zakłada dokładnej kalibracji skali |g|, a jednocześnie
    wykrywa 3D przechyły wektora grawitacji oraz energię obrotu ||w_k||^2 (ARE).

    Uwaga: w połączeniu z `visual_motion_overrides_zupt` (hybrydowe Visual-Inertial ZUPT)
    rozróżnia fizyczny spoczynek od translacji ze stałą prędkością (v = const, w ≈ 0, a ≈ g).
    """
    m = (imu_ts >= tc - half_win_s) & (imu_ts <= tc + half_win_s)
    if int(m.sum()) < 5:
        return False
    wm = np.asarray(cal_w[m], dtype=np.float64)
    am = np.asarray(raw_acc[m], dtype=np.float64)
    a_bar = np.mean(am, axis=0)
    da = am - a_bar
    inv_sa2 = 1.0 / max(acc_std_thr * acc_std_thr, 1e-12)
    inv_sw2 = 1.0 / max(w_thr * w_thr, 1e-12)
    t_glrt = float(np.mean(np.sum(da * da, axis=1) * inv_sa2 + np.sum(wm * wm, axis=1) * inv_sw2))
    return t_glrt < glrt_gamma


def visual_motion_overrides_zupt(
    foe: Dict[str, Any],
    min_tile_cov: float = 0.72,
    min_border_cov: float = 0.625,
    min_inlier: float = 0.80,
    min_med_grad_t: float = 0.022,
) -> bool:
    """Wizualne nadpisanie bramki ZUPT (naprawa luki W1: stała prędkość translacji v=const, w≈0, a≈g).

    Zwraca True WYŁĄCZNIE wtedy, gdy obraz wykazuje silny, pełnokadrowy, brzegowo spójny przepływ
    globalny tła (nie lokalny obiekt IMO ani płaskie migotanie T≈0), więc kamera na pewno się transluje.
    """
    return bool(
        foe.get("valid", False)
        and (float(foe.get("tile_coverage", 0.0)) >= min_tile_cov)
        and (float(foe.get("border_tile_coverage", 0.0)) >= min_border_cov)
        and (float(foe.get("inlier_frac", 0.0)) >= min_inlier)
        and (float(foe.get("median_grad_t", 0.0)) >= min_med_grad_t)
    )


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

    Separacja kanałów polaryzacji (Benosman TNNLS 2014; Gallego TPAMI 2022; Hua et al., arXiv 2025)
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


def _solve_l2_svm_max_margin(
    Q: np.ndarray,
    weights: np.ndarray,
    C: float = 20.0,
    w_init: Optional[np.ndarray] = None,
    max_newton: int = 12,
) -> np.ndarray:
    """Primal L2-SVM bez wyrazu wolnego (Yuan et al., ICCV 2025 — Positive Depth Constraint):
        min_w  0.5 * ||w||^2 + C * sum_i alpha_i * max(0, 1 - q_i^T w)^2
    Rozwiązywany dokładną metodą Newtona 3x3 z zamkniętą inwersją kofaktorową (0 zależności, 100% parytetu z C++17).
    """
    n = Q.shape[0]
    w_sum = float(np.sum(weights))
    if n == 0 or w_sum <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    alpha = weights * (1.0 / w_sum)

    if w_init is not None:
        wx, wy, wz = float(w_init[0]), float(w_init[1]), float(w_init[2])
    else:
        w0 = np.sum(alpha[:, None] * Q, axis=0)
        wn = math.sqrt(float(w0[0] * w0[0] + w0[1] * w0[1] + w0[2] * w0[2]))
        if wn > 1e-9:
            wx, wy, wz = float(w0[0]) / wn, float(w0[1]) / wn, float(w0[2]) / wn
        else:
            wx, wy, wz = 0.0, 0.0, 1.0

    qx, qy, qz = Q[:, 0], Q[:, 1], Q[:, 2]
    two_C = 2.0 * float(C)

    for _ in range(max_newton):
        margins = 1.0 - (qx * wx + qy * wy + qz * wz)
        act = margins > 0.0
        if not act.any():
            break
        qxa, qya, qza = qx[act], qy[act], qz[act]
        aa = alpha[act]
        ma = margins[act]
        am = aa * ma

        g0 = wx - two_C * float(np.sum(am * qxa))
        g1 = wy - two_C * float(np.sum(am * qya))
        g2 = wz - two_C * float(np.sum(am * qza))

        h00 = 1.0 + two_C * float(np.sum(aa * qxa * qxa))
        h01 = two_C * float(np.sum(aa * qxa * qya))
        h02 = two_C * float(np.sum(aa * qxa * qza))
        h11 = 1.0 + two_C * float(np.sum(aa * qya * qya))
        h12 = two_C * float(np.sum(aa * qya * qza))
        h22 = 1.0 + two_C * float(np.sum(aa * qza * qza))

        c00 = h11 * h22 - h12 * h12
        c01 = h02 * h12 - h01 * h22
        c02 = h01 * h12 - h02 * h11
        c11 = h00 * h22 - h02 * h02
        c12 = h01 * h02 - h00 * h12
        c22 = h00 * h11 - h01 * h01
        det = h00 * c00 + h01 * c01 + h02 * c02
        if det <= 1e-18:
            break
        inv_det = 1.0 / det
        sx = -(c00 * g0 + c01 * g1 + c02 * g2) * inv_det
        sy = -(c01 * g0 + c11 * g1 + c12 * g2) * inv_det
        sz = -(c02 * g0 + c12 * g1 + c22 * g2) * inv_det

        g_dot_s = g0 * sx + g1 * sy + g2 * sz
        if g_dot_s >= -1e-12:
            break
        f0 = 0.5 * (wx * wx + wy * wy + wz * wz) + C * float(np.sum(aa * ma * ma))

        step_t = 1.0
        accepted = False
        for _ls in range(8):
            tx = wx + step_t * sx
            ty = wy + step_t * sy
            tz = wz + step_t * sz
            mt = np.maximum(0.0, 1.0 - (qx * tx + qy * ty + qz * tz))
            ft = 0.5 * (tx * tx + ty * ty + tz * tz) + C * float(np.sum(alpha * mt * mt))
            if ft <= f0 + 1e-4 * step_t * g_dot_s:
                wx, wy, wz = tx, ty, tz
                accepted = True
                break
            step_t *= 0.5
        if not accepted:
            break
        if math.sqrt((step_t * sx) ** 2 + (step_t * sy) ** 2 + (step_t * sz) ** 2) < 1e-7:
            break

    nrm = math.sqrt(wx * wx + wy * wy + wz * wz)
    if nrm > 1e-12:
        return np.array([wx / nrm, wy / nrm, wz / nrm], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _extract_nf_samples(
    T: np.ndarray,
    valid: np.ndarray,
    stride: int,
    min_grad_t: float,
    use_sobel_planarity: bool = True,
    max_curv_ratio: float = 0.5,
    use_benosman_plane: bool = True,
    min_plane_r2: float = 0.80,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Ekstrahuje wektory jednostkowe przepływu normalnego z pojedynczej powierzchni czasu T_norm.

    Domyślnie (`use_benosman_plane=True`, Benosman et al., IEEE TNNLS 2014):
      - pełne wsparcie 3x3 (eliminacja krawędzi okluzji przy pustych pikselach),
      - dokładne dopasowanie lokalnej płaszczyzny OLS t(dx,dy) = p_x*dx + p_y*dy + t_0 w formie zamkniętej,
      - bezpierwiastkowy statystyczny test planarności R^2 = 6*(p_x^2 + p_y^2) / SST >= min_plane_r2.
    Opcjonalnie zachowuje tryb legacy (`use_benosman_plane=False`): Sobel 3x3 + norma Hesjanu lub różnica centralna.
    """
    Hs, Ws = T.shape
    gy, gx = np.meshgrid(np.arange(4, Hs - 4, stride), np.arange(4, Ws - 4, stride), indexing="ij")
    gy, gx = gy.ravel(), gx.ravel()

    if use_benosman_plane:
        v_ok = (
            valid[gy, gx]
            & valid[gy - 1, gx - 1] & valid[gy - 1, gx] & valid[gy - 1, gx + 1]
            & valid[gy, gx - 1]                         & valid[gy, gx + 1]
            & valid[gy + 1, gx - 1] & valid[gy + 1, gx] & valid[gy + 1, gx + 1]
        )
        gy, gx = gy[v_ok], gx[v_ok]
        if len(gx) == 0:
            return None

        t00 = T[gy - 1, gx - 1].astype(np.float64); t01 = T[gy - 1, gx].astype(np.float64); t02 = T[gy - 1, gx + 1].astype(np.float64)
        t10 = T[gy, gx - 1].astype(np.float64);     t11 = T[gy, gx].astype(np.float64);     t12 = T[gy, gx + 1].astype(np.float64)
        t20 = T[gy + 1, gx - 1].astype(np.float64); t21 = T[gy + 1, gx].astype(np.float64); t22 = T[gy + 1, gx + 1].astype(np.float64)

        dTx = ((t02 + t12 + t22) - (t00 + t10 + t20)) * (1.0 / 6.0)
        dTy = ((t20 + t21 + t22) - (t00 + t01 + t02)) * (1.0 / 6.0)
        gn2 = dTx * dTx + dTy * dTy
        keep = gn2 > (float(min_grad_t) * float(min_grad_t))
        if min_plane_r2 > 0.0:
            s1 = t00 + t01 + t02 + t10 + t11 + t12 + t20 + t21 + t22
            s2 = t00 * t00 + t01 * t01 + t02 * t02 + t10 * t10 + t11 * t11 + t12 * t12 + t20 * t20 + t21 * t21 + t22 * t22
            sst = np.maximum(s2 - (s1 * s1) * (1.0 / 9.0), 1e-12)
            keep = keep & (6.0 * gn2 >= float(min_plane_r2) * sst)
        if not keep.any():
            return None
        gnorm = np.sqrt(gn2[keep])
        gx_f = (gx[keep].astype(np.float64) + 0.5) * 2.0
        gy_f = (gy[keep].astype(np.float64) + 0.5) * 2.0
        nx = (dTx[keep] / gnorm).astype(np.float64)
        ny = (dTy[keep] / gnorm).astype(np.float64)
        return gx_f, gy_f, nx, ny, gnorm.astype(np.float64)

    if not use_sobel_planarity:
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
    else:
        v_ok = (
            valid[gy, gx]
            & valid[gy - 1, gx - 1] & valid[gy - 1, gx] & valid[gy - 1, gx + 1]
            & valid[gy, gx - 1]                         & valid[gy, gx + 1]
            & valid[gy + 1, gx - 1] & valid[gy + 1, gx] & valid[gy + 1, gx + 1]
        )
        gy, gx = gy[v_ok], gx[v_ok]
        if len(gx) == 0:
            return None

        t_tl = T[gy - 1, gx - 1]; t_tc = T[gy - 1, gx]; t_tr = T[gy - 1, gx + 1]
        t_ml = T[gy, gx - 1];     t_mc = T[gy, gx];     t_mr = T[gy, gx + 1]
        t_bl = T[gy + 1, gx - 1]; t_bc = T[gy + 1, gx]; t_br = T[gy + 1, gx + 1]

        dTx = 0.125 * ((t_tr + 2.0 * t_mr + t_br) - (t_tl + 2.0 * t_ml + t_bl))
        dTy = 0.125 * ((t_bl + 2.0 * t_bc + t_br) - (t_tl + 2.0 * t_tc + t_tr))
        gnorm = np.hypot(dTx, dTy)
        keep = gnorm > min_grad_t

        if max_curv_ratio > 0.0:
            txx = t_ml - 2.0 * t_mc + t_mr
            tyy = t_tc - 2.0 * t_mc + t_bc
            txy = 0.25 * (t_br - t_bl - t_tr + t_tl)
            h_norm = np.sqrt(txx * txx + 2.0 * txy * txy + tyy * tyy)
            keep = keep & (h_norm <= max_curv_ratio * gnorm)

    if not keep.any():
        return None

    gx_f = (gx[keep].astype(np.float64) + 0.5) * 2.0
    gy_f = (gy[keep].astype(np.float64) + 0.5) * 2.0
    nx = (dTx[keep] / gnorm[keep]).astype(np.float64)
    ny = (dTy[keep] / gnorm[keep]).astype(np.float64)
    gn_out = gnorm[keep].astype(np.float64)
    return gx_f, gy_f, nx, ny, gn_out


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
    min_border_coverage: float = 0.35,
    min_median_grad_t: float = 0.015,
    min_inlier_frac: float = 0.72,
    time_surface: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    pe: Optional[np.ndarray] = None,
    polarity_time_surfaces: Optional[
        Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]]]
    ] = None,
    irls_iters: int = 2,
    irls_deadzone: float = 0.25,
    irls_scale: float = 0.35,
    exclude_grid: Optional[np.ndarray] = None,
    use_sobel_planarity: bool = True,
    max_curv_ratio: float = 0.5,
    use_benosman_plane: bool = True,
    min_plane_r2: float = 0.80,
    use_max_margin_svm: bool = True,
    svm_C: float = 20.0,
    svm_max_newton: int = 12,
    v_prior: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Autonomiczna estymacja kierunku translacji kamery v_hat in S^2 (FOE) ze zdarzeń po SO(3).

    W pełni bez udziału Ground Truth / Vicon (Fermüller & Aloimonos IJCV 1995; Ren et al. ECCV 2024; insp. Hua et al., arXiv:2507.14500, 2025):
      - Dwukanałowe powierzchnie czasu ON/OFF (`polarity_time_surfaces` lub `pe`).
      - Równoważenie w 48 makrokafelkach (ochrona przed IMO hijacking).
      - Iteracyjne tłumienie outlierów metodą Cauchy-IRLS ze strefą martwą chroniącą brzeg stożka
        cheiralności (`irls_iters`, `irls_deadzone`, `irls_scale`).
      - Opcjonalna maska wykluczenia `exclude_grid` (H//CELL x W//CELL) dla 2. przebiegu Joint Segmentation.
      - Opcjonalny prior czasowy `v_prior` (kandydat #321 w przeszukiwaniu globalnym + ocena coastingu).
    """
    empty = {
        "v_dir": np.zeros(3, dtype=np.float64),
        "v_dir_raw": np.zeros(3, dtype=np.float64),
        "valid": False,
        "inlier_frac": 0.0,
        "prior_inlier_frac": 0.0,
        "tile_coverage": 0.0,
        "border_tile_coverage": 0.0,
        "median_grad_t": 0.0,
        "n_vectors": 0,
        "irls_steps_done": 0,
        "joint_refined": False,
        "smoothed": False,
        "coasted": False,
        "n_track_rescued": 0,
        "bg_stats": BackgroundFlowStats(),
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

    gxs, gys, nxs, nys, gns = [], [], [], [], []
    for T, valid in surfaces:
        ext = _extract_nf_samples(
            T, valid, stride=stride, min_grad_t=min_grad_t,
            use_sobel_planarity=use_sobel_planarity, max_curv_ratio=max_curv_ratio,
            use_benosman_plane=use_benosman_plane, min_plane_r2=min_plane_r2,
        )
        if ext is not None:
            gxs.append(ext[0])
            gys.append(ext[1])
            nxs.append(ext[2])
            nys.append(ext[3])
            gns.append(ext[4])

    if not gxs:
        return empty

    gx_f = np.concatenate(gxs)
    gy_f = np.concatenate(gys)
    nx = np.concatenate(nxs)
    ny = np.concatenate(nys)
    gn_all = np.concatenate(gns)

    if exclude_grid is not None:
        Hg, Wg = exclude_grid.shape
        cx_i = np.clip((gx_f // CELL).astype(np.int32), 0, Wg - 1)
        cy_i = np.clip((gy_f // CELL).astype(np.int32), 0, Hg - 1)
        keep_bg = ~exclude_grid[cy_i, cx_i]
        gx_f, gy_f, nx, ny, gn_all = gx_f[keep_bg], gy_f[keep_bg], nx[keep_bg], ny[keep_bg], gn_all[keep_bg]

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
    border_active = int((tile_counts[_BORDER_TILE_IDX] >= 3).sum())
    border_tile_coverage = border_active / 24.0
    median_grad_t = float(np.median(gn_all))
    w_base = 1.0 / np.maximum(tile_counts[tid], 1).astype(np.float64)

    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    xn = (gx_f - cx) / fx
    yn = (gy_f - cy) / fy

    def eval_cands(cands: np.ndarray, weights: np.ndarray) -> np.ndarray:
        ud = fx * (-cands[:, 0:1] + xn[None, :] * cands[:, 2:3])
        vd = fy * (-cands[:, 1:2] + yn[None, :] * cands[:, 2:3])
        en = np.hypot(ud, vd) + 1e-9
        dots = (ud / en) * nx[None, :] + (vd / en) * ny[None, :]
        score_pt = np.where(dots >= 0.0, dots, 2.0 * np.maximum(dots, -0.5))
        return np.sum(weights[None, :] * score_pt, axis=1)

    def refine_tangent(v_init: np.ndarray, weights: np.ndarray, step0: float, n_steps: int) -> np.ndarray:
        vb = v_init.copy()
        step = step0
        for _ in range(n_steps):
            ref = np.array([1.0, 0.0, 0.0]) if abs(vb[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(vb, ref)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(vb, t1)
            local = []
            for a in (-step, 0.0, step):
                for b in (-step, 0.0, step):
                    vc = vb + a * t1 + b * t2
                    vc /= np.linalg.norm(vc)
                    local.append(vc)
            local_arr = np.array(local, dtype=np.float64)
            vb = local_arr[int(np.argmax(eval_cands(local_arr, weights)))]
            step *= 0.45
        return vb

    vp_unit: Optional[np.ndarray] = None
    if v_prior is not None:
        vp_raw = np.asarray(v_prior, dtype=np.float64)
        vp_norm = float(np.linalg.norm(vp_raw))
        if vp_norm > 0.5:
            vp_unit = vp_raw / vp_norm

    irls_done = 0
    inv_scale = 1.0 / max(float(irls_scale), 1e-6)

    if use_max_margin_svm:
        # SOTA #3 (Yuan et al., ICCV 2025): Primal L2-SVM 3x3 Newton na warunku dodatniej głębokości q_i^T v > 0 + Cauchy-IRLS
        q0 = -fx * nx
        q1 = -fy * ny
        q2 = fx * xn * nx + fy * yn * ny
        qn = np.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
        qn = np.maximum(qn, 1e-12)
        Q_unit = np.column_stack([q0 / qn, q1 / qn, q2 / qn])

        v_best = _solve_l2_svm_max_margin(Q_unit, w_base, C=svm_C, w_init=None, max_newton=svm_max_newton)
        for _ in range(max(int(irls_iters), 0)):
            ud = fx * (-v_best[0] + xn * v_best[2])
            vd = fy * (-v_best[1] + yn * v_best[2])
            en = np.hypot(ud, vd) + 1e-9
            dots = (ud / en) * nx + (vd / en) * ny

            excess = np.maximum(0.0, -dots - irls_deadzone)
            r_w = 1.0 / (1.0 + (excess * inv_scale) ** 2)
            w_irls = w_base * r_w
            v_new = _solve_l2_svm_max_margin(Q_unit, w_irls, C=svm_C, w_init=v_best, max_newton=svm_max_newton)
            irls_done += 1
            cos_chg = float(np.dot(v_best, v_new))
            v_best = v_new
            if cos_chg > 0.9999985:  # zbieżność < 0.1 deg
                break
    else:
        # Tryb legacy: globalna siatka Fibonacciego 320 pkt (+ opcjonalny prior czasowy v_prior) + Cauchy-IRLS
        scores0 = eval_cands(_SPHERE_CANDS, w_base)
        best_i = int(np.argmax(scores0))
        best_sc = float(scores0[best_i])
        v_best = _SPHERE_CANDS[best_i].copy()
        if vp_unit is not None:
            sc_p = float(eval_cands(vp_unit[None, :], w_base)[0])
            if sc_p > best_sc:
                best_sc = sc_p
                v_best = vp_unit.copy()
        v_best = refine_tangent(v_best, w_base, 0.12, 3)

        for _ in range(max(int(irls_iters), 0)):
            ud = fx * (-v_best[0] + xn * v_best[2])
            vd = fy * (-v_best[1] + yn * v_best[2])
            en = np.hypot(ud, vd) + 1e-9
            dots = (ud / en) * nx + (vd / en) * ny

            excess = np.maximum(0.0, -dots - irls_deadzone)
            r_w = 1.0 / (1.0 + (excess * inv_scale) ** 2)
            w_irls = w_base * r_w
            v_new = refine_tangent(v_best, w_irls, 0.10, 3)
            irls_done += 1
            cos_chg = float(np.dot(v_best, v_new))
            v_best = v_new
            if cos_chg > 0.9999985:  # zbieżność < 0.1 deg
                break

    # Ocena wiarygodności ZAWSZE na pierwotnych wagach kafelkowych w_base (brak sztucznego zawyżania)
    total_w = float(np.sum(w_base))
    ud = fx * (-v_best[0] + xn * v_best[2])
    vd = fy * (-v_best[1] + yn * v_best[2])
    en = np.hypot(ud, vd) + 1e-9
    dots = (ud / en) * nx + (vd / en) * ny
    inlier_frac = float(np.sum(w_base * (dots > 0.0)) / total_w) if total_w > 1e-12 else 0.0

    # Bezstronna ocena zgodności priora czasowego (do bezpiecznego coastingu)
    prior_inlier_frac = 0.0
    if vp_unit is not None and total_w > 1e-12:
        udp = fx * (-vp_unit[0] + xn * vp_unit[2])
        vdp = fy * (-vp_unit[1] + yn * vp_unit[2])
        enp = np.hypot(udp, vdp) + 1e-9
        dotsp = (udp / enp) * nx + (vdp / enp) * ny
        prior_inlier_frac = float(np.sum(w_base * (dotsp > 0.0)) / total_w)

    is_valid = (
        (tile_coverage >= min_tile_coverage)
        and (border_tile_coverage >= min_border_coverage)
        and (median_grad_t >= min_median_grad_t)
        and (inlier_frac >= min_inlier_frac)
    )

    # Statystyka rozkładu tła w bieżącym oknie (adaptacyjne progi + strefa niepewności wokół FOE)
    bg_stats = BackgroundFlowStats()
    if is_valid and n_vec > 0:
        conf = max(0.0, min(1.0, (inlier_frac - 0.72) / 0.23))
        foe_unc_deg = 5.0 + (15.0 - 5.0) * (1.0 - conf)
        sin_dfoe = math.sin(math.radians(foe_unc_deg))

        r_inv = 1.0 / np.sqrt(xn * xn + yn * yn + 1.0)
        rx, ry, rz = xn * r_inv, yn * r_inv, r_inv
        cx_v = ry * v_best[2] - rz * v_best[1]
        cy_v = rz * v_best[0] - rx * v_best[2]
        cz_v = rx * v_best[1] - ry * v_best[0]
        sin_psi = np.sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v)

        sin_dphi = np.minimum(1.0, sin_dfoe / np.maximum(sin_psi, 1e-6))
        rel = np.sqrt(np.maximum(0.0, 1.0 - sin_dphi * sin_dphi))

        exc_b = np.maximum(0.0, -dots - irls_deadzone)
        rw_b = 1.0 / (1.0 + (exc_b * inv_scale) ** 2)
        w_eff = w_base * rw_b * rel
        w_sum = float(np.sum(w_eff))
        if w_sum > 1e-9:
            neg_m_b = -np.maximum(0.05, 0.6 * sin_dphi)
            viol_w = float(np.sum(w_eff * (dots < neg_m_b)))
            bg_m = dots >= -0.25
            wm = w_eff * bg_m
            wm_sum = float(np.sum(wm))
            mu_bg = 0.6366
            sig_bg = 0.3077
            if wm_sum > 1e-9:
                mu_bg = float(np.sum(wm * dots) / wm_sum)
                var_bg = float(np.sum(wm * (dots - mu_bg) ** 2) / wm_sum)
                sig_bg = math.sqrt(max(var_bg, 1e-4))
            bg_stats = BackgroundFlowStats(
                valid=True,
                mu_dot=max(0.45, min(0.78, mu_bg)),
                sigma_dot=max(0.18, min(0.42, sig_bg)),
                p_viol=max(0.02, min(0.22, viol_w / w_sum)),
                foe_unc_deg=foe_unc_deg,
            )

    return {
        "v_dir": v_best if is_valid else np.zeros(3, dtype=np.float64),
        "v_dir_raw": v_best,
        "valid": is_valid,
        "inlier_frac": inlier_frac,
        "prior_inlier_frac": prior_inlier_frac,
        "tile_coverage": tile_coverage,
        "border_tile_coverage": border_tile_coverage,
        "median_grad_t": median_grad_t,
        "n_vectors": n_vec,
        "irls_steps_done": irls_done,
        "joint_refined": exclude_grid is not None and is_valid,
        "smoothed": False,
        "coasted": False,
        "n_track_rescued": 0,
        "bg_stats": bg_stats,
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
    half_mask: Optional[np.ndarray] = None,
    use_sobel_planarity: bool = True,
    max_curv_ratio: float = 1.0,
    use_benosman_plane: bool = True,
    min_plane_r2: float = 0.65,
    sin_dfoe: float = 0.0,
    foe_margin_scale: float = 0.6,
    use_foe_zone: bool = False,
) -> Tuple[float, float, float, int]:
    """Akumuluje (sum_dot, sum_viol, sum_w, n_vec) wewnątrz klastra z opcjonalną strefą niepewności FOE."""
    Hs, Ws = T.shape
    hx0 = max(1, x0 // 2)
    hx1 = min(Ws - 1, (x1 + 1) // 2)
    hy0 = max(1, y0 // 2)
    hy1 = min(Hs - 1, (y1 + 1) // 2)
    if hx1 <= hx0 + 1 or hy1 <= hy0 + 1:
        return 0.0, 0.0, 0.0, 0

    if use_benosman_plane:
        sub_v = (
            valid[hy0:hy1, hx0:hx1]
            & valid[hy0 - 1 : hy1 - 1, hx0 - 1 : hx1 - 1]
            & valid[hy0 - 1 : hy1 - 1, hx0:hx1]
            & valid[hy0 - 1 : hy1 - 1, hx0 + 1 : hx1 + 1]
            & valid[hy0:hy1, hx0 - 1 : hx1 - 1]
            & valid[hy0:hy1, hx0 + 1 : hx1 + 1]
            & valid[hy0 + 1 : hy1 + 1, hx0 - 1 : hx1 - 1]
            & valid[hy0 + 1 : hy1 + 1, hx0:hx1]
            & valid[hy0 + 1 : hy1 + 1, hx0 + 1 : hx1 + 1]
        )
        if half_mask is not None:
            sub_v = sub_v & half_mask[hy0:hy1, hx0:hx1]
        if not sub_v.any():
            return 0.0, 0.0, 0.0, 0
        t00 = T[hy0 - 1 : hy1 - 1, hx0 - 1 : hx1 - 1].astype(np.float64)
        t01 = T[hy0 - 1 : hy1 - 1, hx0:hx1].astype(np.float64)
        t02 = T[hy0 - 1 : hy1 - 1, hx0 + 1 : hx1 + 1].astype(np.float64)
        t10 = T[hy0:hy1, hx0 - 1 : hx1 - 1].astype(np.float64)
        t11 = T[hy0:hy1, hx0:hx1].astype(np.float64)
        t12 = T[hy0:hy1, hx0 + 1 : hx1 + 1].astype(np.float64)
        t20 = T[hy0 + 1 : hy1 + 1, hx0 - 1 : hx1 - 1].astype(np.float64)
        t21 = T[hy0 + 1 : hy1 + 1, hx0:hx1].astype(np.float64)
        t22 = T[hy0 + 1 : hy1 + 1, hx0 + 1 : hx1 + 1].astype(np.float64)
        dTx = ((t02 + t12 + t22) - (t00 + t10 + t20)) * (1.0 / 6.0)
        dTy = ((t20 + t21 + t22) - (t00 + t01 + t02)) * (1.0 / 6.0)
        gn2 = dTx * dTx + dTy * dTy
        m = sub_v & (gn2 > (float(min_grad_t) * float(min_grad_t)))
        if min_plane_r2 > 0.0:
            s1 = t00 + t01 + t02 + t10 + t11 + t12 + t20 + t21 + t22
            s2 = t00 * t00 + t01 * t01 + t02 * t02 + t10 * t10 + t11 * t11 + t12 * t12 + t20 * t20 + t21 * t21 + t22 * t22
            sst = np.maximum(s2 - (s1 * s1) * (1.0 / 9.0), 1e-12)
            m = m & (6.0 * gn2 >= float(min_plane_r2) * sst)
        gn = np.sqrt(np.maximum(gn2, 0.0))
    elif not use_sobel_planarity:
        sub_v = (
            valid[hy0:hy1, hx0:hx1]
            & valid[hy0:hy1, hx0 - 1 : hx1 - 1]
            & valid[hy0:hy1, hx0 + 1 : hx1 + 1]
            & valid[hy0 - 1 : hy1 - 1, hx0:hx1]
            & valid[hy0 + 1 : hy1 + 1, hx0:hx1]
        )
        if half_mask is not None:
            sub_v = sub_v & half_mask[hy0:hy1, hx0:hx1]
        if not sub_v.any():
            return 0.0, 0.0, 0.0, 0
        dTx = 0.5 * (T[hy0:hy1, hx0 + 1 : hx1 + 1] - T[hy0:hy1, hx0 - 1 : hx1 - 1])
        dTy = 0.5 * (T[hy0 + 1 : hy1 + 1, hx0:hx1] - T[hy0 - 1 : hy1 - 1, hx0:hx1])
        gn = np.hypot(dTx, dTy)
        m = sub_v & (gn > min_grad_t)
    else:
        sub_v = (
            valid[hy0:hy1, hx0:hx1]
            & valid[hy0 - 1 : hy1 - 1, hx0 - 1 : hx1 - 1]
            & valid[hy0 - 1 : hy1 - 1, hx0:hx1]
            & valid[hy0 - 1 : hy1 - 1, hx0 + 1 : hx1 + 1]
            & valid[hy0:hy1, hx0 - 1 : hx1 - 1]
            & valid[hy0:hy1, hx0 + 1 : hx1 + 1]
            & valid[hy0 + 1 : hy1 + 1, hx0 - 1 : hx1 - 1]
            & valid[hy0 + 1 : hy1 + 1, hx0:hx1]
            & valid[hy0 + 1 : hy1 + 1, hx0 + 1 : hx1 + 1]
        )
        if half_mask is not None:
            sub_v = sub_v & half_mask[hy0:hy1, hx0:hx1]
        if not sub_v.any():
            return 0.0, 0.0, 0.0, 0

        t_tl = T[hy0 - 1 : hy1 - 1, hx0 - 1 : hx1 - 1]
        t_tc = T[hy0 - 1 : hy1 - 1, hx0:hx1]
        t_tr = T[hy0 - 1 : hy1 - 1, hx0 + 1 : hx1 + 1]
        t_ml = T[hy0:hy1, hx0 - 1 : hx1 - 1]
        t_mc = T[hy0:hy1, hx0:hx1]
        t_mr = T[hy0:hy1, hx0 + 1 : hx1 + 1]
        t_bl = T[hy0 + 1 : hy1 + 1, hx0 - 1 : hx1 - 1]
        t_bc = T[hy0 + 1 : hy1 + 1, hx0:hx1]
        t_br = T[hy0 + 1 : hy1 + 1, hx0 + 1 : hx1 + 1]

        dTx = 0.125 * ((t_tr + 2.0 * t_mr + t_br) - (t_tl + 2.0 * t_ml + t_bl))
        dTy = 0.125 * ((t_bl + 2.0 * t_bc + t_br) - (t_tl + 2.0 * t_tc + t_tr))
        gn = np.hypot(dTx, dTy)
        m = sub_v & (gn > min_grad_t)
        if max_curv_ratio > 0.0:
            txx = t_ml - 2.0 * t_mc + t_mr
            tyy = t_tc - 2.0 * t_mc + t_bc
            txy = 0.25 * (t_br - t_bl - t_tr + t_tl)
            h_norm = np.sqrt(txx * txx + 2.0 * txy * txy + tyy * tyy)
            m = m & (h_norm <= max_curv_ratio * gn)

    n_vec = int(m.sum())
    if n_vec == 0:
        return 0.0, 0.0, 0.0, 0

    ys_i, xs_i = np.where(m)
    uf = (xs_i.astype(np.float64) + hx0 + 0.5) * 2.0
    vf = (ys_i.astype(np.float64) + hy0 + 0.5) * 2.0
    nx = (dTx[m] / gn[m]).astype(np.float64)
    ny = (dTy[m] / gn[m]).astype(np.float64)

    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    xn = (uf - cx) / fx
    yn = (vf - cy) / fy
    vx_c, vy_c, vz_c = float(v_cam[0]), float(v_cam[1]), float(v_cam[2])
    ud = fx * (-vx_c + xn * vz_c)
    vd = fy * (-vy_c + yn * vz_c)
    en = np.hypot(ud, vd) + 1e-9
    dots = (ud / en) * nx + (vd / en) * ny

    if use_foe_zone:
        spd = max(float(np.linalg.norm(v_cam)), 1e-12)
        vux, vuy, vuz = vx_c / spd, vy_c / spd, vz_c / spd
        r_inv = 1.0 / np.sqrt(xn * xn + yn * yn + 1.0)
        rx, ry, rz = xn * r_inv, yn * r_inv, r_inv
        cx_v = ry * vuz - rz * vuy
        cy_v = rz * vux - rx * vuz
        cz_v = rx * vuy - ry * vux
        sin_psi = np.sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v)
        sin_dphi = np.minimum(1.0, sin_dfoe / np.maximum(sin_psi, 1e-6))
        rel = np.sqrt(np.maximum(0.0, 1.0 - sin_dphi * sin_dphi))
        neg_m = -np.maximum(abs(neg_margin), foe_margin_scale * sin_dphi)
        return float(np.sum(rel * dots)), float(np.sum(rel * (dots < neg_m))), float(np.sum(rel)), n_vec

    return float(np.sum(dots)), float(np.sum(dots < neg_margin)), float(n_vec), n_vec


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
    """Ocenia zgodność przepływu normalnego klastra z prawem cheiralności epipolarnej (Fermüller & Aloimonos IJCV 1995; insp. Hua arXiv:2507.14500).

    Dla nieruchomego tła o nieznanej głębi Z > 0 każdy wektor przepływu normalnego v_perp musi
    spełniać nierówność cheiralną (odporną na Problem Apertury na prostych krawędziach):
        n_i . u_epi(u_i, v_i) >= 0,  gdzie E[n_i . u_epi] = 2/pi ≈ 0.637.
    """
    sum_dot, sum_viol, sum_w, n_vec = _cluster_cheirality_accum(
        T, valid, x0, x1, y0, y1, v_cam, intr, min_grad_t=min_grad_t, neg_margin=neg_margin
    )
    if n_vec == 0 or sum_w <= 0.0:
        return 0.0, 0.0, 0
    return sum_dot / sum_w, sum_viol / sum_w, n_vec


def filter_clusters_normal_flow(
    clusters: list,
    T: Optional[np.ndarray],
    valid: Optional[np.ndarray],
    v_cam: np.ndarray,
    intr: Dict[str, float],
    min_speed: float = 0.05,
    min_viol_frac: float = 0.12,
    max_mean_dot: float = 0.37,
    min_grad_t: float = 0.0125,
    min_vectors: int = 4,
    T_off: Optional[np.ndarray] = None,
    valid_off: Optional[np.ndarray] = None,
    cell_labels: Optional[np.ndarray] = None,
    mask_dilate_cells: int = 1,
    use_sobel_planarity: bool = True,
    max_curv_ratio: float = 1.0,
    use_benosman_plane: bool = True,
    min_plane_r2: float = 0.65,
    track_priors: Optional[List[TrackPrior]] = None,
    gate_iou_threshold: float = 0.20,
    gate_radial_iou_threshold: float = 0.35,
    gate_max_dist_px: float = 36.0,
    gate_cover_dist_px: float = 48.0,
    gate_max_area_ratio: float = 2.5,
    gate_max_bbox_frac: float = 0.25,
    gate_min_viol_frac: float = 0.08,
    gate_near_epipolar_max_mean_dot: float = 0.68,
    gate_max_mean_dot: float = 0.55,
    gate_min_epipolar_hits: int = 2,
    gate_radial_min_epipolar_hits: int = 3,
    gate_max_consec_rescues: int = 2,
    bg_stats: Optional[BackgroundFlowStats] = None,
    adaptive_thresholds: bool = True,
    foe_margin_scale: float = 0.6,
    corr_cell_size: float = 8.0,
    adapt_delta_dot: float = 0.26,
    adapt_z_dot: float = 1.5,
    adapt_delta_viol: float = 0.08,
    adapt_z_viol: float = 2.0,
) -> list:
    """Filtr epipolarny oparty o prawo cheiralności przepływu normalnego (Fermüller & Aloimonos IJCV 1995; insp. Hua arXiv:2507.14500).

    Obsługuje zarówno pojedynczą powierzchnię czasu (T, valid), jak i tryb Dual-Channel ON/OFF
    (T_off, valid_off). Gdy podano siatkę etykiet komórek `cell_labels`, ocenia cheiralność wyłącznie
    na dokładnym kształcie klastra (z dylatacją `mask_dilate_cells` = 1 komórka / 4 px) zamiast na
    prostokątnym bounding boxie, eliminując zanieczyszczenie statycznym tłem w narożnikach bboxa.
    Opcjonalne `bg_stats` (z `estimate_foe_normal_flow`) aktywuje statystycznie adaptacyjne progi
    oraz strefę niepewności kątowej wokół FOE; opcjonalne `track_priors` uruchamia pętlę M3 -> M2.
    """
    speed = float(np.linalg.norm(v_cam))

    surfaces = []
    if T is not None and valid is not None:
        surfaces.append((T, valid))
    if T_off is not None and valid_off is not None:
        surfaces.append((T_off, valid_off))

    use_adapt = bool(adaptive_thresholds and bg_stats is not None and bg_stats.valid)
    sin_dfoe = math.sin(math.radians(bg_stats.foe_unc_deg)) if use_adapt else 0.0

    for c in clusters:
        x0, x1, y0, y1 = c["bbox"]
        c["track_rescued"] = False
        c["strong_imo"] = False
        c["matched_track_id"] = -1
        c["tau_dot_used"] = max_mean_dot
        c["tau_viol_used"] = min_viol_frac
        if speed < min_speed or not surfaces:
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            c["nf_vectors"] = 0
            c["nf_eff_vectors"] = 0.0
            c["is_imo"] = True
            continue

        half_mask = None
        if cell_labels is not None:
            cm = cell_labels == c["cid"]
            if mask_dilate_cells > 0:
                cm = dilate(cm, mask_dilate_cells)
            half_mask = np.repeat(np.repeat(cm, 2, axis=0), 2, axis=1)

        sum_dot = 0.0
        sum_viol = 0.0
        sum_w = 0.0
        n_vec = 0
        for Ts, vs in surfaces:
            sd, sv, sw, nv = _cluster_cheirality_accum(
                Ts, vs, x0, x1, y0, y1, v_cam, intr,
                min_grad_t=min_grad_t, half_mask=half_mask,
                use_sobel_planarity=use_sobel_planarity, max_curv_ratio=max_curv_ratio,
                use_benosman_plane=use_benosman_plane, min_plane_r2=min_plane_r2,
                sin_dfoe=sin_dfoe, foe_margin_scale=foe_margin_scale, use_foe_zone=use_adapt,
            )
            sum_dot += sd
            sum_viol += sv
            sum_w += sw
            n_vec += nv

        c["nf_vectors"] = n_vec
        c["nf_eff_vectors"] = sum_w
        if n_vec < min_vectors or sum_w < float(min_vectors):
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            c["is_imo"] = True
            c["strong_imo"] = False
        else:
            mdot = sum_dot / sum_w
            vfrac = sum_viol / sum_w
            c["nf_mean_dot"] = mdot
            c["nf_viol_frac"] = vfrac
            if use_adapt:
                n_ind = max(1.0, sum_w / max(corr_cell_size, 1.0))
                tau_dot = bg_stats.mu_dot - adapt_delta_dot - adapt_z_dot * (bg_stats.sigma_dot / math.sqrt(n_ind))
                tau_dot = max(0.15, min(0.48, tau_dot))
                p_bg = bg_stats.p_viol
                tau_viol = p_bg + adapt_delta_viol + adapt_z_viol * math.sqrt(p_bg * (1.0 - p_bg) / n_ind)
                tau_viol = max(0.08, min(0.45, tau_viol))
                c["tau_dot_used"] = tau_dot
                c["tau_viol_used"] = tau_viol
                c["is_imo"] = (vfrac >= tau_viol) or (mdot < tau_dot)
                c["strong_imo"] = (
                    c["is_imo"]
                    and (sum_w >= 8.0)
                    and (vfrac >= max(0.25, tau_viol + 0.08) or mdot < min(0.20, tau_dot - 0.10))
                )
            else:
                c["is_imo"] = (vfrac >= min_viol_frac) or (mdot < max_mean_dot)
                c["strong_imo"] = c["is_imo"] and (n_vec >= 8) and (vfrac >= 0.25 or mdot < 0.20)

    # Pętla zwrotna Moduł III -> Moduł II: Ekskluzywny 1-do-1 Track-Assisted Epipolar Gating
    if speed >= min_speed and surfaces and track_priors:
        n_p = len(track_priors)
        n_c = len(clusters)
        prior_covered = [False] * n_p

        def _cl_box(cl: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
            cb = cl.get("cell_bbox", cl["bbox"])
            bx0 = float(cb[0])
            bx1 = float(cb[1])
            by0 = float(cb[2])
            by1 = float(cb[3])
            bw = max(bx1 - bx0, 4.0)
            bh = max(by1 - by0, 4.0)
            return bx0, by0, bw, bh, bx0 + 0.5 * bw, by0 + 0.5 * bh

        # Krok 1: Oznacz ścieżki już pokryte przez klastry intrinsic_imo
        for k in range(n_c):
            if not clusters[k]["is_imo"]:
                continue
            bx0, by0, bw, bh, bcx, bcy = _cl_box(clusters[k])
            for p in range(n_p):
                if prior_covered[p]:
                    continue
                tp = track_priors[p]
                iou = _epipolar_bbox_iou(tp.x0, tp.y0, tp.w, tp.h, bx0, by0, bw, bh)
                dist = math.hypot(tp.cx - bcx, tp.cy - bcy)
                if iou >= 0.15 or dist <= gate_cover_dist_px:
                    prior_covered[p] = True

        # Krok 2: Zbierz dopuszczalne pary (niepokryty track <-> odrzucony klaster) i przydziel ściśle 1-do-1
        cands: List[Tuple[float, int, int]] = []
        max_d_norm = max(gate_max_dist_px, 1e-6)
        max_ar = max(gate_max_area_ratio, 1.0)
        img_h_full = surfaces[0][0].shape[0] * 2
        img_w_full = surfaces[0][0].shape[1] * 2
        max_cl_area = gate_max_bbox_frac * float(img_w_full * img_h_full)
        for p in range(n_p):
            if prior_covered[p]:
                continue
            tp = track_priors[p]
            if tp.epipolar_hits < gate_min_epipolar_hits:
                continue
            if tp.consec_rescues >= gate_max_consec_rescues:
                continue
            tp_area = max(tp.w * tp.h, 16.0)
            for k in range(n_c):
                if clusters[k]["is_imo"]:
                    continue
                bx0, by0, bw, bh, bcx, bcy = _cl_box(clusters[k])
                cl_area = max(bw * bh, 16.0)
                if max_cl_area > 0.0 and cl_area > max_cl_area:
                    continue
                area_ratio = max(cl_area / tp_area, tp_area / cl_area)
                if area_ratio > max_ar:
                    continue
                iou = _epipolar_bbox_iou(tp.x0, tp.y0, tp.w, tp.h, bx0, by0, bw, bh)
                dist = math.hypot(tp.cx - bcx, tp.cy - bcy)
                near_epipolar = (
                    clusters[k]["nf_mean_dot"] < gate_max_mean_dot
                    or (
                        clusters[k]["nf_mean_dot"] < gate_near_epipolar_max_mean_dot
                        and clusters[k]["nf_viol_frac"] >= gate_min_viol_frac
                    )
                )
                if near_epipolar:
                    eligible = (iou >= gate_iou_threshold) or (dist <= gate_max_dist_px)
                elif tp.epipolar_hits >= gate_radial_min_epipolar_hits:
                    eligible = iou >= gate_radial_iou_threshold
                else:
                    eligible = False
                if eligible:
                    cost = 0.7 * (1.0 - iou) + 0.3 * min(dist / max_d_norm, 1.0)
                    cands.append((cost, p, k))

        # Deterministyczne sortowanie zgodne z C++ (tolerancja kosztu 1e-12)
        from functools import cmp_to_key

        def _cmp_cand(a: Tuple[float, int, int], b: Tuple[float, int, int]) -> int:
            if abs(a[0] - b[0]) > 1e-12:
                return -1 if a[0] < b[0] else 1
            if a[1] != b[1]:
                return -1 if a[1] < b[1] else 1
            if a[2] != b[2]:
                return -1 if a[2] < b[2] else 1
            return 0

        cands.sort(key=cmp_to_key(_cmp_cand))
        used_p = [False] * n_p
        used_k = [False] * n_c
        for _, p, k in cands:
            if used_p[p] or used_k[k]:
                continue
            used_p[p] = True
            used_k[k] = True
            clusters[k]["is_imo"] = True
            clusters[k]["track_rescued"] = True
            clusters[k]["matched_track_id"] = track_priors[p].track_id

    kept_clusters = [c for c in clusters if c["is_imo"]]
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
    min_viol_frac: float = 0.12,
    max_mean_dot: float = 0.37,
    imu_ts: Optional[np.ndarray] = None,
    cal_w: Optional[np.ndarray] = None,
    raw_acc: Optional[np.ndarray] = None,
    v_cam_override: Optional[np.ndarray] = None,
    W: int = 640,
    H: int = 480,
    pe: Optional[np.ndarray] = None,
    irls_iters: int = 2,
    joint_seg: bool = True,
    joint_min_imo_cells: int = 120,
    foe_smoother: Optional[FoeTemporalSmoother] = None,
    lag_s: float = 0.0,
    dR_override: Optional[np.ndarray] = None,
    track_priors: Optional[List[TrackPrior]] = None,
    adaptive_thresholds: bool = True,
    adaptive_blur: bool = True,
    return_aux_maps: bool = False,
) -> Dict[str, Any]:
    """Kompletny, w pełni autonomiczny potok Modułu II (1:1 odpowiednik silnika C++ `imo_detect --epipolar`).

    Etapy (Fermüller & Aloimonos IJCV 1995; Ren ECCV 2024; insp. Hua, Yuan & Fermüller arXiv:2507.14500, 2025):
      1. Detekcja kandydatów Modułu I (dwukanałowa mapa D_pol gdy podano `pe`).
      2. Bramka stacjonarności ZUPT z wbudowanego IMU (gdy podano imu_ts/cal_w/raw_acc).
      3. Budowa znormalizowanych powierzchni czasu T_norm = (t - t_c) / wlen (Dual-Channel ON/OFF).
      4. Przebieg 1: Autonomiczna estymacja FOE v_hat in S^2 z Cauchy-IRLS (+ opcjonalne wygładzanie na S^2 z IMU dR).
      5. Filtracja klastrów prawem cheiralności Normal Flow (+ opcjonalny Track-Assisted Epipolar Gating M3 -> M2).
      6. Przebieg 2 (Joint Segmentation, gdy `joint_seg=True` i wykryto istotne IMO >= `joint_min_imo_cells`):
         maskowanie pewnych (nie-ratowanych) obiektów IMO, ponowna estymacja FOE wyłącznie na czystym tle
         oraz finalna segmentacja klastrów względem odszumionego pola FOE.
    """
    n = len(xs)
    pred_v1 = np.zeros(n, dtype=bool)
    pred_v2 = np.zeros(n, dtype=bool)

    eff_blur = adaptive_blur_radius(blur, wlen) if adaptive_blur else int(blur)
    rm = residual_map(xs, ys, te, tc, eff_blur, pe=pe)
    if rm is None:
        if foe_smoother is not None:
            foe_smoother.reset()
        return {
            "pred_v1": pred_v1,
            "pred_v2": pred_v2,
            "event_cluster": np.zeros(n, dtype=np.int32),
            "cell_labels": np.zeros((H // CELL, W // CELL), dtype=np.int32),
            "cell_cluster_v2": np.zeros((H // CELL, W // CELL), dtype=np.int32),
            "effective_blur": eff_blur,
            "rescued_cids": set(),
            "strong_cids": set(),
            "n_track_rescued": 0,
            "n_clusters_v1": 0,
            "n_clusters_v2": 0,
            "clusters": [],
            "foe": {
                "valid": False, "v_dir": np.zeros(3), "v_dir_raw": np.zeros(3),
                "inlier_frac": 0.0, "prior_inlier_frac": 0.0, "tile_coverage": 0.0,
                "n_vectors": 0, "irls_steps_done": 0, "joint_refined": False,
                "smoothed": False, "coasted": False, "n_track_rescued": 0,
            },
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
        cx0_raw = int(cx_i.min()) * CELL
        cx1_raw = min(W, (int(cx_i.max()) + 1) * CELL)
        cy0_raw = int(cy_i.min()) * CELL
        cy1_raw = min(H, (int(cy_i.max()) + 1) * CELL)
        x0 = max(0, cx0_raw - margin)
        x1 = min(W, cx1_raw + margin)
        y0 = max(0, cy0_raw - margin)
        y1 = min(H, cy1_raw + margin)
        clusters.append({
            "cid": cid,
            "bbox": (x0, x1, y0, y1),
            "cell_bbox": (cx0_raw, cx1_raw, cy0_raw, cy1_raw),
            "area": int(areas[cid]),
        })

    cx = np.floor(xs / CELL).astype(int)
    cy = np.floor(ys / CELL).astype(int)
    ok = (cx >= 0) & (cx < W // CELL) & (cy >= 0) & (cy < H // CELL)

    if clusters:
        v1_ids = [c["cid"] for c in clusters]
        pred_v1[ok] = np.isin(lab, v1_ids)[cy[ok], cx[ok]]

    imu_stat = False
    if v_cam_override is None and imu_ts is not None and cal_w is not None and raw_acc is not None:
        imu_stat = imu_is_stationary(imu_ts, cal_w, raw_acc, tc)

    pts = None
    ts_res = None
    if pe is not None:
        pts = build_polarity_time_surfaces(xs, ys, te, pe, tc, wlen=wlen, W=W, H=H, blur_r=2)
        ts_res = pts[0] if pts[0] is not None else pts[1]
        has_ts = (pts[0] is not None) or (pts[1] is not None)
    else:
        ts_res = build_time_surface(xs, ys, te, tc, wlen=wlen, W=W, H=H, blur_r=2)
        has_ts = ts_res is not None

    def _run_foe(excl_grid: Optional[np.ndarray] = None, v_prior: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if pts is not None:
            return estimate_foe_normal_flow(
                xs, ys, te, tc, intr, wlen=wlen, W=W, H=H,
                polarity_time_surfaces=pts, irls_iters=irls_iters,
                exclude_grid=excl_grid, v_prior=v_prior,
            )
        return estimate_foe_normal_flow(
            xs, ys, te, tc, intr, wlen=wlen, W=W, H=H,
            time_surface=ts_res, irls_iters=irls_iters,
            exclude_grid=excl_grid, v_prior=v_prior,
        )

    def _run_filter(
        cl_list: list, v_dir: np.ndarray, bg_st: Optional[BackgroundFlowStats] = None
    ) -> list:
        if pts is not None:
            T_on, V_on = pts[0] if pts[0] is not None else (None, None)
            T_off, V_off = pts[1] if pts[1] is not None else (None, None)
            return filter_clusters_normal_flow(
                cl_list, T_on, V_on, v_dir, intr,
                min_viol_frac=min_viol_frac, max_mean_dot=max_mean_dot,
                T_off=T_off, valid_off=V_off, cell_labels=lab,
                track_priors=track_priors, bg_stats=bg_st,
                adaptive_thresholds=adaptive_thresholds,
            )
        return filter_clusters_normal_flow(
            cl_list, ts_res[0], ts_res[1], v_dir, intr,
            min_viol_frac=min_viol_frac, max_mean_dot=max_mean_dot,
            cell_labels=lab, track_priors=track_priors, bg_stats=bg_st,
            adaptive_thresholds=adaptive_thresholds,
        )

    foe_pred = FoePrediction()
    stationary = imu_stat
    zupt_visual_override = False
    if v_cam_override is not None:
        v_dir = np.asarray(v_cam_override, dtype=np.float64)
        v_spd = float(np.linalg.norm(v_dir))
        v_valid = v_spd >= 0.05
        bg_orc = BackgroundFlowStats()
        if v_valid and adaptive_thresholds and has_ts:
            # Uczciwa statystyka tła dla 1:1 wariantu Oracle + AdaptNF (ciasna niepewność FOE = 5 deg z Vicona)
            v_u = v_dir / v_spd
            surfs_o = []
            if pts is not None:
                if pts[0] is not None:
                    surfs_o.append(pts[0])
                if pts[1] is not None:
                    surfs_o.append(pts[1])
            elif ts_res is not None:
                surfs_o.append(ts_res)
            fx_o, fy_o = float(intr["fx"]), float(intr["fy"])
            cx_o, cy_o = float(intr["cx"]), float(intr["cy"])
            x_l, y_l, nx_l, ny_l = [], [], [], []
            for T_s, V_s in surfs_o:
                smp = _extract_nf_samples(T_s, V_s, stride=4, min_grad_t=0.0125, use_sobel_planarity=True, max_curv_ratio=0.5)
                if smp is not None:
                    gx_s, gy_s, nxs, nys, _ = smp
                    x_l.append((2.0 * gx_s + 0.5 - cx_o) / fx_o)
                    y_l.append((2.0 * gy_s + 0.5 - cy_o) / fy_o)
                    nx_l.append(nxs)
                    ny_l.append(nys)
            if x_l:
                xn_o = np.concatenate(x_l)
                yn_o = np.concatenate(y_l)
                nx_o = np.concatenate(nx_l)
                ny_o = np.concatenate(ny_l)
                ud = fx_o * (-v_u[0] + xn_o * v_u[2])
                vd = fy_o * (-v_u[1] + yn_o * v_u[2])
                en = np.hypot(ud, vd)
                ok_e = en > 1e-7
                if np.any(ok_e):
                    xn_o, yn_o, nx_o, ny_o = xn_o[ok_e], yn_o[ok_e], nx_o[ok_e], ny_o[ok_e]
                    ux_o, uy_o = ud[ok_e] / en[ok_e], vd[ok_e] / en[ok_e]
                    dots_o = nx_o * ux_o + ny_o * uy_o
                    sin_dfoe_o = math.sin(math.radians(5.0))
                    r_inv_o = 1.0 / np.sqrt(xn_o * xn_o + yn_o * yn_o + 1.0)
                    rx_o, ry_o, rz_o = xn_o * r_inv_o, yn_o * r_inv_o, r_inv_o
                    cx_v = ry_o * v_u[2] - rz_o * v_u[1]
                    cy_v = rz_o * v_u[0] - rx_o * v_u[2]
                    cz_v = rx_o * v_u[1] - ry_o * v_u[0]
                    sin_psi_o = np.sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v)
                    sin_dphi_o = np.minimum(1.0, sin_dfoe_o / np.maximum(sin_psi_o, 1e-6))
                    rel_o = np.sqrt(np.maximum(0.0, 1.0 - sin_dphi_o * sin_dphi_o))
                    exc_o = np.maximum(0.0, -dots_o - 0.25)
                    rw_o = 1.0 / (1.0 + (exc_o / 0.35) ** 2)
                    w_eff_o = rw_o * rel_o
                    w_sum_o = float(np.sum(w_eff_o))
                    if w_sum_o > 1e-9:
                        neg_m_o = -np.maximum(0.05, 0.6 * sin_dphi_o)
                        viol_w_o = float(np.sum(w_eff_o * (dots_o < neg_m_o)))
                        bg_m_o = dots_o >= -0.25
                        wm_o = w_eff_o * bg_m_o
                        wm_sum_o = float(np.sum(wm_o))
                        mu_bg_o, sig_bg_o = 0.6366, 0.3077
                        if wm_sum_o > 1e-9:
                            mu_bg_o = float(np.sum(wm_o * dots_o) / wm_sum_o)
                            var_bg_o = float(np.sum(wm_o * (dots_o - mu_bg_o) ** 2) / wm_sum_o)
                            sig_bg_o = math.sqrt(max(var_bg_o, 1e-4))
                        bg_orc = BackgroundFlowStats(
                            valid=True,
                            mu_dot=max(0.45, min(0.78, mu_bg_o)),
                            sigma_dot=max(0.18, min(0.42, sig_bg_o)),
                            p_viol=max(0.02, min(0.22, viol_w_o / w_sum_o)),
                            foe_unc_deg=5.0,
                        )
        foe = {
            "v_dir": v_dir,
            "v_dir_raw": v_dir,
            "valid": v_valid,
            "inlier_frac": 1.0,
            "prior_inlier_frac": 0.0,
            "tile_coverage": 1.0,
            "border_tile_coverage": 1.0,
            "median_grad_t": 0.0,
            "n_vectors": 0,
            "irls_steps_done": 0,
            "joint_refined": False,
            "smoothed": False,
            "coasted": False,
            "n_track_rescued": 0,
            "bg_stats": bg_orc,
            "time_surface": ts_res,
            "polarity_time_surfaces": pts,
        }
        foe1_eff = foe
    elif not has_ts:
        if foe_smoother is not None:
            foe_smoother.reset()
        foe = {
            "v_dir": np.zeros(3, dtype=np.float64),
            "v_dir_raw": np.zeros(3, dtype=np.float64),
            "valid": False,
            "inlier_frac": 0.0,
            "prior_inlier_frac": 0.0,
            "tile_coverage": 0.0,
            "border_tile_coverage": 0.0,
            "median_grad_t": 0.0,
            "n_vectors": 0,
            "irls_steps_done": 0,
            "joint_refined": False,
            "smoothed": False,
            "coasted": False,
            "n_track_rescued": 0,
            "time_surface": ts_res,
            "polarity_time_surfaces": pts,
        }
        foe1_eff = foe
    else:
        v_prior = None
        if foe_smoother is not None:
            foe_pred = foe_smoother.predict(tc, imu_ts, cal_w, lag_s=lag_s, dR_override=dR_override)
            if foe_pred.has_pred:
                v_prior = foe_pred.v_pred
        foe_pass1 = _run_foe(excl_grid=None, v_prior=v_prior)
        if imu_stat:
            zupt_visual_override = visual_motion_overrides_zupt(foe_pass1)
            stationary = not zupt_visual_override
        if stationary:
            if foe_smoother is not None:
                foe_smoother.reset()
            foe = {
                "v_dir": np.zeros(3, dtype=np.float64),
                "v_dir_raw": np.zeros(3, dtype=np.float64),
                "valid": False,
                "inlier_frac": 0.0,
                "prior_inlier_frac": 0.0,
                "tile_coverage": 0.0,
                "border_tile_coverage": 0.0,
                "median_grad_t": 0.0,
                "n_vectors": 0,
                "irls_steps_done": 0,
                "joint_refined": False,
                "smoothed": False,
                "coasted": False,
                "n_track_rescued": 0,
                "time_surface": ts_res,
                "polarity_time_surfaces": pts,
            }
            foe1_eff = foe
        else:
            foe = foe_pass1
            foe1_eff = foe_smoother.preview(foe, foe_pred) if foe_smoother is not None else foe

    rescued_cids = set()
    strong_cids = set()
    if foe1_eff["valid"] and has_ts and clusters:
        bg1 = foe1_eff.get("bg_stats")
        kept = _run_filter(clusters, foe1_eff["v_dir"], bg_st=bg1)
        committed = False

        # Przebieg 2 (Joint Segmentation — Hua et al., arXiv 2025): maskowanie silnych, NIE-ratowanych IMO
        if joint_seg and v_cam_override is None and kept:
            conf_ids = [
                c["cid"] for c in kept
                if (not c.get("track_rescued", False))
                and c["nf_vectors"] >= 8
                and (c["nf_viol_frac"] >= 0.25 or c["nf_mean_dot"] < 0.20)
            ]
            if conf_ids:
                imo_grid = np.isin(lab, conf_ids)
                if int(imo_grid.sum()) >= joint_min_imo_cells:
                    v_prior2 = foe_pred.v_pred if foe_pred.has_pred else None
                    foe2 = _run_foe(excl_grid=imo_grid, v_prior=v_prior2)
                    if foe2["valid"]:
                        if foe_smoother is not None:
                            foe2 = foe_smoother.update(foe2, tc, foe_pred, is_stationary=False)
                        foe = foe2
                        kept = _run_filter(clusters, foe["v_dir"], bg_st=foe.get("bg_stats"))
                        committed = True

        if not committed and foe_smoother is not None and v_cam_override is None:
            foe = foe_smoother.update(foe, tc, foe_pred, is_stationary=False)

        rescued_cids = {c["cid"] for c in kept if c.get("track_rescued", False)}
        strong_cids = {c["cid"] for c in kept if c.get("strong_imo", False)}
        foe["n_track_rescued"] = len(rescued_cids)
        if kept:
            pred_v2[ok] = np.isin(lab, [c["cid"] for c in kept])[cy[ok], cx[ok]]
        n_cl_v2 = len(kept)
    else:
        if foe_smoother is not None and v_cam_override is None and not stationary and has_ts:
            foe = foe_smoother.update(foe, tc, foe_pred, is_stationary=False)
        for c in clusters:
            c["is_imo"] = True
            c["strong_imo"] = False
            c["track_rescued"] = False
            c["matched_track_id"] = -1
            c["nf_mean_dot"] = 0.0
            c["nf_viol_frac"] = 0.0
            c["nf_vectors"] = 0
        pred_v2 = pred_v1.copy()
        n_cl_v2 = len(clusters)

    kept_cids = [c["cid"] for c in clusters if c.get("is_imo", False)]
    cell_cluster_v2 = np.where(np.isin(lab, kept_cids), lab, 0).astype(np.int32) if kept_cids else np.zeros_like(lab, dtype=np.int32)

    event_cluster = np.zeros(len(xs), dtype=np.int32)
    if pred_v2.any():
        m_ok = ok & pred_v2
        event_cluster[m_ok] = lab[cy[m_ok], cx[m_ok]]

    out_dict = {
        "pred_v1": pred_v1,
        "pred_v2": pred_v2,
        "event_cluster": event_cluster,
        "cell_labels": lab,
        "cell_cluster_v2": cell_cluster_v2,
        "effective_blur": eff_blur,
        "rescued_cids": rescued_cids,
        "strong_cids": strong_cids,
        "n_track_rescued": len(rescued_cids),
        "n_clusters_v1": len(clusters),
        "n_clusters_v2": n_cl_v2,
        "clusters": clusters,
        "foe": foe,
        "time_surface": ts_res,
        "polarity_time_surfaces": pts,
        "stationary": stationary,
        "zupt_visual_override": zupt_visual_override,
    }
    if return_aux_maps:
        out_dict["D_map"] = D
        out_dict["S_map"] = S
    return out_dict
