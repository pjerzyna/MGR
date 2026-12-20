"""Moduł III: Lekki tracker międzyklatkowy DVS-SORT (6-stanowy Kalman w przestrzeni promieni + Węgierski + IMU-CMC).

Adaptacja SORT (Bewley et al., ICIP 2016) oraz śledzenia IMO z DVS+IMU (Falanga, Kleber & Scaramuzza,
Science Robotics 2020) zaprojektowana specjalnie pod kamery zdarzeniowe DVS i fuzję z IMU (ZERO zależności poza NumPy,
100% zgodności bitowej z `cpp/include/tracker.hpp`):
  * Stan 6D w znormalizowanej przestrzeni promieni (niezmienniczy względem rozdzielczości i ogniskowej!):
    x = [x_n, y_n, vx_n, vy_n, w_n, h_n]^T [rad, rad/s], gdzie x_n = (u - c_x)/f_x, y_n = (v - c_y)/f_y.
    Rozmiary kątowe (w_n, h_n) jako wolnozmienny random-walk bez pochodnych — chroni przed "oddychaniem" klastrów DVS.
  * Pomiar 4D: z = [x_bar_n, y_bar_n, w_n, h_n]^T — centroid ważony zdarzeniami klastra rzutowany na z = 1.
  * Natywne IMU Camera Motion Compensation (CMC) w SO(3): obrót promienia [x_n, y_n, 1]^T macierzą
    dR = R_wc(t_curr)^T R_wc(t_prev) oraz dokładny jakobian rzutowy dla prędkości kątowej [vx_n, vy_n]^T.
  * Rzeczywiste dt [s] w macierzy przejścia F(dt) i szumie procesu Q(dt) (zgodność z oknami Dual-Trigger).
  * Dokładny algorytm węgierski (Kuhn–Munkres O(M^3)) na koszcie hybrydowym (IoU + kątowy dystans centroidów).
  * Histereza narodzin (`min_hits = 2`) z natychmiastowym potwierdzeniem dużych klastrów (`instant_confirm_events`)
    — wycina pojedyncze 1-klatkowe migotania FP bez gubienia nagłych impulsywnych IMO.
"""
import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .epipolar import TrackPrior
from .rotcomp import integrate_delta_rotation

_REF_FOCAL_PX = 555.0
_DEFAULT_MAX_DIST_RAD = 48.0 / _REF_FOCAL_PX


@dataclass
class ClusterDetection:
    """Pojedyncza detekcja klastra IMO w bieżącym oknie (z centroidem ważonym zdarzeniami)."""
    cid: int
    cx: float
    cy: float
    x0: float
    y0: float
    w: float
    h: float
    n_events: int
    epipolar_rescued: bool = False
    epipolar_strong: bool = False


@dataclass
class TrackerParams:
    """Parametry lekkiego trackera DVS-SORT (w znormalizowanej przestrzeni promieni [rad, rad/s])."""
    min_hits: int = 2
    max_age: int = 3
    iou_threshold: float = 0.15
    max_dist_px: float = 48.0
    instant_confirm_events: int = 3500
    max_dt_s: float = 0.25
    # Parametry fizyczne niezmiennicze na ogniskową i rozdzielczość (przestrzeń promieni z=1 [rad, rad/s])
    ref_focal_px: float = _REF_FOCAL_PX
    max_dist_rad: float = _DEFAULT_MAX_DIST_RAD
    q_pos_rad2: float = 4.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    q_vel_rad2: float = 4000.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    q_sz_rad2: float = 6.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    r_pos_rad2: float = 9.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    r_sz_rad2: float = 16.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    init_pos_var_rad2: float = 16.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    init_vel_var_rad2: float = 40000.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    init_sz_var_rad2: float = 25.0 / (_REF_FOCAL_PX * _REF_FOCAL_PX)
    min_sz_rad: float = 4.0 / _REF_FOCAL_PX


@dataclass
class TrackedObject:
    """Stan śledzonego obiektu IMO w bieżącym oknie (piksele + natywne współrzędne promieni [rad])."""
    id: int
    matched_cid: int
    cx: float
    cy: float
    vx: float
    vy: float
    w: float
    h: float
    hits: int
    age: int
    time_since_update: int
    confirmed: bool
    epipolar_hits: int = 0
    consec_rescues: int = 0
    xn: float = 0.0
    yn: float = 0.0
    vxn: float = 0.0
    vyn: float = 0.0
    wn: float = 0.0
    hn: float = 0.0


def _resolve_cam_intr(intr: Optional[Dict[str, float]], ref_focal_px: float) -> Tuple[float, float, float, float]:
    if intr is not None:
        fx = float(intr.get("fx", ref_focal_px))
        fy = float(intr.get("fy", ref_focal_px))
        if fx > 1e-6 and fy > 1e-6:
            return fx, fy, float(intr.get("cx", 0.0)), float(intr.get("cy", 0.0))
    return ref_focal_px, ref_focal_px, 0.0, 0.0


def _resolve_max_dist_rad(p: TrackerParams, fx: float, fy: float) -> float:
    if abs(p.max_dist_px - 48.0) > 1e-9 and abs(p.max_dist_rad - _DEFAULT_MAX_DIST_RAD) < 1e-12:
        return p.max_dist_px / max(0.5 * (fx + fy), 1e-6)
    return p.max_dist_rad


def compute_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    """Intersection over Union dla ramek (x0, y0, w, h)."""
    xA = max(float(b1[0]), float(b2[0]))
    yA = max(float(b1[1]), float(b2[1]))
    xB = min(float(b1[0] + b1[2]), float(b2[0] + b2[2]))
    yB = min(float(b1[1] + b1[3]), float(b2[1] + b2[3]))
    iw = max(0.0, xB - xA)
    ih = max(0.0, yB - yA)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = float(b1[2] * b1[3] + b2[2] * b2[3]) - inter
    return inter / max(union, 1e-9)


def hungarian_assignment(cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
    """Dokładny algorytm węgierski (Kuhn–Munkres O(M^3)) bez SciPy — 100% zgodny z C++17."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] == 0 or C.shape[1] == 0:
        return []
    n_rows, n_cols = C.shape
    transposed = False
    if n_rows > n_cols:
        C = C.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_c = C[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(row_c[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r_idx = int(p[j]) - 1
            c_idx = j - 1
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))
    pairs.sort()
    return pairs


def extract_cluster_detections(
    xs: np.ndarray,
    ys: np.ndarray,
    pred_mask: np.ndarray,
    event_cluster: np.ndarray,
    min_events: int = 10,
    rescued_cids: Optional[Set[int]] = None,
    strong_cids: Optional[Set[int]] = None,
) -> List[ClusterDetection]:
    """Wyznacza detekcje klastrów (centroid ważony zdarzeniami + ciasny bbox) z wyniku Modułu I/II."""
    active_mask = np.asarray(pred_mask, dtype=bool) & (np.asarray(event_cluster) > 0)
    if not active_mask.any():
        return []
    resc = rescued_cids if rescued_cids is not None else set()
    strong = strong_cids if strong_cids is not None else set()
    cids = sorted(int(c) for c in np.unique(event_cluster[active_mask]))
    dets: List[ClusterDetection] = []
    for cid in cids:
        m = active_mask & (event_cluster == cid)
        nev = int(m.sum())
        if nev < min_events:
            continue
        xk = np.asarray(xs[m], dtype=np.float64)
        yk = np.asarray(ys[m], dtype=np.float64)
        x0, x1 = float(xk.min()), float(xk.max())
        y0, y1 = float(yk.min()), float(yk.max())
        cx, cy = float(xk.mean()), float(yk.mean())
        w = max(x1 - x0, 4.0)
        h = max(y1 - y0, 4.0)
        dets.append(
            ClusterDetection(
                cid=cid, cx=cx, cy=cy, x0=x0, y0=y0, w=w, h=h,
                n_events=nev,
                epipolar_rescued=(cid in resc),
                epipolar_strong=(cid in strong),
            )
        )
    return dets


class _KalmanTrack:
    """Wewnętrzna ścieżka z blokowo-rozsprzęgniętym 6-stanowym filtrem Kalmana w znormalizowanej przestrzeni promieni
    [x_n, vx_n, y_n, vy_n, w_n, h_n] [rad, rad/s].

    Matematycznie w 100% równoważna pełnemu 6x6 KF z diagonalnymi blokami F, H, Q, R, P_0,
    ale bez odwracania macierzy 4x4 (każda kowariancja innowacji jest skalarem!) oraz
    całkowicie niezmiennicza względem rozdzielczości i ogniskowej kamery.
    """

    def __init__(self, track_id: int, det: ClusterDetection, fx: float, fy: float, cx0: float, cy0: float, tp: TrackerParams):
        self.id = track_id
        self.matched_cid = det.cid
        # Blok X: [x_n, vx_n] w [rad, rad/s] + macierz 2x2 Px
        self.xn = (float(det.cx) - cx0) / fx
        self.vxn = 0.0
        self.px00, self.px01, self.px11 = tp.init_pos_var_rad2, 0.0, tp.init_vel_var_rad2
        # Blok Y: [y_n, vy_n] w [rad, rad/s] + macierz 2x2 Py
        self.yn = (float(det.cy) - cy0) / fy
        self.vyn = 0.0
        self.py00, self.py01, self.py11 = tp.init_pos_var_rad2, 0.0, tp.init_vel_var_rad2
        # Bloki skalarne w_n, h_n [rad] (wolnozmienny random-walk bez dw_n/dt, dh_n/dt)
        self.wn = max(float(det.w) / fx, tp.min_sz_rad)
        self.pw = tp.init_sz_var_rad2
        self.hn = max(float(det.h) / fy, tp.min_sz_rad)
        self.ph = tp.init_sz_var_rad2

        self.age = 1
        self.hits = 1
        self.intrinsic_hits = 0 if det.epipolar_rescued else 1
        self.epipolar_hits = 1 if (not det.epipolar_rescued and det.epipolar_strong) else 0
        self.consec_rescues = 1 if det.epipolar_rescued else 0
        self.time_since_update = 0
        self.last_events = int(det.n_events)

    def bbox_ray(self) -> Tuple[float, float, float, float]:
        return (self.xn - 0.5 * self.wn, self.yn - 0.5 * self.hn, self.wn, self.hn)

    def predict(
        self,
        dt: float,
        tp: TrackerParams,
        dR: Optional[np.ndarray] = None,
    ) -> None:
        # 1. Natywna kompensacja rotacji kamery IMU-CMC w SO(3) (pozycja + dokładny jakobian prędkości)
        if dR is not None:
            r2x = float(dR[0, 0]) * self.xn + float(dR[0, 1]) * self.yn + float(dR[0, 2])
            r2y = float(dR[1, 0]) * self.xn + float(dR[1, 1]) * self.yn + float(dR[1, 2])
            r2z = float(dR[2, 0]) * self.xn + float(dR[2, 1]) * self.yn + float(dR[2, 2])
            if r2z > 1e-3:
                inv_z = 1.0 / r2z
                nx = r2x * inv_z
                ny = r2y * inv_z
                drx = float(dR[0, 0]) * self.vxn + float(dR[0, 1]) * self.vyn
                dry = float(dR[1, 0]) * self.vxn + float(dR[1, 1]) * self.vyn
                drz = float(dR[2, 0]) * self.vxn + float(dR[2, 1]) * self.vyn
                self.vxn = (drx - nx * drz) * inv_z
                self.vyn = (dry - ny * drz) * inv_z
                self.xn = nx
                self.yn = ny

        # 2. Predykcja stałej prędkości F(dt) + szum procesu Q(dt) w [rad^2]
        dt_n = max(dt / 0.033, 0.25)
        q_pos = tp.q_pos_rad2 * dt_n
        q_vel = tp.q_vel_rad2 * dt_n
        q_sz = tp.q_sz_rad2 * dt_n

        self.xn += self.vxn * dt
        self.px00 = self.px00 + 2.0 * dt * self.px01 + dt * dt * self.px11 + q_pos
        self.px01 = self.px01 + dt * self.px11
        self.px11 = self.px11 + q_vel

        self.yn += self.vyn * dt
        self.py00 = self.py00 + 2.0 * dt * self.py01 + dt * dt * self.py11 + q_pos
        self.py01 = self.py01 + dt * self.py11
        self.py11 = self.py11 + q_vel

        self.pw += q_sz
        self.ph += q_sz

        self.age += 1
        self.time_since_update += 1
        self.matched_cid = -1

    def update(self, det: ClusterDetection, fx: float, fy: float, cx0: float, cy0: float, tp: TrackerParams) -> None:
        r_pos = tp.r_pos_rad2
        r_sz = tp.r_sz_rad2
        zx = (float(det.cx) - cx0) / fx
        zy = (float(det.cy) - cy0) / fy
        zw = max(float(det.w) / fx, tp.min_sz_rad)
        zh = max(float(det.h) / fy, tp.min_sz_rad)

        # Aktualizacja 2x2 bloku X (forma Josepha)
        sx = self.px00 + r_pos
        kx0 = self.px00 / sx
        kx1 = self.px01 / sx
        yx = zx - self.xn
        self.xn += kx0 * yx
        self.vxn += kx1 * yx
        a00, a01 = 1.0 - kx0, 0.0
        a10, a11 = -kx1, 1.0
        ap00 = a00 * self.px00 + a01 * self.px01
        ap01 = a00 * self.px01 + a01 * self.px11
        ap10 = a10 * self.px00 + a11 * self.px01
        ap11 = a10 * self.px01 + a11 * self.px11
        self.px00 = ap00 * a00 + ap01 * a01 + kx0 * kx0 * r_pos
        self.px01 = ap00 * a10 + ap01 * a11 + kx0 * kx1 * r_pos
        self.px11 = ap10 * a10 + ap11 * a11 + kx1 * kx1 * r_pos

        # Aktualizacja 2x2 bloku Y (forma Josepha)
        sy = self.py00 + r_pos
        ky0 = self.py00 / sy
        ky1 = self.py01 / sy
        yy = zy - self.yn
        self.yn += ky0 * yy
        self.vyn += ky1 * yy
        b00, b01 = 1.0 - ky0, 0.0
        b10, b11 = -ky1, 1.0
        bp00 = b00 * self.py00 + b01 * self.py01
        bp01 = b00 * self.py01 + b01 * self.py11
        bp10 = b10 * self.py00 + b11 * self.py01
        bp11 = b10 * self.py01 + b11 * self.py11
        self.py00 = bp00 * b00 + bp01 * b01 + ky0 * ky0 * r_pos
        self.py01 = bp00 * b10 + bp01 * b11 + ky0 * ky1 * r_pos
        self.py11 = bp10 * b10 + bp11 * b11 + ky1 * ky1 * r_pos

        # Aktualizacja skalarna w_n, h_n (forma Josepha)
        sw = self.pw + r_sz
        kw = self.pw / sw
        self.wn = max(self.wn + kw * (zw - self.wn), tp.min_sz_rad)
        self.pw = (1.0 - kw) * (1.0 - kw) * self.pw + kw * kw * r_sz

        sh = self.ph + r_sz
        kh = self.ph / sh
        self.hn = max(self.hn + kh * (zh - self.hn), tp.min_sz_rad)
        self.ph = (1.0 - kh) * (1.0 - kh) * self.ph + kh * kh * r_sz

        self.hits += 1
        if det.epipolar_rescued:
            self.consec_rescues += 1
        else:
            self.intrinsic_hits += 1
            if det.epipolar_strong:
                self.epipolar_hits += 1
                self.consec_rescues = 0
        self.time_since_update = 0
        self.last_events = int(det.n_events)
        self.matched_cid = det.cid


class DvsSortTracker:
    """Lekki wieloobiektowy tracker DVS-SORT w znormalizowanej przestrzeni promieni z natywnym SO(3) IMU-CMC."""

    def __init__(self, params: Optional[TrackerParams] = None):
        self.params = params if params is not None else TrackerParams()
        self._tracks: List[_KalmanTrack] = []
        self._next_id: int = 1
        self._last_t: Optional[float] = None

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_t = None

    def _is_confirmed(self, tr: _KalmanTrack) -> bool:
        if tr.intrinsic_hits <= 0:
            return False
        p = self.params
        return (tr.hits >= p.min_hits) or (
            p.instant_confirm_events > 0 and tr.last_events >= p.instant_confirm_events
        )

    def predict_confirmed_priors(
        self,
        t_curr: float,
        intr: Optional[Dict[str, float]] = None,
        cal_ts: Optional[np.ndarray] = None,
        cal_w: Optional[np.ndarray] = None,
        lag_s: float = 0.0,
        dR_override: Optional[np.ndarray] = None,
    ) -> List[TrackPrior]:
        """Niemutująca predykcja potwierdzonych ścieżek do t_curr (pętla zwrotna M3 -> M2)."""
        if self._last_t is None or not self._tracks:
            return []
        raw_dt = float(t_curr - self._last_t)
        if raw_dt <= 0.0 or raw_dt > self.params.max_dt_s:
            return []

        fx, fy, cx0, cy0 = _resolve_cam_intr(intr, self.params.ref_focal_px)
        dR = dR_override
        if dR is None and cal_ts is not None and cal_w is not None and len(cal_ts) > 0:
            dR = integrate_delta_rotation(self._last_t, t_curr, cal_ts, cal_w, lag_s)

        priors: List[TrackPrior] = []
        for tr in self._tracks:
            if not self._is_confirmed(tr):
                continue
            tr_p = copy.copy(tr)
            tr_p.predict(raw_dt, self.params, dR=dR)
            cx = fx * tr_p.xn + cx0
            cy = fy * tr_p.yn + cy0
            w = fx * tr_p.wn
            h = fy * tr_p.hn
            priors.append(
                TrackPrior(
                    track_id=tr_p.id,
                    cx=cx,
                    cy=cy,
                    x0=cx - 0.5 * w,
                    y0=cy - 0.5 * h,
                    w=w,
                    h=h,
                    hits=tr_p.hits,
                    epipolar_hits=tr_p.epipolar_hits,
                    consec_rescues=tr_p.consec_rescues,
                )
            )
        return priors

    def step(
        self,
        detections: List[ClusterDetection],
        t_curr: float,
        intr: Optional[Dict[str, float]] = None,
        cal_ts: Optional[np.ndarray] = None,
        cal_w: Optional[np.ndarray] = None,
        lag_s: float = 0.0,
        dR_override: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Wykonuje 1 krok trackera (predykcja + SO(3) IMU-CMC + asocjacja węgierska w rad + aktualizacja)."""
        p = self.params
        fx, fy, cx0, cy0 = _resolve_cam_intr(intr, p.ref_focal_px)
        max_dist_rad = _resolve_max_dist_rad(p, fx, fy)
        dets = sorted(detections, key=lambda d: d.cid)

        # Wyznacz dt oraz macierz rotacji dR dla IMU-CMC
        dt = 0.040
        dR = dR_override
        if self._last_t is not None:
            raw_dt = float(t_curr - self._last_t)
            if raw_dt <= 0.0 or raw_dt > p.max_dt_s:
                self._tracks.clear()
                dR = None
                dt = 0.040
            else:
                dt = raw_dt
                if dR is None and cal_ts is not None and cal_w is not None:
                    dR = integrate_delta_rotation(self._last_t, t_curr, cal_ts, cal_w, lag_s)
        self._last_t = float(t_curr)

        # 1. Predykcja wszystkich istniejących ścieżek w przestrzeni promieni
        for tr in self._tracks:
            tr.predict(dt, p, dR=dR)

        # 2. Budowa macierzy kosztu (hybrydowy IoU + kątowa odległość centroidu [rad]) i asocjacja węgierska
        n_t = len(self._tracks)
        n_d = len(dets)
        matched_t: Set[int] = set()
        matched_d: Set[int] = set()
        matches: List[Tuple[int, int]] = []

        if n_t > 0 and n_d > 0:
            cost = np.full((n_t, n_d), 1e3, dtype=np.float64)
            valid_pair = np.zeros((n_t, n_d), dtype=bool)
            for ti, tr in enumerate(self._tracks):
                tb = tr.bbox_ray()
                for di, det in enumerate(dets):
                    dxn = (float(det.cx) - cx0) / fx
                    dyn = (float(det.cy) - cy0) / fy
                    db = ((float(det.x0) - cx0) / fx, (float(det.y0) - cy0) / fy, float(det.w) / fx, float(det.h) / fy)
                    iou = compute_iou(tb, db)
                    dist_rad = math.hypot(tr.xn - dxn, tr.yn - dyn)
                    if iou >= p.iou_threshold or dist_rad <= max_dist_rad:
                        cost[ti, di] = 0.7 * (1.0 - iou) + 0.3 * min(dist_rad / max(max_dist_rad, 1e-9), 1.0)
                        valid_pair[ti, di] = True
            for ti, di in hungarian_assignment(cost):
                if valid_pair[ti, di]:
                    matches.append((ti, di))
                    matched_t.add(ti)
                    matched_d.add(di)

        # 3. Aktualizacja dopasowanych ścieżek
        confirmed_cids: Set[int] = set()
        for ti, di in matches:
            self._tracks[ti].update(dets[di], fx, fy, cx0, cy0, p)
            if self._is_confirmed(self._tracks[ti]):
                confirmed_cids.add(dets[di].cid)

        # 4. Inicjalizacja nowych ścieżek dla niedopasowanych detekcji
        for di in range(n_d):
            if di in matched_d:
                continue
            tr = _KalmanTrack(self._next_id, dets[di], fx, fy, cx0, cy0, p)
            self._next_id += 1
            self._tracks.append(tr)
            if self._is_confirmed(tr):
                confirmed_cids.add(dets[di].cid)

        # 5. Usuwanie wygasłych ścieżek
        self._tracks = [tr for tr in self._tracks if tr.time_since_update <= p.max_age]

        out_tracks: List[TrackedObject] = []
        for tr in self._tracks:
            conf = self._is_confirmed(tr)
            if conf:
                out_tracks.append(
                    TrackedObject(
                        id=tr.id,
                        matched_cid=tr.matched_cid,
                        cx=fx * tr.xn + cx0,
                        cy=fy * tr.yn + cy0,
                        vx=fx * tr.vxn,
                        vy=fy * tr.vyn,
                        w=fx * tr.wn,
                        h=fy * tr.hn,
                        hits=tr.hits,
                        age=tr.age,
                        time_since_update=tr.time_since_update,
                        confirmed=True,
                        epipolar_hits=tr.epipolar_hits,
                        consec_rescues=tr.consec_rescues,
                        xn=tr.xn,
                        yn=tr.yn,
                        vxn=tr.vxn,
                        vyn=tr.vyn,
                        wn=tr.wn,
                        hn=tr.hn,
                    )
                )

        return {
            "confirmed_cids": confirmed_cids,
            "tracks": out_tracks,
            "n_input_clusters": n_d,
            "n_confirmed_clusters": len(confirmed_cids),
            "n_suppressed_clusters": n_d - len(confirmed_cids),
        }
