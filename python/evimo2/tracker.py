"""Moduł III: Lekki tracker międzyklatkowy DVS-SORT (6-stanowy Kalman + Węgierski + IMU-CMC).

Adaptacja SORT (Bewley et al., ICIP 2016) oraz śledzenia IMO z DVS+IMU (Falanga, Kleber & Scaramuzza,
Science Robotics 2020) zaprojektowana specjalnie pod kamery zdarzeniowe DVS i fuzję z IMU (ZERO zależności poza NumPy,
100% zgodności bitowej z `cpp/include/tracker.hpp`):
  * Stan 6D: x = [cx, cy, vx, vy, w, h]^T (prędkość [px/s], rozmiary jako wolnozmienny random-walk
    bez pochodnych dw/dt, dh/dt — chroni przed "oddychaniem" krawędziowych klastrów DVS).
  * Pomiar 4D: z = [x_bar_ev, y_bar_ev, w, h]^T — centroid ważony zdarzeniami klastra zamiast środka bboxa.
  * IMU Camera Motion Compensation (CMC): przed asocjacją obracamy predykowany promień centroidu
    macierzą dR = R_wc(t_curr)^T R_wc(t_prev) z żyroskopu.
  * Rzeczywiste dt [s] w macierzy przejścia F(dt) i szumie procesu Q(dt) (zgodność z oknami Dual-Trigger).
  * Dokładny algorytm węgierski (Kuhn–Munkres O(M^3)) na koszcie hybrydowym (IoU + odległość centroidów).
  * Histereza narodzin (`min_hits = 2`) z natychmiastowym potwierdzeniem dużych klastrów (`instant_confirm_events`)
    — wycina pojedyncze 1-klatkowe migotania FP bez gubienia nagłych impulsywnych IMO.
"""
import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .epipolar import TrackPrior
from .rotcomp import integrate_delta_rotation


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
    """Parametry lekkiego trackera DVS-SORT."""
    min_hits: int = 2
    max_age: int = 3
    iou_threshold: float = 0.15
    max_dist_px: float = 48.0
    instant_confirm_events: int = 3500
    max_dt_s: float = 0.25


@dataclass
class TrackedObject:
    """Stan śledzonego obiektu IMO w bieżącym oknie."""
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
    """Wewnętrzna ścieżka z blokowo-rozsprzęgniętym 6-stanowym filtrem Kalmana [cx, cy, vx, vy, w, h].

    Matematycznie w 100% równoważna pełnemu 6x6 KF z diagonalnymi blokami F, H, Q, R, P_0,
    ale bez odwracania macierzy 4x4 (każda kowariancja innowacji jest skalarem!).
    """

    def __init__(self, track_id: int, det: ClusterDetection):
        self.id = track_id
        self.matched_cid = det.cid
        # Blok X: [cx, vx] + macierz 2x2 Px (vx w fizycznych [px/s] -> sigma_v0 = 200 px/s)
        self.cx = float(det.cx)
        self.vx = 0.0
        self.px00, self.px01, self.px11 = 16.0, 0.0, 40000.0
        # Blok Y: [cy, vy] + macierz 2x2 Py
        self.cy = float(det.cy)
        self.vy = 0.0
        self.py00, self.py01, self.py11 = 16.0, 0.0, 40000.0
        # Bloki skalarne w, h (wolnozmienny random-walk bez dw/dt, dh/dt)
        self.w = max(float(det.w), 4.0)
        self.pw = 25.0
        self.h = max(float(det.h), 4.0)
        self.ph = 25.0

        self.age = 1
        self.hits = 1
        self.intrinsic_hits = 0 if det.epipolar_rescued else 1
        self.epipolar_hits = 1 if (not det.epipolar_rescued and det.epipolar_strong) else 0
        self.consec_rescues = 1 if det.epipolar_rescued else 0
        self.time_since_update = 0
        self.last_events = int(det.n_events)

    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.cx - 0.5 * self.w, self.cy - 0.5 * self.h, self.w, self.h)

    def predict(
        self,
        dt: float,
        dR: Optional[np.ndarray] = None,
        intr: Optional[Dict[str, float]] = None,
    ) -> None:
        # 1. Kompensacja rotacji kamery IMU-CMC w układzie promieni
        if dR is not None and intr is not None:
            fx, fy = float(intr["fx"]), float(intr["fy"])
            cx0, cy0 = float(intr["cx"]), float(intr["cy"])
            rx = (self.cx - cx0) / fx
            ry = (self.cy - cy0) / fy
            r2x = float(dR[0, 0]) * rx + float(dR[0, 1]) * ry + float(dR[0, 2])
            r2y = float(dR[1, 0]) * rx + float(dR[1, 1]) * ry + float(dR[1, 2])
            r2z = float(dR[2, 0]) * rx + float(dR[2, 1]) * ry + float(dR[2, 2])
            if r2z > 1e-3:
                self.cx = fx * (r2x / r2z) + cx0
                self.cy = fy * (r2y / r2z) + cy0

        # 2. Predykcja stałej prędkości F(dt) + szum procesu Q(dt)
        dt_n = max(dt / 0.033, 0.25)
        q_pos = 4.0 * dt_n
        q_vel = 4000.0 * dt_n
        q_sz = 6.0 * dt_n

        self.cx += self.vx * dt
        self.px00 = self.px00 + 2.0 * dt * self.px01 + dt * dt * self.px11 + q_pos
        self.px01 = self.px01 + dt * self.px11
        self.px11 = self.px11 + q_vel

        self.cy += self.vy * dt
        self.py00 = self.py00 + 2.0 * dt * self.py01 + dt * dt * self.py11 + q_pos
        self.py01 = self.py01 + dt * self.py11
        self.py11 = self.py11 + q_vel

        self.pw += q_sz
        self.ph += q_sz

        self.age += 1
        self.time_since_update += 1
        self.matched_cid = -1

    def update(self, det: ClusterDetection) -> None:
        r_pos = 9.0
        r_sz = 16.0

        # Aktualizacja 2x2 bloku X (forma Josepha)
        sx = self.px00 + r_pos
        kx0 = self.px00 / sx
        kx1 = self.px01 / sx
        yx = float(det.cx) - self.cx
        self.cx += kx0 * yx
        self.vx += kx1 * yx
        a00, a01 = 1.0 - kx0, 0.0
        a10, a11 = -kx1, 1.0
        # P_new = A P A^T + K R K^T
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
        yy = float(det.cy) - self.cy
        self.cy += ky0 * yy
        self.vy += ky1 * yy
        b00, b01 = 1.0 - ky0, 0.0
        b10, b11 = -ky1, 1.0
        bp00 = b00 * self.py00 + b01 * self.py01
        bp01 = b00 * self.py01 + b01 * self.py11
        bp10 = b10 * self.py00 + b11 * self.py01
        bp11 = b10 * self.py01 + b11 * self.py11
        self.py00 = bp00 * b00 + bp01 * b01 + ky0 * ky0 * r_pos
        self.py01 = bp00 * b10 + bp01 * b11 + ky0 * ky1 * r_pos
        self.py11 = bp10 * b10 + bp11 * b11 + ky1 * ky1 * r_pos

        # Aktualizacja skalarna w, h (forma Josepha)
        sw = self.pw + r_sz
        kw = self.pw / sw
        self.w = max(self.w + kw * (float(det.w) - self.w), 4.0)
        self.pw = (1.0 - kw) * (1.0 - kw) * self.pw + kw * kw * r_sz

        sh = self.ph + r_sz
        kh = self.ph / sh
        self.h = max(self.h + kh * (float(det.h) - self.h), 4.0)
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
    """Lekki wieloobiektowy tracker DVS-SORT z kompensacją rotacji IMU-CMC i histerezą migotań."""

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

        dR = dR_override
        if dR is None and cal_ts is not None and cal_w is not None and len(cal_ts) > 0:
            dR = integrate_delta_rotation(self._last_t, t_curr, cal_ts, cal_w, lag_s)

        priors: List[TrackPrior] = []
        for tr in self._tracks:
            if not self._is_confirmed(tr):
                continue
            tr_p = copy.copy(tr)
            tr_p.predict(raw_dt, dR=dR, intr=intr)
            priors.append(
                TrackPrior(
                    track_id=tr_p.id,
                    cx=tr_p.cx,
                    cy=tr_p.cy,
                    x0=tr_p.cx - 0.5 * tr_p.w,
                    y0=tr_p.cy - 0.5 * tr_p.h,
                    w=tr_p.w,
                    h=tr_p.h,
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
        """Wykonuje 1 krok trackera (predykcja + IMU-CMC + asocjacja węgierska + aktualizacja)."""
        p = self.params
        dets = sorted(detections, key=lambda d: d.cid)

        # Wyznacz dt oraz macierz rotacji dR dla IMU-CMC
        dt = 0.040
        dR = dR_override
        if self._last_t is not None:
            raw_dt = float(t_curr - self._last_t)
            if raw_dt <= 0.0 or raw_dt > p.max_dt_s:
                # Duża przerwa w strumieniu -> resetujemy nieaktualne ścieżki
                self._tracks.clear()
                dR = None
                dt = 0.040
            else:
                dt = raw_dt
                if dR is None and cal_ts is not None and cal_w is not None:
                    dR = integrate_delta_rotation(self._last_t, t_curr, cal_ts, cal_w, lag_s)
        self._last_t = float(t_curr)

        # 1. Predykcja wszystkich istniejących ścieżek
        for tr in self._tracks:
            tr.predict(dt, dR=dR, intr=intr)

        # 2. Budowa macierzy kosztu (hybrydowy IoU + odległość centroidu) i asocjacja węgierska
        n_t = len(self._tracks)
        n_d = len(dets)
        matched_t: Set[int] = set()
        matched_d: Set[int] = set()
        matches: List[Tuple[int, int]] = []

        if n_t > 0 and n_d > 0:
            cost = np.full((n_t, n_d), 1e3, dtype=np.float64)
            valid_pair = np.zeros((n_t, n_d), dtype=bool)
            for ti, tr in enumerate(self._tracks):
                tb = tr.bbox()
                for di, det in enumerate(dets):
                    db = (det.x0, det.y0, det.w, det.h)
                    iou = compute_iou(tb, db)
                    dist = float(np.hypot(tr.cx - det.cx, tr.cy - det.cy))
                    if iou >= p.iou_threshold or dist <= p.max_dist_px:
                        cost[ti, di] = 0.7 * (1.0 - iou) + 0.3 * min(dist / max(p.max_dist_px, 1e-6), 1.0)
                        valid_pair[ti, di] = True
            for ti, di in hungarian_assignment(cost):
                if valid_pair[ti, di]:
                    matches.append((ti, di))
                    matched_t.add(ti)
                    matched_d.add(di)

        # 3. Aktualizacja dopasowanych ścieżek
        confirmed_cids: Set[int] = set()
        for ti, di in matches:
            self._tracks[ti].update(dets[di])
            if self._is_confirmed(self._tracks[ti]):
                confirmed_cids.add(dets[di].cid)

        # 4. Inicjalizacja nowych ścieżek dla niedopasowanych detekcji
        for di in range(n_d):
            if di in matched_d:
                continue
            tr = _KalmanTrack(self._next_id, dets[di])
            self._next_id += 1
            self._tracks.append(tr)
            if self._is_confirmed(tr):
                confirmed_cids.add(dets[di].cid)

        # 5. Usuwanie wygasłych ścieżek (bez podwójnego zliczania time_since_update!)
        self._tracks = [tr for tr in self._tracks if tr.time_since_update <= p.max_age]

        out_tracks: List[TrackedObject] = []
        for tr in self._tracks:
            conf = self._is_confirmed(tr)
            if conf:
                out_tracks.append(
                    TrackedObject(
                        id=tr.id,
                        matched_cid=tr.matched_cid,
                        cx=tr.cx,
                        cy=tr.cy,
                        vx=tr.vx,
                        vy=tr.vy,
                        w=tr.w,
                        h=tr.h,
                        hits=tr.hits,
                        age=tr.age,
                        time_since_update=tr.time_since_update,
                        confirmed=True,
                        epipolar_hits=tr.epipolar_hits,
                        consec_rescues=tr.consec_rescues,
                    )
                )

        return {
            "confirmed_cids": confirmed_cids,
            "tracks": out_tracks,
            "n_input_clusters": n_d,
            "n_confirmed_clusters": len(confirmed_cids),
            "n_suppressed_clusters": n_d - len(confirmed_cids),
        }
