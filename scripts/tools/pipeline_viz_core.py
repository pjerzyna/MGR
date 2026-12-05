#!/usr/bin/env python3
"""Rdzeń wizualizacji pełnego potoku detekcji i śledzenia IMO (M1 + M2 + M3, ZERO GT).

Moduł współdzielony przez:
  * `scripts/visualize_imo.py`   — generator 3-panelowych animacji (WebP/GIF) i klatek PNG dla dowolnej sekwencji EVIMO2,
  * `scripts/play_imo_live.py`   — lekki interaktywny odtwarzacz okienkowy PyQt6 z pauzą, przewijaniem i przełączaniem warstw.

Nie wymaga GUI (czysty Python + NumPy + Pillow), dzięki czemu działa także bez środowiska graficznego (headless / RPi 5).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import evimo2 as ev
from evimo2.kinematics import dilate

DEFAULT_DATA_ROOT = REPO_ROOT / "data/npz_left_camera_imo/left_camera/imo"
DEFAULT_OUT_DIR = REPO_ROOT / "results/v2_epipolar_foe/sota_eval/comparisons"

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# Krótkie opisy dla 10 głównych sekwencji benchmarkowych (priorytet na liście rozwijanej GUI)
FEATURED_META: Dict[str, Tuple[int, str]] = {
    "scene14_05": (1, "Kat. II — rotacja + translacja + szybkie IMO"),
    "scene13_05": (2, "Kat. III — szybki ruch + silny zysk adaptive 15–40 ms"),
    "scene14_04": (3, "Kat. II — rotacja + mały ruch IMO"),
    "scene15_02": (4, "Kat. III — złożony ruch + wysokie fIoU"),
    "scene13_01": (5, "Kat. III — gęste tło + bardzo silna paralaksa"),
    "scene14_03": (6, "Kat. III — złożony ruch 6-DoF"),
    "scene13_02": (7, "Kat. II — szybka rotacja + gęste tło"),
    "scene13_00": (8, "Kat. I — statyczna (ZUPT)"),
    "scene6_03":  (9, "Kat. I — statyczna (ZUPT)"),
    "scene15_05": (10, "Kat. I — statyczna (ZUPT)"),
}


def short_seq_name(seq_name: str) -> str:
    """Zamienia np. `scene14_dyn_test_05_000000` -> `scene14_05`."""
    parts = seq_name.split("_")
    if len(parts) >= 4:
        return f"{parts[0]}_{parts[3]}"
    return seq_name


def describe_sequence(seq_path: Path) -> str:
    tag = short_seq_name(seq_path.name)
    if tag in FEATURED_META:
        return f"{tag}  ({FEATURED_META[tag][1]})"
    split = seq_path.parent.name
    return f"{tag}  ({split}/{seq_path.name})"


def discover_evimo2_sequences(data_root: Path = DEFAULT_DATA_ROOT) -> List[Tuple[str, Path, str]]:
    """Zwraca posortowaną listę `(short_tag, path, label)` wszystkich sekwencji EVIMO2."""
    if not data_root.exists():
        return []
    found: List[Tuple[int, str, Path, str]] = []
    for p in sorted(data_root.glob("*/*")):
        if p.is_dir() and (p / "dataset_events_t.npy").exists():
            tag = short_seq_name(p.name)
            prio = FEATURED_META[tag][0] if tag in FEATURED_META else 100
            found.append((prio, tag, p, describe_sequence(p)))
    found.sort(key=lambda item: (item[0], item[1]))
    return [(tag, p, lbl) for _, tag, p, lbl in found]


def resolve_sequence_path(spec: str, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    """Rozwiązuje ścieżkę sekwencji po pełnej ścieżce, nazwie katalogu lub skrócie (np. `scene14_05`)."""
    p = Path(spec)
    if p.is_dir() and (p / "dataset_events_t.npy").exists():
        return p.resolve()
    seqs = discover_evimo2_sequences(data_root)
    spec_l = spec.strip().lower()
    for tag, sp, _ in seqs:
        if spec_l in (tag.lower(), sp.name.lower()):
            return sp.resolve()
    for tag, sp, _ in seqs:
        if spec_l in sp.name.lower():
            return sp.resolve()
    avail = ", ".join(tag for tag, _, _ in seqs)
    raise FileNotFoundError(
        f"Nie znaleziono sekwencji '{spec}'. Dostępne skróty: {avail}"
    )


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _find_frames(info: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("meta/frames", "frames", "meta"):
        if key in info and isinstance(info[key], (list, dict)):
            val = info[key]
            return val if isinstance(val, list) else val.get("frames", [])
    return []


def _mask_outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    if not mask.any():
        return mask
    return dilate(mask, width) & ~mask


@dataclass
class PipelineVizConfig:
    slice_mode: str = "adaptive"      # "adaptive" (Dual-Trigger 15-40ms) lub "fixed" (40ms)
    dt_min_ms: float = 15.0
    dt_max_ms: float = 40.0
    n_target: int = 60000
    n_min: int = 5000
    window_ms: float = 40.0
    step_ms: float = 40.0
    tau: float = 0.30
    blur: int = 3
    t_start: Optional[float] = None
    start_frac: float = 0.08
    span_s: Optional[float] = None
    max_frames: int = 120
    stride: int = 1
    use_gt_ref: bool = True           # GT (Vicon) używane WYŁĄCZNIE jako zielony kontur ref. i metryki w HUD


@dataclass
class SequenceData:
    path: Path
    tag: str
    title: str
    intr: Dict[str, Any]
    t_ev: np.ndarray
    xy_ev: np.ndarray
    p_ev: np.ndarray
    lut: ev.UndistortLUT
    cal_ts: np.ndarray
    cal_w: np.ndarray
    raw_acc: np.ndarray
    lag_s: float
    sync_valid: bool
    has_gt: bool
    fts: Dict[int, float] = field(default_factory=dict)
    valid_fids: List[int] = field(default_factory=list)
    fid_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    kin: Dict[str, Any] = field(default_factory=dict)
    z_mask: Any = None
    gt_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)

    def get_gt(self, fid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zwraca `(excl, fmask, gt_outline_640x480)` dla danej klatki GT (z cache)."""
        if fid not in self.gt_cache:
            tsf = self.fts[fid]
            excl, fmask = ev.regions_for_frame(
                self.z_mask, fid, tsf, self.kin,
                slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6,
            )
            raw_mask = self.z_mask[f"mask_{fid:010d}"]
            outline = np.zeros((480, 640), dtype=bool)
            for uid in np.unique(raw_mask):
                if uid == 0:
                    continue
                k_id = str(int(uid // 1000))
                if k_id in self.kin:
                    ki = int(np.clip(np.searchsorted(self.kin[k_id]["ts"], tsf), 0, len(self.kin[k_id]["v"]) - 1))
                    if float(self.kin[k_id]["v"][ki]) > 0.3:
                        outline |= _mask_outline(raw_mask == uid, width=2)
            self.gt_cache[fid] = (excl, fmask, outline)
        return self.gt_cache[fid]


def load_sequence_data(seq_path: Path, use_gt_ref: bool = True) -> SequenceData:
    """Ładuje zdarzenia, IMU, intrynsyki, wykonuje Auto-Sync MAP-CMax (ZERO GT) i opcjonalnie wczytuje GT ref."""
    intr = json.loads((seq_path / "dataset_intrinsics.json").read_text())
    t_ev, xy_ev, p_ev = ev.load_events(seq_path)
    lut = ev.UndistortLUT(intr)
    raw_imu = np.load(seq_path / "dataset_imu.npy")
    cal_ts = raw_imu[:, 0].astype(np.float64)
    cal_w = ev.calibrated_gyro(raw_imu[:, 1:4])
    raw_acc = raw_imu[:, 4:7].astype(np.float64)

    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut)
    lag_s = float(sync_res["lag_s"])
    sync_valid = bool(sync_res.get("valid", False))

    has_gt = False
    fts: Dict[int, float] = {}
    valid_fids: List[int] = []
    fid_ts = np.empty(0, dtype=np.float64)
    kin: Dict[str, Any] = {}
    z_mask = None

    if use_gt_ref and (seq_path / "dataset_mask.npz").exists() and (seq_path / "dataset_info.npz").exists():
        try:
            info = ev.load_info(seq_path)
            z_mask = np.load(seq_path / "dataset_mask.npz")
            fts = {
                int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
                for i, d in enumerate(_find_frames(info))
                if "ts" in d
            }
            _, tracks_gt = ev.load_tracks(info)
            kin = ev.kinematics(tracks_gt, "R*S", 0.025)
            valid_fids = sorted(
                f for f in fts
                if f"mask_{f:010d}" in z_mask and t_ev[0] + 0.05 <= fts[f] <= t_ev[-1] - 0.05
            )
            if valid_fids:
                fid_ts = np.array([fts[f] for f in valid_fids], dtype=np.float64)
                has_gt = True
        except Exception:
            has_gt = False

    return SequenceData(
        path=seq_path,
        tag=short_seq_name(seq_path.name),
        title=describe_sequence(seq_path),
        intr=intr,
        t_ev=t_ev,
        xy_ev=xy_ev,
        p_ev=p_ev,
        lut=lut,
        cal_ts=cal_ts,
        cal_w=cal_w,
        raw_acc=raw_acc,
        lag_s=lag_s,
        sync_valid=sync_valid,
        has_gt=has_gt,
        fts=fts,
        valid_fids=valid_fids,
        fid_ts=fid_ts,
        kin=kin,
        z_mask=z_mask,
    )


def _prep_slice_win(sl: Dict[str, Any], seq: SequenceData) -> Dict[str, Any]:
    i0, i1, tc, wlen = sl["i0"], sl["i1"], sl["tc"], sl["wlen"]
    te = seq.t_ev[i0:i1].astype(np.float64)
    xy = seq.xy_ev[i0:i1]
    pe = (seq.p_ev[i0:i1] != 0).astype(np.uint8)
    bx, by = seq.lut.lookup(xy[:, 0].astype(np.int32), xy[:, 1].astype(np.int32))
    nst = max(2, int(round(wlen / 0.001)))
    return {
        "tc": tc,
        "wlen": wlen,
        "te": te,
        "pe": pe,
        "pix": xy.astype(np.float32),
        "bearing": np.stack([bx, by, np.ones_like(bx)], axis=1),
        "grid": np.linspace(sl["t_start"], sl["t_end"], nst + 1),
        "kref": nst // 2,
        "intr": seq.intr,
    }


def _render_raw_panel(pix: np.ndarray, pe: np.ndarray, W: int = 640, H: int = 480) -> np.ndarray:
    img = np.full((H, W, 3), (13, 17, 23), dtype=np.uint8)
    px = np.clip(np.rint(pix[:, 0]).astype(np.int32), 0, W - 1)
    py = np.clip(np.rint(pix[:, 1]).astype(np.int32), 0, H - 1)
    off = pe == 0
    on = pe > 0
    img[py[off], px[off]] = (230, 159, 45)   # OFF: ciepły bursztyn
    img[py[on], px[on]] = (56, 189, 248)     # ON: jasny cyjan
    return img


def _render_det_panel(
    xs: np.ndarray,
    ys: np.ndarray,
    imo_mask: np.ndarray,
    imo_color: Tuple[int, int, int],
    W: int = 640,
    H: int = 480,
) -> np.ndarray:
    img = np.full((H, W, 3), (13, 17, 23), dtype=np.uint8)
    px = np.rint(xs).astype(np.int32)
    py = np.rint(ys).astype(np.int32)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    px_ok, py_ok = px[ok], py[ok]
    imo_ok = imo_mask[ok]

    img[py_ok[~imo_ok], px_ok[~imo_ok]] = (68, 86, 114)  # stonowane tło
    img[py_ok[imo_ok], px_ok[imo_ok]] = imo_color        # wykryte IMO
    return img


@dataclass
class TrackSnapshot:
    id: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class FrameRecord:
    index: int
    t_c: float
    wlen_ms: float
    trig_tag: str
    n_events: int
    omega_norm: float
    lag_ms: float
    raw_rgb: np.ndarray             # (480, 640, 3) uint8
    m1_rgb: np.ndarray              # (480, 640, 3) uint8 (bez konturu GT — nakładany dynamicznie!)
    m3_rgb: np.ndarray              # (480, 640, 3) uint8
    gt_outline: Optional[np.ndarray]  # (480, 640) bool lub None
    foe: Dict[str, Any]
    intr: Dict[str, Any]
    tracks: List[TrackSnapshot]
    n_m1_clusters: int
    n_m3_clusters: int
    n_rescued: int
    compute_ms: float
    has_gt: bool
    tp1: int = 0
    fp1: int = 0
    tp3: int = 0
    fp3: int = 0
    p_cnt: int = 0
    n_cnt: int = 0
    fpr1: float = 0.0
    rec1: float = 0.0
    f1_1: float = 0.0
    fpr3: float = 0.0
    rec3: float = 0.0
    f1_3: float = 0.0


def build_slices(seq: SequenceData, cfg: PipelineVizConfig) -> List[Dict[str, Any]]:
    t_ev_min = float(seq.t_ev[0]) + 0.06
    t_ev_max = float(seq.t_ev[-1]) - 0.06
    dur = max(t_ev_max - t_ev_min, 0.1)

    t0 = cfg.t_start if cfg.t_start is not None else (t_ev_min + dur * max(0.0, min(0.9, cfg.start_frac)))
    t0 = max(t_ev_min, min(t0, t_ev_max - 0.05))
    t1 = min(t_ev_max, t0 + cfg.span_s) if cfg.span_s is not None else t_ev_max

    need_raw_windows = cfg.max_frames * max(1, cfg.stride) if cfg.max_frames > 0 else -1
    if cfg.slice_mode == "adaptive":
        acfg = ev.AdaptiveWindowConfig(
            dt_min=cfg.dt_min_ms * 1e-3,
            dt_max=cfg.dt_max_ms * 1e-3,
            n_target=cfg.n_target,
            n_min=cfg.n_min,
        )
        return ev.generate_adaptive_windows(seq.t_ev, t0, t1, acfg, max_windows=need_raw_windows)
    return ev.generate_fixed_windows(
        seq.t_ev, t0, t1,
        cfg.window_ms * 1e-3,
        cfg.step_ms * 1e-3,
        max_windows=need_raw_windows,
        n_min=cfg.n_min,
    )


def iter_pipeline_frames(
    seq: SequenceData,
    cfg: PipelineVizConfig,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Iterator[Tuple[FrameRecord, int]]:
    """Generator przetwarzający okna pełnym potokiem `M1+M2+M3` i zwracający `(FrameRecord, total_expected)`."""
    slices = build_slices(seq, cfg)
    stride = max(1, cfg.stride)
    total_expected = (len(slices) + stride - 1) // stride
    if cfg.max_frames > 0:
        total_expected = min(total_expected, cfg.max_frames)

    sm = ev.FoeTemporalSmoother()
    tracker = ev.DvsSortTracker()
    emitted = 0

    for idx_s, sl in enumerate(slices):
        if cancel_check is not None and cancel_check():
            return
        if cfg.max_frames > 0 and emitted >= cfg.max_frames:
            return

        t_wall0 = time.perf_counter()
        tc = float(sl["tc"])
        wlen = float(sl["wlen"])
        win = _prep_slice_win(sl, seq)
        te, pe = win["te"], win["pe"]
        if len(te) < cfg.n_min:
            continue

        xs_c, ys_c = ev.warp(win, seq.cal_ts, seq.cal_w, seq.lag_s)

        # Pełny potok: M1 (SO(3) + ON/OFF + adapt. blur) + M2 (FOE S^2 + AdaptNF + M3->M2) + M3 (DVS-SORT + consolidate/refine)
        priors = tracker.predict_confirmed_priors(
            tc, intr=seq.intr, cal_ts=seq.cal_ts, cal_w=seq.cal_w, lag_s=seq.lag_s
        )
        res = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, seq.intr,
            wlen=wlen, blur=cfg.blur, tau=cfg.tau,
            imu_ts=seq.cal_ts, cal_w=seq.cal_w, raw_acc=seq.raw_acc, pe=pe,
            foe_smoother=sm, lag_s=seq.lag_s, track_priors=priors,
            adaptive_thresholds=True, adaptive_blur=True,
        )
        cc, sc, rc = ev.consolidate_imo_clusters(
            res["cell_cluster_v2"], res["strong_cids"], res["rescued_cids"], merge_gap_cells=2
        )
        pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
        dets = ev.extract_cluster_detections(
            xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc
        )
        tr_res = tracker.step(
            dets, tc, intr=seq.intr, cal_ts=seq.cal_ts, cal_w=seq.cal_w, lag_s=seq.lag_s
        )
        ref_cell = ev.refine_confirmed_mask(cc, tr_res["confirmed_cids"], close_r=1, fill=True)
        pred_m3, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)
        compute_ms = (time.perf_counter() - t_wall0) * 1000.0

        if idx_s % stride != 0:
            continue

        pred_m1 = res["pred_v1"]
        imu_i = int(np.clip(np.searchsorted(seq.cal_ts, tc), 0, len(seq.cal_ts) - 1))
        omega_norm = float(np.linalg.norm(seq.cal_w[imu_i]))

        # Referencyjne GT (wyłącznie do konturu i metryk HUD — nie wchodzi nigdzie do algorytmu!)
        gt_outline = None
        has_gt_frame = False
        tp1 = fp1 = tp3 = fp3 = p_cnt = n_cnt = 0
        fpr1 = rec1 = f1_1 = fpr3 = rec3 = f1_3 = 0.0

        if cfg.use_gt_ref and seq.has_gt and len(seq.fid_ts) > 0:
            j = int(np.argmin(np.abs(seq.fid_ts - tc)))
            if abs(float(seq.fid_ts[j]) - tc) <= 0.025:
                fid = seq.valid_fids[j]
                excl, fmask, gt_outline = seq.get_gt(fid)
                px = np.clip(win["pix"][:, 0].astype(int), 0, 639)
                py = np.clip(win["pix"][:, 1].astype(int), 0, 479)
                posm, negm = fmask[py, px], ~excl[py, px]
                p_cnt, n_cnt = int(posm.sum()), int(negm.sum())
                tp1, fp1 = int((pred_m1 & posm).sum()), int((pred_m1 & negm).sum())
                tp3, fp3 = int((pred_m3 & posm).sum()), int((pred_m3 & negm).sum())
                fpr1 = 100.0 * fp1 / max(n_cnt, 1)
                rec1 = 100.0 * tp1 / max(p_cnt, 1) if p_cnt > 0 else 0.0
                pr1 = 100.0 * tp1 / max(tp1 + fp1, 1)
                f1_1 = 2.0 * pr1 * rec1 / max(pr1 + rec1, 1e-9)
                fpr3 = 100.0 * fp3 / max(n_cnt, 1)
                rec3 = 100.0 * tp3 / max(p_cnt, 1) if p_cnt > 0 else 0.0
                pr3 = 100.0 * tp3 / max(tp3 + fp3, 1)
                f1_3 = 2.0 * pr3 * rec3 / max(pr3 + rec3, 1e-9)
                has_gt_frame = True

        active_tracks = [
            TrackSnapshot(id=int(t.id), cx=float(t.cx), cy=float(t.cy), w=float(t.w), h=float(t.h))
            for t in tr_res["tracks"]
            if t.time_since_update == 0
        ]

        if cfg.slice_mode == "adaptive":
            trig_tag = "[N]" if sl.get("triggered_by_count", False) else "[dt]"
        else:
            trig_tag = "[fix]"

        foe_copy = {
            "valid": bool(res["foe"].get("valid", False)),
            "smoothed": bool(res["foe"].get("smoothed", False)),
            "coasted": bool(res["foe"].get("coasted", False)),
            "v_dir": np.array(res["foe"]["v_dir"], dtype=np.float64) if res["foe"].get("valid") else np.zeros(3),
        }

        rec = FrameRecord(
            index=emitted,
            t_c=tc,
            wlen_ms=wlen * 1000.0,
            trig_tag=trig_tag,
            n_events=len(te),
            omega_norm=omega_norm,
            lag_ms=seq.lag_s * 1000.0,
            raw_rgb=_render_raw_panel(win["pix"], pe),
            m1_rgb=_render_det_panel(xs_c, ys_c, pred_m1, (255, 115, 45)),
            m3_rgb=_render_det_panel(xs_c, ys_c, pred_m3, (255, 46, 99)),
            gt_outline=gt_outline,
            foe=foe_copy,
            intr=seq.intr,
            tracks=active_tracks,
            n_m1_clusters=int(res["n_clusters_v1"]),
            n_m3_clusters=len(active_tracks),
            n_rescued=int(res["n_track_rescued"]),
            compute_ms=compute_ms,
            has_gt=has_gt_frame,
            tp1=tp1, fp1=fp1, tp3=tp3, fp3=fp3, p_cnt=p_cnt, n_cnt=n_cnt,
            fpr1=fpr1, rec1=rec1, f1_1=f1_1, fpr3=fpr3, rec3=rec3, f1_3=f1_3,
        )
        emitted += 1
        yield rec, total_expected


# Cache czcionek (unikamy ponownego otwierania plików TTF per klatka)
_FONTS: Dict[Tuple[str, int], Any] = {}


def _get_font(bold: bool, size: int):
    key = ("b" if bold else "r", size)
    if key not in _FONTS:
        _FONTS[key] = load_font(FONT_BOLD_PATH if bold else FONT_REG_PATH, size)
    return _FONTS[key]


def _apply_gt_outline(rgb: np.ndarray, gt_outline: Optional[np.ndarray]) -> np.ndarray:
    if gt_outline is None or not gt_outline.any():
        return rgb
    out = rgb.copy()
    out[gt_outline] = (34, 211, 102)
    return out


def _draw_foe_overlay(
    draw: ImageDraw.ImageDraw,
    foe: Dict[str, Any],
    intr: Dict[str, Any],
    sx: float,
    sy: float,
    ox: int,
    oy: int,
):
    if not foe.get("valid", False):
        return
    v = foe["v_dir"]
    arrow_len = max(14.0, 20.0 * sx)
    for u in (120.0, 260.0, 380.0, 520.0):
        for wv in (110.0, 240.0, 370.0):
            ue, norm = ev.epipolar_direction(u, wv, v, intr)
            if norm < 1e-4:
                continue
            x0 = ox + int(u * sx)
            y0 = oy + int(wv * sy)
            x1 = x0 + int(ue[0] * arrow_len)
            y1 = y0 + int(ue[1] * arrow_len)
            draw.line([(x0, y0), (x1, y1)], fill=(56, 189, 248), width=max(1, int(round(sx * 1.4))))
            draw.ellipse([x1 - 2, y1 - 2, x1 + 2, y1 + 2], fill=(56, 189, 248))

    if abs(float(v[2])) > 0.15:
        fu = intr["fx"] * (float(v[0]) / float(v[2])) + intr["cx"]
        fv = intr["fy"] * (float(v[1]) / float(v[2])) + intr["cy"]
        if 15 <= fu <= 625 and 15 <= fv <= 465:
            fxp = ox + int(fu * sx)
            fyp = oy + int(fv * sy)
            r = max(7, int(10 * sx))
            draw.ellipse([fxp - r, fyp - r, fxp + r, fyp + r], outline=(250, 204, 21), width=2)
            draw.line([(fxp - r - 4, fyp), (fxp + r + 4, fyp)], fill=(250, 204, 21), width=1)
            draw.line([(fxp, fyp - r - 4), (fxp, fyp + r + 4)], fill=(250, 204, 21), width=1)


def _draw_track_boxes(
    draw: ImageDraw.ImageDraw,
    tracks: List[TrackSnapshot],
    sx: float,
    sy: float,
    ox: int,
    oy: int,
    W: int = 640,
    H: int = 480,
):
    f_small = _get_font(True, 12 if sx < 1.0 else 14)
    for tr in tracks:
        bx0 = ox + int(max(0.0, tr.cx - 0.5 * tr.w) * sx)
        by0 = oy + int(max(0.0, tr.cy - 0.5 * tr.h) * sy)
        bx1 = ox + int(min(W - 1.0, tr.cx + 0.5 * tr.w) * sx)
        by1 = oy + int(min(H - 1.0, tr.cy + 0.5 * tr.h) * sy)
        if (bx1 - bx0) < 10 or (by1 - by0) < 10:
            continue
        draw.rectangle([bx0, by0, bx1, by1], outline=(250, 204, 21), width=2)
        lbl = f"ID #{tr.id}"
        bh = 15 if sx < 1.0 else 18
        ly_t = max(oy + 2, by0 - bh - 1)
        tb = draw.textbbox((0, 0), lbl, font=f_small)
        bw = (tb[2] - tb[0]) + 8
        draw.rectangle([bx0, ly_t, bx0 + bw, ly_t + bh], fill=(250, 204, 21))
        draw.text((bx0 + 4, ly_t + 1), lbl, fill=(13, 17, 23), font=f_small)


def _draw_fitted_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    fill: Tuple[int, int, int],
    max_width: int,
    bold: bool = True,
    start_size: int = 16,
    min_size: int = 11,
) -> None:
    """Rysuje tekst automatycznie zmniejszając czcionkę, jeśli przekracza `max_width` (zero przycięć)."""
    for sz in range(start_size, min_size - 1, -1):
        font = _get_font(bold, sz)
        tb = draw.textbbox((0, 0), text, font=font)
        if (tb[2] - tb[0]) <= max_width or sz == min_size:
            draw.text(pos, text, fill=fill, font=font)
            return


def compose_frame_pil(
    rec: FrameRecord,
    *,
    view_mode: str = "3panel",       # "3panel" lub "full"
    show_foe: bool = True,
    show_tracks: bool = True,
    show_gt: bool = True,
    seq_title: str = "",
    frame_idx: int = 0,
    total_frames: int = 0,
) -> Image.Image:
    """Składa gotową klatkę wizualizacji (3-panelową lub powiększony widok pełnego potoku)."""
    W, H = 640, 480
    f_sub = _get_font(True, 14)
    f_hud = _get_font(False, 13)

    gt_ov = rec.gt_outline if show_gt else None
    foe_tag = (
        "FOE S²-Coasting" if rec.foe.get("coasted")
        else ("FOE S²-Smooth" if rec.foe.get("smoothed")
              else ("FOE aktywne" if rec.foe.get("valid") else "ZUPT / brak trans."))
    )
    rec1_str = f"{rec.rec1:5.1f}%" if rec.p_cnt > 0 else "  n/d "
    rec3_str = f"{rec.rec3:5.1f}%" if rec.p_cnt > 0 else "  n/d "
    f1_3_str = f"{rec.f1_3:5.1f}%" if rec.p_cnt > 0 else "  n/d "

    if view_mode == "full":
        PW, PH = 960, 720
        GAP, TOP_H, SUB_H, BOT_H = 12, 58, 28, 48
        CW = PW + 2 * GAP
        CH = TOP_H + SUB_H + PH + BOT_H + GAP
        sx, sy = PW / W, PH / H

        canvas = Image.new("RGB", (CW, CH), (18, 22, 30))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, CW, TOP_H], fill=(24, 30, 41))
        hdr = f"EVIMO2: {seq_title}  |  t = {rec.t_c:.2f} s  |  okno {rec.wlen_ms:.1f} ms {rec.trig_tag}  |  |ω| = {rec.omega_norm:.2f} rad/s"
        _draw_fitted_text(draw, (GAP, 8), hdr, (240, 246, 252), CW - 2 * GAP, bold=True, start_size=15)
        ly, lx = 34, GAP
        legend_items = [
            ((255, 46, 99), "Wykryte IMO (M1+M2+M3)"),
            ((56, 189, 248), "Pole FOE"),
            ((250, 204, 21), "Ramki DVS-SORT (M3)"),
        ]
        if show_gt and rec.has_gt:
            legend_items.append(((34, 211, 102), "Kontur GT (Vicon, ref.)"))
        for col, txt in legend_items:
            draw.rectangle([lx, ly + 2, lx + 12, ly + 14], fill=col)
            draw.text((lx + 16, ly), txt, fill=(195, 208, 224), font=f_hud)
            tb = draw.textbbox((0, 0), txt, font=f_hud)
            lx += 16 + (tb[2] - tb[0]) + 18

        py0 = TOP_H + SUB_H
        im3 = Image.fromarray(_apply_gt_outline(rec.m3_rgb, gt_ov)).resize((PW, PH), Image.BILINEAR)
        canvas.paste(im3, (GAP, py0))
        draw.rectangle([GAP, TOP_H + 2, GAP + PW, py0 - 2], fill=(28, 35, 48))
        draw.text(
            (GAP + 10, TOP_H + 6),
            f"Pełny potok SOTA (M1 + M2 FOE S² + M3 DVS-SORT, ZERO GT)  |  Auto-Sync {rec.lag_ms:+.1f} ms",
            fill=(255, 75, 130), font=f_sub,
        )
        draw.rectangle([GAP, py0, GAP + PW - 1, py0 + PH - 1], outline=(55, 65, 81), width=1)

        if show_foe:
            _draw_foe_overlay(draw, rec.foe, rec.intr, sx, sy, GAP, py0)
        if show_tracks:
            _draw_track_boxes(draw, rec.tracks, sx, sy, GAP, py0, W, H)

        fy = py0 + PH + 6
        if rec.has_gt:
            red_str = f"Redukcja FPR vs M1: {rec.fpr1 / max(rec.fpr3, 0.1):.1f}×" if rec.fpr1 > 1.0 else "Niskie tło"
            draw.text(
                (GAP + 8, fy),
                f"FPR: {rec.fpr3:5.1f}% (M1: {rec.fpr1:5.1f}%)  |  Recall: {rec3_str}  |  F1: {f1_3_str}  |  {red_str}",
                fill=(120, 235, 175), font=f_hud,
            )
        else:
            draw.text(
                (GAP + 8, fy),
                f"Zdarzenia: {rec.n_events:,}  |  Klastry M1→M3: {rec.n_m1_clusters}→{rec.n_m3_clusters}  |  Brak masek GT (tryb 100% autonomiczny)",
                fill=(120, 235, 175), font=f_hud,
            )
        draw.text(
            (GAP + 8, fy + 20),
            f"Klatka {frame_idx + 1}/{max(total_frames, 1)}  |  Ścieżki M3: {rec.n_m3_clusters}  |  {foe_tag}  |  Bramka M3→M2: {rec.n_rescued}",
            fill=(140, 210, 255), font=f_hud,
        )
        return canvas

    # Domyślny widok 3-panelowy: Surowe DVS | Tylko Moduł I | Pełny potok M1+M2+M3
    PW, PH = 480, 360
    GAP, TOP_H, SUB_H, BOT_H = 10, 58, 28, 44
    CW = 3 * PW + 4 * GAP
    CH = TOP_H + SUB_H + PH + BOT_H + GAP
    sx, sy = PW / W, PH / H

    im1 = Image.fromarray(rec.raw_rgb).resize((PW, PH), Image.BILINEAR)
    im2 = Image.fromarray(_apply_gt_outline(rec.m1_rgb, gt_ov)).resize((PW, PH), Image.BILINEAR)
    im3 = Image.fromarray(_apply_gt_outline(rec.m3_rgb, gt_ov)).resize((PW, PH), Image.BILINEAR)

    canvas = Image.new("RGB", (CW, CH), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, CW, TOP_H], fill=(24, 30, 41))
    hdr = (
        f"EVIMO2: {seq_title}  |  t = {rec.t_c:.2f} s  |  okno {rec.wlen_ms:.1f} ms {rec.trig_tag}  |  "
        f"|ω_IMU| = {rec.omega_norm:.2f} rad/s  |  Auto-Sync = {rec.lag_ms:+.1f} ms"
    )
    _draw_fitted_text(draw, (GAP, 8), hdr, (240, 246, 252), CW - 2 * GAP, bold=True, start_size=16)
    ly, lx = 35, GAP
    legend_items = [
        ((56, 189, 248), "Zdarzenia ON / pole FOE"),
        ((230, 159, 45), "Zdarzenia OFF (raw)"),
        ((255, 115, 45), "Kandydaci Modułu I"),
        ((255, 46, 99), "Wykryte IMO (M1+M2+M3)"),
    ]
    if show_gt and rec.has_gt:
        legend_items.append(((34, 211, 102), "Kontur GT (Vicon, ref.)"))
    if show_tracks:
        legend_items.append(((250, 204, 21), "Ramka DVS-SORT (ID)"))
    for col, txt in legend_items:
        draw.rectangle([lx, ly + 2, lx + 12, ly + 14], fill=col)
        draw.text((lx + 16, ly), txt, fill=(195, 208, 224), font=f_hud)
        tb = draw.textbbox((0, 0), txt, font=f_hud)
        lx += 16 + (tb[2] - tb[0]) + 18

    pxs = [GAP, 2 * GAP + PW, 3 * GAP + 2 * PW]
    py0 = TOP_H + SUB_H
    canvas.paste(im1, (pxs[0], py0))
    canvas.paste(im2, (pxs[1], py0))
    canvas.paste(im3, (pxs[2], py0))

    titles = [
        ("1. Surowe wideo DVS (brak ingerencji)", (148, 163, 184)),
        ("2. Tylko Moduł I (SO(3) IMU + D_pol)", (255, 159, 67)),
        ("3. Pełny potok (M1 + M2 + M3, ZERO GT)", (255, 75, 130)),
    ]
    for i, (ttl, col) in enumerate(titles):
        ox = pxs[i]
        draw.rectangle([ox, TOP_H + 2, ox + PW, py0 - 2], fill=(28, 35, 48))
        draw.text((ox + 10, TOP_H + 6), ttl, fill=col, font=f_sub)
        draw.rectangle([ox, py0, ox + PW - 1, py0 + PH - 1], outline=(55, 65, 81), width=1)

    if show_foe:
        _draw_foe_overlay(draw, rec.foe, rec.intr, sx, sy, pxs[2], py0)
    if show_tracks:
        _draw_track_boxes(draw, rec.tracks, sx, sy, pxs[2], py0, W, H)

    fy = py0 + PH + 6
    draw.text(
        (pxs[0] + 8, fy),
        f"Zdarzenia ({rec.wlen_ms:.0f} ms): {rec.n_events:,}   |   Rozmyte tło (brak kompensacji)",
        fill=(180, 192, 208), font=f_hud,
    )
    if rec.has_gt:
        draw.text(
            (pxs[1] + 8, fy),
            f"FPR: {rec.fpr1:5.1f}%   |   Recall: {rec1_str}   |   Klastry M1: {rec.n_m1_clusters}",
            fill=(255, 180, 110), font=f_hud,
        )
        draw.text(
            (pxs[2] + 8, fy),
            f"FPR: {rec.fpr3:5.1f}%   |   Recall: {rec3_str}   |   Ścieżki: {rec.n_m3_clusters}  ({foe_tag})",
            fill=(120, 235, 175), font=f_hud,
        )
        red_str = f"Redukcja FPR vs M1: {rec.fpr1 / max(rec.fpr3, 0.1):.1f}×" if rec.fpr1 > 1.0 else "Niskie tło"
    else:
        draw.text(
            (pxs[1] + 8, fy),
            f"Klastry kandydujące M1: {rec.n_m1_clusters}   (zawierają paralaksę tła)",
            fill=(255, 180, 110), font=f_hud,
        )
        draw.text(
            (pxs[2] + 8, fy),
            f"Potwierdzone ścieżki M3: {rec.n_m3_clusters}   ({foe_tag})",
            fill=(120, 235, 175), font=f_hud,
        )
        red_str = f"Klastry M1→M3: {rec.n_m1_clusters}→{rec.n_m3_clusters}"

    draw.text(
        (pxs[0] + 8, fy + 18),
        f"Klatka {frame_idx + 1}/{max(total_frames, 1)}   |   Okienkowanie: {rec.trig_tag}",
        fill=(120, 134, 152), font=f_hud,
    )
    draw.text(
        (pxs[1] + 8, fy + 18),
        "Kandydaci zawierają fałszywe alarmy z paralaksy tła",
        fill=(155, 165, 180), font=f_hud,
    )
    draw.text(
        (pxs[2] + 8, fy + 18),
        f"{red_str}   |   Bramka M3→M2: {rec.n_rescued}",
        fill=(140, 210, 255), font=f_hud,
    )
    return canvas


def summarize_records(records: Sequence[FrameRecord]) -> Dict[str, float]:
    tp1 = sum(r.tp1 for r in records)
    fp1 = sum(r.fp1 for r in records)
    tp3 = sum(r.tp3 for r in records)
    fp3 = sum(r.fp3 for r in records)
    p = sum(r.p_cnt for r in records)
    n = sum(r.n_cnt for r in records)

    def _m(tp, fp):
        rec = 100.0 * tp / max(p, 1)
        fpr = 100.0 * fp / max(n, 1)
        prec = 100.0 * tp / max(tp + fp, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        return rec, fpr, prec, f1

    r1, f1p, p1, f1_1 = _m(tp1, fp1)
    r3, f3p, p3, f1_3 = _m(tp3, fp3)
    return {
        "n_frames": float(len(records)),
        "has_gt": float(p > 0 or n > 0),
        "m1_rec": r1, "m1_fpr": f1p, "m1_prec": p1, "m1_f1": f1_1,
        "m3_rec": r3, "m3_fpr": f3p, "m3_prec": p3, "m3_f1": f1_3,
        "fpr_reduction": f1p / max(f3p, 0.01),
    }


def export_demo(
    records: Sequence[FrameRecord],
    seq_title: str,
    out_dir: Path,
    seq_tag: str,
    *,
    fps: int = 12,
    view_mode: str = "3panel",
    show_foe: bool = True,
    show_tracks: bool = True,
    show_gt: bool = True,
    formats: Sequence[str] = ("webp", "gif", "png"),
    prefix: str = "comparison_3panel",
) -> Dict[str, Path]:
    """Eksportuje zbuforowane klatki jako WebP / GIF oraz automatycznie wybraną klatkę kluczową PNG."""
    if not records:
        raise ValueError("Brak klatek do wyeksportowania.")
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt_set = {f.strip().lower() for f in formats}
    total = len(records)

    pil_frames: List[Image.Image] = []
    best_idx = total // 2
    best_score = -1e9
    for idx, rec in enumerate(records):
        im = compose_frame_pil(
            rec,
            view_mode=view_mode,
            show_foe=show_foe,
            show_tracks=show_tracks,
            show_gt=show_gt,
            seq_title=seq_title,
            frame_idx=idx,
            total_frames=total,
        )
        pil_frames.append(im)
        if rec.has_gt and rec.p_cnt > 1200:
            score = (rec.fpr1 - rec.fpr3) * (1.0 if rec.rec3 > 45.0 else 0.25) + 0.4 * rec.rec3
            if rec.foe.get("valid"):
                score += 10.0
            if score > best_score:
                best_score = score
                best_idx = idx
        elif not rec.has_gt and rec.n_m3_clusters > 0:
            score = float(rec.n_m1_clusters - rec.n_m3_clusters)
            if score > best_score:
                best_score = score
                best_idx = idx

    saved: Dict[str, Path] = {}
    dur_ms = max(20, int(round(1000.0 / max(1, fps))))

    if "webp" in fmt_set:
        wp = out_dir / f"{prefix}_{seq_tag}.webp"
        pil_frames[0].save(
            wp, save_all=True, append_images=pil_frames[1:],
            duration=dur_ms, loop=0, quality=82, method=4,
        )
        saved["webp"] = wp

    if "gif" in fmt_set:
        gp = out_dir / f"{prefix}_{seq_tag}.gif"
        gif_frames = [fr.convert("P", palette=Image.ADAPTIVE, colors=128) for fr in pil_frames]
        gif_frames[0].save(
            gp, save_all=True, append_images=gif_frames[1:],
            duration=dur_ms, loop=0, optimize=True,
        )
        saved["gif"] = gp

    if "png" in fmt_set:
        pp = out_dir / f"keyframe_{view_mode}_{seq_tag}.png"
        pil_frames[best_idx].save(pp)
        saved["png"] = pp

    return saved
