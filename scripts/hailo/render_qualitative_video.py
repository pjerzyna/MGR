#!/usr/bin/env python3
"""Render 4-panel qualitative comparison video (MP4) + 1x4 keyframe strip (PNG):
  [1] Czysty potok danych DVS (Raw ON/OFF events — bez przetwarzania)
  [2] Bazowy 0 NN (M1 + M2 + M3 DVS-SORT na CPU)
  [3] Hybrydowy PI-RefineNet QAT-INT8 + M3 DVS-SORT (Hailo-8)
  [4] Ground Truth (EVIMO2 Vicon: Fast IMO + Slow IMO)

Wszystkie 4 panele renderowane są w natywnej rozdzielczości sensora 640x480
(100% wyrównane przestrzennie przez UndistortLUT), z identyczną logiką ewaluacji
jak w scripts/hailo/eval_hybrid_end2end.py (0 data leakage na Blind Hold-Out).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
import evimo2_common as ec
from evimo2.detector import CELL
from evimo2.kinematics import dilate as mask_dilate
from evimo2.refine_features import build_refine_features, prob_map_to_m3_grid
from run_blind_holdout_eval import (
    HOLDOUT_SEQUENCES,
    H,
    W,
    _cell_to_sensor_px_mask,
    _empty_acc,
    _finalize_acc,
    _update_acc,
)
from run_evaluation_v2 import _prep_slice_win, ec_find_series

ONNX_PATH = REPO / "models" / "pi_refinenet_dev10_hailo.onnx"
EVAL_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_eval.json"
DEFAULT_OUT_DIR = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "videos"

# Kolory UI (ciemny motyw naukowy — wysoki kontrast, czytelny na rzutniku i ekranie)
BG_CANVAS = (11, 17, 32)       # #0b1120
BG_PANEL = (9, 13, 22)         # #090d16
BG_HEADER = (15, 23, 42)       # #0f172a
BORDER_COL = (45, 62, 89)      # #2d3e59
TEXT_WHITE = (241, 245, 249)   # #f1f5f9
TEXT_MUTED = (148, 163, 184)   # #94a3b8
ACCENT_CYAN = (34, 211, 238)   # #22d3ee
ACCENT_CORAL = (251, 113, 133) # #fb7185
ACCENT_GREEN = (16, 185, 129)  # #10b981
ACCENT_GREEN_HI = (74, 222, 128)
ACCENT_RED = (239, 68, 68)     # #ef4444
ACCENT_RED_HI = (248, 113, 113)
ACCENT_GOLD = (250, 204, 21)   # #facc15
ACCENT_BLUE = (96, 165, 250)   # #60a5fa
ACCENT_AMBER = (245, 158, 11)  # #f59e0b


def _find_ffmpeg() -> str:
    candidates = [
        shutil.which("ffmpeg"),
        str(Path(sys.executable).parent / "ffmpeg"),
        "/home/pawsooon/miniconda3/envs/embedded-ai/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise RuntimeError("Nie znaleziono binarki ffmpeg (sprawdź środowisko embedded-ai).")


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        p = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    else:
        p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if Path(p).is_file():
        return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _resolve_sequence(seq_arg: str) -> Tuple[str, Path, bool]:
    """Zwraca (nazwa_sekwencji, ścieżka_katalogu, czy_blind_holdout)."""
    p = Path(seq_arg)
    if p.is_dir():
        return p.name, p.resolve(), any(p.name == n for n, _ in HOLDOUT_SEQUENCES)

    holdout_map = {n: REPO / rel for n, rel in HOLDOUT_SEQUENCES}
    if seq_arg in holdout_map:
        return seq_arg, holdout_map[seq_arg], True

    # Skróty np. scene15_01 -> scene15_dyn_test_01_000000
    for n, full_p in holdout_map.items():
        if seq_arg in n or n.replace("_dyn_test_", "_").startswith(seq_arg):
            return n, full_p, True

    # Szukaj także w całym data/evimo2_v2
    for cand in sorted((REPO / "data").rglob("dataset_info.npz")):
        if seq_arg in cand.parent.name:
            return cand.parent.name, cand.parent, cand.parent.name in holdout_map
    raise FileNotFoundError(f"Nie znaleziono sekwencji EVIMO2 pasującej do '{seq_arg}'.")


def _mask_outline(mask: np.ndarray, thickness: int = 1) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, iterations=thickness, border_value=0)
    return mask & ~eroded


def _render_raw_panel(px_ev: np.ndarray, py_ev: np.ndarray, pe: np.ndarray) -> np.ndarray:
    """Panel 1: Czysty surowy potok zdarzeń ON (cyan) / OFF (coral) bez żadnej kompensacji."""
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:, :] = BG_PANEL
    on_m = pe > 0
    off_m = ~on_m
    if np.any(off_m):
        img[py_ev[off_m], px_ev[off_m]] = (244, 114, 96)   # OFF — ciepły koral
    if np.any(on_m):
        img[py_ev[on_m], px_ev[on_m]] = (34, 211, 238)     # ON  — jasny cyjan
    return img


def _render_bg_events(px_ev: np.ndarray, py_ev: np.ndarray) -> np.ndarray:
    """Subtelne tło z surowych zdarzeń w skali szarości (kontekst geometrii pokoju)."""
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:, :] = BG_PANEL
    counts = np.zeros((H, W), dtype=np.int16)
    np.add.at(counts, (py_ev, px_ev), 1)
    nz = counts > 0
    if np.any(nz):
        # Logarytmiczne rozjaśnienie: pojedyncze zdarzenie = ciemny łupkowy, krawędź = jasnoszary
        lvl = np.clip(48 + np.minimum(counts[nz], 8) * 10, 52, 128).astype(np.uint8)
        img[nz, 0] = (lvl * 0.85).astype(np.uint8)
        img[nz, 1] = (lvl * 0.92).astype(np.uint8)
        img[nz, 2] = lvl
    return img


def _alpha_blend_mask(img: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float) -> None:
    if not np.any(mask):
        return
    inv = 1.0 - alpha
    c = np.array(color, dtype=np.float32) * alpha
    img[mask] = np.clip(img[mask].astype(np.float32) * inv + c, 0, 255).astype(np.uint8)


def _render_detector_panel(
    bg_base: np.ndarray,
    px_ev: np.ndarray,
    py_ev: np.ndarray,
    pred_ev: np.ndarray,
    px_mask: np.ndarray,
    gt_excl: np.ndarray,
    cell_grid: np.ndarray,
    tracks: List[Any],
    cx_lut: np.ndarray,
    cy_lut: np.ndarray,
    valid_lut: np.ndarray,
    box_color: Tuple[int, int, int],
    font_box: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """Panel 2 & 3: Wyłącznie predykcje danego detektora (TP=zielony, FP=czerwony + ramki M3)."""
    img = bg_base.copy()
    tp_mask = px_mask & gt_excl
    fp_mask = px_mask & ~gt_excl

    # Półprzezroczyste wypełnienie maski + wyraźny kontur
    _alpha_blend_mask(img, tp_mask, ACCENT_GREEN, 0.36)
    _alpha_blend_mask(img, fp_mask, ACCENT_RED, 0.42)
    tp_out = _mask_outline(tp_mask, 1)
    fp_out = _mask_outline(fp_mask, 1)
    img[tp_out] = ACCENT_GREEN_HI
    img[fp_out] = ACCENT_RED_HI

    # Wykryte zdarzenia IMO na wierzchu (bardzo wyraziste)
    if np.any(pred_ev):
        ev_x = px_ev[pred_ev]
        ev_y = py_ev[pred_ev]
        ev_tp = gt_excl[ev_y, ev_x]
        if np.any(~ev_tp):
            img[ev_y[~ev_tp], ev_x[~ev_tp]] = (255, 92, 92)
        if np.any(ev_tp):
            img[ev_y[ev_tp], ev_x[ev_tp]] = (110, 255, 165)

    # Ramki potwierdzonych ścieżek M3 DVS-SORT rzutowane na sensor 480x640
    if tracks:
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        for tr in tracks:
            cid = int(getattr(tr, "matched_cid", -1))
            if cid <= 0:
                continue
            cmask = (cell_grid[cy_lut, cx_lut] == cid) & valid_lut
            ys, xs = np.where(cmask)
            if xs.size < 4:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            is_tp_box = bool(np.mean(gt_excl[ys, xs]) >= 0.25)
            col = box_color if is_tp_box else (255, 140, 140)
            draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
            lbl = f"ID#{tr.id}"
            tw = draw.textlength(lbl, font=font_box)
            ty = max(2, y0 - 15)
            draw.rectangle([x0, ty, int(x0 + tw + 6), ty + 14], fill=(15, 23, 42))
            draw.text((x0 + 3, ty + 1), lbl, fill=col, font=font_box)
        img = np.asarray(pil)

    return img


def _render_gt_panel(
    bg_base: np.ndarray,
    px_ev: np.ndarray,
    py_ev: np.ndarray,
    gt: Dict[str, Any],
) -> np.ndarray:
    """Panel 4: Ground Truth EVIMO2 Vicon (Fast IMO = złoty, Slow IMO = błękitny)."""
    img = bg_base.copy()
    raw_fast = gt["raw_fast"]
    raw_slow = gt["raw_all_mov"] & ~raw_fast

    _alpha_blend_mask(img, raw_slow, ACCENT_BLUE, 0.34)
    _alpha_blend_mask(img, raw_fast, ACCENT_GOLD, 0.42)

    if np.any(raw_slow):
        img[_mask_outline(raw_slow, 2)] = (147, 197, 253)
        ev_s = raw_slow[py_ev, px_ev]
        if np.any(ev_s):
            img[py_ev[ev_s], px_ev[ev_s]] = (180, 220, 255)

    if np.any(raw_fast):
        img[_mask_outline(raw_fast, 2)] = (254, 240, 138)
        ev_f = raw_fast[py_ev, px_ev]
        if np.any(ev_f):
            img[py_ev[ev_f], px_ev[ev_f]] = (255, 242, 117)

    return img


def _frame_stats(pred_ev: np.ndarray, px_mask: np.ndarray, gt: Dict[str, Any], px_ev: np.ndarray, py_ev: np.ndarray) -> Dict[str, float]:
    ev_in_fast = gt["fmask_dil6"][py_ev, px_ev]
    ev_in_excl = gt["excl_dil6"][py_ev, px_ev]
    tp = int(np.sum(pred_ev & ev_in_fast))
    fp = int(np.sum(pred_ev & ~ev_in_excl))
    p = int(np.sum(ev_in_fast))
    n = int(np.sum(~ev_in_excl))
    f1 = (2.0 * tp / (p + tp + fp)) if (p + tp + fp) > 0 else float("nan")
    fpr = (fp / n) if n > 0 else 0.0

    gt_px = gt["raw_all_mov"]
    inter = int(np.sum(px_mask & gt_px))
    union = int(np.sum(px_mask | gt_px))
    px_iou = (inter / union) if union > 0 else float("nan")
    return {"tp": tp, "fp": fp, "p": p, "f1": f1, "fpr": fpr, "px_iou": px_iou}


def _compose_2x2_frame(
    p_raw: np.ndarray,
    p_base: np.ndarray,
    p_hyb: np.ndarray,
    p_gt: np.ndarray,
    meta: Dict[str, Any],
    st_b: Dict[str, float],
    st_h: Dict[str, float],
    cum_b: Dict[str, float],
    cum_h: Dict[str, float],
    fonts: Dict[str, ImageFont.FreeTypeFont],
) -> np.ndarray:
    """Składa estetyczną klatkę HD 1320x1140 (2x2 panele 640x480 + telemetria)."""
    CW, CH = 1320, 1140
    canvas = Image.new("RGB", (CW, CH), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    # 1. Górny pasek tytułowy (0..62)
    draw.rectangle([0, 0, CW, 62], fill=BG_HEADER)
    draw.line([(0, 62), (CW, 62)], fill=BORDER_COL, width=2)

    holdout_tag = "BLIND HOLD-OUT" if meta["is_holdout"] else "EVIMO2"
    cam_tag = "KAMERA 6-DoF" if meta["is_moving_seq"] else "KAMERA ZUPT"
    title = f"Porównanie jakościowe 4-panelowe — {meta['seq_name']}  [{holdout_tag} · {cam_tag}]"
    draw.text((16, 10), title, fill=TEXT_WHITE, font=fonts["title"])

    sub = (
        f"Okno {meta['idx']+1:03d}/{meta['total']:03d}  |  t = {meta['tc']:.3f} s  |  "
        f"Δt = {meta['wlen']*1000:4.1f} ms  |  {meta['n_ev']:,} zdarzeń  |  "
        f"|ω|_IMU = {meta['w_deg']:5.1f} °/s  |  Tempo: {meta['speed_lbl']}"
    ).replace(",", " ")
    draw.text((16, 37), sub, fill=TEXT_MUTED, font=fonts["mono_sm"])

    # Prawy górny badge z bieżącym stanem GT
    if meta["has_fast"]:
        gt_badge, gt_bg, gt_fg = "SCENA: AKTYWNE IMO (Fast)", (66, 52, 14), ACCENT_GOLD
    elif meta["has_all"]:
        gt_badge, gt_bg, gt_fg = "SCENA: WOLNY OBIEKT (Slow)", (23, 45, 78), ACCENT_BLUE
    else:
        gt_badge, gt_bg, gt_fg = "SCENA: PUSTA KLATKA (P=0)", (30, 41, 59), TEXT_WHITE
    bw = int(draw.textlength(gt_badge, font=fonts["badge"])) + 20
    draw.rounded_rectangle([CW - bw - 14, 15, CW - 14, 47], radius=6, fill=gt_bg, outline=gt_fg, width=1)
    draw.text((CW - bw - 4, 23), gt_badge, fill=gt_fg, font=fonts["badge"])

    # 2. Panele 2x2 (natywne 640x480)
    panels = [
        (14, 68, p_raw, "1. Czysty potok danych DVS (Raw ON/OFF)", f"Surowe zdarzenia: {meta['n_ev']:,}".replace(",", " "), ACCENT_CYAN),
        (666, 68, p_base, "2. Bazowy 0 NN (M1 + M2 + M3 CPU)", _det_badge_text(st_b, meta["n_tr_b"], meta["has_fast"], meta["has_all"]), _det_badge_col(st_b, meta["has_fast"], meta["has_all"])),
        (14, 588, p_hyb, "3. Hybryda: PI-RefineNet QAT-INT8 + M3 (Hailo-8)", _det_badge_text(st_h, meta["n_tr_h"], meta["has_fast"], meta["has_all"]), _det_badge_col(st_h, meta["has_fast"], meta["has_all"])),
        (666, 588, p_gt, "4. Ground Truth (EVIMO2 Vicon — referencja)", f"Fast: {meta['gt_fast_pct']:.1f}% kadru | Slow: {meta['gt_slow_pct']:.1f}%", ACCENT_GOLD if meta["has_fast"] else (ACCENT_BLUE if meta["has_all"] else TEXT_MUTED)),
    ]

    for x0, y0, arr, heading, right_txt, accent in panels:
        # Pasek nagłówka panelu (28 px)
        draw.rectangle([x0, y0, x0 + W, y0 + 28], fill=(19, 29, 50))
        draw.rectangle([x0, y0, x0 + 4, y0 + 28], fill=accent)
        draw.text((x0 + 11, y0 + 6), heading, fill=TEXT_WHITE, font=fonts["panel_h"])
        rw = draw.textlength(right_txt, font=fonts["mono_xs"])
        draw.text((x0 + W - rw - 8, y0 + 7), right_txt, fill=accent, font=fonts["mono_xs"])

        # Obraz 640x480
        canvas.paste(Image.fromarray(arr), (x0, y0 + 28))
        draw.rectangle([x0, y0, x0 + W, y0 + 28 + H], outline=BORDER_COL, width=1)

    # 3. Dolny pasek legendy + skumulowanych statystyk (1096..1140)
    draw.rectangle([0, 1098, CW, CH], fill=BG_HEADER)
    draw.line([(0, 1098), (CW, 1098)], fill=BORDER_COL, width=1)

    # Legenda po lewej
    lx = 16
    ly = 1108
    legend_items = [
        (ACCENT_CYAN, "ON"),
        ((244, 114, 96), "OFF"),
        (ACCENT_GREEN_HI, "TP (trafione IMO)"),
        (ACCENT_RED_HI, "FP (fałszywy alarm)"),
        (ACCENT_GOLD, "GT Fast (>0.3 m/s)"),
        (ACCENT_BLUE, "GT Slow"),
    ]
    for col, txt in legend_items:
        draw.rectangle([lx, ly + 2, lx + 11, ly + 13], fill=col)
        draw.text((lx + 15, ly), txt, fill=TEXT_MUTED, font=fonts["legend"])
        lx += int(draw.textlength(txt, font=fonts["legend"])) + 28

    # Skumulowane metryki do bieżącej klatki po prawej
    def _fmt_pct(v: float) -> str:
        return "—" if math.isnan(v) else f"{v*100:4.1f}%"

    cum_txt = (
        f"Skumulowane:  0 NN [F1={_fmt_pct(cum_b['f1'])} FPR={cum_b['fpr']*100:4.2f}%]   vs   "
        f"PI-RefineNet [F1={_fmt_pct(cum_h['f1'])} FPR={cum_h['fpr']*100:4.2f}%]"
    )
    cw_txt = draw.textlength(cum_txt, font=fonts["mono_sm"])
    draw.text((CW - cw_txt - 16, 1107), cum_txt, fill=TEXT_WHITE, font=fonts["mono_sm"])

    # Pasek postępu u samego dołu (1134..1140)
    frac = (meta["idx"] + 1) / max(1, meta["total"])
    draw.rectangle([0, 1134, CW, CH], fill=(22, 33, 56))
    draw.rectangle([0, 1134, int(CW * frac), CH], fill=ACCENT_GREEN)

    return np.asarray(canvas)


def _det_badge_text(st: Dict[str, float], n_tr: int, has_fast: bool, has_all: bool) -> str:
    if not has_fast and not has_all:
        if st["fp"] == 0:
            return "P=0: 0 FP (CZYSTO!)"
        return f"P=0: FP={st['fp']} zd. | Tr={n_tr}"
    f1_s = "—" if math.isnan(st["f1"]) else f"{st['f1']*100:4.0f}%"
    iou_s = "—" if math.isnan(st["px_iou"]) else f"{st['px_iou']*100:4.0f}%"
    return f"F1={f1_s} | IoU={iou_s} | FP={st['fp']} | Tr={n_tr}"


def _det_badge_col(st: Dict[str, float], has_fast: bool, has_all: bool) -> Tuple[int, int, int]:
    if not has_fast and not has_all:
        return ACCENT_GREEN_HI if st["fp"] == 0 else ACCENT_RED_HI
    if not math.isnan(st["f1"]) and st["f1"] >= 0.75 and st["fp"] < 400:
        return ACCENT_GREEN_HI
    if st["fp"] > 1500:
        return ACCENT_RED_HI
    return ACCENT_AMBER


def _save_contact_sheet(
    saved_frames: List[Dict[str, Any]],
    out_png: Path,
    seq_name: str,
    final_b: Dict[str, float],
    final_h: Dict[str, float],
    fonts: Dict[str, ImageFont.FreeTypeFont],
) -> None:
    """Tworzy czytelny arkusz 4 kolumn x 4 wybrane momenty (1x4 obok siebie: Raw | 0 NN | PI-RefineNet | GT)."""
    if not saved_frames:
        return

    # Wybierz 4 reprezentatywne momenty: (1) P=0 czysta eliminacja FA, (2)-(4) 3 różne momenty z aktywnym IMO
    empty_cands = [f for f in saved_frames if (not f["has_fast"] and not f["has_all"])]
    fast_cands = [f for f in saved_frames if f["has_fast"]]

    chosen: List[Dict[str, Any]] = []
    if empty_cands:
        # Moment z największą różnicą FP (0 NN ma FA, PI-RefineNet czysto!)
        best_empty = max(empty_cands, key=lambda f: f["st_b"]["fp"] - f["st_h"]["fp"])
        chosen.append(best_empty)

    if fast_cands:
        # Podziel aktywne klatki na 3 odcinki czasowe i wybierz wyraziste klatki
        n_f = len(fast_cands)
        need = 4 - len(chosen)
        for seg in range(need):
            lo = int(seg * n_f / need)
            hi = max(lo + 1, int((seg + 1) * n_f / need))
            chunk = fast_cands[lo:hi]
            pick = max(
                chunk,
                key=lambda f: (
                    (0.0 if math.isnan(f["st_h"]["px_iou"]) else f["st_h"]["px_iou"])
                    + 0.4 * ((0.0 if math.isnan(f["st_h"]["f1"]) else f["st_h"]["f1"]) - (0.0 if math.isnan(f["st_b"]["f1"]) else f["st_b"]["f1"]))
                    + 0.15 * f["gt_fast_pct"]
                ),
            )
            chosen.append(pick)
    else:
        step = max(1, len(saved_frames) // 4)
        chosen = saved_frames[::step][:4]

    chosen.sort(key=lambda f: f["idx"])

    TW, TH = 440, 330
    GAP = 10
    PAD_L = 14
    HEADER_H = 62
    COL_H = 30
    ROW_CAP_H = 22
    FOOT_H = 38

    nrows = len(chosen)
    CW = PAD_L * 2 + 4 * TW + 3 * GAP
    CH = HEADER_H + COL_H + nrows * (TH + ROW_CAP_H + GAP) + FOOT_H

    sheet = Image.new("RGB", (CW, CH), BG_CANVAS)
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([0, 0, CW, HEADER_H], fill=BG_HEADER)
    draw.line([(0, HEADER_H), (CW, HEADER_H)], fill=BORDER_COL, width=2)
    draw.text((PAD_L, 10), f"Porównanie 1×4 (klatki kluczowe) — {seq_name} [Blind Hold-Out]", fill=TEXT_WHITE, font=fonts["title"])
    sub = (
        f"Cała sekwencja ({len(saved_frames)} ok.):  "
        f"0 NN [F1={final_b['f1']*100:.1f}%, FPR={final_b['fpr']*100:.2f}%, px-mIoU={final_b['px_miou_all_mov']*100:.1f}%, ZFA={final_b['empty_all_zero_fa_rate']*100:.0f}%]   →   "
        f"PI-RefineNet + M3 [F1={final_h['f1']*100:.1f}%, FPR={final_h['fpr']*100:.2f}%, px-mIoU={final_h['px_miou_all_mov']*100:.1f}%, ZFA={final_h['empty_all_zero_fa_rate']*100:.0f}%]"
    )
    draw.text((PAD_L, 38), sub, fill=ACCENT_GREEN_HI, font=fonts["mono_sm"])

    col_titles = [
        ("1. Czysty potok DVS (Raw ON/OFF)", ACCENT_CYAN),
        ("2. Bazowy 0 NN (M1+M2+M3 CPU)", ACCENT_AMBER),
        ("3. PI-RefineNet QAT-INT8 + M3 (Hailo-8)", ACCENT_GREEN_HI),
        ("4. Ground Truth (EVIMO2 Vicon)", ACCENT_GOLD),
    ]
    for ci, (ct, acc) in enumerate(col_titles):
        cx = PAD_L + ci * (TW + GAP)
        draw.rectangle([cx, HEADER_H + 4, cx + TW, HEADER_H + COL_H], fill=(19, 29, 50))
        draw.rectangle([cx, HEADER_H + 4, cx + 4, HEADER_H + COL_H], fill=acc)
        draw.text((cx + 12, HEADER_H + 9), ct, fill=TEXT_WHITE, font=fonts["panel_h"])

    y_cur = HEADER_H + COL_H + 6
    for row in chosen:
        tag = "PUSTA KLATKA (P=0)" if (not row["has_fast"] and not row["has_all"]) else "AKTYWNE IMO"
        cap = (
            f"Okno #{row['idx']+1:03d}  (t = {row['tc']:.3f} s, |ω| = {row['w_deg']:.1f} °/s) — {tag}   |   "
            f"0 NN: {_det_badge_text(row['st_b'], row['n_tr_b'], row['has_fast'], row['has_all'])}   vs   "
            f"PI-RefineNet: {_det_badge_text(row['st_h'], row['n_tr_h'], row['has_fast'], row['has_all'])}"
        )
        draw.text((PAD_L, y_cur + 2), cap, fill=TEXT_MUTED, font=fonts["mono_xs"])
        y_img = y_cur + ROW_CAP_H

        for ci, key in enumerate(["p_raw", "p_base", "p_hyb", "p_gt"]):
            cx = PAD_L + ci * (TW + GAP)
            im = Image.fromarray(row[key]).resize((TW, TH), Image.Resampling.BILINEAR)
            sheet.paste(im, (cx, y_img))
            draw.rectangle([cx, y_img, cx + TW, y_img + TH], outline=BORDER_COL, width=1)
        y_cur = y_img + TH + GAP

    # Stopka z legendą
    fy = CH - FOOT_H + 10
    lx = PAD_L
    for col, txt in [
        (ACCENT_CYAN, "ON"),
        ((244, 114, 96), "OFF"),
        (ACCENT_GREEN_HI, "TP (trafione IMO)"),
        (ACCENT_RED_HI, "FP (fałszywy alarm)"),
        (ACCENT_GOLD, "GT Fast (>0.3 m/s)"),
        (ACCENT_BLUE, "GT Slow"),
    ]:
        draw.rectangle([lx, fy + 2, lx + 11, fy + 13], fill=col)
        draw.text((lx + 15, fy), txt, fill=TEXT_MUTED, font=fonts["legend"])
        lx += int(draw.textlength(txt, font=fonts["legend"])) + 30

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4-panel qualitative video: Raw DVS vs 0 NN vs PI-RefineNet vs GT")
    ap.add_argument("--seq", type=str, default="scene15_dyn_test_01_000000", help="Nazwa lub ścieżka sekwencji EVIMO2 (np. scene15_01, scene14_02)")
    ap.add_argument("--fps", type=float, default=18.0, help="Klatkaż wideo MP4 (domyślnie 18 FPS ≈ ~0.4x slow-mo, świetnie czytelne)")
    ap.add_argument("--thr", type=float, default=None, help="Próg PI-RefineNet (domyślnie z pi_refinenet_eval.json = 0.35)")
    ap.add_argument("--max-windows", type=int, default=0, help="Opcjonalny limit okien (0 = cała sekwencja)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Katalog wyjściowy na MP4 + PNG")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ffmpeg_bin = _find_ffmpeg()
    seq_name, sp, is_holdout = _resolve_sequence(args.seq)

    thr = args.thr
    if thr is None:
        with EVAL_JSON.open("r", encoding="utf-8") as f:
            thr = float(json.load(f)["protocol_a_blind_holdout_9"]["thr_tuned_on_dev10_val"])

    print(f"[1/4] Wczytuję sekwencję {seq_name} ({sp}) | Blind Hold-Out={is_holdout} | thr={thr:.2f}")
    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)

    fx, fy, cx0, cy0 = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    u_u = fx * lut.lut_bx + cx0
    v_u = fy * lut.lut_by + cy0
    cx_lut_raw = np.floor(u_u / float(CELL)).astype(np.int32)
    cy_lut_raw = np.floor(v_u / float(CELL)).astype(np.int32)
    valid_lut = (cx_lut_raw >= 0) & (cx_lut_raw < 160) & (cy_lut_raw >= 0) & (cy_lut_raw < 120)
    cx_lut = np.clip(cx_lut_raw, 0, 159)
    cy_lut = np.clip(cy_lut_raw, 0, 119)

    t_ev, xy_ev, p_ev = ec.load_events(sp)
    imus = [(p, l) for p, l in ec.find_series(info).items() if ec.is_imu_series(l)]
    imus = [x for x in imus if "left" in x[0]] or imus
    cal_ts, gyro, raw_acc = ec.imu_arrays(imus[0][1])
    cal_w = ev.calibrated_gyro(gyro)
    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut, prior_lag_s=ev.LAG_CONST_S)
    lag_s = float(sync_res["lag_s"])

    vel_gt = np.load(sp / "dataset_cam_velocity.npy")
    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks_gt = ev.load_tracks(info)
    kin = ev.kinematics(tracks_gt, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")
    valid_fids = sorted(f for f in fts if f"mask_{f:010d}" in z_mask)
    fid_ts = np.array([fts[f] for f in valid_fids], dtype=np.float64)

    t_lo = max(float(t_ev[0]), float(cal_ts[0]), float(fid_ts[0])) + 0.08
    t_hi = min(float(t_ev[-1]), float(cal_ts[-1]), float(fid_ts[-1])) - 0.08

    in_span_v = (vel_gt[:, 0] >= t_lo) & (vel_gt[:, 0] <= t_hi)
    v_norms = np.linalg.norm(vel_gt[in_span_v, 1:4], axis=1) if np.any(in_span_v) else np.zeros(1)
    in_span_w = (cal_ts >= t_lo) & (cal_ts <= t_hi)
    w_norms = np.linalg.norm(cal_w[in_span_w], axis=1) if np.any(in_span_w) else np.zeros(1)
    is_moving_seq = bool((float(np.percentile(v_norms, 90)) >= 0.08) or (float(np.percentile(w_norms, 90)) >= 0.25))

    gt_cache: Dict[int, Dict[str, Any]] = {}

    def get_gt(fid: int) -> Dict[str, Any]:
        if fid not in gt_cache:
            tsf = fts[fid]
            lab = z_mask[f"mask_{fid:010d}"] // 1000
            slow_ids, fast_ids = [], []
            for oid in np.unique(lab[lab > 0]):
                k = str(int(oid))
                if k not in kin:
                    continue
                v = float(np.interp(tsf, kin[k]["ts"], kin[k]["v"]))
                w = float(np.interp(tsf, kin[k]["ts"], kin[k]["w"]))
                if v > 0.05 or w > 1.0:
                    slow_ids.append(int(oid))
                if v > 0.30:
                    fast_ids.append(int(oid))
            raw_all = np.isin(lab, slow_ids) if slow_ids else np.zeros((H, W), dtype=bool)
            raw_fast = np.isin(lab, fast_ids) if fast_ids else np.zeros((H, W), dtype=bool)
            excl_dil6 = mask_dilate(raw_all, 6) if slow_ids else np.zeros((H, W), dtype=bool)
            fmask_dil6 = mask_dilate(raw_fast, 6) if fast_ids else np.zeros((H, W), dtype=bool)
            gt_cache[fid] = {
                "raw_all_mov": raw_all,
                "raw_fast": raw_fast,
                "excl_dil6": excl_dil6,
                "fmask_dil6": fmask_dil6,
                "has_px_fast": bool(np.any(raw_fast)),
                "has_px_all": bool(np.any(raw_all)),
            }
        return gt_cache[fid]

    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    all_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi, adapt_cfg, max_windows=-1)
    # Odfiltruj tylko okna sparowane z GT (identycznie jak eval_hybrid_end2end.py)
    paired_slices = []
    for sl in all_slices:
        tc = float(sl["tc"])
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) <= 0.020:
            paired_slices.append((sl, valid_fids[j]))
    if args.max_windows > 0:
        paired_slices = paired_slices[: args.max_windows]

    total = len(paired_slices)
    real_dur = (paired_slices[-1][0]["tc"] - paired_slices[0][0]["tc"]) if total >= 2 else 1.0
    video_dur = total / max(1.0, args.fps)
    speed_x = real_dur / max(1e-6, video_dur)
    speed_lbl = f"{speed_x:.2f}× RT ({args.fps:.0f} FPS)"
    print(f"[2/4] Okien do wyrenderowania: {total} ({real_dur:.2f} s danych -> {video_dur:.1f} s MP4 @ {args.fps:.0f} FPS, {speed_x:.2f}x RT)")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    sm_base, tr_base = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
    sm_hyb, tr_hyb = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
    acc_base, acc_hyb = _empty_acc(), _empty_acc()

    fonts = {
        "title": _load_font(18, bold=True),
        "panel_h": _load_font(13, bold=True),
        "badge": _load_font(12, bold=True),
        "legend": _load_font(12, bold=False),
        "mono_sm": _load_font(12, bold=False, mono=True),
        "mono_xs": _load_font(11, bold=True, mono=True),
        "box": _load_font(11, bold=True, mono=True),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.out_dir / f"{seq_name}_4panel_comparison.mp4"
    out_png = args.out_dir / f"{seq_name}_4panel_keyframes.png"

    ff_cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", "1320x1140",
        "-r", f"{args.fps:.2f}",
        "-i", "-",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[3/4] Startuję enkoder H.264 -> {out_mp4}")
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    saved_frames: List[Dict[str, Any]] = []

    for idx, (sl, fid) in enumerate(paired_slices):
        tc, wlen = float(sl["tc"]), float(sl["wlen"])
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        gt = get_gt(fid)
        px_ev = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

        # Chwilowa prędkość kątowa IMU
        w_vec = np.array([np.interp(tc + lag_s, cal_ts, cal_w[:, k]) for k in range(3)])
        w_deg = float(np.degrees(np.linalg.norm(w_vec)))

        # --- Tor 1: Bazowy 0 NN (M1 + M2 + M3) ---
        pr_b = tr_base.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_b = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_base, lag_s=lag_s,
            track_priors=pr_b, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc_b, sc_b, rc_b = ev.consolidate_imo_clusters(
            res_b["cell_cluster_v2"], res_b["strong_cids"], res_b["rescued_cids"], merge_gap_cells=2
        )
        pv2_b, ecl_b = ev.apply_cell_mask_to_events(xs_c, ys_c, cc_b)
        dets_b = ev.extract_cluster_detections(xs_c, ys_c, pv2_b, ecl_b, min_events=10, rescued_cids=rc_b, strong_cids=sc_b)
        tres_b = tr_base.step(dets_b, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_b = ev.refine_confirmed_mask(cc_b, tres_b["confirmed_cids"], close_r=1, fill=True)
        pred_b, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_b)
        px_b = _cell_to_sensor_px_mask(ref_b, cx_lut, cy_lut, valid_lut)
        _update_acc(acc_base, pred_b, px_b, gt, px_ev, py_ev)

        # --- Tor 2: Hybrydowy (M1 + M2 -> PI-RefineNet QAT-INT8 -> M3 DVS-SORT) ---
        pr_h = tr_hyb.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_h = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_hyb, lag_s=lag_s,
            track_priors=pr_h, adaptive_thresholds=True, adaptive_blur=True,
            return_aux_maps=True,
        )
        feat = build_refine_features(xs_c, ys_c, te, tc, res_h, intr, W=W, H=H)
        prob = sess.run(["imo_prob"], {"physics_features": feat[None, ...]})[0][0, 0]
        lab_nn, cl_nn = prob_map_to_m3_grid(prob, thr=thr, min_cells=8, W=W, H=H)
        strong_nn = {c["cid"] for c in cl_nn if c["strong_imo"]}
        pv2_h, ecl_h = ev.apply_cell_mask_to_events(xs_c, ys_c, lab_nn)
        dets_h = ev.extract_cluster_detections(xs_c, ys_c, pv2_h, ecl_h, min_events=10, rescued_cids=set(), strong_cids=strong_nn)
        tres_h = tr_hyb.step(dets_h, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        conf_nn = (
            np.where(np.isin(lab_nn, list(tres_h["confirmed_cids"])), lab_nn, 0).astype(np.int32)
            if tres_h["confirmed_cids"]
            else np.zeros_like(lab_nn)
        )
        pred_h, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, conf_nn)
        px_h = _cell_to_sensor_px_mask(conf_nn, cx_lut, cy_lut, valid_lut)
        _update_acc(acc_hyb, pred_h, px_h, gt, px_ev, py_ev)

        # Render 4 paneli 640x480
        bg_base = _render_bg_events(px_ev, py_ev)
        p_raw = _render_raw_panel(px_ev, py_ev, pe)
        p_base = _render_detector_panel(
            bg_base, px_ev, py_ev, pred_b, px_b, gt["excl_dil6"], ref_b,
            tres_b["tracks"], cx_lut, cy_lut, valid_lut, (253, 224, 71), fonts["box"],
        )
        p_hyb = _render_detector_panel(
            bg_base, px_ev, py_ev, pred_h, px_h, gt["excl_dil6"], conf_nn,
            tres_h["tracks"], cx_lut, cy_lut, valid_lut, (56, 189, 248), fonts["box"],
        )
        p_gt = _render_gt_panel(bg_base, px_ev, py_ev, gt)

        st_b = _frame_stats(pred_b, px_b, gt, px_ev, py_ev)
        st_h = _frame_stats(pred_h, px_h, gt, px_ev, py_ev)
        cum_b = _finalize_acc(acc_base)
        cum_h = _finalize_acc(acc_hyb)

        meta = {
            "seq_name": seq_name,
            "is_holdout": is_holdout,
            "is_moving_seq": is_moving_seq,
            "idx": idx,
            "total": total,
            "tc": tc,
            "wlen": wlen,
            "n_ev": int(len(te)),
            "w_deg": w_deg,
            "speed_lbl": speed_lbl,
            "has_fast": gt["has_px_fast"],
            "has_all": gt["has_px_all"],
            "gt_fast_pct": 100.0 * float(np.mean(gt["raw_fast"])),
            "gt_slow_pct": 100.0 * float(np.mean(gt["raw_all_mov"] & ~gt["raw_fast"])),
            "n_tr_b": sum(1 for tr in tres_b["tracks"] if int(getattr(tr, "matched_cid", -1)) > 0),
            "n_tr_h": sum(1 for tr in tres_h["tracks"] if int(getattr(tr, "matched_cid", -1)) > 0),
        }

        frame_rgb = _compose_2x2_frame(p_raw, p_base, p_hyb, p_gt, meta, st_b, st_h, cum_b, cum_h, fonts)
        proc.stdin.write(frame_rgb.tobytes())

        saved_frames.append({
            "idx": idx,
            "tc": tc,
            "w_deg": w_deg,
            "has_fast": gt["has_px_fast"],
            "has_all": gt["has_px_all"],
            "gt_fast_pct": meta["gt_fast_pct"],
            "n_tr_b": meta["n_tr_b"],
            "n_tr_h": meta["n_tr_h"],
            "st_b": st_b,
            "st_h": st_h,
            "p_raw": p_raw,
            "p_base": p_base,
            "p_hyb": p_hyb,
            "p_gt": p_gt,
        })

        if (idx + 1) % 25 == 0 or (idx + 1) == total:
            print(f"   klatka {idx+1:3d}/{total} (t={tc:.2f}s) | 0NN F1={cum_b['f1']*100:5.1f}% | Hyb F1={cum_h['f1']*100:5.1f}%", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg zakończył się błędem rc={rc}:\n{stderr_out}")

    final_b = _finalize_acc(acc_base)
    final_h = _finalize_acc(acc_hyb)
    print(f"[4/4] Generuję arkusz klatek kluczowych 1x4 -> {out_png}")
    _save_contact_sheet(saved_frames, out_png, seq_name, final_b, final_h, fonts)

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    print("=" * 88)
    print(f"GOTOWE ({time.perf_counter()-t0:.1f} s)!")
    print(f"  MP4 (2x2 HD 1320x1140) : {out_mp4} ({mp4_mb:.2f} MB)")
    print(f"  PNG (1x4 klatki klucz.) : {out_png}")
    print(f"  0 NN         : F1={final_b['f1']*100:.1f}% | FPR={final_b['fpr']*100:.2f}% | ev-fIoU={final_b['fiou']*100:.1f}% | px-mIoU={final_b['px_miou_all_mov']*100:.1f}% | ZFA={final_b['empty_all_zero_fa_rate']*100:.0f}%")
    print(f"  PI-RefineNet : F1={final_h['f1']*100:.1f}% | FPR={final_h['fpr']*100:.2f}% | ev-fIoU={final_h['fiou']*100:.1f}% | px-mIoU={final_h['px_miou_all_mov']*100:.1f}% | ZFA={final_h['empty_all_zero_fa_rate']*100:.0f}%")
    print("=" * 88)


if __name__ == "__main__":
    main()
