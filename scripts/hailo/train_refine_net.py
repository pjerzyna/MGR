#!/usr/bin/env python3
"""Trening GPU, kwantyzacja QAT INT8 (Hailo-8), eksport ONNX oraz podwójny bezwyciekowy audyt PI-RefineNet.

Uruchamia dwa rygorystyczne protokoły ZERO data leakage:
  - Protokół A (Sequence-Disjoint 1:1 z dotychczasowym Blind Hold-Out 9/9):
      Train = 8 sekwencji z DEV-10 | Val = 2 sekwencje z DEV-10 | Test = 9 nietkniętych sekwencji Blind Hold-Out
      + QAT INT8 fine-tuning (schemat Hailo-8) + eksport ONNX opset 13 + zbiór kalibracyjny 256 tensorów (z DEV-10).
  - Protokół B (Cross-Scene 3-Fold LOSO — ZERO wspólnych konfiguracji sceny/nagrań):
      Fold 1: test na całkowicie niewidzianym scene15 (7 seq)
      Fold 2: test na całkowicie niewidzianym scene14 (6 seq)
      Fold 3: test na całkowicie niewidzianym scene13 (5 seq)

Wyniki zapisuje do:
  - models/pi_refinenet_dev10_hailo.onnx (gotowy pod Hailo-8 DFC)
  - models/pi_refinenet_dev10_qat.pt
  - data_cache/hailo_calib_256.npy
  - results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval.json
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from evimo2.detector import label_cc
from evimo2.refine_features import NUM_REFINE_CHANNELS
from evimo2.refine_net import (
    PIRefineNet,
    count_params_and_macs,
    fold_bn_for_deploy,
    prepare_hailo_qat_model,
    strip_qat_to_clean_fp32_onnx_model,
)

CACHE_DIR = REPO / "data_cache" / "refine_v1"
MODELS_DIR = REPO / "models"
OUT_DIR = REPO / "results" / "v2_epipolar_foe" / "hailo_refine"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_sequence_cache(seq_name: str) -> Dict[str, Any]:
    z = np.load(CACHE_DIR / f"{seq_name}.npz")
    return {
        "seq_name": seq_name,
        "X": z["X"].astype(np.float32),               # [N, 10, 120, 160]
        "Y_all": z["Y_all"].astype(np.float32),       # [N, 120, 160]
        "Y_fast": z["Y_fast"].astype(np.float32),     # [N, 120, 160]
        "ev_pos_fast": z["ev_pos_fast"].astype(np.int64),
        "ev_neg_fast": z["ev_neg_fast"].astype(np.int64),
        "ev_pos_all": z["ev_pos_all"].astype(np.int64),
        "ev_neg_all": z["ev_neg_all"].astype(np.int64),
        "m3_base": z["m3_base"].astype(np.uint8),
        "tc": z["tc"].astype(np.float64),
        "wlen": z["wlen"].astype(np.float32),
        "is_moving": bool(z["is_moving"]),
    }


class RefineWindowDataset(Dataset):
    """Zbiór okien z fizycznie poprawnymi augmentacjami (H/V flip, crop/scale, M2-dropout, szum tła)."""

    def __init__(self, seq_dicts: List[Dict[str, Any]], augment: bool = False) -> None:
        self.X = np.concatenate([d["X"] for d in seq_dicts], axis=0)
        self.Y = np.concatenate([d["Y_all"] for d in seq_dicts], axis=0)
        self.augment = augment

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.X[idx].copy())          # [10, 120, 160]
        y = torch.from_numpy(self.Y[idx].copy()).unsqueeze(0)  # [1, 120, 160]

        if not self.augment:
            return x, y

        # 1. Dokładne fizycznie odbicia poziome i pionowe (iloczyn skalarny u_epi . n jest niezmienniczy!)
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
            y = torch.flip(y, dims=[2])
        if random.random() < 0.5:
            x = torch.flip(x, dims=[1])
            y = torch.flip(y, dims=[1])

        # 2. Losowe skalowanie/kadrowanie (niezmienniczość skali/odległości obiektu)
        if random.random() < 0.40:
            scale = random.uniform(0.78, 1.0)
            _, h, w = x.shape
            nh = max(32, int(round(h * scale)))
            nw = max(32, int(round(w * scale)))
            y0 = random.randint(0, h - nh)
            x0 = random.randint(0, w - nw)
            xc = x[:, y0:y0 + nh, x0:x0 + nw].unsqueeze(0)
            yc = y[:, y0:y0 + nh, x0:x0 + nw].unsqueeze(0)
            x = F.interpolate(xc, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
            y = (F.interpolate(yc, size=(h, w), mode="nearest").squeeze(0) > 0.5).float()

        # 3. Dropout prioru M2 (Ch 8): zmusza sieć do korzystania z fizycznych kanałów Ch 0..7
        #    (ratuje wolne obiekty i obiekty w ślepej plamie epipolarnej, gdy M2 je zgubi!)
        r_drop = random.random()
        if r_drop < 0.15:
            x[8].zero_()
        elif r_drop < 0.30:
            # Wyzeruj losowy prostokąt w M2 (częściowa utrata klastra)
            ry0 = random.randint(0, 80)
            rx0 = random.randint(0, 120)
            rh = random.randint(20, 50)
            rw = random.randint(20, 50)
            x[8, ry0:ry0 + rh, rx0:rx0 + rw] = 0.0

        # 4. Syntetyczny fałszywy alarm paralaksy/migotania (uczy tłumienia FA na pustych klatkach!)
        if random.random() < 0.25:
            ry0 = random.randint(0, 104)
            rx0 = random.randint(0, 144)
            rh = random.randint(4, 14)
            rw = random.randint(4, 14)
            # Wstrzyknij plamkę w M1/M2 WYŁĄCZNIE tam, gdzie Y == 0
            bg = (y[0, ry0:ry0 + rh, rx0:rx0 + rw] < 0.5)
            x[0, ry0:ry0 + rh, rx0:rx0 + rw][bg] = torch.clamp(
                x[0, ry0:ry0 + rh, rx0:rx0 + rw][bg] + random.uniform(0.25, 0.55), 0.0, 1.0
            )
            x[1, ry0:ry0 + rh, rx0:rx0 + rw][bg] = torch.clamp(
                x[1, ry0:ry0 + rh, rx0:rx0 + rw][bg] + random.uniform(0.35, 0.70), 0.0, 1.0
            )
            x[7, ry0:ry0 + rh, rx0:rx0 + rw][bg] = 1.0
            if random.random() < 0.6:
                x[8, ry0:ry0 + rh, rx0:rx0 + rw][bg] = 1.0
            # Jeśli kamera w ruchu, dodaj zgodny z tłem epipolar_dot (+0.6..+0.9) i zerowe cheir_viol
            if float(x[9, 0, 0]) > 0.5:
                x[5, ry0:ry0 + rh, rx0:rx0 + rw][bg] = 0.0
                x[6, ry0:ry0 + rh, rx0:rx0 + rw][bg] = random.uniform(0.55, 0.90)

        # 5. Lekki szum i skalowanie kanałów ciągłych (odporność na tempo zdarzeń i kwantyzację INT8)
        if random.random() < 0.5:
            gain = random.uniform(0.85, 1.15)
            for ch in (0, 1, 2, 4):
                x[ch] = torch.clamp(x[ch] * gain + torch.randn_like(x[ch]) * 0.015, 0.0, 1.0)
            x[3] = torch.clamp(x[3] + torch.randn_like(x[3]) * 0.02, -1.0, 1.0)

        return x, y


def hybrid_imo_loss(logits: torch.Tensor, target: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
    """Hybrydowa funkcja straty pod skrajną nierównowagę klas i puste klatki P=0:
       0.55 * EventWeighted-FocalBCE + 0.45 * Batch-SoftDice.
    """
    # Waga per komórka: komórki zawierające zdarzenia (log_S_norm > 0.05) mają wyższą wagę 2.5x,
    # a puste wnętrze obiektu nadal ma wagę 1.0x (wymusza wypełnianie sylwetki dla px-mIoU!).
    has_ev = (x_in[:, 2:3] > 0.05).float()
    cell_w = 1.0 + 1.5 * has_ev

    pos_w = torch.tensor(2.0, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_w, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * target + (1.0 - probs) * (1.0 - target)
    focal = ((1.0 - pt).clamp(min=1e-6) ** 1.5) * bce
    loss_bce = (focal * cell_w).mean()

    # Batch-level Soft-Dice: gładko obsługuje puste klatki P=0 bez dzielenia 0/0!
    inter = (probs * target).sum()
    denom = probs.sum() + target.sum()
    loss_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    return 0.55 * loss_bce + 0.45 * loss_dice


def _filter_small_cc(bw: np.ndarray, min_cells: int = 8) -> np.ndarray:
    if min_cells <= 1 or not np.any(bw):
        return bw
    lab, areas = label_cc(bw)
    keep = np.where(areas >= min_cells)[0]
    keep = keep[keep > 0]
    if len(keep) == 0:
        return np.zeros_like(bw, dtype=bool)
    return np.isin(lab, keep)


@torch.no_grad()
def predict_probs(model: nn.Module, X_np: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    outs: List[np.ndarray] = []
    n = X_np.shape[0]
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_np[i:i + batch_size]).to(device, non_blocking=True)
        lg = model(xb)
        pb = lg if getattr(model, "apply_sigmoid", False) else torch.sigmoid(lg)
        outs.append(pb.squeeze(1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate_masks_on_sequence(seq_d: Dict[str, Any], pred_masks: np.ndarray) -> Dict[str, Any]:
    """Oblicza dokładne metryki event-level (Std F1/FPR/ev-fIoU, AllMov F1, SlowRec, Empty P=0)
    oraz gęste cell-mIoU (120x160) bezpośrednio na zapisanych licznikach zdarzeń.
    """
    n_win = pred_masks.shape[0]
    tp = fp = p_tot = n_tot = 0
    tp_a = fp_a = p_a_tot = n_a_tot = 0
    tp_slow = p_slow = 0
    emp_fp = emp_n = emp_zfa = emp_cnt = 0
    fious: List[float] = []
    fious_all: List[float] = []
    cell_ious_all: List[float] = []
    cell_ious_fast: List[float] = []

    ev_pf = seq_d["ev_pos_fast"]
    ev_nf = seq_d["ev_neg_fast"]
    ev_pa = seq_d["ev_pos_all"]
    ev_na = seq_d["ev_neg_all"]
    y_all = seq_d["Y_all"] > 0.5
    y_fast = seq_d["Y_fast"] > 0.5

    for i in range(n_win):
        m = pred_masks[i].astype(bool)
        # Event-level Standard (fast v > 0.30, dil6, slow excluded)
        pi = int(ev_pf[i].sum())
        ni = int(ev_nf[i].sum())
        tpi = int(ev_pf[i][m].sum())
        fpi = int(ev_nf[i][m].sum())
        tp += tpi
        fp += fpi
        p_tot += pi
        n_tot += ni
        if pi > 0:
            fious.append(tpi / max(pi + fpi, 1))
        else:
            emp_cnt += 1
            emp_fp += fpi
            emp_n += ni
            if fpi == 0:
                emp_zfa += 1

        # Event-level All-Moving (ZERO exclusion!)
        pia = int(ev_pa[i].sum())
        nia = int(ev_na[i].sum())
        tpia = int(ev_pa[i][m].sum())
        fpia = int(ev_na[i][m].sum())
        tp_a += tpia
        fp_a += fpia
        p_a_tot += pia
        n_a_tot += nia
        if pia > 0:
            fious_all.append(tpia / max(pia + fpia, 1))

        # Slow-only recall
        slow_ev = np.maximum(ev_pa[i] - ev_pf[i], 0)
        ps = int(slow_ev.sum())
        if ps > 0:
            p_slow += ps
            tp_slow += int(slow_ev[m].sum())

        # Cell-level dense mIoU (120x160, bez dylatacji!)
        ya = y_all[i]
        if np.any(ya):
            inter = int((m & ya).sum())
            union = int((m | ya).sum())
            cell_ious_all.append(inter / max(union, 1))
        yf = y_fast[i]
        if np.any(yf):
            excl = ya & (~yf)
            tp_c = int((m & yf).sum())
            fp_c = int((m & (~yf) & (~excl)).sum())
            fn_c = int(((~m) & yf).sum())
            cell_ious_fast.append(tp_c / max(tp_c + fp_c + fn_c, 1))

    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(p_tot, 1) if p_tot > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(n_tot, 1) if n_tot > 0 else 0.0

    prec_a = tp_a / max(tp_a + fp_a, 1) if (tp_a + fp_a) > 0 else 0.0
    rec_a = tp_a / max(p_a_tot, 1) if p_a_tot > 0 else 0.0
    f1_a = (2 * prec_a * rec_a / (prec_a + rec_a)) if (prec_a + rec_a) > 0 else 0.0
    fpr_a = fp_a / max(n_a_tot, 1) if n_a_tot > 0 else 0.0

    return {
        "seq_name": seq_d["seq_name"],
        "is_moving": seq_d["is_moving"],
        "n_windows": n_win,
        "f1": f1, "prec": prec, "rec": rec, "fpr": fpr,
        "fiou": float(np.mean(fious)) if fious else float("nan"),
        "f1_all_mov": f1_a, "fpr_all_mov": fpr_a,
        "fiou_all_mov": float(np.mean(fious_all)) if fious_all else float("nan"),
        "rec_slow_only": (tp_slow / max(p_slow, 1)) if p_slow > 0 else float("nan"),
        "cell_miou_all": float(np.mean(cell_ious_all)) if cell_ious_all else float("nan"),
        "cell_miou_fast": float(np.mean(cell_ious_fast)) if cell_ious_fast else float("nan"),
        "empty_fpr": (emp_fp / max(emp_n, 1)) if emp_cnt > 0 else float("nan"),
        "empty_zfa": (emp_zfa / emp_cnt) if emp_cnt > 0 else float("nan"),
    }


def aggregate_metrics(rows: List[Dict[str, Any]], only_moving: Optional[bool] = None) -> Dict[str, float]:
    sel = [r for r in rows if (only_moving is None or r["is_moving"] == only_moving)]
    if not sel:
        return {}
    keys = [
        "f1", "prec", "rec", "fpr", "fiou",
        "f1_all_mov", "fiou_all_mov", "rec_slow_only",
        "cell_miou_all", "cell_miou_fast", "empty_fpr", "empty_zfa",
    ]
    out: Dict[str, float] = {"n_seqs": len(sel)}
    for k in keys:
        vals = [r[k] for r in sel if not math.isnan(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def eval_model_on_seqs(
    model: nn.Module,
    seq_dicts: List[Dict[str, Any]],
    device: torch.device,
    thr: float = 0.5,
    min_cells: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    rows = []
    for sd in seq_dicts:
        probs = predict_probs(model, sd["X"], device)
        masks = np.stack([_filter_small_cc(probs[i] >= thr, min_cells=min_cells) for i in range(probs.shape[0])], axis=0)
        rows.append(evaluate_masks_on_sequence(sd, masks))
    return rows, aggregate_metrics(rows, only_moving=None), aggregate_metrics(rows, only_moving=True)


def eval_baseline_m3_on_seqs(seq_dicts: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    rows = [evaluate_masks_on_sequence(sd, sd["m3_base"] > 0) for sd in seq_dicts]
    return rows, aggregate_metrics(rows, only_moving=None), aggregate_metrics(rows, only_moving=True)


def tune_threshold_on_val(
    model: nn.Module,
    val_seqs: List[Dict[str, Any]],
    device: torch.device,
    min_cells: int = 8,
) -> Tuple[float, float]:
    cached_probs = [predict_probs(model, sd["X"], device) for sd in val_seqs]
    best_thr, best_score = 0.5, -1.0
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        rows = []
        for sd, pr in zip(val_seqs, cached_probs):
            masks = np.stack([_filter_small_cc(pr[i] >= thr, min_cells=min_cells) for i in range(pr.shape[0])], axis=0)
            rows.append(evaluate_masks_on_sequence(sd, masks))
        agg = aggregate_metrics(rows, only_moving=None)
        score = 0.5 * agg["f1_all_mov"] + 0.5 * agg["cell_miou_all"]
        if score > best_score:
            best_score = score
            best_thr = thr
    return best_thr, best_score


def train_one_model(
    train_seqs: List[Dict[str, Any]],
    val_seqs: List[Dict[str, Any]],
    device: torch.device,
    epochs_fp32: int = 28,
    epochs_qat: int = 8,
    base_ch: int = 16,
    batch_size: int = 32,
    tag: str = "model",
) -> Tuple[PIRefineNet, nn.Module, float]:
    seed_everything(42)
    ds_tr = RefineWindowDataset(train_seqs, augment=True)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)

    model = PIRefineNet(in_channels=NUM_REFINE_CHANNELS, base_ch=base_ch, dropout_p=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=3.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_fp32, eta_min=5e-5)

    best_val = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs_fp32 + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = hybrid_imo_loss(lg, yb, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        sched.step()

        if ep % 4 == 0 or ep == epochs_fp32:
            _, agg_v, _ = eval_model_on_seqs(model, val_seqs, device, thr=0.50, min_cells=8)
            score = 0.5 * agg_v["f1_all_mov"] + 0.5 * agg_v["cell_miou_all"]
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{tag} FP32 ep {ep:2d}/{epochs_fp32}] loss={loss_sum/max(n_b,1):.4f} | "
                f"VAL F1={agg_v['f1']*100:.1f}% AllF1={agg_v['f1_all_mov']*100:.1f}% "
                f"cell-mIoU={agg_v['cell_miou_all']*100:.1f}% FPR={agg_v['fpr']*100:.2f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Faza 2: QAT INT8 (Hailo-8: symetryczne per-channel W + asymetryczne INT8 Act)
    qat_model = prepare_hailo_qat_model(model).to(device)
    # 2 krótkie przebiegi kalibracji obserwatorów EMA min/max przed fine-tuningiem
    qat_model.train()
    with torch.no_grad():
        for step, (xb, _) in enumerate(dl_tr):
            qat_model(xb.to(device, non_blocking=True))
            if step >= 20:
                break

    opt_q = torch.optim.AdamW(qat_model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=epochs_qat, eta_min=2e-5)
    best_q_val = -1.0
    best_q_state = None
    for ep in range(1, epochs_qat + 1):
        qat_model.train()
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt_q.zero_grad(set_to_none=True)
            lg = qat_model(xb)
            loss = hybrid_imo_loss(lg, yb, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 2.0)
            opt_q.step()
        sched_q.step()

        if ep % 2 == 0 or ep == epochs_qat:
            _, agg_v, _ = eval_model_on_seqs(qat_model, val_seqs, device, thr=0.50, min_cells=8)
            score = 0.5 * agg_v["f1_all_mov"] + 0.5 * agg_v["cell_miou_all"]
            if score > best_q_val:
                best_q_val = score
                best_q_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}
            print(
                f"  [{tag} QAT  ep {ep:2d}/{epochs_qat}] VAL F1={agg_v['f1']*100:.1f}% "
                f"AllF1={agg_v['f1_all_mov']*100:.1f}% cell-mIoU={agg_v['cell_miou_all']*100:.1f}% "
                f"FPR={agg_v['fpr']*100:.2f}%"
            )

    if best_q_state is not None:
        qat_model.load_state_dict(best_q_state)

    best_thr, _ = tune_threshold_on_val(qat_model, val_seqs, device, min_cells=8)
    print(f"  [{tag}] Zakończono w {time.perf_counter() - t0:.1f}s | Dobrany na VAL próg tau_nn = {best_thr:.2f}")
    return model, qat_model, best_thr


def export_hailo_onnx_and_benchmark(
    qat_model: nn.Module,
    calib_seqs: List[Dict[str, Any]],
    onnx_path: Path,
    calib_path: Path,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    deploy_m = strip_qat_to_clean_fp32_onnx_model(qat_model, apply_sigmoid=True).cpu().eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, NUM_REFINE_CHANNELS, 120, 160, dtype=torch.float32)

    torch.onnx.export(
        deploy_m,
        dummy,
        str(onnx_path),
        input_names=["physics_features"],
        output_names=["imo_prob"],
        opset_version=13,
        do_constant_folding=True,
    )
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    ops = sorted({n.op_type for n in om.graph.node})

    # Weryfikacja parzystości numerycznej PyTorch <-> ONNXRuntime + pomiar latencji CPU
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        ref_out = deploy_m(dummy).numpy()
    ort_out = sess.run(["imo_prob"], {"physics_features": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_out - ort_out)))

    # Benchmark latencji ONNXRuntime na PC (2T, 100 przebiegów po rozgrzewce)
    x_bench = dummy.numpy()
    for _ in range(15):
        sess.run(["imo_prob"], {"physics_features": x_bench})
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(["imo_prob"], {"physics_features": x_bench})
        ts.append((time.perf_counter() - t0) * 1e3)

    # Zapis reprezentatywnego zbioru kalibracyjnego 256 tensorów (WYŁĄCZNIE z DEV-10 — ZERO Hold-Out!)
    X_all_calib = np.concatenate([d["X"] for d in calib_seqs], axis=0)
    idx = np.linspace(0, len(X_all_calib) - 1, min(256, len(X_all_calib)), dtype=int)
    calib_arr = X_all_calib[idx].astype(np.float32)
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(calib_path, calib_arr)

    return {
        "onnx_path": str(onnx_path.relative_to(REPO)),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "onnx_ops": ops,
        "ort_max_abs_diff": max_diff,
        "ort_pc_2t_mean_ms": round(float(np.mean(ts)), 3),
        "ort_pc_2t_p95_ms": round(float(np.percentile(ts, 95)), 3),
        "calib_shape": list(calib_arr.shape),
    }


def _fmt_agg(tag: str, agg: Dict[str, float]) -> str:
    return (
        f"  {tag:32s} | F1={agg['f1']*100:5.1f}% | FPR={agg['fpr']*100:5.2f}% | "
        f"ev-fIoU={agg['fiou']*100:5.1f}% | AllF1={agg['f1_all_mov']*100:5.1f}% | "
        f"SlowRec={agg['rec_slow_only']*100:5.1f}% | cell-mIoU={agg['cell_miou_all']*100:5.1f}% | "
        f"EmpFPR={agg['empty_fpr']*100:4.2f}%"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PI-RefineNet (Hailo-8 INT8) | Urządzenie treningowe: {device} ===")

    with (CACHE_DIR / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_seqs: Dict[str, Dict[str, Any]] = {}
    meta_by_name: Dict[str, Dict[str, Any]] = {}
    for m in manifest["sequences"]:
        all_seqs[m["seq_name"]] = load_sequence_cache(m["seq_name"])
        meta_by_name[m["seq_name"]] = m

    probe = PIRefineNet(in_channels=NUM_REFINE_CHANNELS, base_ch=16)
    n_params, n_macs = count_params_and_macs(probe)
    print(
        f"Architektura PI-RefineNet (base_ch=16): {n_params:,} parametrów (~{n_params/1024:.0f} KB w INT8), "
        f"{n_macs/1e9:.3f} GMAC ({2*n_macs/1e9:.3f} GOPS -> <1 ms na Hailo-8 26 TOPS)\n"
    )

    # =========================================================================
    # PROTOKÓŁ A: Sequence-Disjoint (Train: 8 DEV-10, Val: 2 DEV-10 -> Test: Blind Hold-Out 9/9)
    # =========================================================================
    print("=" * 105)
    print("PROTOKÓŁ A: STRICT SEQUENCE-DISJOINT (Train 8 DEV-10 + Val 2 DEV-10 -> Test Blind Hold-Out 9/9)")
    print("=" * 105)
    tr_a = [all_seqs[n] for n, m in meta_by_name.items() if m["split"] == "dev10_train"]
    va_a = [all_seqs[n] for n, m in meta_by_name.items() if m["split"] == "dev10_val"]
    te_a = [all_seqs[n] for n, m in meta_by_name.items() if m["split"] == "blind_holdout"]
    print(f"Okna: train={sum(len(d['tc']) for d in tr_a)}, val={sum(len(d['tc']) for d in va_a)}, BLIND TEST={sum(len(d['tc']) for d in te_a)}")

    fp32_a, qat_a, thr_a = train_one_model(tr_a, va_a, device, epochs_fp32=28, epochs_qat=8, base_ch=16, tag="ProtoA")

    base_rows_a, base_all_a, base_mov_a = eval_baseline_m3_on_seqs(te_a)
    fp32_rows_a, fp32_all_a, fp32_mov_a = eval_model_on_seqs(fp32_a, te_a, device, thr=thr_a, min_cells=8)
    qat_rows_a,  qat_all_a,  qat_mov_a  = eval_model_on_seqs(qat_a,  te_a, device, thr=thr_a, min_cells=8)

    print("\n--- WYNIKI NA BLIND HOLD-OUT 9/9 (ALL-9) ---")
    print(_fmt_agg("0 NN Bazowy (M1+M2+M3 CPU)", base_all_a))
    print(_fmt_agg("PI-RefineNet FP32 (CPU/GPU)", fp32_all_a))
    print(_fmt_agg("PI-RefineNet QAT-INT8 (Hailo-8)", qat_all_a))
    print("--- WYNIKI NA BLIND HOLD-OUT 9/9 (MOV-5: kamera w ruchu) ---")
    print(_fmt_agg("0 NN Bazowy (M1+M2+M3 CPU)", base_mov_a))
    print(_fmt_agg("PI-RefineNet FP32 (CPU/GPU)", fp32_mov_a))
    print(_fmt_agg("PI-RefineNet QAT-INT8 (Hailo-8)", qat_mov_a))

    print("\n--- Per sekwencja Blind Hold-Out 9/9 (0 NN vs QAT-INT8) ---")
    for rb, rq in zip(base_rows_a, qat_rows_a):
        short = rb["seq_name"].replace("_dyn_test_", "_").replace("_000000", "")
        print(
            f"  {short:10s} (mov={int(rb['is_moving'])}) | "
            f"F1: {rb['f1']*100:4.1f}% -> {rq['f1']*100:4.1f}% | "
            f"FPR: {rb['fpr']*100:5.2f}% -> {rq['fpr']*100:5.2f}% | "
            f"ev-fIoU: {rb['fiou']*100:4.1f}% -> {rq['fiou']*100:4.1f}% | "
            f"cell-mIoU: {rb['cell_miou_all']*100:4.1f}% -> {rq['cell_miou_all']*100:4.1f}%"
        )

    # Zapis checkpointu i eksport ONNX + kalibracja dla Hailo-8
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "base_ch": 16,
            "in_channels": NUM_REFINE_CHANNELS,
            "thr": thr_a,
            "fp32_state": fp32_a.state_dict(),
            "qat_state": qat_a.state_dict(),
        },
        MODELS_DIR / "pi_refinenet_dev10_qat.pt",
    )
    onnx_info = export_hailo_onnx_and_benchmark(
        qat_a, tr_a + va_a,
        MODELS_DIR / "pi_refinenet_dev10_hailo.onnx",
        REPO / "data_cache" / "hailo_calib_256.npy",
    )
    print(
        f"\n[ONNX Hailo-8] {onnx_info['onnx_path']} ({onnx_info['onnx_size_kb']} KB) | "
        f"ops={onnx_info['onnx_ops']} | max_diff={onnx_info['ort_max_abs_diff']:.2e} | "
        f"ORT PC 2T={onnx_info['ort_pc_2t_mean_ms']:.2f} ms (p95={onnx_info['ort_pc_2t_p95_ms']:.2f} ms)"
    )

    # =========================================================================
    # PROTOKÓŁ B: 3-FOLD CROSS-SCENE LOSO (ZERO wspólnych konfiguracji sceny/nagrań!)
    # =========================================================================
    print("\n" + "=" * 105)
    print("PROTOKÓŁ B: 3-FOLD CROSS-SCENE LOSO (Test na całkowicie niewidzianym pokoju i nowych obiektach!)")
    print("=" * 105)
    loso_groups = ["scene15", "scene14", "scene13"]
    loso_results: Dict[str, Any] = {}
    loso_base_all_rows: List[Dict[str, Any]] = []
    loso_qat_all_rows: List[Dict[str, Any]] = []

    for test_grp in loso_groups:
        test_seqs = [all_seqs[n] for n, m in meta_by_name.items() if m["scene_group"] == test_grp]
        pool_names = [n for n, m in meta_by_name.items() if m["scene_group"] != test_grp]
        # Wybierz 2 sekwencje walidacyjne (po 1 z każdej z pozostałych dużych grup scen, najlepiej ruchome)
        val_names: List[str] = []
        for other_g in loso_groups:
            if other_g == test_grp:
                continue
            cand = [n for n in pool_names if meta_by_name[n]["scene_group"] == other_g and all_seqs[n]["is_moving"]]
            if cand:
                val_names.append(cand[0])
        tr_seqs = [all_seqs[n] for n in pool_names if n not in val_names]
        va_seqs = [all_seqs[n] for n in val_names]

        print(f"\n>>> LOSO Fold: TEST = {test_grp} ({len(test_seqs)} seq, {sum(len(d['tc']) for d in test_seqs)} okien) | "
              f"Train={len(tr_seqs)} seq, Val={val_names}")
        _, qat_f, thr_f = train_one_model(tr_seqs, va_seqs, device, epochs_fp32=24, epochs_qat=6, base_ch=16, tag=f"LOSO-{test_grp}")

        b_rows, b_all, b_mov = eval_baseline_m3_on_seqs(test_seqs)
        q_rows, q_all, q_mov = eval_model_on_seqs(qat_f, test_seqs, device, thr=thr_f, min_cells=8)
        loso_base_all_rows.extend(b_rows)
        loso_qat_all_rows.extend(q_rows)
        loso_results[test_grp] = {
            "thr": thr_f,
            "baseline_all": b_all, "qat_all": q_all,
            "baseline_mov": b_mov, "qat_mov": q_mov,
        }
        print(_fmt_agg(f"[{test_grp}] 0 NN Bazowy", b_all))
        print(_fmt_agg(f"[{test_grp}] PI-RefineNet QAT", q_all))

    loso_base_agg = aggregate_metrics(loso_base_all_rows, only_moving=None)
    loso_qat_agg = aggregate_metrics(loso_qat_all_rows, only_moving=None)
    loso_base_mov = aggregate_metrics(loso_base_all_rows, only_moving=True)
    loso_qat_mov = aggregate_metrics(loso_qat_all_rows, only_moving=True)

    print("\n--- PODSUMOWANIE 3-FOLD CROSS-SCENE LOSO (18 sekwencji, ZERO wspólnego pokoju!) ---")
    print(_fmt_agg("LOSO ALL-18: 0 NN Bazowy", loso_base_agg))
    print(_fmt_agg("LOSO ALL-18: PI-RefineNet QAT", loso_qat_agg))
    print(_fmt_agg("LOSO MOV:    0 NN Bazowy", loso_base_mov))
    print(_fmt_agg("LOSO MOV:    PI-RefineNet QAT", loso_qat_mov))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "model": {
            "name": "PI-RefineNet",
            "in_channels": NUM_REFINE_CHANNELS,
            "base_ch": 16,
            "params": n_params,
            "macs": n_macs,
            "gops": 2.0 * n_macs / 1e9,
        },
        "onnx_hailo": onnx_info,
        "protocol_a_blind_holdout_9": {
            "thr_tuned_on_dev10_val": thr_a,
            "baseline_all9": base_all_a,
            "fp32_all9": fp32_all_a,
            "qat_int8_all9": qat_all_a,
            "baseline_mov5": base_mov_a,
            "fp32_mov5": fp32_mov_a,
            "qat_int8_mov5": qat_mov_a,
            "per_seq_baseline": base_rows_a,
            "per_seq_qat_int8": qat_rows_a,
        },
        "protocol_b_cross_scene_loso": {
            "per_group": loso_results,
            "all18_baseline": loso_base_agg,
            "all18_qat_int8": loso_qat_agg,
            "mov_baseline": loso_base_mov,
            "mov_qat_int8": loso_qat_mov,
        },
    }
    out_json = OUT_DIR / "pi_refinenet_eval.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nZapisano pełny raport ewaluacji -> {out_json}")


if __name__ == "__main__":
    main()
