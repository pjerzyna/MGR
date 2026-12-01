#!/usr/bin/env python3
"""Wizualizator Modułu I: Kompensacja Rotacji SO(3) oraz Detekcja Obiektów IMO.

Wizualizacja opiera się WYŁĄCZNIE na Module I (Detektor v1: żyroskopowa kompensacja obrotu SO(3)):
1. Panel [1]: Surowy strumień zdarzeń zdominowany przez ego-motion kamery (kontury obiektów statycznych vs IMO).
2. Panel [2]: Skompensowany strumień po de-rotacji SO(3) żyroskopem IMU (wyostrzenie krawędzi tła + wskaźnik kontrastu IWE).
3. Panel [3]: Zamaskowana resztkowa mapa energii niespójności D = |E-L|/(E+L) (tylko dla obszarów S >= support * mean(S)).
4. Panel [4]: Czytelna segmentacja semantyczna: tło/ego-motion (szaroniebieski) vs wykryte IMO (zieleń) vs kontur GT (żółty).
"""

import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "python"))

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from PIL import Image

import evimo2 as ev
from evimo2.detector import label_cc
from evimo2.kinematics import dilate


def ec_find_series(info):
    """Wyszukuje serię metadanych klatek w info."""
    for key in ("meta/frames", "frames", "meta"):
        if key in info and isinstance(info[key], (list, dict)):
            val = info[key]
            if isinstance(val, list):
                return {"frames": val}
            if isinstance(val, dict) and "frames" in val:
                return val
    return {}


def mask_outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """Zwraca kontur (obrys) maski binarnej o zadanej grubości w pikselach."""
    if not mask.any():
        return mask
    return dilate(mask, width) & ~mask


def extract_objects_from_mask(mask_2d, kin, tsf, min_px=150, max_frac=0.22):
    """Wyciąga maski i metadane dyskretnych obiektów statycznych oraz IMO (pomija gigantyczne tło/stół)."""
    H, W = mask_2d.shape
    max_px = int(H * W * max_frac)
    static_objs = []
    imo_objs = []

    for uid in np.unique(mask_2d):
        if uid == 0:
            continue
        obj_id = int(uid // 1000)
        omask = (mask_2d == uid)
        area = int(omask.sum())
        if area < min_px:
            continue

        speed = 0.0
        k = str(obj_id)
        if k in kin:
            idx = np.searchsorted(kin[k]["ts"], tsf)
            idx = np.clip(idx, 0, len(kin[k]["v"]) - 1)
            speed = float(kin[k]["v"][idx])

        ys, xs = np.where(omask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))

        if speed > 0.3:
            imo_objs.append({"id": obj_id, "mask": omask, "bbox": bbox, "speed": speed, "area": area})
        else:
            # Pomijamy wielkie powierzchnie tła (np. cały stół/podłoga > 22% kadru),
            # aby nie rysować mylącej ramki na cały ekran
            if area <= max_px:
                static_objs.append({"id": obj_id, "mask": omask, "bbox": bbox, "speed": speed, "area": area})

    return static_objs, imo_objs


def place_label_non_overlapping(ax, x, y, text, color, used_boxes, W=640, H=480, fontsize=8.5, fontweight="normal"):
    """Umieszcza etykietę tekstową bez nakładania się na wcześniej dodane etykiety."""
    est_w = max(55, len(text) * 6.2)
    est_h = 18

    # Kilka kandydatów pozycji wokół punktu (x, y)
    candidates = [
        (x, y - 10),
        (x, y + 16),
        (x + 25, y - 10),
        (x - est_w * 0.5, y - 10),
        (x, y - 28),
    ]
    for cx, cy in candidates:
        cx = float(np.clip(cx, 6, W - est_w - 6))
        cy = float(np.clip(cy, 16, H - 8))
        box = (cx, cy - est_h, cx + est_w, cy + 4)
        overlap = False
        for ub in used_boxes:
            if not (box[2] < ub[0] or box[0] > ub[2] or box[3] < ub[1] or box[1] > ub[3]):
                overlap = True
                break
        if not overlap:
            used_boxes.append(box)
            ax.text(
                cx, cy, text,
                color=color, fontsize=fontsize, fontweight=fontweight,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0b0f19", edgecolor=color, alpha=0.82, lw=0.8),
                zorder=10,
            )
            return True
    return False


def render_quad_panel(
    seq_label,
    xs_uncomp, ys_uncomp,
    xs_comp, ys_comp,
    D_vis,
    pred_comp,
    clusters,
    static_objs,
    imo_objs,
    metrics,
    params,
    fid,
    tsf,
    save_path
):
    """Renderuje czytelne, 4-panelowe zestawienie Modułu I w jakości publikacyjnej."""
    H, W = 480, 640
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.5), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.06, hspace=0.23, left=0.035, right=0.965, top=0.875, bottom=0.065)

    # Dwuwarstwowy nagłówek główny bez kolizji
    fig.suptitle(
        f"Moduł I: Kompensacja Rotacji SO(3) i Detekcja IMO — {seq_label}",
        color="#f8fafc", fontsize=16.5, fontweight="bold", y=0.968
    )
    fig.text(
        0.5, 0.933,
        f"Klatka: {fid:03d}  |  t = {tsf:.3f} s  |  |ω| = {metrics['w_mag']:.2f} rad/s  |  "
        f"Kontrast IWE: {metrics['var_gain']:.2f}×  |  "
        f"FPR: {metrics['fpr_raw']:.1%} → {metrics['fpr_comp']:.1%}  |  "
        f"Parametry: blur r={params['blur']}, τ={params['tau']:.2f}, min_cells={params['min_cells']}",
        color="#cbd5e1", fontsize=10.5, ha="center"
    )

    # Obrazy akumulacji zdarzeń (IWE)
    img_raw = np.zeros((H, W), np.float32)
    np.add.at(img_raw, (np.clip(ys_uncomp.astype(int), 0, H - 1), np.clip(xs_uncomp.astype(int), 0, W - 1)), 1)
    vis_raw = np.clip(img_raw / 4.0, 0, 1)

    img_comp = np.zeros((H, W), np.float32)
    np.add.at(img_comp, (np.clip(ys_comp.astype(int), 0, H - 1), np.clip(xs_comp.astype(int), 0, W - 1)), 1)
    vis_comp = np.clip(img_comp / 4.0, 0, 1)

    # Przygotowanie konturów GT (obiekty statyczne i IMO)
    static_contour = np.zeros((H, W), bool)
    for o in static_objs:
        static_contour |= mask_outline(o["mask"], width=1)
    imo_contour = np.zeros((H, W), bool)
    for o in imo_objs:
        imo_contour |= mask_outline(o["mask"], width=2)

    # ==========================================
    # Panel [1]: Surowy strumień zdarzeń (Ego-Motion bez kompensacji)
    # ==========================================
    ax1 = axes[0, 0]
    ax1.set_facecolor("#0f172a")
    rgb1 = np.stack([vis_raw * 0.85, vis_raw * 0.88, vis_raw * 0.96], axis=-1)
    rgb1[static_contour] = [0.22, 0.74, 0.97]   # Cyjan: dyskretne obiekty statyczne
    rgb1[imo_contour] = [0.98, 0.57, 0.24]      # Pomarańczowy: obiekt niezależnie ruchomy (IMO)
    ax1.imshow(rgb1)
    ax1.set_title(
        "[1] Surowy strumień zdarzeń (Ego-Motion bez kompensacji)\n"
        "Ruch kamery rozmywa tło i obiekty statyczne — brak separacji od IMO",
        color="#e2e8f0", fontsize=11, pad=8
    )

    used_l1 = []
    for o in imo_objs:
        x0, y0, wb, hb = o["bbox"]
        place_label_non_overlapping(ax1, x0, y0, f"IMO #{o['id']} ({o['speed']:.2f} m/s)", "#fb923c", used_l1, fontweight="bold")
    for o in sorted(static_objs, key=lambda d: -d["area"])[:4]:
        x0, y0, wb, hb = o["bbox"]
        place_label_non_overlapping(ax1, x0, y0, f"Statyczny #{o['id']}", "#38bdf8", used_l1)

    # ==========================================
    # Panel [2]: Kompensacja rotacji SO(3) (Żyroskop IMU)
    # ==========================================
    ax2 = axes[0, 1]
    ax2.set_facecolor("#0f172a")
    rgb2 = np.stack([vis_comp * 0.90, vis_comp * 0.93, vis_comp * 0.98], axis=-1)
    rgb2[static_contour] = [0.22, 0.74, 0.97]
    ax2.imshow(rgb2)
    ax2.set_title(
        f"[2] Po kompensacji rotacji SO(3) żyroskopem IMU (Kontrast IWE: {metrics['var_gain']:.2f}×)\n"
        "Krawędzie tła i obiektów statycznych ulegają wyostrzeniu i zamrożeniu",
        color="#e2e8f0", fontsize=11, pad=8
    )

    # ==========================================
    # Panel [3]: Zamaskowana mapa niespójności D (bez szumu z pustego tła!)
    # ==========================================
    ax3 = axes[1, 0]
    ax3.set_facecolor("#030712")
    if D_vis is not None:
        im3 = ax3.imshow(D_vis, cmap="inferno", vmin=0.0, vmax=1.0)
    else:
        ax3.imshow(np.zeros((H, W)), cmap="inferno", vmin=0.0, vmax=1.0)
    ax3.set_title(
        f"[3] Resztkowa mapa energii D = |E-L|/(E+L) (maska wsparcia S ≥ S̄)\n"
        f"Skompensowane tło zostaje wygaszone (czarne); jasne obszary = niespójność czasowa",
        color="#e2e8f0", fontsize=11, pad=8
    )

    # Delikatny kontur GT IMO dla odniesienia na mapie D
    if imo_contour.any():
        overlay_gt = np.zeros((H, W, 4), dtype=np.float32)
        overlay_gt[imo_contour] = [0.98, 0.80, 0.08, 0.85]
        ax3.imshow(overlay_gt)

    # ==========================================
    # Panel [4]: Segmentacja semantyczna (Ego-motion vs Statyczne vs IMO)
    # ==========================================
    ax4 = axes[1, 1]
    ax4.set_facecolor("#090d16")

    # Rozdzielenie zdarzeń na tło/ego-motion vs wykryte IMO (bezpośrednio na chmurze zdarzeń!)
    bg_img = np.zeros((H, W), np.float32)
    imo_img = np.zeros((H, W), np.float32)

    xc_i = np.clip(xs_comp.astype(int), 0, W - 1)
    yc_i = np.clip(ys_comp.astype(int), 0, H - 1)

    bg_mask_ev = ~pred_comp
    if bg_mask_ev.any():
        np.add.at(bg_img, (yc_i[bg_mask_ev], xc_i[bg_mask_ev]), 1)
    if pred_comp.any():
        np.add.at(imo_img, (yc_i[pred_comp], xc_i[pred_comp]), 1)

    bg_vis = np.clip(bg_img / 4.0, 0, 1)
    imo_vis = np.clip(imo_img / 3.0, 0, 1)

    # Kolorowanie: tło/ego-motion (stonowany stalowo-niebieski), wykryte IMO (jaskrawa zieleń)
    rgb4 = np.zeros((H, W, 3), dtype=np.float32)
    rgb4[..., 0] = bg_vis * 0.30
    rgb4[..., 1] = bg_vis * 0.38
    rgb4[..., 2] = bg_vis * 0.50

    has_imo = imo_vis > 0.05
    rgb4[has_imo, 0] = 0.08 + 0.12 * imo_vis[has_imo]
    rgb4[has_imo, 1] = 0.55 + 0.45 * imo_vis[has_imo]
    rgb4[has_imo, 2] = 0.18 + 0.15 * imo_vis[has_imo]

    # Delikatne kontury GT obiektów statycznych (cyjan) i prawdziwego IMO (złoty)
    rgb4[static_contour] = [0.22, 0.74, 0.97]
    rgb4[imo_contour] = [0.98, 0.80, 0.08]

    ax4.imshow(rgb4)
    ax4.set_title(
        f"[4] Wynik Modułu I: Rozróżnienie Ego-Motion vs Wykryte IMO ({len(clusters)} klastrów)\n"
        f"Precyzja: {metrics['prec_comp']:.1%}  |  Czułość: {metrics['rec_comp']:.1%}  |  FPR: {metrics['fpr_comp']:.1%}",
        color="#e2e8f0", fontsize=11, pad=8
    )

    # Ramki tylko dla największych klastrów (max 5), bez ściany nakładających się napisów
    top_clusters = sorted(clusters, key=lambda c: -c["area"])[:5]
    used_l4 = []
    for idx_c, c in enumerate(top_clusters):
        x0, x1, y0, y1 = c["bbox"]
        rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.6, edgecolor="#22c55e", facecolor="none", alpha=0.85)
        ax4.add_patch(rect)
        if idx_c < 3:
            place_label_non_overlapping(ax4, x0, y0, f"Klaster #{idx_c+1}", "#4ade80", used_l4, fontsize=8.0, fontweight="bold")

    # Etykieta GT IMO
    for o in imo_objs:
        x0, y0, wb, hb = o["bbox"]
        place_label_non_overlapping(ax4, x0 + wb * 0.3, y0 + hb + 6, f"GT IMO ({o['speed']:.2f} m/s)", "#facc15", used_l4, fontsize=8.5, fontweight="bold")

    # Wspólna, czysta legenda na samym dole planszy
    legend_elements = [
        Line2D([0], [0], color="#64748b", lw=4, label="Tło / Ego-motion (skompensowane)"),
        Line2D([0], [0], color="#38bdf8", lw=2.5, label="Kontur obiektu statycznego (GT)"),
        Line2D([0], [0], color="#22c55e", lw=4, label="Wykryte zdarzenia IMO (Moduł I)"),
        Line2D([0], [0], color="#facc15", lw=2.5, linestyle="--", label="Kontur obiektu ruchomego GT (Vicon, v > 0.3 m/s)"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#111827",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=10,
        bbox_to_anchor=(0.5, 0.012),
    )

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.1)

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Wizualizator Modułu I (Kompensacja rotacji SO(3) + Detekcja IMO).")
    parser.add_argument("--seq", type=Path, default=Path("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000"))
    parser.add_argument("--label", type=str, default="", help="Czytelna etykieta sekwencji w nagłówku")
    parser.add_argument("--out-dir", type=Path, default=Path("results/visualizer_showcase"))
    parser.add_argument("--start-frame", type=int, default=54, help="Początkowa klatka do wizualizacji")
    parser.add_argument("--end-frame", type=int, default=70, help="Końcowa klatka do wizualizacji")
    parser.add_argument("--step", type=int, default=1, help="Krok próbkowania klatek")
    parser.add_argument("--lag-ms", type=float, default=-15.7, help="Opóźnienie IMU [ms]")
    parser.add_argument("--blur", type=int, default=3, help="Promień filtra pudełkowego")
    parser.add_argument("--tau", type=float, default=0.5, help="Próg mapy niespójności D")
    parser.add_argument("--support", type=float, default=1.0, help="Próg wsparcia energii (wielokrotność średniej)")
    parser.add_argument("--min-cells", type=int, default=12, help="Minimalna liczba komórek 4x4 klastra CCL")
    parser.add_argument("--fps", type=int, default=8, help="Liczba klatek na sekundę dla animacji")
    parser.add_argument("--key-frames", type=str, default="58,60,66", help="Klatki do eksportu PNG")
    args = parser.parse_args()

    seq_path = args.seq
    seq_label = args.label if args.label else seq_path.name
    out_dir = args.out_dir
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    key_fids = set([int(x.strip()) for x in args.key_frames.split(",") if x.strip()])
    lag_s = args.lag_ms * 1e-3

    print(f"=== WIZUALIZATOR MODUŁU I: {seq_label} ===")
    print(f"Sekwencja: {seq_path.name} | lag={args.lag_ms} ms | blur={args.blur}, tau={args.tau}, min_cells={args.min_cells}")
    print(f"Zakres klatek: {args.start_frame} -> {args.end_frame} (krok: {args.step})")

    with open(seq_path / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(seq_path)
    t_ev, xy_ev, _ = ev.load_events(seq_path)
    raw_imu = np.load(seq_path / "dataset_imu.npy")
    cal_ts = raw_imu[:, 0]
    cal_w = ev.calibrated_gyro(raw_imu[:, 1:4])

    series_dict = ec_find_series(info)
    frames_list = series_dict.get("frames", [])
    fts = {int(d.get("fid", d.get("frame_id", i))): float(d["ts"]) for i, d in enumerate(frames_list) if "ts" in d}

    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(seq_path / "dataset_mask.npz")

    target_fids = [f for f in range(args.start_frame, args.end_frame + 1, args.step) if f in fts and f"mask_{f:010d}" in z_mask]
    print(f"Do wyrenderowania: {len(target_fids)} klatek...")

    rendered_images = []
    H, W = 480, 640
    params = {"blur": args.blur, "tau": args.tau, "min_cells": args.min_cells}

    for idx_f, fid in enumerate(target_fids):
        tsf = fts[fid]
        raw_mask = z_mask[f"mask_{fid:010d}"]

        win = ev.prep_window(tsf, 0.040, t_ev, xy_ev, intr)
        te = win["te"]

        # Surowe (bez kompensacji) vs SO(3)
        xs_uncomp, ys_uncomp = ev.warp(win, cal_ts, cal_w, None)
        xs_comp, ys_comp = ev.warp(win, cal_ts, cal_w, lag_s)

        # Kontrast IWE (wariancja obrazu po kompensacji vs przed)
        var_raw = float(ev.iwe(xs_uncomp, ys_uncomp).var())
        var_comp = float(ev.iwe(xs_comp, ys_comp).var())
        var_gain = var_comp / max(var_raw, 1e-12)

        # Prędkość kątowa kamery
        i_imu = np.clip(np.searchsorted(cal_ts, tsf), 0, len(cal_w) - 1)
        w_mag = float(np.linalg.norm(cal_w[i_imu]))

        # Detekcja RAW (referencja bez kompensacji) oraz SO(3) (Moduł I)
        pred_raw, _ = ev.detect_imo(xs_uncomp, ys_uncomp, te, tsf, blur=args.blur, tau=args.tau, support=args.support, min_cells=args.min_cells)
        pred_comp, _ = ev.detect_imo(xs_comp, ys_comp, te, tsf, blur=args.blur, tau=args.tau, support=args.support, min_cells=args.min_cells)

        # Metryki względem GT
        excl, fmask = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
        pix_x = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        pix_y = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        posm = fmask[pix_y, pix_x]
        negm = ~excl[pix_y, pix_x]

        fpr_raw = float((pred_raw & negm).sum()) / max(int(negm.sum()), 1)
        fpr_comp = float((pred_comp & negm).sum()) / max(int(negm.sum()), 1)
        tp_c = int((pred_comp & posm).sum())
        fp_c = int((pred_comp & negm).sum())
        rec_comp = tp_c / max(int(posm.sum()), 1)
        prec_comp = tp_c / max(tp_c + fp_c, 1)

        metrics = {
            "w_mag": w_mag,
            "var_gain": var_gain,
            "fpr_raw": fpr_raw,
            "fpr_comp": fpr_comp,
            "rec_comp": rec_comp,
            "prec_comp": prec_comp,
        }

        # Mapa niespójności D ZAMASKOWANA progiem wsparcia S >= support * S.mean()
        rm = ev.residual_map(xs_comp, ys_comp, te, tsf, args.blur)
        D_vis = None
        clusters = []
        if rm is not None:
            D_map, S = rm
            s_thr = args.support * S.mean()
            # Gładkie wygaszenie tła poniżej progu wsparcia (koniec z żółtym szumem w pustych pikselach!)
            weight = np.clip(S / max(s_thr, 1e-12), 0.0, 1.0)
            D_vis = D_map * (weight ** 2)

            m = (D_map >= args.tau) & (S >= s_thr)
            g = m.reshape(H // 4, 4, W // 4, 4).mean(axis=(1, 3)) >= 0.3
            lab, areas = label_cc(g)
            for c_id in range(1, int(lab.max()) + 1):
                if areas[c_id] < args.min_cells:
                    continue
                cy_idx, cx_idx = np.where(lab == c_id)
                gx0, gx1 = int(cx_idx.min()), int(cx_idx.max())
                gy0, gy1 = int(cy_idx.min()), int(cy_idx.max())
                x0, x1 = gx0 * 4, min((gx1 + 1) * 4, W)
                y0, y1 = gy0 * 4, min((gy1 + 1) * 4, H)
                clusters.append({"bbox": (x0, x1, y0, y1), "area": int(areas[c_id])})

        static_objs, imo_objs = extract_objects_from_mask(raw_mask, kin, tsf)

        frame_png = frames_dir / f"frame_{fid:04d}_quad.png"
        render_quad_panel(
            seq_label,
            xs_uncomp, ys_uncomp,
            xs_comp, ys_comp,
            D_vis,
            pred_comp,
            clusters,
            static_objs,
            imo_objs,
            metrics,
            params,
            fid,
            tsf,
            frame_png
        )

        rendered_images.append(frame_png)
        if fid in key_fids:
            key_png = out_dir / f"keyframe_{fid:04d}_quad_presentation.png"
            shutil.copy(frame_png, key_png)
            print(f"  -> Zapisano planszę prezentacyjną: {key_png.name}")

        print(f"[{idx_f + 1}/{len(target_fids)}] Klatka {fid:03d} | Kontrast: {var_gain:.2f}x | FPR: {fpr_raw:.1%}->{fpr_comp:.1%} | Klastry: {len(clusters)}")

    if rendered_images:
        print("\nGenerowanie płynnej animacji GIF i WebP...")
        gif_path = out_dir / "imo_detection_showcase.gif"
        webp_path = out_dir / "imo_detection_showcase.webp"

        frames = [Image.open(p).convert("RGB") for p in rendered_images]
        w, h = frames[0].size
        scale = 1280 / w
        frames_scaled = [im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS) for im in frames]

        duration_ms = int(1000 / args.fps)
        frames_scaled[0].save(gif_path, save_all=True, append_images=frames_scaled[1:], duration=duration_ms, loop=0, optimize=True)
        frames_scaled[0].save(webp_path, format="WEBP", save_all=True, append_images=frames_scaled[1:], duration=duration_ms, loop=0, quality=90)
        print(f"  -> GIF:  {gif_path} ({gif_path.stat().st_size / 1e6:.1f} MB)")
        print(f"  -> WebP: {webp_path} ({webp_path.stat().st_size / 1e6:.1f} MB)")

    print("Gotowe!")


if __name__ == "__main__":
    main()
