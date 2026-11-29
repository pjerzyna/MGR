#!/usr/bin/env python3
"""Wizualizator Ego-Motion oraz Detekcji Niezależnie Poruszających się Obiektów (IMO).

Generuje publikacyjnej jakości zestawienie 4-panelowe (Quad-View) oraz animację (GIF/WebP)
pokazujące:
1. Surowy strumień zdarzeń zdominowany przez ego-motion kamery (rozmycie tła).
2. Skompensowany strumień po de-rotacji SO(3) żyroskopem IMU (wyostrzenie i zamrożenie tła).
3. Resztkową mapę energii niespójności D wraz z polem wektorowym FOE i liniami epipolarnymi.
4. Klasyfikację semantyczną: obiekty statyczne (podążające za ego-motion) vs obiekty IMO (ruch niezależny) vs Ground Truth Vicon.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "python"))

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

import evimo2 as ev
from evimo2.geometry import qrot, qconj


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


def render_quad_panel(
    win,
    xs_uncomp, ys_uncomp,
    xs_comp, ys_comp,
    D_map,
    clusters,
    foe_xy,
    v_cam,
    static_objs_info,
    imo_gt_boxes,
    fid,
    tsf,
    save_path
):
    """Renderuje 4-panelowe zestawienie diagnostyczno-naukowe w rozdzielczości Full HD."""
    H, W = 480, 640
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.08, hspace=0.18, left=0.04, right=0.96, top=0.92, bottom=0.05)

    # Nagłówek główny
    v_norm = float(np.linalg.norm(v_cam))
    fig.suptitle(
        f"Kompensacja Ego-Motion i Detekcja Obiektów IMO (EVIMO2 | Klatka {fid:03d} | t = {tsf:.3f} s | Prędkość kamery |v| = {v_norm:.2f} m/s)",
        color="#f8fafc", fontsize=15, fontweight="bold", y=0.96
    )

    # Obrazy akumulacji IWE
    img_raw = np.zeros((H, W), np.float32)
    np.add.at(img_raw, (np.clip(ys_uncomp.astype(int), 0, H - 1), np.clip(xs_uncomp.astype(int), 0, W - 1)), 1)
    vis_raw = np.clip(img_raw / 4.0, 0, 1)

    img_comp = np.zeros((H, W), np.float32)
    np.add.at(img_comp, (np.clip(ys_comp.astype(int), 0, H - 1), np.clip(xs_comp.astype(int), 0, W - 1)), 1)
    vis_comp = np.clip(img_comp / 4.0, 0, 1)

    # ==========================================
    # Panel 1 (Góra-Lewo): Surowy strumień zdarzeń (Ego-Motion)
    # ==========================================
    ax1 = axes[0, 0]
    ax1.set_facecolor("#111827")
    rgb1 = np.stack([vis_raw * 0.85, vis_raw * 0.85, vis_raw * 0.95], axis=-1)
    ax1.imshow(rgb1)
    ax1.set_title(
        "[1] Surowy strumień zdarzeń (Ego-Motion bez kompensacji)\n"
        "Ruch obrotowy i translacyjny kamery rozmywa całą scenę (krawędzie tła)",
        color="#e2e8f0", fontsize=11, pad=8
    )
    # Zaznacz obiekty statyczne w scenie (niebieski) i ruchome (pomarańczowy) dla kontekstu
    for (obj_id, bbox, spd) in static_objs_info:
        x0, y0, w_b, h_b = bbox
        rect = patches.Rectangle((x0, y0), w_b, h_b, linewidth=1.5, edgecolor="#38bdf8", facecolor="none", linestyle=":")
        ax1.add_patch(rect)
        ax1.text(x0, max(y0 - 5, 15), f"Obj {obj_id} (statyczny)", color="#38bdf8", fontsize=8, backgroundcolor="#0f172a")

    for (obj_id, bbox, spd) in imo_gt_boxes:
        x0, y0, w_b, h_b = bbox
        rect = patches.Rectangle((x0, y0), w_b, h_b, linewidth=1.5, edgecolor="#fb923c", facecolor="none", linestyle="--")
        ax1.add_patch(rect)
        ax1.text(x0, max(y0 - 5, 15), f"Obj {obj_id} (ruchomy)", color="#fb923c", fontsize=8, backgroundcolor="#0f172a")

    # ==========================================
    # Panel 2 (Góra-Prawo): Kompensacja rotacji SO(3)
    # ==========================================
    ax2 = axes[0, 1]
    ax2.set_facecolor("#111827")
    rgb2 = np.stack([vis_comp * 0.9, vis_comp * 0.9, vis_comp * 0.9], axis=-1)
    ax2.imshow(rgb2)
    ax2.set_title(
        "[2] Kompensacja rotacji SO(3) (Żyroskop IMU)\n"
        "Krawędzie tła i obiektów statycznych zostają zamrożone i wyostrzone",
        color="#e2e8f0", fontsize=11, pad=8
    )
    for (obj_id, bbox, spd) in static_objs_info:
        x0, y0, w_b, h_b = bbox
        rect = patches.Rectangle((x0, y0), w_b, h_b, linewidth=1.2, edgecolor="#38bdf8", facecolor="none", linestyle=":")
        ax2.add_patch(rect)

    # ==========================================
    # Panel 3 (Dół-Lewo): Mapa niespójności D + Wektory Epipolarne FOE
    # ==========================================
    ax3 = axes[1, 0]
    ax3.set_facecolor("#030712")
    if D_map is not None:
        ax3.imshow(D_map, cmap="inferno", vmin=0.0, vmax=1.0)
    else:
        ax3.imshow(np.zeros((H, W)), cmap="inferno")

    ax3.set_title(
        "[3] Resztkowa mapa energii D = |E-L|/(E+L) + Geometria FOE\n"
        "Tło statyczne znika | Fiolet: paralaksa zgodna z FOE | Błękit: wektor IMO",
        color="#e2e8f0", fontsize=11, pad=8
    )

    # Rysuj punkt FOE i promienie, jeśli FOE w granicach lub blisko
    if foe_xy is not None:
        fx_p, fy_p = foe_xy
        if -500 <= fx_p <= W + 500 and -500 <= fy_p <= H + 500:
            ax3.plot(fx_p, fy_p, "r*", markersize=12, label="FOE (Focus of Expansion)")
            # Promienie poglądowe
            for corner in [(0, 0), (W, 0), (0, H), (W, H)]:
                ax3.plot([fx_p, corner[0]], [fy_p, corner[1]], color="red", linestyle="--", alpha=0.25, lw=0.8)

    # Rysuj wektory klastrów
    for c in clusters:
        x0, x1, y0, y1 = c["bbox"]
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dx, dy = c.get("shift", (0, 0))
        is_imo = c.get("is_imo", False)
        arr_color = "#38bdf8" if is_imo else "#c084fc"
        ax3.arrow(xm, ym, dx * 3.5, dy * 3.5, head_width=9, color=arr_color, lw=2.0, zorder=5)

    # ==========================================
    # Panel 4 (Dół-Prawo): Klasyfikacja Semantyczna: Statyczne vs IMO
    # ==========================================
    ax4 = axes[1, 1]
    ax4.set_facecolor("#111827")
    rgb4 = np.stack([vis_comp * 0.35, vis_comp * 0.35, vis_comp * 0.35], axis=-1)

    # Pomaluj klastry IMO na zielono
    imo_detected_boxes = []
    for c in clusters:
        x0, x1, y0, y1 = c["bbox"]
        is_imo = c.get("is_imo", False)
        if is_imo:
            imo_detected_boxes.append((x0, y0, x1 - x0, y1 - y0))
            # Podświetl region
            sub_y, sub_x = np.where(vis_comp[y0:y1, x0:x1] > 0.05)
            rgb4[y0 + sub_y, x0 + sub_x] = [0.1, 0.95, 0.2]
        else:
            # Paralaksa tła na fioletowo
            sub_y, sub_x = np.where(vis_comp[y0:y1, x0:x1] > 0.05)
            rgb4[y0 + sub_y, x0 + sub_x] = [0.7, 0.4, 0.9]

    ax4.imshow(rgb4)
    ax4.set_title(
        "[4] Semantyczne rozróżnienie: Statyczne vs IMO (Wynik końcowy)\n"
        "Niebieski: Obiekty statyczne | Fiolet: Paralaksa tła | Zielony: IMO | Żółty: GT",
        color="#e2e8f0", fontsize=11, pad=8
    )

    # Obiekty statyczne (niebieskie ramki)
    for (obj_id, bbox, spd) in static_objs_info:
        x0, y0, w_b, h_b = bbox
        rect = patches.Rectangle((x0, y0), w_b, h_b, linewidth=1.5, edgecolor="#38bdf8", facecolor="none", linestyle=":")
        ax4.add_patch(rect)
        ax4.text(x0, y0 + h_b + 12, f"Statyczny {obj_id}", color="#38bdf8", fontsize=8, backgroundcolor="#0f172a")

    # Wykryte IMO (jaskrawozielone ramki)
    for i, (bx, by, bw, bh) in enumerate(imo_detected_boxes):
        rect = patches.Rectangle((bx, by), bw, bh, linewidth=2.2, edgecolor="#22c55e", facecolor="none")
        ax4.add_patch(rect)
        ax4.text(bx, max(by - 6, 15), f"DETEKCJA IMO #{i+1}", color="#22c55e", fontsize=9, fontweight="bold", backgroundcolor="#0f172a")

    # Ground Truth Vicon (żółta przerywana ramka)
    for (obj_id, bbox, spd) in imo_gt_boxes:
        x0, y0, w_b, h_b = bbox
        rect = patches.Rectangle((x0, y0), w_b, h_b, linewidth=1.8, edgecolor="#eab308", facecolor="none", linestyle="--")
        ax4.add_patch(rect)
        ax4.text(x0 + w_b - 65, max(y0 - 6, 15), f"GT IMO (v={spd:.2f})", color="#eab308", fontsize=8, backgroundcolor="#0f172a")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def extract_bboxes_from_mask(mask_2d, kin, tsf, min_px=80):
    """Wyciąga bounding boxy dla obiektów statycznych i dynamicznych z maski GT."""
    static_objs = []
    imo_objs = []
    unique_ids = np.unique(mask_2d)

    for uid in unique_ids:
        if uid == 0:
            continue
        obj_id = int(uid // 1000)
        coords = np.where(mask_2d == uid)
        if len(coords[0]) < min_px:
            continue
        y0, y1 = int(np.min(coords[0])), int(np.max(coords[0]))
        x0, x1 = int(np.min(coords[1])), int(np.max(coords[1]))
        w_b = x1 - x0
        h_b = y1 - y0

        speed = 0.0
        k = str(obj_id)
        if k in kin:
            idx = np.searchsorted(kin[k]["ts"], tsf)
            idx = np.clip(idx, 0, len(kin[k]["v"]) - 1)
            speed = float(kin[k]["v"][idx])

        bbox_item = (obj_id, (x0, y0, w_b, h_b), speed)
        if speed > 0.3:
            imo_objs.append(bbox_item)
        else:
            static_objs.append(bbox_item)

    return static_objs, imo_objs


def main():
    parser = argparse.ArgumentParser(description="Wizualizator Ego-Motion oraz Detekcji IMO.")
    parser.add_argument("--seq", type=Path, default=Path("data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/visualizer_showcase"))
    parser.add_argument("--start-frame", type=int, default=45, help="Początkowa klatka do wizualizacji")
    parser.add_argument("--end-frame", type=int, default=75, help="Końcowa klatka do wizualizacji")
    parser.add_argument("--step", type=int, default=1, help="Krok próbkowania klatek")
    parser.add_argument("--fps", type=int, default=10, help="Liczba klatek na sekundę dla wyjściowej animacji")
    parser.add_argument("--key-frames", type=str, default="45,55,65,75", help="Klatki do eksportu w wysokiej rozdzielczości PNG")
    args = parser.parse_args()

    seq_path = args.seq
    out_dir = args.out_dir
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    key_fids = set([int(x.strip()) for x in args.key_frames.split(",") if x.strip()])

    print(f"=== WIZUALIZATOR EGO-MOTION & DETEKCJI IMO ===")
    print(f"Sekwencja: {seq_path.name}")
    print(f"Zakres klatek: {args.start_frame} -> {args.end_frame} (krok: {args.step})")
    print(f"Katalog wyjściowy: {out_dir}")

    with open(seq_path / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(seq_path)
    t_ev, xy_ev, p_ev = ev.load_events(seq_path)
    raw_imu = np.load(seq_path / "dataset_imu.npy")
    cal_ts = raw_imu[:, 0]
    cal_w = ev.calibrated_gyro(raw_imu[:, 1:4])

    traj = info["meta"].get("full_trajectory") or []
    cam_ts, cam_q, cam_p = ev.pose_series(traj, "cam")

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
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])

    for idx_f, fid in enumerate(target_fids):
        tsf = fts[fid]
        raw_mask = z_mask[f"mask_{fid:010d}"]

        # Prędkość kamery dla FOE
        idx = np.searchsorted(cam_ts, tsf)
        idx = np.clip(idx, 2, len(cam_ts) - 3)
        dt = cam_ts[idx+2] - cam_ts[idx-2]
        v_world = (cam_p[idx+2] - cam_p[idx-2]) / dt
        q_wc = cam_q[idx:idx+1]
        q_cw = qconj(q_wc)
        v_cam = qrot(q_cw, v_world[None, :])[0]

        # Wyznaczenie współrzędnych Focus of Expansion (FOE)
        vx, vy, vz = v_cam
        foe_xy = None
        if abs(vz) > 0.01:
            foe_u = fx * (vx / vz) + cx
            foe_v = fy * (vy / vz) + cy
            foe_xy = (foe_u, foe_v)

        # Okno zdarzeń
        win = ev.prep_window(tsf, 0.040, t_ev, xy_ev, intr)
        te = win["te"]

        # Surowe zdarzenia (bez kompensacji: R = I)
        xs_uncomp = win["pix"][:, 0]
        ys_uncomp = win["pix"][:, 1]

        # Skompensowane zdarzenia (SO3 warp żyroskopem)
        xs_comp, ys_comp = ev.warp(win, cal_ts, cal_w, -0.0309)

        # Mapa niespójności D (tau=0.3, blur=3)
        rm = ev.residual_map(xs_comp, ys_comp, te, tsf, 3)
        D_map = None
        clusters = []

        if rm is not None:
            D_map, S = rm
            m = (D_map >= 0.3) & (S >= 1.0 * S.mean())
            g = m.reshape(H // 4, 4, W // 4, 4).mean(axis=(1, 3)) >= 0.3
            from evimo2.detector import label_cc, box_blur
            lab, areas = label_cc(g)

            # Obrazy wczesne i późne do NCC
            t_mid = tsf
            e_mask = te < t_mid
            l_mask = te >= t_mid
            I_E = np.zeros((H, W), np.float32)
            I_L = np.zeros((H, W), np.float32)
            np.add.at(I_E, (np.clip(ys_comp[e_mask].astype(int), 0, H - 1), np.clip(xs_comp[e_mask].astype(int), 0, W - 1)), 1)
            np.add.at(I_L, (np.clip(ys_comp[l_mask].astype(int), 0, H - 1), np.clip(xs_comp[l_mask].astype(int), 0, W - 1)), 1)
            I_E = box_blur(I_E, 3)
            I_L = box_blur(I_L, 3)

            for c_id in range(1, int(lab.max()) + 1):
                cy_idx, cx_idx = np.where(lab == c_id)
                if len(cy_idx) < 8:
                    continue
                gx0, gx1 = int(cx_idx.min()), int(cx_idx.max())
                gy0, gy1 = int(cy_idx.min()), int(cy_idx.max())
                x0, x1 = gx0 * 4, min((gx1 + 1) * 4, W)
                y0, y1 = gy0 * 4, min((gy1 + 1) * 4, H)

                (dx, dy), corr = ev.estimate_cluster_shift(I_E, I_L, x0, x1, y0, y1, max_shift=8)

                # Weryfikacja z linią epipolarną FOE
                xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                u_epi, epi_norm = ev.epipolar_direction(xm, ym, v_cam, intr)

                cluster_vec = np.array([dx, dy], dtype=np.float32)
                vec_len = float(np.linalg.norm(cluster_vec))

                is_imo = False
                if vec_len > 0.5:
                    u_clust = cluster_vec / vec_len
                    cos_theta = np.clip(np.dot(u_clust, u_epi), -1.0, 1.0)
                    angle_deg = float(np.degrees(np.arccos(cos_theta)))
                    # Jeśli kąt >= 35 stopni lub zwrot przeciwny -> IMO
                    if angle_deg >= 35.0 or cos_theta < 0:
                        is_imo = True
                else:
                    # Zbyt małe przemieszczenie -> resztka tła
                    is_imo = False

                clusters.append({
                    "bbox": (x0, x1, y0, y1),
                    "shift": (dx, dy),
                    "is_imo": is_imo
                })

        static_objs_info, imo_gt_boxes = extract_bboxes_from_mask(raw_mask, kin, tsf)

        frame_png = frames_dir / f"frame_{fid:04d}_quad.png"
        render_quad_panel(
            win,
            xs_uncomp, ys_uncomp,
            xs_comp, ys_comp,
            D_map,
            clusters,
            foe_xy,
            v_cam,
            static_objs_info,
            imo_gt_boxes,
            fid,
            tsf,
            frame_png
        )

        rendered_images.append(frame_png)
        if fid in key_fids:
            key_png = out_dir / f"keyframe_{fid:04d}_quad_presentation.png"
            import shutil
            shutil.copy(frame_png, key_png)
            print(f"  -> Zapisano planszę prezentacyjną: {key_png.name}")

        print(f"[{idx_f + 1}/{len(target_fids)}] Wyrenderowano klatkę {fid:03d}")

    # Generowanie animacji GIF i WebP
    if rendered_images:
        print("\nGenerowanie płynnej animacji wideo/GIF...")
        gif_path = out_dir / "imo_detection_showcase.gif"
        webp_path = out_dir / "imo_detection_showcase.webp"

        frames = [Image.open(p).convert("RGB") for p in rendered_images]
        # Zmniejsz rozmiar GIF dla optymalnej wagi na slajdach (np. szerokość 1280px)
        w, h = frames[0].size
        scale = 1280 / w
        frames_scaled = [im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS) for im in frames]

        duration_ms = int(1000 / args.fps)
        # Zapis GIF
        frames_scaled[0].save(
            gif_path,
            save_all=True,
            append_images=frames_scaled[1:],
            duration=duration_ms,
            loop=0,
            optimize=True
        )
        print(f"  -> Animacja GIF zapisana: {gif_path} ({gif_path.stat().st_size / 1e6:.1f} MB)")

        # Zapis WebP (mniejszy rozmiar, wyższa jakość)
        frames_scaled[0].save(
            webp_path,
            format="WEBP",
            save_all=True,
            append_images=frames_scaled[1:],
            duration=duration_ms,
            loop=0,
            quality=90
        )
        print(f"  -> Animacja WebP zapisana: {webp_path} ({webp_path.stat().st_size / 1e6:.1f} MB)")

    print("\nGotowe! Wszystkie materiały wizualne zostały pomyślnie wygenerowane.")


if __name__ == "__main__":
    main()
