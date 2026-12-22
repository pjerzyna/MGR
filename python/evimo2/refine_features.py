"""Ekstraktor 10-kanałowego tensora cech fizycznych (ZERO GT) dla sieci PI-RefineNet (Hailo-8).

Zamiast uczyć sieć od zera na surowych zdarzeniach, CPU wykonuje ścisłą fizykę:
  Undistort -> Warp SO(3) (IMU) -> M1 (D_pol, S, wczesne/późne IWE) -> M2 (Benosman 3x3 OLS + Yuan L2-SVM FOE).
Wynikowy gęsty tensor [10, H/4, W/4] (dla VGA: [10, 120, 160]; wszystkie kanały ograniczone do [0,1] lub [-1,1]
pod kwantyzację INT8 na Hailo-8) trafia do lekkiego modelu PI-RefineNet, a oczyszczona maska zasila Moduł III (DVS-SORT).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .detector import CELL, label_cc
from .epipolar import _extract_nf_samples

FEATURE_CHANNEL_NAMES: Tuple[str, ...] = (
    "D_pol_mean",       # Ch 0 [0, 1]  : średnia niespójność D_pol w komórce 4x4 (ciągły sygnał M1 przed progiem tau)
    "D_pol_max",        # Ch 1 [0, 1]  : maks. niespójność D_pol w komórce 4x4 (ostry pik na krawędzi IMO)
    "log_S_norm",       # Ch 2 [0, 1]  : znormalizowane wsparcie zdarzeń log1p(S_cell / S_mean) / 3.5
    "early_late_bal",   # Ch 3 [-1, 1] : znakowany bilans (L - E) / (L + E + 2) -> krawędź wiodąca (+1) vs spływowa (-1)
    "sae_grad_mag",     # Ch 4 [0, 1]  : znormalizowana amplituda gradientu SAE ||∇T|| z Benosman 3x3 OLS
    "cheir_viol_frac",  # Ch 5 [0, 1]  : odsetek wektorów Normal Flow łamiących cheiralność (u_epi . n < -0.05)
    "epi_dot_mean",     # Ch 6 [-1, 1] : średnia rzutowania u_epi . n (+1 tło/paralaksa, -1 IMO, ~0 ślepa plama/ZUPT)
    "m1_cand_mask",     # Ch 7 {0, 1}  : maska kandydatów M1 (>= min_cells) przed filtracją epipolarną M2
    "m2_imo_mask",      # Ch 8 {0, 1}  : maska klastrów potwierdzonych przez Moduł II (cheiralność + JointSeg)
    "is_moving_cam",    # Ch 9 {0, 1}  : flaga ruchu kamery z bramki Skog GLRT ZUPT + ważnego FOE (1=ruch, 0=ZUPT)
)
NUM_REFINE_CHANNELS = len(FEATURE_CHANNEL_NAMES)


def build_refine_features(
    xs_c: np.ndarray,
    ys_c: np.ndarray,
    te: np.ndarray,
    tc: float,
    res_v2: Dict[str, Any],
    intr: Dict[str, float],
    W: int = 640,
    H: int = 480,
    min_grad_t: float = 0.0125,
    min_plane_r2: float = 0.65,
    neg_margin: float = -0.05,
) -> np.ndarray:
    """Buduje 10-kanałowy tensor fizyczny [10, H//4, W//4] (float32, ZERO GT) z wyjścia detect_imo_v2(..., return_aux_maps=True)."""
    gh, gw = H // CELL, W // CELL
    feat = np.zeros((NUM_REFINE_CHANNELS, gh, gw), dtype=np.float32)

    D = res_v2.get("D_map")
    S = res_v2.get("S_map")
    if D is not None and S is not None and D.shape == (H, W) and S.shape == (H, W):
        D_cells = D.reshape(gh, CELL, gw, CELL)
        S_cells = S.reshape(gh, CELL, gw, CELL).mean(axis=(1, 3))
        s_mean = max(float(S.mean()), 1e-6)
        feat[0] = np.clip(D_cells.mean(axis=(1, 3)), 0.0, 1.0)
        feat[1] = np.clip(D_cells.max(axis=(1, 3)), 0.0, 1.0)
        feat[2] = np.clip(np.log1p(np.maximum(S_cells, 0.0) / s_mean) / 3.5, 0.0, 1.0)

    # Ch 3: znakowany bilans wczesne/późne w komórkach 4x4
    if len(xs_c) > 0:
        cx_i = np.floor(xs_c / CELL).astype(np.int32)
        cy_i = np.floor(ys_c / CELL).astype(np.int32)
        ok = (cx_i >= 0) & (cx_i < gw) & (cy_i >= 0) & (cy_i < gh)
        cx_ok, cy_ok = cx_i[ok], cy_i[ok]
        is_late = (te[ok] >= tc)
        cnt_late = np.zeros((gh, gw), dtype=np.float32)
        cnt_early = np.zeros((gh, gw), dtype=np.float32)
        if np.any(is_late):
            np.add.at(cnt_late, (cy_ok[is_late], cx_ok[is_late]), 1.0)
        if np.any(~is_late):
            np.add.at(cnt_early, (cy_ok[~is_late], cx_ok[~is_late]), 1.0)
        feat[3] = (cnt_late - cnt_early) / (cnt_late + cnt_early + 2.0)

    # Ch 4, 5, 6: gęste cechy Benosman 3x3 Normal Flow + cheiralność epipolarna względem autonomicznego FOE
    foe = res_v2.get("foe", {})
    stationary = bool(res_v2.get("stationary", False))
    foe_valid = bool(foe.get("valid", False)) and (not stationary)
    v_dir = np.asarray(foe.get("v_dir", np.zeros(3)), dtype=np.float64)
    v_norm = float(np.linalg.norm(v_dir))
    use_epi = foe_valid and (v_norm >= 0.05)

    surfaces: List[Tuple[np.ndarray, np.ndarray]] = []
    pts = res_v2.get("polarity_time_surfaces")
    if pts is not None:
        if pts[0] is not None:
            surfaces.append(pts[0])
        if pts[1] is not None:
            surfaces.append(pts[1])
    else:
        ts_res = res_v2.get("time_surface")
        if ts_res is not None:
            surfaces.append(ts_res)

    if surfaces:
        gmag_sum = np.zeros((gh, gw), dtype=np.float32)
        gmag_cnt = np.zeros((gh, gw), dtype=np.float32)
        viol_sum = np.zeros((gh, gw), dtype=np.float32)
        dot_sum = np.zeros((gh, gw), dtype=np.float32)

        fx = float(intr["fx"])
        fy = float(intr["fy"])
        cx0 = float(intr["cx"])
        cy0 = float(intr["cy"])
        vx_c, vy_c, vz_c = float(v_dir[0]), float(v_dir[1]), float(v_dir[2])

        for T_s, V_s in surfaces:
            smp = _extract_nf_samples(
                T_s, V_s, stride=1, min_grad_t=min_grad_t,
                use_sobel_planarity=True, use_benosman_plane=True,
                min_plane_r2=min_plane_r2,
            )
            if smp is None:
                continue
            u_f, v_f, nxs, nys, gmags = smp
            # _extract_nf_samples() zwraca współrzędne pełnorozdzielcze: u_f = (gx+0.5)*2, v_f = (gy+0.5)*2.
            # Komórka siatki 4x4 px (CELL=4) to dzielenie przez 4 (>> 2), równoważne half-res (gx >> 1).
            cx_s = np.clip(u_f.astype(np.int32) >> 2, 0, gw - 1)
            cy_s = np.clip(v_f.astype(np.int32) >> 2, 0, gh - 1)
            np.add.at(gmag_sum, (cy_s, cx_s), gmags.astype(np.float32))
            np.add.at(gmag_cnt, (cy_s, cx_s), 1.0)

            if use_epi:
                xn = (u_f - cx0) / fx
                yn = (v_f - cy0) / fy
                ud = fx * (-vx_c + xn * vz_c)
                vd = fy * (-vy_c + yn * vz_c)
                en = np.hypot(ud, vd) + 1e-9
                dots = ((ud / en) * nxs + (vd / en) * nys).astype(np.float32)
                viols = (dots < neg_margin).astype(np.float32)
                np.add.at(dot_sum, (cy_s, cx_s), dots)
                np.add.at(viol_sum, (cy_s, cx_s), viols)

        has_nf = gmag_cnt > 0.0
        if np.any(has_nf):
            feat[4, has_nf] = np.clip((gmag_sum[has_nf] / gmag_cnt[has_nf]) / 0.15, 0.0, 1.0)
            if use_epi:
                feat[5, has_nf] = np.clip(viol_sum[has_nf] / gmag_cnt[has_nf], 0.0, 1.0)
                feat[6, has_nf] = np.clip(dot_sum[has_nf] / gmag_cnt[has_nf], -1.0, 1.0)

    # Ch 7: maska kandydatów M1 (>= min_cells, czyli tylko klastry obecne w clusters)
    lab_m1 = res_v2.get("cell_labels")
    clusters = res_v2.get("clusters", [])
    if lab_m1 is not None and clusters:
        valid_cids = [c["cid"] for c in clusters]
        feat[7] = np.isin(lab_m1, valid_cids).astype(np.float32)

    # Ch 8: maska potwierdzona przez M2 (po cheiralności + JointSeg)
    lab_m2 = res_v2.get("cell_cluster_v2")
    if lab_m2 is not None:
        feat[8] = (lab_m2 > 0).astype(np.float32)

    # Ch 9: globalna flaga ruchu kamery (0 = ZUPT spoczynek, 1 = ruch z ważnym FOE)
    feat[9].fill(1.0 if use_epi else 0.0)

    return feat


def project_sensor_mask_to_cell_grid(
    sensor_mask: np.ndarray,
    cx_lut: np.ndarray,
    cy_lut: np.ndarray,
    valid_lut: np.ndarray,
    gh: int = 120,
    gw: int = 160,
    min_frac: float = 0.25,
) -> np.ndarray:
    """Rzutuje gęstą maskę GT z pikseli sensora (480x640) na siatkę komórek 4x4 (120x160) przez dokładną tablicę LUT."""
    cnt_tot = np.zeros((gh, gw), dtype=np.float32)
    cnt_pos = np.zeros((gh, gw), dtype=np.float32)
    cy_v = cy_lut[valid_lut]
    cx_v = cx_lut[valid_lut]
    np.add.at(cnt_tot, (cy_v, cx_v), 1.0)
    pos_v = valid_lut & sensor_mask
    if np.any(pos_v):
        np.add.at(cnt_pos, (cy_lut[pos_v], cx_lut[pos_v]), 1.0)
    frac = np.where(cnt_tot > 0.0, cnt_pos / np.maximum(cnt_tot, 1.0), 0.0)
    return (frac >= min_frac).astype(np.float32)


def prob_map_to_m3_grid(
    prob_map: np.ndarray,
    thr: float = 0.5,
    min_cells: int = 8,
    W: int = 640,
    H: int = 480,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Konwertuje mapę prawdopodobieństwa PI-RefineNet [H//4, W//4] na etykiety i klastry gotowe dla Modułu III (DVS-SORT)."""
    gh, gw = prob_map.shape
    bw = prob_map >= float(thr)
    if not np.any(bw):
        return np.zeros((gh, gw), dtype=np.int32), []
    lab, areas = label_cc(bw)
    clusters: List[Dict[str, Any]] = []
    keep_ids: List[int] = []
    for cid in range(1, int(lab.max()) + 1):
        area = int(areas[cid])
        if area < min_cells:
            continue
        cy_i, cx_i = np.where(lab == cid)
        cx0_raw = int(cx_i.min()) * CELL
        cx1_raw = min(W, (int(cx_i.max()) + 1) * CELL)
        cy0_raw = int(cy_i.min()) * CELL
        cy1_raw = min(H, (int(cy_i.max()) + 1) * CELL)
        x0 = max(0, cx0_raw - 4)
        x1 = min(W, cx1_raw + 4)
        y0 = max(0, cy0_raw - 4)
        y1 = min(H, cy1_raw + 4)
        keep_ids.append(cid)
        clusters.append({
            "cid": cid,
            "bbox": (x0, x1, y0, y1),
            "cell_bbox": (cx0_raw, cx1_raw, cy0_raw, cy1_raw),
            "area": area,
            "is_imo": True,
            "strong_imo": bool(float(prob_map[cy_i, cx_i].mean()) >= max(thr + 0.15, 0.70)),
            "track_rescued": False,
            "matched_track_id": -1,
            "nf_mean_dot": 0.0,
            "nf_viol_frac": 0.0,
            "nf_vectors": 0,
        })
    if not keep_ids:
        return np.zeros((gh, gw), dtype=np.int32), []
    clean_lab = np.where(np.isin(lab, keep_ids), lab, 0).astype(np.int32)
    return clean_lab, clusters
