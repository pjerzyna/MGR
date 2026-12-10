"""Detektor kandydatów IMO (Moduł I): autorska dwukanałowa mapa niespójności D_pol i klasteryzacja CCL.

Kontekst literaturowy (detekcja residuów po kompensacji rotacji z IMU):
Falanga, Kleber & Scaramuzza (Science Robotics 2020), Mitrokhin et al. (IROS 2018), Gallego et al. (TPAMI 2022).
"""
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .kinematics import dilate
from .rotcomp import iwe

CELL = 4


def box_blur(img: np.ndarray, r: int) -> np.ndarray:
    """Szybki filtr pudełkowy 2D z tablicą sum skumulowanych."""
    k = 2 * r + 1
    p = np.pad(img, r, mode="edge")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1), dtype=np.float64)
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def residual_map(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    tc: float,
    r: int,
    eps: float = 1e-12,
    pe: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Generuje mapę niespójności D pomiędzy wczesną i późną połówką okna zdarzeń.

    Gdy podano polaryzację `pe` (SOTA Dual-Channel ON/OFF, Gallego TPAMI 2022):
        D_pol = (|E^+ - L^+| + |E^- - L^-|) / (E^+ + E^- + L^+ + L^- + eps),
    co eliminuje znoszenie się krawędzi natarcia (ON) i spływu (OFF) na ruchomych obiektach IMO
    przy zachowaniu identycznego wsparcia S = E + L oraz D_pol ≈ 0 na statycznym tle.
    Gdy `pe is None`, stosuje klasyczną definicję bez polaryzacji: D = |E - L| / (E + L + eps).
    """
    early = te < tc
    if pe is None:
        E = iwe(xs[early], ys[early])
        L = iwe(xs[~early], ys[~early])
        ne, nl = E.sum(), L.sum()
        if ne < 1 or nl < 1:
            return None
        E, L = E / ne, L / nl
        for _ in range(2):
            E, L = box_blur(E, r), box_blur(L, r)
        S = E + L
        return np.abs(E - L) / (S + eps), S

    on = np.asarray(pe) > 0
    early_on = early & on
    early_off = early & ~on
    late_on = (~early) & on
    late_off = (~early) & ~on

    Ep = iwe(xs[early_on], ys[early_on])
    Em = iwe(xs[early_off], ys[early_off])
    Lp = iwe(xs[late_on], ys[late_on])
    Lm = iwe(xs[late_off], ys[late_off])

    ne = Ep.sum() + Em.sum()
    nl = Lp.sum() + Lm.sum()
    if ne < 1 or nl < 1:
        return None

    Ep, Em = Ep / ne, Em / ne
    Lp, Lm = Lp / nl, Lm / nl
    for _ in range(2):
        Ep, Em = box_blur(Ep, r), box_blur(Em, r)
        Lp, Lm = box_blur(Lp, r), box_blur(Lm, r)

    S = Ep + Em + Lp + Lm
    D = (np.abs(Ep - Lp) + np.abs(Em - Lm)) / (S + eps)
    return D, S


def label_cc(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Składowe spójne (8-sąsiedztwo) maski logicznej: (etykiety, pola; indeks 0 = tło)."""
    H, W = g.shape
    lab = np.zeros((H, W), np.int32)
    areas = [0]
    n = 0
    for y0, x0 in zip(*np.nonzero(g)):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        q, cnt = deque([(y0, x0)]), 0
        while q:
            y, x = q.popleft()
            cnt += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and g[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        q.append((yy, xx))
        areas.append(cnt)
    return lab, np.array(areas)


def fill_holes(g: np.ndarray) -> np.ndarray:
    """Wypełnia dziury maski logicznej (komórki tła niedostępne z brzegu siatki, 4-sąsiedztwo)."""
    H, W = g.shape
    reach = np.zeros_like(g, bool)
    q = deque()
    for y in range(H):
        for x in (0, W - 1):
            if not g[y, x] and not reach[y, x]:
                reach[y, x] = True; q.append((y, x))
    for x in range(W):
        for y in (0, H - 1):
            if not g[y, x] and not reach[y, x]:
                reach[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and not g[yy, xx] and not reach[yy, xx]:
                reach[yy, xx] = True; q.append((yy, xx))
    return g | ~reach


def detect_imo(
    xs: np.ndarray,
    ys: np.ndarray,
    te: np.ndarray,
    tc: float,
    blur: int = 3,
    tau: float = 0.5,
    support: float = 1.0,
    min_cells: int = 8,
    fill: bool = False,
    close: int = 0,
    pe: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Detekcja IMO: zwraca maskę logiczną zdarzeń (N,) zaklasyfikowanych jako IMO oraz liczbę klastrów."""
    pred = np.zeros(len(xs), bool)
    rm = residual_map(xs, ys, te, tc, blur, pe=pe)
    if rm is None:
        return pred, 0
    D, S = rm
    m = (D >= tau) & (S >= support * S.mean())
    H, W = m.shape
    g = m.reshape(H // CELL, CELL, W // CELL, CELL).mean(axis=(1, 3)) >= 0.3
    if close:
        g = ~dilate(~dilate(g, close), close)
    lab, areas = label_cc(g)
    keep = np.nonzero(areas >= min_cells)[0]
    keep = keep[keep > 0]
    if len(keep) == 0:
        return pred, 0
    kept = np.isin(lab, keep)
    if fill:
        kept = fill_holes(kept)
    cx, cy = np.floor(xs / CELL).astype(int), np.floor(ys / CELL).astype(int)
    ok = (cx >= 0) & (cx < g.shape[1]) & (cy >= 0) & (cy < g.shape[0])
    pred[ok] = kept[cy[ok], cx[ok]]
    return pred, len(keep)


def iwe_contrast_stats(xs: np.ndarray, ys: np.ndarray, W: int = 640, H: int = 480) -> Dict[str, float]:
    """Oblicza metryki ostrości/kontrastu obrazu skompensowanego IWE (Gallego TPAMI 2018).

    Zwraca:
        variance: wariancja populacyjna obrazu IWE (funkcja celu Contrast Maximization),
        max_peak: maksymalna liczba zdarzeń zakumulowanych w pojedynczym pikselu (siła najostrzejszej krawędzi),
        mean_nz:  średnia gęstość zdarzeń w aktywnych pikselach (I > 1e-6).
    """
    I = iwe(xs, ys, W=W, H=H)
    mean_all = float(I.mean())
    var_all = float(np.mean((I - mean_all) ** 2))
    max_peak = float(I.max()) if I.size else 0.0
    nz = I[I > 1e-6]
    mean_nz = float(nz.mean()) if nz.size else 0.0
    return {"variance": var_all, "max_peak": max_peak, "mean_nz": mean_nz}


def detect_imo_iwe_peak(
    xs: np.ndarray,
    ys: np.ndarray,
    blur: int = 3,
    peak_ratio: float = 1.5,
    support: float = 1.0,
    min_cells: int = 8,
    fill: bool = False,
    close: int = 0,
    W: int = 640,
    H: int = 480,
) -> Tuple[np.ndarray, int]:
    """Referencyjny detektor kontrastowy (IWE Peak Thresholding) po kompensacji ruchu.

    Implementacja intuicji kontrastowej: piksele o wysokiej koncentracji zdarzeń po warpingu
    (I(x, y) >= peak_ratio * mean_nz) reprezentują ostre, zalignowane krawędzie tła (ego-motion).
    Pozostałe zdarzenia w aktywnych obszarach (S >= support * mean(S), ale poniżej progu piku)
    traktowane są jako kandydaci IMO i poddawane identycznej klasteryzacji CCL jak w Module I.
    """
    pred = np.zeros(len(xs), bool)
    I = iwe(xs, ys, W=W, H=H)
    total = float(I.sum())
    if total < 1.0:
        return pred, 0
    nz = I[I > 1e-6]
    if nz.size == 0:
        return pred, 0
    peak_thr = peak_ratio * float(nz.mean())

    S = I / total
    for _ in range(2):
        S = box_blur(S, blur)
    s_thr = support * float(S.mean())

    m = (I < peak_thr) & (S >= s_thr)
    g = m.reshape(H // CELL, CELL, W // CELL, CELL).mean(axis=(1, 3)) >= 0.3
    if close:
        g = ~dilate(~dilate(g, close), close)
    lab, areas = label_cc(g)
    keep = np.nonzero(areas >= min_cells)[0]
    keep = keep[keep > 0]
    if len(keep) == 0:
        return pred, 0
    kept = np.isin(lab, keep)
    if fill:
        kept = fill_holes(kept)
    cx, cy = np.floor(xs / CELL).astype(int), np.floor(ys / CELL).astype(int)
    ok = (cx >= 0) & (cx < g.shape[1]) & (cy >= 0) & (cy < g.shape[0])
    pred[ok] = kept[cy[ok], cx[ok]]
    return pred, len(keep)


def outline(m: np.ndarray) -> np.ndarray:
    """Brzeg maski logicznej (piksele maski sąsiadujące z tłem)."""
    return m & ~(~dilate(~m, 1))


def regions_for_frame(
    z: Any,
    fid: int,
    tsf: float,
    kin: Dict[str, Any],
    slow_v: float = 0.05,
    fast_v: float = 0.3,
    w_thr: float = 1.0,
    dilate_px: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Maski GT dla klatki: (wszystkie obiekty ruchome v > slow_v lub w > w_thr) oraz (szybkie v > fast_v)."""
    lab = z[f"mask_{fid:010d}"] // 1000
    slow, fast = [], []
    for oid in np.unique(lab[lab > 0]):
        k = str(int(oid))
        if k not in kin:
            continue
        v = float(np.interp(tsf, kin[k]["ts"], kin[k]["v"]))
        w = float(np.interp(tsf, kin[k]["ts"], kin[k]["w"]))
        if v > slow_v or w > w_thr:
            slow.append(int(oid))
        if v > fast_v:
            fast.append(int(oid))
    excl = dilate(np.isin(lab, slow), dilate_px) if slow else np.zeros(lab.shape, bool)
    fmask = dilate(np.isin(lab, fast), dilate_px) if fast else np.zeros(lab.shape, bool)
    return excl, fmask


def render_events(
    x: np.ndarray,
    y: np.ndarray,
    posm: np.ndarray,
    negm: np.ndarray,
    pred: np.ndarray,
    fm: Optional[np.ndarray] = None,
    ex: Optional[np.ndarray] = None,
    H: int = 480,
    W: int = 640,
) -> np.ndarray:
    """Wizualizacja klasyfikacji zdarzeń: TP zielony, FP czerwony, FN niebieski, TN szary, pominięte pomarańczowy."""
    img = np.ones((H, W, 3), np.float32)
    amb, tn = ~posm & ~negm, negm & ~pred
    fn, fp, tp = posm & ~pred, negm & pred, posm & pred
    for m, c in (
        (amb, (1.0, 0.85, 0.5)),
        (tn, (0.82, 0.82, 0.82)),
        (fn, (0.1, 0.3, 0.95)),
        (fp, (0.9, 0.1, 0.1)),
        (tp, (0.1, 0.65, 0.2)),
    ):
        img[y[m], x[m]] = c
    if ex is not None:
        img[outline(ex)] = (0.75, 0.1, 0.75)              # obrys ruchomych v > 0.05, fiolet
    if fm is not None:
        img[outline(fm)] = (0.0, 0.0, 0.0)                # obrys szybkich IMO v > 0.3, czerń
    return img


def adaptive_blur_radius(base_blur: int, wlen_s: float, short_wlen_s: float = 0.025) -> int:
    """Adaptacyjny promień rozmycia Box Blur dla krótkich okien Dual-Trigger (wlen < 25 ms -> r-1)."""
    if base_blur >= 3 and wlen_s > 0.0 and wlen_s < short_wlen_s:
        return int(base_blur) - 1
    return int(base_blur)


def close_mask(g: np.ndarray, r: int) -> np.ndarray:
    """Domknięcie morfologiczne maski logicznej (8-sąsiedztwo: dylatacja, a następnie erozja)."""
    if r <= 0:
        return g.copy()
    return ~dilate(~dilate(g, r), r)


def consolidate_imo_clusters(
    cell_cluster: np.ndarray,
    strong_cids: Optional[Set[int]] = None,
    rescued_cids: Optional[Set[int]] = None,
    merge_gap_cells: int = 2,
) -> Tuple[np.ndarray, Set[int], Set[int]]:
    """Konsolidacja fragmentów klastrów PO Module II (przed trackerem M3; 1:1 z C++ `consolidate_imo_clusters`).

    Łączy etykiety pobliskich klastrów IMO w promieniu `merge_gap_cells` komórek 4x4 bez dodawania nowych komórek,
    propagując flagi `strong_cids` (OR) oraz `rescued_cids` (AND).
    """
    strong_old = set(strong_cids) if strong_cids else set()
    resc_old = set(rescued_cids) if rescued_cids else set()
    if merge_gap_cells <= 0 or cell_cluster.size == 0 or not np.any(cell_cluster > 0):
        return cell_cluster.copy(), strong_old, resc_old

    imo_mask = cell_cluster > 0
    bridged = dilate(imo_mask, merge_gap_cells)
    glab, _ = label_cc(bridged)
    raw_lab = np.where(imo_mask, glab, 0)

    uniq = [int(u) for u in np.unique(raw_lab) if u > 0]
    if not uniq:
        return np.zeros_like(cell_cluster, dtype=np.int32), set(), set()

    remap = np.zeros(int(raw_lab.max()) + 1, dtype=np.int32)
    for ni, oi in enumerate(uniq, start=1):
        remap[oi] = ni
    new_lab = remap[raw_lab].astype(np.int32, copy=False)

    new_strong: Set[int] = set()
    new_resc: Set[int] = set()
    for nc in range(1, len(uniq) + 1):
        old_here = {int(c) for c in np.unique(cell_cluster[(new_lab == nc) & (cell_cluster > 0)])}
        if old_here & strong_old:
            new_strong.add(nc)
        if old_here and old_here.issubset(resc_old):
            new_resc.add(nc)
    return new_lab, new_strong, new_resc


def refine_confirmed_mask(
    cell_cluster: np.ndarray,
    confirmed_cids: Set[int],
    close_r: int = 1,
    fill: bool = True,
) -> np.ndarray:
    """Morfologiczne domknięcie (close_r) i wypełnienie dziur WYŁĄCZNIE dla potwierdzonych ścieżek M3 (1:1 z C++)."""
    if not confirmed_cids or cell_cluster.size == 0:
        return np.zeros_like(cell_cluster, dtype=np.int32)
    if close_r <= 0 and not fill:
        keep_mask = np.isin(cell_cluster, sorted(confirmed_cids))
        return np.where(keep_mask, cell_cluster, 0).astype(np.int32, copy=False)

    out_cell = np.zeros_like(cell_cluster, dtype=np.int32)
    for cid in sorted(confirmed_cids):
        if cid <= 0:
            continue
        cm = cell_cluster == cid
        if not np.any(cm):
            continue
        ref = cm
        if close_r > 0:
            ref = close_mask(ref, close_r)
        if fill:
            ref = fill_holes(ref)
        out_cell[ref & (out_cell == 0)] = int(cid)
    return out_cell


def apply_cell_mask_to_events(
    xs: np.ndarray,
    ys: np.ndarray,
    cell_cluster: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rzutuje siatkę etykiet komórek 4x4 na maskę logiczną zdarzeń `pred` oraz wektor `event_cluster`."""
    n = len(xs)
    pred = np.zeros(n, dtype=bool)
    ev_cl = np.zeros(n, dtype=np.int32)
    if n == 0 or cell_cluster.size == 0 or not np.any(cell_cluster > 0):
        return pred, ev_cl
    hg, wg = cell_cluster.shape
    cx = np.floor(np.asarray(xs, dtype=np.float32) / CELL).astype(np.int32)
    cy = np.floor(np.asarray(ys, dtype=np.float32) / CELL).astype(np.int32)
    ok = (cx >= 0) & (cx < wg) & (cy >= 0) & (cy < hg)
    cids = cell_cluster[cy[ok], cx[ok]]
    ev_cl[ok] = cids
    pred[ok] = cids > 0
    return pred, ev_cl


def depth_for_events(
    zd: Any,
    zdfiles: Set[str],
    fts: Dict[int, float],
    fid: int,
    te: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[Optional[np.ndarray], float]:
    """Głębia [m] w pikselu każdego zdarzenia z najbliższej w czasie klatki z mapą głębi (mm w pliku);
    brakujące piksele (0) zastępowane medianą głębi okna. Zwraca (głębia albo None, udział zdarzeń z poprawną głębią)."""
    cand = [f for f in (fid - 1, fid, fid + 1) if f in fts and f"depth_{f:010d}" in zdfiles]
    if not cand:
        return None, 0.0
    tsc = np.array([fts[f] for f in cand])
    maps = np.stack([zd[f"depth_{f:010d}"] for f in cand]).astype(np.float32) / 1000.0
    fi = np.abs(te[:, None] - tsc[None, :]).argmin(1)
    z = maps[fi, y, x].astype(np.float64)
    valid = z > 0.05
    if not valid.any():
        return None, 0.0
    return np.where(valid, z, float(np.median(z[valid]))), float(valid.mean())

