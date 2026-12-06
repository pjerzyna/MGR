#!/usr/bin/env python3
"""Generator 13-slajdowej prezentacji statusu prac magisterskich (16:9) w formatach PPTX oraz PDF.

Zapisuje:
  * docs/presentation_status_prac.pptx  (w pełni edytowalny PowerPoint 16:9)
  * docs/presentation_status_prac.pdf   (konwersja 1:1 przez LibreOffice Impress)
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[2]
OUT_PPTX = REPO / "docs/presentation_status_prac.pptx"
OUT_PDF = REPO / "docs/presentation_status_prac.pdf"

FONT = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

# Spójna paleta akademicka (czytelna na rzutniku i w PDF)
NAVY = RGBColor(15, 23, 42)        # #0F172A
SLATE_DARK = RGBColor(30, 41, 59)  # #1E293B
SLATE_MID = RGBColor(71, 85, 105)  # #475569
SLATE_MUTED = RGBColor(100, 116, 139)
BORDER = RGBColor(203, 213, 225)   # #CBD5E1
CARD_BG = RGBColor(248, 250, 252)  # #F8FAFC
SOFT_BLUE = RGBColor(239, 246, 255)
SOFT_VIOLET = RGBColor(245, 243, 255)
SOFT_GREEN = RGBColor(236, 253, 245)
SOFT_AMBER = RGBColor(255, 251, 235)
SOFT_RED = RGBColor(254, 242, 242)

BLUE = RGBColor(29, 78, 216)       # #1D4ED8
SKY = RGBColor(2, 132, 199)        # #0284C7
VIOLET = RGBColor(124, 58, 237)    # #7C3AED
GREEN = RGBColor(5, 150, 105)      # #059669
AMBER = RGBColor(217, 119, 6)      # #D97706
RED = RGBColor(220, 38, 38)        # #DC2626
WHITE = RGBColor(255, 255, 255)
LIGHT_TEXT = RGBColor(226, 232, 240)
ACCENT_CYAN = RGBColor(56, 189, 248)

TOTAL_SLIDES = 13


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill: Optional[RGBColor] = None,
    border: Optional[RGBColor] = None,
    border_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        shp.adjustments[0] = 0.06
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    size: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = FONT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Tuple[str, str]],
    *,
    size: float = 10.5,
    color: RGBColor = SLATE_DARK,
    lead_color: Optional[RGBColor] = None,
    space_after: float = 5.0,
    bullet_char: str = "• ",
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            rb.font.name = FONT
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = lead_color or BLUE
        if lead:
            rl = p.add_run()
            rl.text = lead + (" " if body else "")
            rl.font.name = FONT
            rl.font.size = Pt(size)
            rl.font.bold = True
            rl.font.color.rgb = lead_color or SLATE_DARK
        if body:
            rt = p.add_run()
            rt.text = body
            rt.font.name = FONT
            rt.font.size = Pt(size)
            rt.font.color.rgb = color
    return tb


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_items: Sequence[Tuple[str, str]],
    *,
    accent: RGBColor = BLUE,
    bg: RGBColor = CARD_BG,
    title_size: float = 11.5,
    body_size: float = 9.8,
    space_after: float = 4.0,
):
    add_rect(slide, left, top, width, height, fill=bg, border=BORDER, border_pt=0.9, rounded=True)
    add_rect(slide, left, top, 0.08, height, fill=accent, border=None, rounded=False)
    add_text(
        slide, left + 0.16, top + 0.08, width - 0.24, 0.30, title,
        size=title_size, bold=True, color=accent,
    )
    add_bullets(
        slide, left + 0.16, top + 0.38, width - 0.24, height - 0.44,
        body_items, size=body_size, color=SLATE_DARK, lead_color=NAVY,
        space_after=space_after, bullet_char="▪ ",
    )


def add_header_footer(slide, slide_num: int, section_tag: str, title: str, subtitle: str = "") -> None:
    set_bg(slide, WHITE)
    # Górny cienki akcent
    add_rect(slide, 0.0, 0.0, 13.333, 0.07, fill=BLUE)
    # Pigułka sekcji (szeroka, nigdy nie zawija)
    add_text(slide, 0.50, 0.14, 11.5, 0.22, section_tag.upper(), size=8.5, bold=True, color=BLUE)
    # Główny tytuł (zawsze w 1 czystej linii)
    add_text(slide, 0.50, 0.34, 12.33, 0.38, title, size=16.5, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, 0.50, 0.72, 12.33, 0.24, subtitle, size=10.0, italic=True, color=SLATE_MID)
        line_y = 1.00
    else:
        line_y = 0.80
    add_rect(slide, 0.50, line_y, 12.33, 0.015, fill=BORDER)

    # Stopka
    add_rect(slide, 0.50, 7.12, 12.33, 0.012, fill=BORDER)
    add_text(
        slide, 0.50, 7.16, 9.8, 0.25,
        "Detekcja i śledzenie IMO (DVS + IMU, ZERO GT)   |   Status prac magisterskich — Paweł Jerzyna, AGH",
        size=8.3, color=SLATE_MUTED,
    )
    add_text(
        slide, 11.40, 7.16, 1.43, 0.25,
        f"Slajd {slide_num} / {TOTAL_SLIDES}",
        size=8.5, bold=True, color=SLATE_MID, align=PP_ALIGN.RIGHT,
    )


def add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    *,
    border: Optional[RGBColor] = BORDER,
    caption: str = "",
):
    with Image.open(img_path) as im:
        iw, ih = im.size
    cap_h = 0.24 if caption else 0.0
    avail_h = max(0.2, max_h - cap_h)
    ar = iw / ih
    if max_w / avail_h > ar:
        h = avail_h
        w = h * ar
    else:
        w = max_w
        h = w / ar
    x = left + 0.5 * (max_w - w)
    y = top + 0.5 * (avail_h - h)
    if border is not None:
        add_rect(slide, x - 0.02, y - 0.02, w + 0.04, h + 0.04, fill=WHITE, border=border, border_pt=0.8)
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if caption:
        add_text(
            slide, left, y + h + 0.03, max_w, 0.24, caption,
            size=8.3, italic=True, color=SLATE_MID, align=PP_ALIGN.CENTER,
        )


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    *,
    font_size: float = 9.0,
    highlight_rows: Optional[set] = None,
    highlight_bg: RGBColor = SOFT_VIOLET,
    highlight_color: RGBColor = VIOLET,
    right_align_cols: Optional[set] = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Nagłówek
    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if (right_align_cols and ci in right_align_cols) else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Wiersze danych
    hi = highlight_rows or set()
    for ri, row in enumerate(rows):
        is_hi = ri in hi
        bg = highlight_bg if is_hi else (WHITE if ri % 2 == 0 else CARD_BG)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (right_align_cols and ci in right_align_cols) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (ci == 0)
            r.font.color.rgb = highlight_color if (is_hi and ci in (0, 1)) else SLATE_DARK
    return tbl_shape


def build_presentation() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLAJD 1: STRONA TYTUŁOWA (DARK NAVY KEYNOTE)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    add_rect(s1, 0.0, 0.0, 0.22, 7.5, fill=VIOLET)
    add_rect(s1, 0.22, 0.0, 0.06, 7.5, fill=ACCENT_CYAN)

    add_text(
        s1, 0.85, 0.85, 11.5, 0.35,
        "PRACA MAGISTERSKA  |  STATUS PRAC I PRZEGLĄD METOD EGO-MOTION",
        size=11.0, bold=True, color=ACCENT_CYAN,
    )
    add_text(
        s1, 0.85, 1.35, 11.6, 1.55,
        "Fuzja kamery zdarzeniowej (DVS) i IMU\ndo detekcji oraz śledzenia obiektów\nporuszających się niezależnie (IMO)",
        size=31.0, bold=True, color=WHITE,
    )
    add_text(
        s1, 0.85, 3.20, 11.2, 0.70,
        "Kompletny autonomiczny potok M1 + M2 + M3 (ZERO GT, czysty C++17 STL)\n"
        "Ewaluacja na 10 sekwencjach EVIMO2v2 • Przegląd SOTA • Wizualizator na żywo",
        size=14.0, color=LIGHT_TEXT,
    )
    add_rect(s1, 0.85, 4.15, 4.0, 0.04, fill=VIOLET)
    add_text(
        s1, 0.85, 4.35, 11.2, 0.40,
        "Autor: Paweł Jerzyna   |   AGH Akademia Górniczo-Hutnicza w Krakowie   |   Grudzień 2026",
        size=12.0, bold=True, color=LIGHT_TEXT,
    )

    # 4 kafelki KPI na dole slajdu 1
    kpis = [
        ("59,67% F1 / 41,75% fIoU", "MOVING 7 (adaptive 15–40 ms)\n> Oracle GT FOE (34,20% fIoU)", VIOLET),
        ("4,8 – 10,1 ms / okno", "C++17 (2 wątki M1 ‖ M2)\n1,49× – 8,41× czasu rzecz.", GREEN),
        ("100% ZERO GT & 0 dep.", "Wyłącznie DVS + IMU w runtime\nCzysty C++17 STL pod RPi 5", ACCENT_CYAN),
        ("100,000% Parytetu", "0 różnic na 19,34 mln zdarzeń\n22/22 C++17 + 32/32 Python", AMBER),
    ]
    for i, (big, sub, col) in enumerate(kpis):
        x = 0.85 + i * 2.98
        add_rect(s1, x, 5.20, 2.78, 1.55, fill=SLATE_DARK, border=col, border_pt=1.3, rounded=True)
        add_rect(s1, x, 5.20, 2.78, 0.09, fill=col)
        add_text(s1, x + 0.12, 5.42, 2.54, 0.38, big, size=12.2, bold=True, color=WHITE)
        add_text(s1, x + 0.12, 5.88, 2.54, 0.72, sub, size=9.4, color=LIGHT_TEXT)

    # =========================================================================
    # SLAJD 2: PROBLEM BADAWCZY I DEKOMPOZYCJA FIZYCZNA
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(
        s2, 2, "1. Problem badawczy i koncept twórczy",
        "Dlaczego detekcja IMO z kamery DVS jest trudna? Fizyczna dekompozycja ego-motion",
        "Rozdzielenie ruchu pozornego tła na rotację (niezależną od głębi) i paralaksę translacyjną (zależną od 1/Z)",
    )

    # Centralny boks równania
    add_rect(s2, 0.50, 1.24, 12.33, 1.15, fill=NAVY, border=BLUE, border_pt=1.5, rounded=True)
    add_text(
        s2, 0.70, 1.32, 11.9, 0.25,
        "RÓWNANIE PRZEPŁYWU OPTYCZNEGO STATYCZNEGO TŁA NA MATRYCY DVS (6-DoF EGO-MOTION):",
        size=9.2, bold=True, color=ACCENT_CYAN, align=PP_ALIGN.CENTER,
    )
    add_text(
        s2, 0.65, 1.62, 12.0, 0.42,
        "u̇_tło(u, v)  =  J_rot(u, v) · ω_cam   +   [ 1 / Z(u, v) ] · J_trans(u, v) · v_cam",
        size=14.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, font_name=FONT_MONO,
    )
    add_text(
        s2, 0.70, 2.08, 11.9, 0.25,
        "←  Rotacja SO(3): NIE zależy od głębi Z  →              ←  Paralaksa translacyjna: ZALEŻY od nieznanej głębi Z(u, v) > 0  →",
        size=9.5, italic=True, color=LIGHT_TEXT, align=PP_ALIGN.CENTER,
    )

    # 3 karty pod równaniem (3 moduły)
    add_card(
        s2, 0.50, 2.60, 3.92, 2.85,
        "Moduł I — Kompensacja SO(3) + D_pol",
        [
            ("Fizyka:", "rotacja kamery nie zależy od Z → cofamy ją analitycznie żyroskopem IMU (1000 Hz) + Auto-Sync MAP-CMax."),
            ("Detekcja:", "dwukanałowa (ON/OFF) mapa niespójności czasowej połówek okna D_pol."),
            ("Ograniczenie:", "przy translacji kamery bliskie tło nadal generuje fałszywe alarmy (paralaksa)."),
        ],
        accent=AMBER, bg=SOFT_AMBER, title_size=11.5, body_size=9.7,
    )
    add_card(
        s2, 4.70, 2.60, 3.92, 2.85,
        "Moduł II — Filtr Paralaksy FOE S²",
        [
            ("Klucz geometryczny:", "długość wektora translacji zależy od 1/Z, ale KIERUNEK i ZWROT określa wyłącznie punkt FOE (v̂ ∈ S²)."),
            ("Bez Problemu Apertury:", "prawo cheiralności Normal Flow n·u_epi ≥ 0 działa bez mapy głębi Z i bez GT."),
            ("Ochrona:", "bramka ZUPT z IMU (spoczynek), Cauchy-IRLS, JointSeg Pass 2 i adaptacyjne progi + strefa FOE."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=11.5, body_size=9.7,
    )
    add_card(
        s2, 8.90, 2.60, 3.93, 2.85,
        "Moduł III — DVS-SORT + Pętla M3→M2",
        [
            ("Ciągłość w czasie:", "6-stanowy Kalman w czasie ciągłym Δt + IMU-CMC + algorytm węgierski O(M³)."),
            ("Czyste maski:", "konsolidacja fragmentów po M2 (0 dodanych px) i domknięcie/fill WYŁĄCZNIE po M3."),
            ("Pętla M3 → M2:", "bezpieczne ratowanie silnych ścieżek przechodzących przez ślepą plamę epipolarną."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=11.5, body_size=9.7,
    )

    # Dolny pasek założeń projektowych
    add_rect(s2, 0.50, 5.65, 12.33, 1.28, fill=CARD_BG, border=BORDER, rounded=True)
    add_text(s2, 0.70, 5.74, 11.9, 0.25, "Kluczowe założenia inżynierskie i charakterystyka sensora EVIMO2v2 (Prophesee Gen3 VGA 640×480):", size=10.5, bold=True, color=NAVY)
    add_bullets(
        s2, 0.70, 6.02, 5.85, 0.85,
        [
            ("Skala problemu:", "w ruchu tło generuje 3–6 Mev/s; prawdziwe IMO to często 5–15% zdarzeń."),
            ("100% ZERO GT w runtime:", "Vicon służy wyłącznie do offline'owej oceny jakości."),
        ],
        size=9.4, space_after=3.0,
    )
    add_bullets(
        s2, 6.75, 6.02, 5.90, 0.85,
        [
            ("Brak głębokiego uczenia:", "pełna interpretowalność fizyczna, brak GPU i brak domain gap."),
            ("Czysty C++17 STL (RPi 5):", "zero OpenCV/Eigen, 100,000% parytetu numerycznego z Pythonem."),
        ],
        size=9.4, space_after=3.0,
    )

    # =========================================================================
    # SLAJD 3: RESEARCH SOTA — JAK INNI FILTRUJĄ EGO-MOTION?
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(
        s3, 3, "2. Przegląd literatury SOTA (Research ego-motion)",
        "Jak inni filtrują ego-motion w kamerach DVS? Porównanie podejść i ich ograniczeń",
        "Odpowiedź na uwagę #4 promotora: zestawienie głównych nurtów badawczych (2018–2026) oraz luka, którą wypełnia nasz potok",
    )

    sota_headers = ["Nurt / Praca SOTA", "Mechanizm filtracji ego-motion", "Główne ograniczenia", "Czas / Platforma"]
    sota_rows = [
        [
            "Contrast Maximization (CMax)\nGallego CVPR '18, TPAMI '22",
            "Iteracyjna optymalizacja parametrów ruchu przez maks. wariancji IWE",
            "Kosztowne gradientowe iteracje; słaba separacja paralaksy 3D przy translacji (jeden model ruchu)",
            "50–300 ms / okno\nCPU / GPU",
        ],
        [
            "EMSGC (Graph-Cut MRF)\nZhou et al., IEEE TNNLS '21/'23",
            "Wielomodelowa segmentacja ruchem na grafie MRF + iteracyjny EM (EV-IMO v1, 346×260)",
            "Wyłącznie OFFLINE (~16,5 s/okno w re-ewal. Zhong ICRA '26!); bezużyteczne w robotyce RT",
            "~16 500 ms / okno\nOffline CPU (346×260)",
        ],
        [
            "Sieci neuronowe (DL / SNN)\nEV-IMO '19, EVDodge '20, SpikeMS '21",
            "Uczone CNN / GNN / SNN przewidujące maski IMO lub przepływ + głębię",
            "Wymagają GPU i zbiorów GT (domain gap na nowych teksturach); brak gwarancji fizycznych",
            "15–60 ms\nGPU (RTX / Jetson)",
        ],
        [
            "Normal Flow + FOE / Graph-Cut\nRen ECCV '24, Hua '25, Zhong ICRA '26",
            "Cheiralność / Graph-Cut na gęstym Normal Flow z sieci VecKM Flow (+ IMU w Hua '25)",
            "Hua '25 (77,4% IoU EVIMO2v2) i Zhong '26 wymagają GPU (VecKM Flow); Hua bez czasu RT",
            "47,5 ms + GPU (Zhong)\nBrak RT (Hua arXiv '25)",
        ],
        [
            "NASZ POTOK (DVS + IMU)\nM1 + M2 + M3 (ZERO GT)",
            "SO(3) IMU + Auto-Sync + ON/OFF D_pol + ZUPT + FOE S² + AdaptNF + DVS-SORT + M3→M2",
            "Niższe surowe IoU (38,1% na HUA-5) niż GPU VecKM; ślepa plama epipolarna bez głębi Z",
            "4,8–10,1 ms (CPU)\nC++17 STL (0 NN/GPU)",
        ],
    ]
    add_styled_table(
        s3, 0.50, 1.24, 12.33, 4.45,
        sota_headers, sota_rows, [2.75, 3.65, 3.93, 2.00],
        font_size=8.6, highlight_rows={4}, highlight_bg=SOFT_VIOLET, highlight_color=VIOLET,
    )

    add_rect(s3, 0.50, 5.88, 12.33, 1.05, fill=SOFT_BLUE, border=BLUE, border_pt=1.0, rounded=True)
    add_text(s3, 0.70, 5.96, 11.9, 0.26, "Jakie konkretne usprawnienia wnosimy względem literatury (2024–2026)?", size=10.5, bold=True, color=BLUE)
    add_bullets(
        s3, 0.70, 6.23, 11.9, 0.68,
        [
            ("Fuzja z 6-osiowym IMU (bez GT i bez sieci NN):", "eliminuje rotację w 0,5–2 ms (Auto-Sync MAP-CMax), daje bramkę ZUPT w spoczynku oraz kompensację ΔR dla FOE S² i trackera."),
            ("Adaptacyjność i czas rzeczywisty na CPU:", "Dual-Trigger 15–40 ms + Sobel/Hesjan + AdaptNF + M3→M2 → 41,75% fIoU (> Oracle GT 34,2%) w 4,8–10,1 ms (>1500× szybciej niż EMSGC)."),
        ],
        size=9.1, space_after=2.5,
    )

    # =========================================================================
    # SLAJD 4: ARCHITEKTURA FINALNEGO POTOKU (SCHEMAT BLOKOWY)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(
        s4, 4, "3. Architektura systemu",
        "Finalny potok detekcji i śledzenia IMO — 17 bloków (Moduł I + II + III, ZERO GT)",
    )
    add_picture_fit(
        s4, REPO / "results/v2_epipolar_foe/sota_eval/pipeline_block_diagram_sota.png",
        0.50, 0.90, 12.33, 5.56, border=BORDER,
    )
    # 4 kompaktowe etykiety pod schematem
    strips = [
        ("Tor wspólny (0–4)", "Auto-Sync + LUT O(1) + Dual-Trigger 15–40 ms + SO(3)", SKY),
        ("Moduł I (5–8)", "ON/OFF IWE + Adapt. Blur + D_pol + CCL 4×4", AMBER),
        ("Moduł II (9–13)", "ZUPT + SAE + Sobel/Hesjan + FOE S² + AdaptNF + JointSeg", GREEN),
        ("Moduł III (14–16)", "Merge po M2 + Kalman 6D + Węgierski + Close/Fill + M3→M2", VIOLET),
    ]
    for i, (ttl, txt, col) in enumerate(strips):
        x = 0.50 + i * 3.12
        add_rect(s4, x, 6.53, 2.97, 0.52, fill=CARD_BG, border=col, border_pt=0.9, rounded=True)
        add_text(s4, x + 0.08, 6.55, 2.81, 0.18, ttl, size=8.0, bold=True, color=col)
        add_text(s4, x + 0.08, 6.73, 2.81, 0.30, txt, size=7.1, color=SLATE_DARK)

    # =========================================================================
    # SLAJD 5: TOR WSPÓLNY I MODUŁ I (KALIBRACJA, AUTO-SYNC, DUAL-TRIGGER, ON/OFF)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(
        s5, 5, "4. Tor wspólny & Moduł I (Bloki 0–8)",
        "Kalibracja IMU, Auto-Sync MAP-CMax, Okienkowanie 15–40 ms i Detekcja ON/OFF",
        "Eliminacja rozmycia rotacyjnego SO(3) oraz rozwiązanie problemu znoszenia krawędzi ON/OFF i krótkich okien",
    )

    # Lewa strona: dwa wykresy kalibracji i kontrastu
    add_picture_fit(
        s5, REPO / "results/v1_rotcomp/per_sequence/scene14_05/gyro_vs_gt.png",
        0.50, 1.18, 5.75, 2.85,
        caption="Kalibracja ekstrynsyk R_imu→cam (Kabsch/SVD): Konwencja A (5,4%) vs B (16,0%), lag −15,6 ms",
    )
    add_picture_fit(
        s5, REPO / "results/v1_rotcomp/per_sequence/scene14_05/event_lag_check.png",
        0.50, 4.14, 5.75, 2.85,
        caption="Wzrost ostrości obrazu IWE po de-rotacji SO(3) + synchronizacji czasu (Var: 2,96 → 13,82)",
    )

    # Prawa strona: 4 karty techniczne
    add_card(
        s5, 6.45, 1.18, 6.38, 1.33,
        "1. Auto-Sync MAP-CMax (Blok 0b — ZERO GT)",
        [
            ("Obserwowalność Fishera (~‖ω̇‖²):", "wybór do 12 okien o największym przyspieszeniu kątowym."),
            ("ON/OFF CMax + MAP:", "max median_m(Var(IWE⁺)+Var(IWE⁻)) na siatce 4 ms → 1 ms + parabola (~220 ms raz na start)."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=10.5, body_size=9.1, space_after=2.5,
    )
    add_card(
        s5, 6.45, 2.61, 6.38, 1.33,
        "2. UndistortLUT O(1) + Fuzja warp() (Bloki 2–4)",
        [
            ("Prekomputowany LUT 640×480:", "błąd 1,1×10⁻¹⁶ względem 8-iter. RadTan; etap undistort spada do ~0,8 ms."),
            ("Wektorowy Rodrigues Taylora:", "dla kroku <1 ms (θ²<10⁻³) zero sin/cos (błąd <10⁻¹³) → warp 5× szybciej."),
        ],
        accent=SKY, bg=CARD_BG, title_size=10.5, body_size=9.1, space_after=2.5,
    )
    add_card(
        s5, 6.45, 4.04, 6.38, 1.38,
        "3. Okienkowanie Dual-Trigger: dlaczego dt_min = 15 ms? (Blok 1)",
        [
            ("Reguła:", "(N ≥ 60 000 ∧ Δt ≥ 15 ms) ∨ (Δt ≥ 40 ms ∧ N ≥ 5 000) — stała gęstość w ruchu, brak timeoutów."),
            ("Optimum Pareto:", "dt_min=15 ms bije 10 ms (scene13_01 F1: 17,1→24,5%) i stałe 40 ms (MOV-7: +10,4 pp F1)."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=10.5, body_size=9.1, space_after=2.5,
    )
    add_card(
        s5, 6.45, 5.52, 6.38, 1.46,
        "4. Dual-Channel ON/OFF D_pol + Adaptacyjny Blur (Bloki 5–8)",
        [
            ("D_pol = (|E⁺−L⁺|+|E⁻−L⁻|)/(S+ε):", "eliminuje znoszenie krawędzi natarcia (ON) i spływu (OFF) (D: 0 → 1)."),
            ("Adaptacyjny Box Blur (r=2 dla <25 ms):", "ratuje małe przesunięcia wolnych IMO (+12,05 pp F1 na 10/10 sekwencji!)."),
        ],
        accent=AMBER, bg=SOFT_AMBER, title_size=10.5, body_size=9.1, space_after=2.5,
    )

    # =========================================================================
    # SLAJD 6: DOWÓD ORACLE 3D I MODUŁ II (FOE S^2 + NORMAL FLOW CHEIRALITY)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(
        s6, 6, "5. Moduł II — Filtr paralaksy translacyjnej (Bloki 9–13)",
        "Dlaczego samo SO(3) nie wystarcza? Dowód Oracle 3D i filtr FOE Normal Flow",
        "Odrzucanie paralaksy tła bez znajomości głębi Z(u,v) i bez Vicona (Ren ECCV '24, Hua arXiv '25 + rozszerzenia S² i AdaptNF)",
    )

    add_picture_fit(
        s6, REPO / "results/archive/todo_oracle/oracle_experiment_results.png",
        0.50, 1.18, 12.33, 3.30,
        caption="Formalny dowód Oracle 3D: samo SO(3) ogranicza paralaksa translacyjna (Precyzja 19–37% → po dodaniu translacji 3D skok do 74–81%)",
    )

    # 4 kafelki opisujące Moduł II
    m2_cards = [
        ("9. Bramka IMU ZUPT", "Spoczynek kamery (|ω|<0,04 rad/s, σ(|a|)<0,07 m/s²) → bypass M2 + reset FOE. Chroni przed „object hijacking” na statycznych scenach.", SKY),
        ("10–11. SAE + Sobel/Hesjan", "Znormalizowane SAE ON/OFF T=(t−t_c)/wlen (niezmiennicze na 15–40 ms). Sobel 3×3 + filtr krzywizny ‖H_T‖_F ≤ κ‖∇T‖ usuwa narożniki.", GREEN),
        ("12. FOE S² + Cauchy-IRLS", "48 makrokafelków + 320 pkt Fibonacciego + Cauchy-IRLS (strefa martwa 0,25) + JointSeg Pass 2 (błąd FOE 62,5°→0,1°) + SLERP z IMU ΔR.", BLUE),
        ("13. AdaptNF + Strefa FOE", "Progi τ_dot, τ_viol wyznaczane z rozkładu tła okna (μ, σ, p_bg; n_ind=W/8) + waga wiarygodności cos(Δφ) wyciszająca okolice FOE.", VIOLET),
    ]
    for i, (ttl, body, col) in enumerate(m2_cards):
        x = 0.50 + i * 3.12
        add_rect(s6, x, 4.70, 2.97, 2.26, fill=CARD_BG, border=BORDER, rounded=True)
        add_rect(s6, x, 4.70, 2.97, 0.08, fill=col)
        add_text(s6, x + 0.12, 4.86, 2.73, 0.30, ttl, size=10.2, bold=True, color=col)
        add_text(s6, x + 0.12, 5.20, 2.73, 1.66, body, size=9.0, color=SLATE_DARK)

    # =========================================================================
    # SLAJD 7: MODUŁ III (DVS-SORT), PĘTLA M3->M2 I REKONSTRUKCJA MASEK
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(
        s7, 7, "6. Moduł III — Śledzenie i sprzężenie zwrotne (Bloki 14–16)",
        "Lekki tracker DVS-SORT (czas ciągły Δt), konsolidacja masek i pętla zwrotna M3 → M2",
        "Eliminacja migotań 1-klatkowych, odbudowa spójnych masek obiektów oraz przeżycie ślepej plamy epipolarnej",
    )

    add_card(
        s7, 0.50, 1.24, 6.02, 2.70,
        "Blok 14: Konsolidacja fragmentów PO M2 (merge_gap = 2)",
        [
            ("Problem w DVS:", "obiekt bez tekstury w środku rozbija się na 2–3 osobne krawędzie (natarcie/spływ), mnożąc fałszywe ID trackera."),
            ("Rozwiązanie (0 dodanych px):", "dylatacja + CCL wyłącznie do scalenia etykiet, po czym rzut z powrotem na pierwotną maskę IMO (strong: OR, rescued: AND)."),
            ("Zysk empiryczny:", "fragmentacja spada z 1,52 → 1,04 klastra/obiekt, liczba unikalnych ID maleje o −57% (248 → 106)."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=11.0, body_size=9.5,
    )
    add_card(
        s7, 6.81, 1.24, 6.02, 2.70,
        "Blok 15: 6-stanowy Kalman + IMU-CMC + Węgierski O(M³)",
        [
            ("Czas ciągły Δt (uwaga #8):", "stan [cx, vx, cy, vy, w, h] z rzeczywistym Δt ∈ [15..40 ms] w F(Δt), Q(Δt); brak dw/dt, dh/dt przeciw „oddychaniu” ramek DVS."),
            ("IMU-CMC + Centroid ev.:", "przed asocjacją obracamy promień centroidu macierzą ΔR z IMU; centroid ważony zdarzeniami nie skacze na szumie."),
            ("Forma Josepha + Węgierski:", "gwarancja dodatniej określoności P; koszt 0,7(1−IoU) + 0,3·d/48 (czysty C++17, zero SciPy)."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=11.0, body_size=9.5,
    )
    add_card(
        s7, 0.50, 4.14, 6.02, 2.80,
        "Blok 16: Histereza narodzin + Domknięcie WYŁĄCZNIE po M3",
        [
            ("Wycinanie migotań:", "potwierdzenie po min_hits=2 lub natychmiast dla dużego obiektu ≥3500 zdarzeń; okluzja do max_age=3 okien."),
            ("Post-M3 refine (close=1, fill=true):", "wykonywane w ciasnym ROI (<0,7 ms) wyłącznie na potwierdzonych ścieżkach → +5,5 pp F1 oraz +6,1..9,2 pp fIoU."),
            ("Kluczowa lekcja ablacyjna:", "close=1 PRZED Modułem II skleja IMO z tłem i załamuje scene13_01 (29,7% → 2,5% F1) — kolejność M2→Merge→M3→Close jest krytyczna!"),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=11.0, body_size=9.5,
    )
    add_card(
        s7, 6.81, 4.14, 6.02, 2.80,
        "Pętla zwrotna M3 → M2: Track-Assisted Epipolar Gating",
        [
            ("Cel:", "utrzymanie ciągłości śledzonego obiektu, gdy chwilowo wchodzi w geometryczną ślepą plamę epipolarną (ruch wzdłuż linii FOE)."),
            ("Ekskluzywne ratowanie 1-do-1:", "niemutująca predykcja potwierdzonych ścieżek ratuje niepokryte klastry spełniające ścisłe kryteria IoU/dystansu."),
            ("5 bezpieczników przeciw lock-in:", "wymagane epipolar_hits ≥ 2 (≥3 radialnie), maks. 2 kolejne ratunki, area_ratio ≤ 2,5, klaster ≤ 25% FOV, ratunek NIE liczy się do JointSeg ani epipolar_hits."),
        ],
        accent=AMBER, bg=SOFT_AMBER, title_size=11.0, body_size=9.5,
    )

    # =========================================================================
    # SLAJD 8: WYNIKI ILOŚCIOWE (REF A, REF B, M1, M2, M3 VS ORACLE & SOTA)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(
        s8, 8, "7. Wyniki eksperymentalne (10 sekwencji EVIMO2)",
        "Progresja jakości detekcji (τ = 0,30): Ref A, Ref B (pik IWE), M1, M2, M3 vs SOTA",
        "Ciągły odcinek 2,4 s każdej z 10 sekwencji EVIMO2 (7 ruchomych MOVING 7 + 3 statyczne ZUPT), 100% ZERO GT",
    )

    q_headers = ["Podzbiór", "Etap potoku / Punkt odniesienia", "F1 [%]", "Rec [%]", "Prec [%]", "FPR [%]", "fIoU [%]"]
    q_rows = [
        ["MOV-7", "Ref A — Brak kompensacji (R = I, 40 ms)", "25,08", "72,40", "16,83", "45,18", "24,20"],
        ["MOV-7", "Ref B — SO(3) + pik kontrastu IWE (pomysł prom.)", "13,34", "56,47", "7,75", "70,86", "13,09"],
        ["MOV-7", "Moduł I — SO(3) IMU + Auto-Sync (40 ms)", "31,77", "68,81", "23,09", "27,41", "27,75"],
        ["MOV-7", "Moduł I + II — FOE S² + AdaptNF (40 ms)", "44,88", "56,52", "41,68", "8,49", "31,49"],
        ["MOV-7", "Pełny M1+M2+M3 — fixed 40 ms (ZERO GT)", "49,25", "69,74", "42,38", "10,16", "37,08"],
        ["MOV-7", "Pełny M1+M2+M3 — adaptive 15–40 ms (ZERO GT)", "59,67", "70,95", "56,40", "5,89", "41,75"],
        ["MOV-7", "Moduł II Oracle — GT Vicon FOE (40 ms, górna gr.)", "46,72", "63,02", "39,94", "9,91", "34,20"],
        ["ALL-10", "Ref A / Ref B (40 ms)", "39,9 / 21,8", "73,3 / 53,7", "34,3 / 17,5", "40,5 / 71,0", "35,5 / 18,8"],
        ["ALL-10", "Pełny M1+M2+M3 — adaptive 15–40 ms (ZERO GT)", "66,36", "75,55", "63,16", "13,18", "52,06"],
    ]
    add_styled_table(
        s8, 0.50, 1.24, 8.20, 5.55,
        q_headers, q_rows, [0.85, 3.60, 0.75, 0.75, 0.75, 0.75, 0.75],
        font_size=8.6, highlight_rows={5, 8}, highlight_bg=SOFT_VIOLET, highlight_color=VIOLET,
        right_align_cols={2, 3, 4, 5, 6},
    )

    # Prawa kolumna: 3 mocne karty interpretacji
    add_card(
        s8, 8.90, 1.24, 3.93, 1.72,
        "1. Dlaczego Ref B (pik IWE) zawodzi?",
        [
            ("Zróżnicowany kontrast tła:", "słabsze krawędzie tła i ich obrzeża spadają poniżej progu 1,5·mean_nz → FPR = 70,86%, F1 = 13,34%."),
            ("Przewaga M1+M2+M3:", "12× niższe FPR i 4,5× wyższe F1."),
        ],
        accent=RED, bg=SOFT_RED, title_size=10.3, body_size=8.9, space_after=2.5,
    )
    add_card(
        s8, 8.90, 3.06, 3.93, 1.88,
        "2. Uczciwy kontekst: Oracle i SOTA",
        [
            ("vs Oracle GT FOE:", "adapt (41,75% fIoU, d=6) bije wariant z Viconem (34,20%) dzięki M3 + adapt. blur + refine!"),
            ("vs Hua '25 / EMSGC:", "surowe d=0 (HUA-5): 38,1% vs 77,4% Hua (sieć VecKM GPU, brak RT); klasyczne EMSGC (EV-IMO1) trwa ~16,5 s (>1500× wolniej)."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=10.2, body_size=8.5, space_after=2.0,
    )
    add_card(
        s8, 8.90, 5.08, 3.93, 1.71,
        "3. Rola każdego kolejnego etapu",
        [
            ("Ref A → M1:", "FPR 45,2% → 27,4% (zysk samego SO(3))."),
            ("M1 → M1+M2:", "FPR 27,4% → 8,5% (wycięcie paralaksy)."),
            ("Fixed → Adapt 15–40:", "F1 +10,4 pp, FPR −42%, 2× szybszy."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=10.3, body_size=8.9, space_after=2.5,
    )

    # =========================================================================
    # SLAJD 9: WYKRES ZBIORCZY fIoU + WYDAJNOŚĆ C++17 (1T vs 2T, RT)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9, 9, "8. Wydajność i inżynieria C++17 (ARM / Raspberry Pi 5)",
        "Jakość fIoU (vs Oracle GT 34,2%) oraz czas obliczeń C++17 (1T vs 2T M1 ‖ M2)",
    )
    add_picture_fit(
        s9, REPO / "results/v2_epipolar_foe/sota_eval/summary_final_m123_10seqs.png",
        0.50, 0.96, 12.33, 4.55, border=BORDER,
    )
    perf_cards = [
        ("Optymalizacje C++17 (2,1–2,5× szybciej)", "Fuzja warp() bez alokacji Mat3 (5× szybciej) • SIMD 5/7-tap box_blur • SoA float Fibonacci • −fno-math-errno • ROI refine (<0,7 ms).", BLUE),
        ("Równoległość M1 ‖ M2 (2 wątki, czysty STL)", "Trwały wątek PersistentWorker liczy SAE+FOE Pass 1 równolegle z Modułem I. Adapt 15–40 ms: 4,76–10,06 ms/okno (1,49–8,41× RT; RPi 5: ~10–18 ms).", GREEN),
        ("100,000000% parytetu i rygor testowy", "0 różnic na 19 342 381 zdarzeń (200 okien, 1T == 2T == Python) • 22/22 testy C++17 + 32/32 Python • ASan + UBSan bez błędów.", VIOLET),
    ]
    for i, (ttl, body, col) in enumerate(perf_cards):
        x = 0.50 + i * 4.18
        add_rect(s9, x, 5.66, 3.98, 1.32, fill=CARD_BG, border=BORDER, rounded=True)
        add_rect(s9, x, 5.66, 0.08, 1.32, fill=col)
        add_text(s9, x + 0.16, 5.73, 3.74, 0.24, ttl, size=9.6, bold=True, color=col)
        add_text(s9, x + 0.16, 6.00, 3.74, 0.92, body, size=8.6, color=SLATE_DARK)

    # =========================================================================
    # SLAJD 10: WERYFIKACJA WIZUALNA — 3-PANELOWE PORÓWNANIA
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(
        s10, 10, "9. Wizualizator i weryfikacja jakościowa",
        "Porównanie na żywo: Surowe DVS vs Tylko Moduł I vs Pełny potok M1+M2+M3 (ZERO GT)",
        "Zaimplementowano interaktywny odtwarzacz PyQt6 (play_imo_live.py), generator demo (visualize_imo.py) oraz natywny wizualizator C++17 (--viz)",
    )
    add_picture_fit(
        s10, REPO / "results/v2_epipolar_foe/sota_eval/comparisons/keyframe_3panel_scene14_05.png",
        0.50, 1.15, 12.33, 2.75, border=BORDER,
        caption="scene14_05 (rotacja + translacja): FPR spada 40,3% → 1,9% (21× redukcja), Recall rośnie 59,0% → 79,5%, spójna maska ID #149",
    )
    add_picture_fit(
        s10, REPO / "results/v2_epipolar_foe/sota_eval/comparisons/keyframe_3panel_scene13_01.png",
        0.50, 4.08, 12.33, 2.75, border=BORDER,
        caption="scene13_01 (gęsta teksturowana ściana): FPR spada 57,3% → 0,9% (66× redukcja), Recall 61,4% → 75,1%, paralaksa ściany wycięta",
    )

    # =========================================================================
    # SLAJD 11: DIAGNOSTYKA FOE 2×2 + ABLACJA BILINEAR VS NEAREST-NEIGHBOR
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(
        s11, 11, "10. Diagnostyka Modułu II & Ablacja Bilinear vs Nearest-Neighbor",
        "Wektory Normal Flow FOE w praktyce oraz test A/B: Bilinear Voting vs zaokrąglenie NN",
        "Bezpośrednia weryfikacja uwagi #3 promotora — wpływ splattingu na Auto-Sync, jakość detekcji i czas C++17",
    )

    add_picture_fit(
        s11, REPO / "results/v2_epipolar_foe/sota_eval/foe_diag_scene14_04_f60.png",
        0.50, 1.22, 6.20, 4.70, border=BORDER,
        caption="scene14_04 (klatka 60): cyjan = NF zgodny z FOE (tło), pomarańcz = IMO; fiolet w [4] = paralaksa odrzucona przez M2+M3 (Prec 71,4% → 90,7%)",
    )
    add_rect(s11, 0.50, 6.08, 6.20, 0.85, fill=SOFT_GREEN, border=GREEN, border_pt=0.9, rounded=True)
    add_text(
        s11, 0.66, 6.16, 5.90, 0.68,
        "Na planszy [4] widać precyzyjne rozróżnienie 3 klas (uwaga #5): "
        "tło/ego-motion (szary), paralaksa odrzucona przez M2+M3 (fiolet) oraz niezależne IMO (zieleń w obrysie GT).",
        size=9.1, color=SLATE_DARK,
    )

    # Prawa połowa: Tabela A/B Bilinear vs NN + werdykt
    add_text(s11, 6.95, 1.22, 5.88, 0.30, "Eksperyment A/B: Bilinear Voting vs Nearest-Neighbor (MOVING 7)", size=11.0, bold=True, color=NAVY)
    ab_headers = ["Metryka (MOVING 7, adapt. 15–40 ms)", "Bilinear", "Nearest-N.", "Różnica"]
    ab_rows = [
        ["Miara F1 [%]", "59,67%", "58,71%", "−0,96 pp"],
        ["Precyzja [%]", "56,40%", "54,13%", "−2,27 pp"],
        ["FPR [%] (gorszy na 7/7 sekwencji!)", "5,89%", "6,40%", "+0,51 pp"],
        ["fIoU [%]", "41,75%", "42,09%", "+0,34 pp"],
        ["Auto-Sync: śr. rozpiętość kontrastu", "0,067", "0,035", "−48% !"],
        ["Auto-Sync: fallbacki (błąd do 8,6 ms)", "0 / 5", "2 / 5", "14_04, 13_05"],
        ["C++17 splat (200k / 60k zdarzeń)", "2,30 / 0,69 ms", "1,61 / 0,48 ms", "−0,68 / −0,21 ms"],
    ]
    add_styled_table(
        s11, 6.95, 1.56, 5.88, 3.05,
        ab_headers, ab_rows, [2.58, 1.05, 1.05, 1.20],
        font_size=8.4, highlight_rows={4, 5}, highlight_bg=SOFT_RED, highlight_color=RED,
        right_align_cols={1, 2, 3},
    )

    add_card(
        s11, 6.95, 4.78, 5.88, 2.15,
        "Werdykt naukowy: dlaczego zostawiamy Bilinear Voting?",
        [
            ("Trafna intuicja promotora w M1:", "dzięki 2× Box Blur w samym Module I różnica jakościowa jest umiarkowana (−0,96 pp F1, choć FPR rośnie na 7/7 sekwencji)."),
            ("Krytyczne dla Auto-Sync MAP-CMax:", "NN niszczy podpikselową gładkość Var(IWE(d)), spłaszczając kontrast o −48% i psując synchronizację na 2 z 5 aktywnych scen."),
            ("Minimalny koszt w C++17:", "tylko ~0,20 ms dla okna 60k zdarzeń — nie opłaca się tracić precyzji i synchronizacji dla 0,2 ms."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=10.3, body_size=8.9, space_after=3.0,
    )

    # =========================================================================
    # SLAJD 12: OGRANICZENIA + CHECKLISTA 8 UWAG PROMOTORA
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(
        s12, 12, "11. Ograniczenia metody & Realizacja uwag promotora",
        "Uczciwa analiza ograniczeń oraz status wszystkich 8 uwag z poprzedniego spotkania",
    )

    # Lewa kolumna: ograniczenia + obrazek ślepej plamy
    add_card(
        s12, 0.50, 0.98, 5.55, 2.88,
        "3 rzetelnie zidentyfikowane ograniczenia",
        [
            ("1. Ślepa plama epipolarna:", "obiekt lecący dokładnie wzdłuż promienia FOE (bez mapy Z) jest matematycznie nierozróżnialny od bliskiego tła; pętla M3→M2 ratuje go do 2 okien po wcześniejszym wykryciu."),
            ("2. Wolny IMO w gęstym tle (scene13_01):", "przy ~6 Mev/s okno 15 ms daje 24,5% F1 vs 35,9% dla 40 ms (obiekt przesuwa się o ~2 px); na 6/7 pozostałych scen 15–40 ms wygrywa."),
            ("3. Mały mianownik N_neg w ZUPT:", "na statycznych scene6_03/15_05 tło to tylko 25–28% zdarzeń → wysoki % FPR mimo F1 > 81% i precyzji > 80%."),
        ],
        accent=RED, bg=SOFT_RED, title_size=10.3, body_size=8.7, space_after=3.5,
    )
    add_picture_fit(
        s12, REPO / "results/v2_epipolar_foe/sota_eval/foe_diag_scene13_01_f60.png",
        0.50, 3.96, 5.55, 3.04, border=BORDER,
        caption="Ilustracja ślepej plamy epipolarnej (scene13_01 f60): paralaksa tła spada 5,9% → 0,0%, lecz obiekt w dolnym rogu porusza się radialnie wzdłuż FOE",
    )

    # Prawa kolumna: Checklista 8 uwag promotora
    add_text(s12, 6.28, 0.98, 6.55, 0.28, "Realizacja wszystkich 8 uwag promotora (100% domknięte)", size=10.8, bold=True, color=NAVY)
    chk_headers = ["#", "Uwaga promotora", "Status i rozwiązanie w projekcie"]
    chk_rows = [
        ["1", "Dystorsja offline w LUT", "✅ UndistortLUT 640×480 O(1) (błąd 10⁻¹⁶, ~0,8 ms/okno)"],
        ["2", "Batchowanie po N zdarzeń\n(vs „co 100 zdarzeń”)", "✅ Dual-Trigger 15–40 ms / 60k ev (+10,4 pp F1). 100 ev na VGA to 20 µs (<0,05 px — brak ruchu do detekcji)"],
        ["3", "Czy Bilinear jest konieczny?", "✅ Test A/B: kluczowy dla Auto-Sync (swing −48% w NN) i FPR (7/7 scen); narzut tylko ~0,20 ms w C++17"],
        ["4", "Research ego-motion +\nprezentacja statusu", "✅ Przegląd SOTA (2018–2025) + kompendium 22 str. (MD/PDF) + niniejsza prezentacja (PPTX/PDF)"],
        ["5", "Wizualizator (ego vs IMO)", "✅ Odtwarzacz live PyQt6 (play_imo_live.py) + 3-panel CLI + C++17 --viz + plansze FOE 2×2"],
        ["6", "Definicja „Brak comp”", "✅ Jawna Ref A (R=I, Bloki 3–4 wyłączone): FPR 45,2% → 27,4% (M1) → 5,89% (M1+M2+M3)"],
        ["7", "Referencja pik IWE (Ref B)", "✅ Zaimplementowane (--detector iwe_peak) i zmierzone na 10 sek.: FPR 70,9%, F1 13,3% (M1+M2+M3: 12× mniej FPR)"],
        ["8", "Kalman i Splajny a czas", "✅ Wewnątrz okna: IMU 1000 Hz + sub-ms δt_i; między oknami: Kalman 6D i FOE S² w czasie ciągłym Δt [s]"],
    ]
    add_styled_table(
        s12, 6.28, 1.30, 6.55, 5.68,
        chk_headers, chk_rows, [0.35, 1.95, 4.25],
        font_size=8.1, highlight_rows=set(),
    )

    # =========================================================================
    # SLAJD 13: PODSUMOWANIE I KOLEJNE KROKI (DARK NAVY CLOSING)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, NAVY)
    add_rect(s13, 0.0, 0.0, 0.22, 7.5, fill=GREEN)
    add_rect(s13, 0.22, 0.0, 0.06, 7.5, fill=VIOLET)

    add_text(s13, 0.85, 0.65, 11.5, 0.30, "PODSUMOWANIE STATUSU PRAC", size=11.0, bold=True, color=ACCENT_CYAN)
    add_text(s13, 0.85, 1.02, 11.6, 0.55, "Kompletny system czasu rzeczywistego jest gotowy — kolejne kroki do obrony", size=20.5, bold=True, color=WHITE)

    # Lewa karta: Co jest ukończone
    add_rect(s13, 0.85, 1.90, 5.65, 3.65, fill=SLATE_DARK, border=GREEN, border_pt=1.3, rounded=True)
    add_rect(s13, 0.85, 1.90, 5.65, 0.09, fill=GREEN)
    add_text(s13, 1.10, 2.12, 5.15, 0.35, "Ukończono i zweryfikowano", size=14.0, bold=True, color=GREEN)
    add_bullets(
        s13, 1.10, 2.55, 5.15, 2.85,
        [
            ("Pełny autonomiczny potok M1+M2+M3 (ZERO GT):", "MOV-7 F1 = 59,67%, fIoU = 41,75%, FPR = 5,89% (ALL-10: F1 = 66,36%, fIoU = 52,06%) — bije Oracle GT (34,2%), >1500× szybciej od EMSGC."),
            ("Produkcyjny silnik C++17 STL (2 wątki M1 ‖ M2):", "4,76–10,06 ms/okno (1,5–8,4× RT), 100,000% parytetu bitowego (0 różnic na 19,34 mln zdarzeń), ASan+UBSan czysto."),
            ("Kompletna dokumentacja i ablacje:", "Ref A, Ref B (pik IWE), Bilinear vs NN, sweep dt_min, Oracle 3D, kompendium 23 str. (MD/PDF)."),
            ("Wizualizacja:", "interaktywny odtwarzacz PyQt6 (play_imo_live.py), generator 3-panelowy (visualize_imo.py) i C++ --viz."),
        ],
        size=10.2, color=LIGHT_TEXT, lead_color=WHITE, space_after=7.0,
    )

    # Prawa karta: Kolejne kroki
    add_rect(s13, 6.85, 1.90, 5.65, 3.65, fill=SLATE_DARK, border=VIOLET, border_pt=1.3, rounded=True)
    add_rect(s13, 6.85, 1.90, 5.65, 0.09, fill=VIOLET)
    add_text(s13, 7.10, 2.12, 5.15, 0.35, "Plan końcowy (do obrony pracy)", size=14.0, bold=True, color=ACCENT_CYAN)
    add_bullets(
        s13, 7.10, 2.55, 5.15, 2.85,
        [
            ("1. Benchmark na fizycznym Raspberry Pi 5:", "pomiar realnych czasów na ARM64 Cortex-A76 (4 rdzenie + NEON), zużycia RAM i temperatury w trybie 2T."),
            ("2. Walidacja generalizacji poza EVIMO2:", "uruchomienie potoku ZERO GT na dodatkowym nagraniu / zbiorze z inną kamerą DVS + IMU (potwierdzenie braku overfittingu)."),
            ("3. Redakcja tekstu pracy magisterskiej:", "przeniesienie gotowych tabel, wykresów, ablacji i rzetelnej dyskusji ograniczeń (ślepa plama epipolarna) do rozdziałów pracy."),
        ],
        size=10.2, color=LIGHT_TEXT, lead_color=WHITE, space_after=10.0,
    )

    # Dolny pasek demo na żywo
    add_rect(s13, 0.85, 5.85, 11.65, 0.95, fill=RGBColor(23, 37, 84), border=ACCENT_CYAN, border_pt=1.1, rounded=True)
    add_text(
        s13, 1.10, 5.96, 11.15, 0.28,
        "CZAS NA POKAZ NA ŻYWO — KOMENDY DEMO:",
        size=10.0, bold=True, color=ACCENT_CYAN,
    )
    add_text(
        s13, 1.10, 6.26, 11.15, 0.42,
        "GUI (PyQt6):   python scripts/play_imo_live.py scene14_05 --slice-mode adaptive\n"
        "C++17 RT:      ./cpp/bin/imo_detect data/.../scene14_dyn_test_05_000000 --epipolar --track --slice-mode adaptive --tau 0.3 --viz /tmp/demo",
        size=9.5, color=WHITE, font_name=FONT_MONO,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Zapisano PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB)")

    # Konwersja 1:1 do PDF przez LibreOffice Impress
    subprocess.check_call(
        [
            "libreoffice", "--headless", "--convert-to", "pdf",
            "--outdir", str(OUT_PDF.parent), str(OUT_PPTX),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Zapisano PDF : {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_presentation()
