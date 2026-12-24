#!/usr/bin/env python3
"""Generator 19-slajdowej prezentacji statusu prac magisterskich (16:9) w formatach PPTX oraz PDF.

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

TOTAL_SLIDES = 23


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
        ("61,01% F1 / 43,29% fIoU", "MOVING 7 (adaptive 15–40 ms)\n98,6% F1 / 95,0% fIoU vs 1:1 Oracle", VIOLET),
        ("11,2 – 12,2 ms (RPi 5)", "Fizyczne RPi 5 (4T: 1,24–1,99× RT)\n99,5% ≤ wlen • 7,13 Mev/s • 2T/3T: RT", GREEN),
        ("100% ZERO GT & 0 dep.", "Wyłącznie DVS + IMU w runtime\nCzysty C++17 STL (GenX320 / RPi 5)", ACCENT_CYAN),
        ("100,000% Parytetu", "1T == 2T == 4T == Python (0 różnic)\n41/41 C++17 + 44/44 Python", AMBER),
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
            "IMU Derotacja + Mapa Czasu\nFalanga et al., Science Robotics '20",
            "Kompensacja ego-rotacji z IMU, obraz średniego czasu, progowanie, CCL i Kalman (kwadrokopter)",
            "Najbliższa nam praca (Moduł I+III), ale nie filtruje geometrycznie paralaksy translacyjnej tła 6-DoF",
            "~3,5 ms / okno\nOnboard CPU (dron)",
        ],
        [
            "Contrast Maximization (CMax)\nGallego CVPR '18, TPAMI '22",
            "Iteracyjna optymalizacja parametrów ruchu przez maks. wariancji IWE",
            "Kosztowne gradientowe iteracje; słaba separacja paralaksy 3D przy translacji (jeden model ruchu)",
            "50–300 ms / okno\nCPU / GPU",
        ],
        [
            "EMSGC (Graph-Cut MRF)\nZhou et al., IEEE TNNLS '21/'23",
            "Wielomodelowa segmentacja ruchem na grafie MRF + iteracyjny EM (EV-IMO v1, 346×260)",
            "Wyłącznie OFFLINE (~25,9 s/okno na VGA w naszym benchmarku!); bezużyteczne w robotyce RT",
            "~25 900 ms / okno\nOffline CPU (VGA)",
        ],
        [
            "Sieci neuronowe (DL / SNN)\nEV-IMO '19, EVDodge '20, SpikeMS '21",
            "Uczone CNN / GNN / SNN przewidujące maski IMO lub przepływ + głębię",
            "Wymagają GPU i zbiorów GT (domain gap na nowych teksturach); brak gwarancji fizycznych",
            "15–60 ms\nGPU (RTX / Jetson)",
        ],
        [
            "Normal Flow + Cheiralność / FOE\nFermüller '95, Ren '24, Yuan ICCV '25, Hua '25",
            "Znak Normal Flow (Z>0) / max-margin SVC (Yuan ICCV '25) i sieć VecKM Flow (+ IMU w Hua arXiv:2507.14500)",
            "Hua arXiv '25 (77,4% IoU EVIMO2v2) wymaga GPU (VecKM Flow) i jest offline (brak budżetu RT)",
            "Brak RT + GPU\n(Hua arXiv:2507.14500)",
        ],
        [
            "NASZ POTOK (DVS + IMU)\nM1 + M2 + M3 (ZERO GT)",
            "SO(3) IMU + Auto-Sync + ON/OFF D_pol + MV+ARE ZUPT + Benosman OLS/R² + Yuan L2-SVM + AdaptNF + Ray-Space DVS-SORT",
            "Niższe surowe IoU (39,1% HUA-5) niż GPU VecKM; fundamentalna ślepa plama epipolarna bez głębi Z",
            "11,2–12,2 ms RPi 5\n4,9–6,2 ms x86 (4T)",
        ],
    ]
    add_styled_table(
        s3, 0.50, 1.20, 12.33, 4.55,
        sota_headers, sota_rows, [2.85, 3.60, 3.93, 1.95],
        font_size=7.9, highlight_rows={5}, highlight_bg=SOFT_VIOLET, highlight_color=VIOLET,
    )

    add_rect(s3, 0.50, 5.88, 12.33, 1.05, fill=SOFT_BLUE, border=BLUE, border_pt=1.0, rounded=True)
    add_text(s3, 0.70, 5.96, 11.9, 0.26, "Jakie konkretne usprawnienia wnosimy względem literatury (2024–2026)?", size=10.5, bold=True, color=BLUE)
    add_bullets(
        s3, 0.70, 6.23, 11.9, 0.68,
        [
            ("Fuzja z 6-osiowym IMU (bez GT i bez sieci NN):", "eliminuje rotację w 0,5–2 ms (Auto-Sync MAP-CMax), daje bramkę Visual-Inertial ZUPT oraz kompensację ΔR dla FOE S² i trackera."),
            ("Czas rzeczywisty zweryfikowany na RPi 5 + 4 ulepszenia SOTA:", "Dual-Trigger 15–40 ms + Benosman OLS + Yuan L2-SVM + Ray-Space KF → 61,01% F1 / 43,29% fIoU (98,6% / 95,0% Oracle), −10,48° 3D FOE, RPi 5: 11,2–12,2 ms (4T: 1,24–1,99× RT, 99,5% ≤w; 2T/3T: 1,06–1,74×)."),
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
        ("Moduł II (9–13)", "MV+ARE ZUPT + SAE + Benosman OLS/R² + Yuan L2-SVM + AdaptNF + JointSeg", GREEN),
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
            ("Optimum Pareto:", "dt_min=15 ms poprawia 13_01 (17,1→24,1% F1) i wygrywa ze stałym 40 ms na MOV-7 (+9,6 pp F1, −41% FPR)."),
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
        "Odrzucanie paralaksy bez głębi Z(u,v) i bez Vicona (Fermüller '95; Skog '10 MV+ARE; Benosman '14 OLS/R²; Yuan ICCV '25 L2-SVM; insp. Hua arXiv '25)",
    )

    add_picture_fit(
        s6, REPO / "results/archive/todo_oracle/oracle_experiment_results.png",
        0.50, 1.18, 12.33, 3.30,
        caption="Formalny dowód Oracle 3D: samo SO(3) ogranicza paralaksa translacyjna (Precyzja 19–37% → po dodaniu translacji 3D skok do 74–81%)",
    )

    # 4 kafelki opisujące Moduł II
    m2_cards = [
        ("9. Visual-Inertial MV+ARE", "Skog '10 3D MV+ARE (γ=2,5; bias-inv., wykrywa 3D przechył) + override v=const (0% FA na 7/7 ZUPT; aktywny bocznie ≥0,25 i forward_Z 0,60 s⁻¹!).", SKY),
        ("10–11. SAE + Benosman OLS/R²", "Znormalizowane SAE ON/OFF T=(t−t_c)/wlen + dokładny OLS 3×3 i bezpierwiastkowy test planarności R² ≥ 0,80/0,65 (Benosman TNNLS '14).", GREEN),
        ("12. FOE: Yuan L2-SVM + S²", "48 makrokafelków + Primal L2-SVM 3×3 Newton (Yuan ICCV '25, ~60× mniej FLOP, −10,5° błędu 3D, −55% jittera) + Cauchy-IRLS + JointSeg + SLERP ΔR.", BLUE),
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
        "Blok 15: Ray-Space Kalman 6D + SO(3) IMU-CMC + Węgierski O(M³)",
        [
            ("Przestrzeń promieni z=1 [rad, rad/s]:", "stan [x_n, v_xn, y_n, v_yn, w_n, h_n] z realnym Δt (niezmienniczy na rozdzielczość/ogniskową VGA ↔ GenX320 z błędem <10⁻¹²); brak dw_n/dt, dh_n/dt."),
            ("Natywne SO(3) IMU-CMC + Jacobian:", "macierz ΔR obraca promień pozycji ORAZ wektor prędkości dokładnym Jacobianem rzutowym (poprawny nawet przy roll 90°)."),
            ("Forma Josepha + Węgierski:", "gwarancja dodatniej określoności P; koszt kątowy 0,7(1−IoU) + 0,3·d_rad/max_d_rad (czysty C++17, zero SciPy)."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=10.6, body_size=9.2,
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
        ["MOV-7", "Ref B — SO(3) + pik IWE (pomysł prom.)", "13,34", "56,44", "7,75", "70,83", "13,09"],
        ["MOV-7", "Moduł I — SO(3) IMU + Auto-Sync (40 ms)", "31,75", "68,80", "23,07", "27,42", "27,70"],
        ["MOV-7", "Moduł I + II — FOE S² + AdaptNF (40 ms, bez M3)", "44,63", "57,36", "40,18", "8,63", "32,48"],
        ["MOV-7", "Moduł I + II Oracle — GT FOE (40 ms, bez M3)", "43,26", "66,51", "35,12", "13,00", "33,29"],
        ["MOV-7", "Pełny M1+M2+M3 — fixed 40 ms (ZERO GT)", "49,52", "71,55", "41,17", "10,24", "38,98"],
        ["MOV-7", "Pełny M1+M2+M3 — adaptive 15–40 ms (ZERO GT)", "61,01", "73,26", "56,33", "5,99", "43,29"],
        ["MOV-7", "1:1 Górna gr.: Pełny Adapt + Oracle GT FOE", "61,84", "75,09", "56,29", "6,01", "45,58"],
        ["ALL-10", "Pełny M1+M2+M3 — adaptive 15–40 ms (ZERO GT)", "67,79", "78,06", "63,26", "13,24", "53,74"],
        ["ALL-10", "1:1 Górna gr.: Pełny Adapt + Oracle GT FOE", "68,56", "79,36", "63,80", "13,25", "55,10"],
    ]
    add_styled_table(
        s8, 0.50, 1.24, 8.20, 5.62,
        q_headers, q_rows, [0.85, 3.60, 0.75, 0.75, 0.75, 0.75, 0.75],
        font_size=8.1, highlight_rows={6, 8}, highlight_bg=SOFT_VIOLET, highlight_color=VIOLET,
        right_align_cols={2, 3, 4, 5, 6},
    )

    # Prawa kolumna: 3 mocne karty interpretacji
    add_card(
        s8, 8.90, 1.24, 3.93, 1.72,
        "1. Dlaczego Ref B (pik IWE) zawodzi?",
        [
            ("Zróżnicowany kontrast tła:", "słabsze krawędzie tła i ich obrzeża spadają poniżej progu 1,5·mean_nz → FPR = 70,83%, F1 = 13,34%."),
            ("Przewaga M1+M2+M3:", "11,8× niższe FPR i 4,5× wyższe F1."),
        ],
        accent=RED, bg=SOFT_RED, title_size=10.3, body_size=8.9, space_after=2.5,
    )
    add_card(
        s8, 8.90, 3.06, 3.93, 1.88,
        "2. Uczciwe porównanie 1:1 z Oracle GT",
        [
            ("vs 1:1 Full Adapt Oracle:", "nasz potok ZERO GT (61,01% F1, 43,29% fIoU) osiąga 98,6% F1 i 95,0% fIoU wyroczni z Viconem (61,84% / 45,58%) przy identycznym FPR oraz −10,48° błędu 3D FOE!"),
            ("Osobny wkład M3 + Adapt:", "surowy M1+M2 Oracle 40 ms bez M3 daje 46,81% F1 / 34,22% fIoU."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=10.2, body_size=8.5, space_after=2.0,
    )
    add_card(
        s8, 8.90, 5.08, 3.93, 1.78,
        "3. Rola każdego kolejnego etapu",
        [
            ("Ref A → M1:", "FPR 45,2% → 27,4% (zysk samego SO(3))."),
            ("M1 → M1+M2:", "FPR 27,4% → 8,5% (wycięcie paralaksy)."),
            ("Fixed → Adapt 15–40:", "F1 +9,6 pp, FPR −41%, ~1,8× szybszy."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=10.3, body_size=8.9, space_after=2.5,
    )

    # =========================================================================
    # SLAJD 9: WYKRES ZBIORCZY fIoU + WYDAJNOŚĆ C++17 (1T vs 2T, RT)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9, 9, "8. Wydajność i inżynieria C++17 (ARM / Raspberry Pi 5)",
        "Jakość fIoU (vs 1:1 Oracle GT 45,6%) oraz czas obliczeń C++17 (1T vs 2T, PersistentThreadPool)",
    )
    add_picture_fit(
        s9, REPO / "results/v2_epipolar_foe/sota_eval/summary_final_m123_10seqs.png",
        0.50, 0.96, 12.33, 4.55, border=BORDER,
    )
    perf_cards = [
        ("Fuzja L1/LPDDR4X + SIMD (C++17 STL)", "In-place double_box_blur w L1D (30–41 KB/rdzeń, −3,5× ruchu RAM) • maska cell_mask 38 KB bez mapy D • LUT 16 B • NormalFlowCache • warp() bez Mat3.", BLUE),
        ("4-rdzeniowa pula PersistentThreadPool (RPi 5!)", "Równoległe undist/warp/M1/M2 (0 OpenMP/TBB). Fizyczne RPi 5 (VGA): 4T 11,17–12,24 ms (1,24–1,99× RT, 7,13 Mev/s, 99,5% ≤w, 54,3°C, 0x0); 2T/3T 1,06–1,74× RT.", GREEN),
        ("100,000000% parytetu i rygor testowy", "0 różnic (1T == 2T == 4T == Python; 69,21 mln zdarzeń na RPi 5) • 41/41 sekcji C++17 (hailort=ON) + 44/44 Python • ASan+UBSan.", VIOLET),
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
    add_text(s11, 6.95, 1.22, 5.88, 0.30, "Test A/B: Bilinear vs NN (MOV-7, kalibracja bazowa d₀ = −15,7 ms)", size=10.3, bold=True, color=NAVY)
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
        "Rzetelnie zidentyfikowane ograniczenia i koperta fizyczna",
        [
            ("1. Ślepa plama epipolarna (W2):", "obiekt lecący wzdłuż promienia FOE (bez mapy Z) jest nierozróżnialny od bliskiego tła; M3→M2 ratuje go do 2 okien po wcześniejszym wykryciu."),
            ("2. Koperta W1 (Visual-Inertial ZUPT) i M2 (W3):", "przy v=const override działa od v/Z≥0,25 s⁻¹ bocznie (0% FA na 7/7 ZUPT), a w ruchu w przód próg tCov≥0,72 jest ostrzejszy; W3 (bCov≥0,35, gn≥0,015) odcina szum."),
            ("3. Gęste tło (13_01) i mały N_neg w ZUPT:", "w 13_01 (~6 Mev/s) 15 ms daje 24,1% vs 35,8% (40 ms); w statycznych 6_03/15_05 mały N_neg + dłonie + 100 Hz (AFK w GenX320) podbijają % FPR (F1 > 81%)."),
        ],
        accent=RED, bg=SOFT_RED, title_size=10.0, body_size=8.1, space_after=2.8,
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
        ["2", "Batchowanie po N zdarzeń\n(vs „co 100 zdarzeń”)", "✅ Dual-Trigger 15–40 ms / 60k ev (+9,6 pp F1). 100 ev na VGA to 20 µs (<0,05 px — brak ruchu do detekcji)"],
        ["3", "Czy Bilinear jest konieczny?", "✅ Test A/B: kluczowy dla Auto-Sync (swing −48% w NN) i FPR (7/7 scen); narzut tylko ~0,20 ms w C++17"],
        ["4", "Research ego-motion +\nprezentacja statusu", "✅ Przegląd SOTA (2018–2025) + kompendium (MD/PDF) + niniejsza prezentacja (PPTX/PDF)"],
        ["5", "Wizualizator (ego vs IMO)", "✅ Odtwarzacz live PyQt6 (play_imo_live.py) + 3-panel CLI + C++17 --viz + plansze FOE 2×2"],
        ["6", "Definicja „Brak comp”", "✅ Jawna Ref A (R=I, Bloki 3–4 wyłączone): FPR 45,2% → 27,4% (M1) → 5,99% (M1+M2+M3)"],
        ["7", "Referencja pik IWE (Ref B)", "✅ Zaimplementowane (--detector iwe_peak) i zmierzone na 10 sek.: FPR 70,8%, F1 13,3% (M1+M2+M3: 11,8× mniej FPR)"],
        ["8", "Kalman i Splajny a czas", "✅ Wewnątrz okna: IMU 1000 Hz + sub-ms δt_i; między oknami: Kalman 6D i FOE S² w czasie ciągłym Δt [s]"],
    ]
    add_styled_table(
        s12, 6.28, 1.30, 6.55, 5.68,
        chk_headers, chk_rows, [0.35, 1.95, 4.25],
        font_size=8.1, highlight_rows=set(),
    )

    # =========================================================================
    # SLAJD 13: BEZPOŚREDNI BENCHMARK SOTA — PRZEBIEG I FORMA EKSPERYMENTU
    # =========================================================================
    s13_b = prs.slides.add_slide(blank)
    add_header_footer(
        s13_b, 13, "12a. Bezpośredni benchmark SOTA na EVIMO2v2 — Przebieg i forma eksperymentu",
        "Porównanie 1:1 z EMSGC (TNNLS '21/'23) i VCMax (CVPRW '25) na tych samych danych i CPU",
        "Koniec z porównywaniem liczb z różnych zbiorów: wszystkie 3 algorytmy uruchomiono na tych samych 10 sekwencjach i 100 oknach 40 ms",
    )

    # Górny pasek protokołu (4 kafelki KPI)
    proto_kpis = [
        ("10 sekwencji EVIMO2v2", "VGA 640×480 (left_camera)\n7 ruchomych + 3 ZUPT (w tym HUA-5)", BLUE),
        ("100 identycznych okien", "10 równomiernych okien 40 ms / sekw.\nDokładnie te same indeksy [i0, i1)", VIOLET),
        ("2 protokoły metryk", "d=6, excl (F1, Rec, Prec, FPR, fIoU)\noraz surowy d=0, v>0,05 (IoU raw)", GREEN),
        ("1 zegar CPU (i5-13500H)", "std::chrono::high_resolution_clock\nSekwencyjnie (zero rywalizacji wątków)", AMBER),
    ]
    for i, (ttl, sub, col) in enumerate(proto_kpis):
        x = 0.50 + i * 3.12
        add_rect(s13_b, x, 1.15, 2.97, 1.05, fill=CARD_BG, border=BORDER, rounded=True)
        add_rect(s13_b, x, 1.15, 2.97, 0.08, fill=col)
        add_text(s13_b, x + 0.12, 1.29, 2.73, 0.28, ttl, size=10.2, bold=True, color=col)
        add_text(s13_b, x + 0.12, 1.59, 2.73, 0.52, sub, size=8.5, color=SLATE_DARK)

    # 3 główne karty opisujące formę uruchomienia każdego algorytmu
    add_card(
        s13_b, 0.50, 2.38, 3.96, 3.55,
        "1. Nasz potok M1+M2+M3 (C++17 STL)",
        [
            ("Wejście i stan:", "DVS + skalibrowany żyroskop IMU (Auto-Sync, ZERO GT), 100% zdarzeń w oknie, ciągły stan przyczynowy przez 2,4 s."),
            ("Warianty oceniane:", "fixed 40 ms dla τ=0,30 (balans) oraz τ=0,50 (niski FPR), plus wiersze kontrolne: pełne 2,4 s (~510 okien) i adaptive 15–40 ms."),
            ("Pomiar czasu:", "natywna binarka ./cpp/bin/imo_detect (2T M1 ‖ M2 oraz 1T), izolowana od Pythona."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=10.1, body_size=9.2, space_after=6.5,
    )
    add_card(
        s13_b, 4.68, 2.38, 3.96, 3.55,
        "2. EMSGC — oficjalny C++ (Zhou '21/'23)",
        [
            ("Kod źródłowy:", "100% niezmodyfikowane jądro HKUST-Aerial-Robotics/EMSGC (bez ROS, środowisko emsgc_bench; obejście data race std::map w adapterze)."),
            ("Konfiguracja EVIMO:", "oficjalny box/seq00.yaml (siatka 6×6, 4-DoF, λ_smooth=30, λ_label=8000, N_max=30 tys. jak w table/seq01.yaml; bez IMU)."),
            ("2 tryby oceny masek:", "unsupervised (największy klaster = tło, ZERO GT) oraz oracle-match (wyrocznia ID klastra — pełna uczciwość dla wieloruchu!)."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=10.1, body_size=9.2, space_after=6.5,
    )
    add_card(
        s13_b, 8.87, 2.38, 3.96, 3.55,
        "3. VCMax — repro C++17 (Yamaki '25)",
        [
            ("Transparentność kodu:", "oficjalne repo aoki-media-lab zawiera wyłącznie README.md (brak kodu) → wierna reprodukcja analityczna C++17 z arXiv:2504.18447."),
            ("Algorytm:", "dokładna 1. wariacja Var(IWE) (równ. 6, odpowiednik autograd) + próg Otsu (Alg. 1) + odszumianie Gaussa IWE residuów (Sekcja 8 / Rys. 9, σ=5)."),
            ("2 warianty bez głębi GT:", "VCMax-CMax (4-DoF Adam lr=0,5, 0 IMU) oraz VCMax-IMU (ten sam żyroskop SO(3) co u nas — izoluje samą metodę segmentacji)."),
        ],
        accent=AMBER, bg=SOFT_AMBER, title_size=10.1, body_size=9.2, space_after=6.5,
    )

    # Dolny pasek transparentności metodologicznej
    add_rect(s13_b, 0.50, 6.10, 12.33, 0.88, fill=SOFT_RED, border=RED, border_pt=0.9, rounded=True)
    add_text(
        s13_b, 0.68, 6.17, 11.98, 0.24,
        "KLUCZOWE ZASTRZEŻENIA METODOLOGICZNE (PEŁNA UCZCIWOŚĆ PORÓWNANIA):",
        size=9.2, bold=True, color=RED,
    )
    add_text(
        s13_b, 0.68, 6.42, 11.98, 0.52,
        "1) EMSGC i VCMax-CMax nie dostają IMU (trudniejsze warunki przy rotacji 3D), stąd dodano VCMax-IMU z naszym żyroskopem.   "
        "2) W CVPRW '25 wynik 0,84 IoU VCMax uzyskał z mapą głębi GT + Vicona (tu bez GT).   "
        "3) Ablacja limitu EMSGC (30k vs 60k vs full ~235k na 4 gęstych oknach): brak limitu wydłuża czas do 221,6 s/okno (5 540× RT) i POGARSZA FPR unsup o +9,8 pp (9–17 klastrów).",
        size=8.3, color=SLATE_DARK,
    )

    # =========================================================================
    # SLAJD 14: BEZPOŚREDNI BENCHMARK SOTA — REZULTATY ILOŚCIOWE I WYKRES PARETO
    # =========================================================================
    s14_b = prs.slides.add_slide(blank)
    add_header_footer(
        s14_b, 14, "12b. Bezpośredni benchmark SOTA — Rezultaty ilościowe i czas CPU",
        "Wyniki na tych samych 100 oknach EVIMO2v2 (MOVING 7, ALL 10, HUA-5) i krzywa Pareto",
        "Bezpośrednie zestawienie jakości segmentacji (F1, FPR, fIoU d=6, IoU raw d=0) oraz czasu CPU na Intel Core i5-13500H",
    )

    # Górny obraz: 2-panelowy wykres Pareto + fIoU wg kategorii
    add_picture_fit(
        s14_b, REPO / "results/v2_epipolar_foe/sota_eval/sota_baselines_summary.png",
        0.50, 1.10, 12.33, 3.18, border=BORDER,
    )

    # Dolna tabela zbiorcza MOVING 7 + ALL 10
    sota_headers = [
        "Metoda (te same 70 okien MOVING 7 / 100 okien ALL 10)",
        "Sensory", "MOV-7 F1", "MOV-7 FPR", "MOV-7 fIoU", "MOV-7 IoU raw",
        "ALL-10 fIoU", "Czas CPU", "RT (40 ms)",
    ]
    sota_rows = [
        ["Ours M1+M2+M3 (fixed 40 ms, τ=0,30)",        "DVS+IMU",   "56,8%", "8,33%",  "44,3%", "32,2%", "57,1%", "10,2 ms",    "0,25×"],
        ["Ours M1+M2+M3 (fixed 40 ms, τ=0,50)",        "DVS+IMU",   "56,9%", "1,89%",  "35,0%", "32,1%", "44,3%", "10,2 ms",    "0,25×"],
        ["EMSGC — unsupervised (oficjalny C++)",       "DVS (0 GT)","40,4%", "18,78%", "39,9%", "19,3%", "46,8%", "28 208 ms",  "705,2×"],
        ["EMSGC — oracle-match (oficjalny C++)",       "DVS+orc.",  "47,9%", "20,09%", "48,1%", "21,8%", "59,6%", "28 208 ms",  "705,2×"],
        ["VCMax-CMax (4-DoF repro CVPRW '25)",         "DVS (0 GT)","26,0%", "38,64%", "32,0%", "15,6%", "39,1%", "380,7 ms",   "9,52×"],
        ["VCMax-IMU (SO(3) repro CVPRW '25)",          "DVS+IMU",   "26,6%", "34,92%", "31,1%", "14,3%", "38,2%", "21,7 ms",    "0,54×"],
        ["Kontrola: Ours adaptive 15–40 ms (pełne 2,4 s)", "DVS+IMU", "61,0%", "5,99%", "43,2%", "34,7%", "53,7%", "5,8 ms",    "0,15×"],
    ]
    add_styled_table(
        s14_b, 0.50, 4.38, 12.33, 2.58,
        sota_headers, sota_rows,
        [3.88, 1.00, 0.92, 0.98, 1.02, 1.18, 1.02, 1.25, 1.08],
        font_size=8.2, highlight_rows={0, 6}, highlight_bg=SOFT_BLUE, highlight_color=BLUE,
        right_align_cols={2, 3, 4, 5, 6, 7, 8},
    )

    # =========================================================================
    # SLAJD 15: WNIOSKI Z EKSPERYMENTU — CO BYŁO LEPSZE, A CO BYŁO GORSZE?
    # =========================================================================
    s15_b = prs.slides.add_slide(blank)
    add_header_footer(
        s15_b, 15, "12c. Wnioski z benchmarku SOTA — Bilans przewag i słabości",
        "Obiektywna ocena rezultatów: co wypadło lepiej, a gdzie rywale byli równi lub lepsi?",
        "Chłodne wnioski na podstawie faktów z 10 sekwencji EVIMO2v2 — bez hurraoptymizmu i bez zatajania słabszych punktów",
    )

    # Lewa kolumna: CO BYŁO LEPSZE (zielona karta)
    add_card(
        s15_b, 0.50, 1.18, 6.00, 4.78,
        "CO BYŁO LEPSZE W NASZYM POTOKU (M1+M2+M3)",
        [
            ("Czas CPU — przewaga 37× do 2 770× (4 850× adapt):",
             "10,2 ms (fixed) i 5,8 ms (adapt) na MOVING 7 vs 381 ms (VCMax-CMax) i 28 208 ms (EMSGC przy 30k; bez limitu aż 221,6 s/okno z +9,8 pp gorszym FPR!). Przetwarzamy 100% zdarzeń."),
            ("FPR i precyzja w ruchu (MOVING 7):",
             "FPR = 8,33% (1,89% przy τ=0,50; 5,99% adapt) i F1 = 56,8–61,0% wobec 18,8–20,1% FPR (F1 40,4–47,9%) w EMSGC oraz 34,9–38,6% FPR (F1 26,0–26,6%) w VCMax."),
            ("Surowe IoU raw (d=0, v>0,05 — zero dylatacji):",
             "32,2% fixed / 34,7% adapt na MOVING 7 (43,9% ALL-10; 76,3% na scene13_00!) wobec 19,3–21,8% w EMSGC i 14,3–15,6% w VCMax — zwarte maski bez sztucznej dylatacji."),
            ("Trudna paralaksa 6-DoF (Kat. III) i HUA-5:",
             "wygrana na scene15_02 (68,0% vs 65,9% oracle), scene13_05 (48,1% przy τ=0,50 vs 25,9%/25,3%) oraz HUA-5 d=6 (51,2% adapt vs 50,2% EMSGC oracle) — geometria FOE bije 4-DoF CMax."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=10.8, body_size=9.4, space_after=7.5,
    )

    # Prawa kolumna: CO BYŁO GORSZE / GDZIE RYWALE WYGRALI (czerwono-bursztynowa karta)
    add_card(
        s15_b, 6.83, 1.18, 6.00, 4.78,
        "CO BYŁO GORSZE / GDZIE RYWALE BYLI RÓWNI LUB LEPSI",
        [
            ("Wyższe fIoU (d=6) i Recall w EMSGC (oracle) na 70 ok. fixed:",
             "przy wyroczni ID klastrów EMSGC wyprzedza nasz wariant fixed 40 ms w fIoU d=6 (48,1% vs 44,3% MOV-7; 59,6% vs 57,1% ALL-10) i ma wyższy Recall (84,3% vs 74,1%)."),
            ("Pojedyncze sekwencje wygrane przez EMSGC (fixed 40 ms):",
             "scene14_04 (EMSGC unsup 36,6% / oracle 42,0% vs nasze 28,6% fIoU), scene13_02 (75,4% vs 65,3% na 1 oknie), oraz w trybie oracle: scene15_05 (88,9% vs 80,7%) i scene14_03 (48,8% vs 45,1%)."),
            ("Wyższy FPR w spoczynku (STATIC 3 ZUPT) dla τ=0,30:",
             "nasz potok ma 31,6% FPR (scene15_05: 50,9%, scene6_03: 39,9%), podczas gdy VCMax uzyskuje 14,8–16,6% FPR, a EMSGC oracle 15,5% — wyraźne pole do strojenia progu w ZUPT."),
            ("Kontekst sensoryczny i ograniczenia baz:",
             "EMSGC osiąga te wyniki bez IMU (trudniejsze zadanie czysto wizyjne), a VCMax bez mapy głębi GT traci przy paralaksie 6-DoF (w CVPRW '25 korzystał z głębi GT + Vicona)."),
        ],
        accent=RED, bg=SOFT_RED, title_size=10.8, body_size=9.4, space_after=7.5,
    )

    # Dolny pasek syntezy (wniosek ogólny)
    add_rect(s15_b, 0.50, 6.12, 12.33, 0.86, fill=SOFT_BLUE, border=BLUE, border_pt=1.0, rounded=True)
    add_text(
        s15_b, 0.68, 6.19, 11.98, 0.24,
        "WNIOSEK OGÓLNY Z EKSPERYMENTU:",
        size=9.3, bold=True, color=BLUE,
    )
    add_text(
        s15_b, 0.68, 6.44, 11.98, 0.48,
        "Żadna z badanych klasycznych metod CMax nie łączy jednocześnie odporności na paralaksę 6-DoF z czasem rzeczywistym na CPU: "
        "EMSGC wygrywa w fIoU wyłącznie przy wyroczni klastrów kosztem ~28 s/okno (offline), VCMax bez głębi GT generuje ~35–39% FPR w ruchu, "
        "natomiast nasz potok M1+M2+M3 daje najlepszy bilans F1/FPR/IoU raw w 5,8–10,2 ms — przy jasno wskazanym zadaniu obniżenia FPR w trybie ZUPT.",
        size=8.6, color=SLATE_DARK,
    )

    # =========================================================================
    # SLAJD 16: OPCJA B — ZESTAWIENIE 1:1 NA HUA-5 (KLASYCZNE CPU VS GPU HUA '25)
    # =========================================================================
    s16_b = prs.slides.add_slide(blank)
    add_header_footer(
        s16_b, 16, "12d. Opcja B — Zestawienie 1:1 na HUA-5 (EVIMO2v2: Klasyczne CPU vs Sieć GPU)",
        "HUA-5 per sekwencja: klasyczne algorytmy CPU (0 NN) vs Hua '25 (GPU)",
        "Surowy protokół event-level fIoU (d=0, v>0,05 — zero dylatacji) na tych samych 5 sekwencjach co Hua, Yuan & Fermüller (arXiv:2507.14500)",
    )

    # Górna połowa: wykres per-sekwencyjny HUA-5
    add_picture_fit(
        s16_b, REPO / "results/v2_epipolar_foe/sota_eval/hua5_comparison.png",
        0.50, 1.09, 12.33, 3.22, border=BORDER,
    )

    # Dolna lewa kolumna: kompaktowa tabela per sekwencja HUA-5
    h5_headers = ["Sekw. HUA-5", "VCMax-IMU", "EMSGC unsup", "Ours adapt", "EMSGC orc.", "Hua '25 GPU"]
    h5_rows = [
        ["13-00 (ZUPT)",   "48,2%", "74,5%", "67,1% (6,8 ms)", "74,5%", "82,2%"],
        ["14-05 (Rot.)",   "19,2%", "21,9%", "30,1% (5,1 ms)", "23,2%", "75,7%"],
        ["14-04 (Rot.)",   "19,6%", "21,8%", "26,2% (5,9 ms)", "26,3%", "73,4%"],
        ["14-03 (6-DoF)",  "21,4%", "28,5%", "31,6% (4,2 ms)", "38,7%", "79,6%"],
        ["13-05 (6-DoF)",  "21,2%", "23,3%", "40,6% (8,3 ms)", "35,5%", "76,2%"],
        ["Średnia HUA-5",  "25,9%", "34,0%", "39,1% (6,0 ms)", "39,7%", "77,4%"],
    ]
    add_styled_table(
        s16_b, 0.50, 4.42, 7.42, 2.52,
        h5_headers, h5_rows,
        [1.36, 1.05, 1.22, 1.54, 1.15, 1.10],
        font_size=8.2, highlight_rows={5}, highlight_bg=SOFT_BLUE, highlight_color=BLUE,
        right_align_cols={1, 2, 3, 4, 5},
    )

    # Dolna prawa kolumna: uczciwa interpretacja luki CPU vs GPU
    add_card(
        s16_b, 8.10, 4.42, 4.73, 2.52,
        "Co wyjaśnia lukę 39,1% vs 77,4% Hua '25?",
        [
            ("Pasmo metod 0 NN / 0 GPU:",
             "wszystkie klasyczne algorytmy CPU lądują w 25,9–39,7% (nawet EMSGC w 27,7 s: 34,0% unsup / 39,7% oracle) — nasz potok daje 39,1% w 6,0 ms (i wygrywa d=6: 51,2% vs 50,2%!)."),
            ("Cena braku GPU VecKM Flow:",
             "Hua używa nadzorowanej sieci gęstego przepływu na GPU i iteracyjnego scalania offline (brak RT); my stawiamy na determinizm i zweryfikowane 1,24–1,99× RT (99,5% ≤w) na fizycznym RPi 5."),
            ("Uczciwe zastrzeżenie:",
             "liczby Hua pochodzą z publikacji (nie podano wprost left_camera vs samsung_mono); na 13-00 CNN Jiang (VISAPP '24) ma 77,9% IoU (u nas d=6: 83,9%)."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=10.1, body_size=8.3, space_after=3.5,
    )

    # =========================================================================
    # SLAJD 17: BLIND HOLD-OUT TEST (9 NIEUŻYWANYCH SEKWENCJI EVIMO2v2)
    # =========================================================================
    s17_ho = prs.slides.add_slide(blank)
    add_header_footer(
        s17_ho, 17, "13. WERYFIKACJA GENERALIZACJI — BLIND HOLD-OUT (PAKIET C)",
        "Blind Hold-Out na 9 nietkniętych sekwencjach EVIMO2v2 (zamrożony potok)",
        "Pełna długość sekwencji (2 669 okien, ~169,5 mln zdarzeń) • Kalibracja wyłącznie z DEV-10 • Event-level + pixel-level mIoU (d=0) + P=0",
    )

    add_picture_fit(
        s17_ho, REPO / "results/v2_epipolar_foe/blind_holdout/blind_holdout_9seqs.png",
        0.50, 1.07, 12.33, 3.28, border=BORDER,
    )

    # Dolna lewa kolumna: kompaktowa tabela agregatów Blind Hold-Out
    ho_headers = ["Grupa (pełna dł.)", "Wariant", "Std F1", "FPR", "ev-fIoU", "AllMov F1", "px-mIoU"]
    ho_rows = [
        ["MOV-5 Hold-Out", "Ref A (R=I) / Moduł I", "14,0 / 20,9%", "42,3 / 21,2%", "26,4 / 33,0%", "15,7 / 20,6%", "11,2 / 14,1%"],
        ["MOV-5 Hold-Out", "M1+M2+M3 Adapt (ZERO GT)", "42,6%", "3,6%", "45,7%", "40,3%", "29,3%"],
        ["MOV-5 Hold-Out", "1:1 Full Adapt + Oracle GT FOE", "44,0%", "3,3%", "45,7%", "40,8%", "29,7%"],
        ["ALL-9 Hold-Out", "M1+M2+M3 Adapt (ZERO GT)", "49,0%", "8,0%", "56,6%", "46,0%", "32,6%"],
        ["ALL-9 Hold-Out", "Adapt (100% ZERO-GT cal)", "49,0%", "8,0%", "56,3%", "45,9%", "32,5%"],
        ["ALL-9 Hold-Out", "1:1 Full Adapt + Oracle GT FOE", "49,6%", "7,9%", "56,0%", "50,5%", "32,4%"],
    ]
    add_styled_table(
        s17_ho, 0.50, 4.46, 7.58, 2.50,
        ho_headers, ho_rows,
        [1.28, 2.02, 0.98, 0.94, 0.88, 0.78, 0.70],
        font_size=7.8, highlight_rows={1, 3}, highlight_bg=SOFT_BLUE, highlight_color=BLUE,
        right_align_cols={2, 3, 4, 5, 6},
    )

    # Dolna prawa kolumna: rzetelne wnioski i przypadki brzegowe
    add_card(
        s17_ho, 8.24, 4.46, 4.59, 2.50,
        "Wnioski z Blind Hold-Out (zero przeuczenia)",
        [
            ("Parytet 1:1 z górną granicą Vicona (9/9 scen):",
             "ALL-9: +0,6 pp fIoU (56,6% vs 56,0%), +0,2 pp px-mIoU (32,6% vs 32,4%), 98,7% F1; MOV-5: 100% fIoU Oracle (45,7%), FPR 12× niżej niż Ref A."),
            ("Audyt P=0, ZUPT (MV+ARE) i scene14_00:",
             "STAT-4 MV+ARE fIoU +1,1 pp (70,1%) przy 0% FA ZUPT. Niskie F1 na 14_00 (0,9% vs Oracle 1,7%) z P=0,08% przy FPR=3,1%. Streaming C++17: 47,9% F1."),
            ("SOTA na Hold-Out (N3) i wydajność C++17 2T:",
             "Full: 0 NN 49,0% vs VCMax-IMU 17,1%; MOV-5 (36 ok.): 0 NN 37,3% vs EMSGC 36,6% (~4 900× ↑), Hyb 60,4% > EMSGC 57,2% (ALL-9); 5,0–6,4 ms."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=9.8, body_size=7.9, space_after=3.0,
    )

    # =========================================================================
    # SLAJD 18: WALIDACJA SPRZĘTOWA — FIZYCZNE RASPBERRY PI 5 (ARM64, PEŁNE VGA)
    # =========================================================================
    s18_rpi = prs.slides.add_slide(blank)
    add_header_footer(
        s18_rpi, 18, "14. WALIDACJA SPRZĘTOWA — FIZYCZNE RASPBERRY PI 5 (ARM64)",
        "Pełny czas rzeczywisty VGA 640×480 na fizycznym Raspberry Pi 5 (4× Cortex-A76)",
        "4 pełne sekwencje EVIMO2v2 (--max-windows 0, 882 okna, 69,21 mln zdarzeń) • C++17 STL (-DEVIMO2_NATIVE_ARCH=ON) • 54,3°C • throttled=0x0",
    )

    add_picture_fit(
        s18_rpi, REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png",
        0.50, 1.05, 12.33, 3.30, border=BORDER,
    )

    # Dolna lewa kolumna: tabela pełnych sekwencji z fizycznego Raspberry Pi 5 (1T / 2T / 3T / 4T)
    rpi_headers = ["Pełna sekwencja (VGA)", "1T [ms]", "2T [ms] (RT)", "3T [ms] (RT)", "4T śr.", "4T p95 / max", "4T RT / Mev/s"]
    rpi_rows = [
        ["scene13_00 (78 ok., 5,0M)",  "19,34", "13,12 (1,53×)", "13,38 (1,50×)", "11,51", "13,50 / 13,82", "1,74× / 5,59"],
        ["scene14_03 (244 ok., 16,4M)","19,54", "12,94 (1,72×)", "12,81 (1,74×)", "11,17", "13,98 / 15,27", "1,99× / 6,02"],
        ["scene13_05 (133 ok., 10,9M)","21,18", "14,27 (1,15×)", "14,10 (1,16×)", "12,24", "14,61 / 15,68", "1,34× / 6,67"],
        ["scene13_01 (427 ok., 36,9M)","21,73", "14,22 (1,06×)", "14,05 (1,07×)", "12,13", "14,08 / 14,78", "1,24× / 7,13"],
        ["Łącznie (882 ok., 15,61 s)", "20,84", "13,78 (1,28×)", "13,64 (1,30×)", "11,84", "99,5% ≤ wlen!", "1,50× / 6,63"],
    ]
    add_styled_table(
        s18_rpi, 0.50, 4.46, 7.66, 2.48,
        rpi_headers, rpi_rows,
        [1.82, 0.62, 1.06, 1.06, 0.64, 1.23, 1.23],
        font_size=7.4, highlight_rows={4}, highlight_bg=SOFT_GREEN, highlight_color=GREEN,
        right_align_cols={1, 2, 3, 4, 5, 6},
    )

    # Dolna prawa kolumna: kluczowe wnioski inżynierskie ARM64 / LPDDR4X
    add_card(
        s18_rpi, 8.30, 4.46, 4.53, 2.48,
        "Kluczowe wnioski sprzętowe (RPi 5)",
        [
            ("100,0% okien ≤ 15 ms na najcięższej scene13_01:",
             "Benosman OLS + Yuan L2-SVM ścięło max z 20,69 → 14,78 ms (427/427 okien w budżecie!, 7,13 Mev/s) i 878/882 (99,5%) łącznie."),
            ("Niemal identyczne 2T i 3T (+1–2 rdzenie I/O):",
             "już 2T (13,78 ms, 1,28×) i 3T (13,64 ms, 1,30×) wyrabiają pełne VGA w RT (⌈4/2⌉=⌈4/3⌉=2 fale); GenX320 ma domyślnie threads=2."),
            ("Stabilność termiczna i pełny determinizm:",
             "69,21 mln zdarzeń: 45,0 → 54,3°C, throttled=0x0, 41/41 testów na ARM64, 100% parytetu bitowego (1T == 2T == 4T na 882/882 oknach)."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=9.7, body_size=7.9, space_after=3.0,
    )

    # =========================================================================
    # SLAJD 19: WERYFIKACJA HIL 1.0x RT — PROFILE GENX320 vs VGA, MOC PMIC, CPU/RAM
    # =========================================================================
    s19_hil = prs.slides.add_slide(blank)
    add_header_footer(
        s19_hil, 19, "14b. WERYFIKACJA STRUMIENIOWA HIL — RASPBERRY PI 5 (1.0× RT)",
        "HIL Real-Time Replay na RPi 5: GenX320 (320×320) vs VGA, moc PMIC i RAM",
        "3-wątkowy strumień 1.0× RT (MIPI 2 ms + IMU 1 kHz → ImoPipeline) • ondemand • Idle PMIC = 1,63 W • throttled = 0x0 we wszystkich 8 testach",
    )

    add_picture_fit(
        s19_hil, REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png",
        0.42, 1.04, 8.68, 5.92, border=BORDER,
    )

    add_card(
        s19_hil, 9.22, 1.04, 3.66, 3.36,
        "Prophesee GenX320 (320×320)",
        [
            ("100,0% okien ≤ wlen i 0 dropów (4/4 testy):",
             "docelowy 2T: 4,41–5,12 ms (2,94–4,76× RT), E2E 6,4–7,2 ms (p95 ≤ 8,9 ms); działa nawet na 1 rdzeniu (1T: 6,60 ms, 11,4 MB RAM)!"),
            ("Ogromny zapas SoC i niska moc:",
             "11,4–19,7% CPU całego SoC (>3 wolne rdzenie!) oraz zaledwie 2,11–2,40 W PMIC (+0,48..+0,77 W ponad 1,63 W idle, T_max ≤ 54,3°C)."),
            ("Test stresowy 5,73 Mev/s w 320×320:",
             "100% zdarzeń VGA (genx320_scale): 6,91 ms (12,44 Mev/s), 100% ≤ wlen, 0 dropów, 27,4% SoC."),
            ("Online Auto-Sync ASYNC w locie:",
             "wyznaczony bez blokowania (d = −7,26 / −14,13 ms, CMax OK)."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=9.6, body_size=7.7, space_after=2.8,
    )

    add_card(
        s19_hil, 9.22, 4.52, 3.66, 2.44,
        "Zysk diagnostyczny HIL (std::deque)",
        [
            ("Bug wykryty WYŁĄCZNIE na RPi 5 HIL:",
             "kolejka std::vector + compact_events_locked na limicie 500k robiła memmove 3,9 GB/s (500 Hz) na VGA 2T (31,1 ms, 268% CPU, 53,6% dropów)."),
            ("Naprawa std::deque + reużywalny slice_ev_:",
             "O(k) bez memmove → VGA 2T 2,11× szybciej (14,7 ms), E2E 4,34× niżej (73,5 ms), CPU 198%, dropy 16,9× mniej (3,17%)."),
        ],
        accent=AMBER, bg=SOFT_AMBER, title_size=9.5, body_size=7.7, space_after=2.8,
    )

    # =========================================================================
    # SLAJD 20: TELEMETRIA HIL 2 Hz — SZEREGI CZASOWE CPU(t), RAM(t), PMIC(t), TEMP(t)
    # =========================================================================
    s20_ts = prs.slides.add_slide(blank)
    add_header_footer(
        s20_ts, 20, "14c. TELEMETRIA CZASOWA HIL — RASPBERRY PI 5 (2 Hz, 20 s CIĄGŁEGO STRUMIENIA)",
        "Przebiegi czasowe CPU(t), sterty RAM(t), mocy PMIC(t) i temperatury na RPi 5",
        "Ciągłe odtwarzanie scene13_01 (1.0× RT, do 3 pętli = 20 s, >114 mln zdarzeń VGA / 42,6 mln GenX320) • brak wycieków pamięci i throttlingu",
    )

    add_picture_fit(
        s20_ts, REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hil_timeseries.png",
        0.42, 1.04, 8.38, 5.92, border=BORDER,
    )

    hil_headers = ["Profil HIL", "Comp", "E2E p50", "CPU%", "RAM", "PMIC"]
    hil_rows = [
        ["GenX320 2T (2,1M)",  "5,1 ms",  "7,2 ms",  "19,7%", "24,8 MB", "2,40 W"],
        ["GenX320 1T (2,1M)",  "6,6 ms",  "8,6 ms",  "13,9%", "11,4 MB", "2,48 W"],
        ["GenX320* (5,7M)",    "6,9 ms",  "9,6 ms",  "27,4%", "19,1 MB", "3,02 W"],
        ["GenX320 s14 2T",     "4,4 ms",  "6,4 ms",  "11,4%", "25,3 MB", "2,11 W"],
        ["VGA 4T s14 (2,9M)",  "12,3 ms", "21,7 ms", "46,4%", "34,0 MB", "3,28 W"],
        ["VGA 4T s13 (5,7M)",  "13,9 ms", "29,7 ms", "80,5%", "35,5 MB", "4,55 W"],
        ["VGA 2T s13 (5,7M)",  "14,7 ms", "73,5 ms", "49,5%", "35,1 MB", "3,92 W"],
    ]
    add_styled_table(
        s20_ts, 8.92, 1.04, 3.96, 2.74,
        hil_headers, hil_rows,
        [1.12, 0.52, 0.56, 0.52, 0.66, 0.58],
        font_size=6.9, highlight_rows={0, 3}, highlight_bg=SOFT_GREEN, highlight_color=GREEN,
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_card(
        s20_ts, 8.92, 3.92, 3.96, 3.04,
        "Stabilność długoczasowa i metodologia",
        [
            ("Płaska sterta RAM RssAnon (0 wycieków):",
             "po rozruchu pamięć nie rośnie przez całe 20 s: 11,4 MB (GenX320 1T), 21,2 MB (GenX320 2T), 35,1–35,5 MB (VGA)."),
            ("Bezpieczeństwo termiczne (Active Cooler):",
             "51–58°C przy 80°C progu throttlingu (>21°C zapasu, throttled=0x0 w 100% próbek)."),
            ("Uczciwy zakres testu HIL:",
             "Real-Time Dataset Replay bez fizycznego sterownika MIPI CSI-2/I2C; moc z ADC PMIC SoC (nie obejmuje strat zasilacza 5 V i samej matrycy DVS)."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=9.4, body_size=7.6, space_after=2.8,
    )

    # =========================================================================
    # SLAJD 21: WARIANT HYBRYDOWY — CPU + AKCELERATOR AI HAILO-8 (PI-REFINENET)
    # =========================================================================
    s21_hailo = prs.slides.add_slide(blank)
    add_header_footer(
        s21_hailo, 21, "15. ROZSZERZENIE HYBRYDOWE — CPU + AKCELERATOR AI HAILO-8 (26 TOPS)",
        "PI-RefineNet (QAT-INT8): fizyka M1+M2 na CPU + gęsta rafinacja na Hailo-8",
        "10-kanałowy tensor ZERO GT • 341k param. (~333 KB INT8, Single-Context .hef) • Bezwyciekowy Blind Hold-Out 9/9 + 3-Fold LOSO",
    )

    add_picture_fit(
        s21_hailo, REPO / "results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval_summary.png",
        0.42, 1.05, 12.48, 3.35, border=BORDER,
    )

    hl_headers = ["Protokół bezwyciekowy", "Wariant", "Std F1", "FPR ↓", "ev-fIoU", "AllF1", "mIoU*", "P=0 ZFA ↑"]
    hl_rows = [
        ["Hold-Out ALL-9 (2 629 ok.)", "0 NN CPU (M1+M2+M3)",      "49,0%", "8,02%", "56,6%", "46,0%", "21,6%", "14,5%"],
        ["Hold-Out ALL-9 (2 629 ok.)", "PI-RefineNet QAT + M3",    "66,8%", "2,77%", "59,9%", "61,6%", "30,8%", "81,0%"],
        ["Hold-Out MOV-5 (6-DoF)",     "0 NN → PI-RefineNet + M3", "42,6→58,1%", "3,58→1,18%", "45,7→50,1%", "40,3→53,4%", "20,9→26,1%", "23,8→82,7%"],
        ["Hold-Out STAT-4 (ZUPT)",     "0 NN → PI-RefineNet + M3", "57,0→77,7%", "13,57→4,76%", "70,1→72,3%", "53,2→71,8%", "22,4→36,7%", "2,9→78,9%"],
        ["3-Fold LOSO (0 wsp. scen)",  "0 NN → PI-RefineNet QAT",  "53,8→67,6%", "7,11→2,77%", "51,0→54,5%", "50,6→58,6%", "24,2→30,9%", "3/3 sceny!"],
    ]
    add_styled_table(
        s21_hailo, 0.42, 4.49, 8.20, 2.46,
        hl_headers, hl_rows,
        [1.70, 1.46, 0.90, 0.90, 0.84, 0.84, 0.78, 0.78],
        font_size=6.7, highlight_rows={1, 4}, highlight_bg=SOFT_GREEN, highlight_color=GREEN,
        right_align_cols={2, 3, 4, 5, 6, 7},
    )

    add_card(
        s21_hailo, 8.76, 4.49, 4.14, 2.46,
        "Dowód generalizacji (*px-mIoU / cell-mIoU)",
        [
            ("Brak leakage i overfittingu (LOSO + Zero-Shot):",
             "ΔF1: Train +17,9 pp ≈ Hold-Out +17,4 pp; LOSO +13,8 pp (3/3 sceny); Zero-Shot right_camera: F1 45,8→60,0%, ZFA 0→81%."),
            ("Skok jakości w ruchu 6-DoF i na pustych klatkach:",
             "MOV-5: F1 +15,5 pp, FPR 3,0× ↓ (1,18%), ev-fIoU +4,4 pp, EmpFPR 0,91% (<1%!), ALL-9 SlowRec +11,1 pp, ZFA 14,5% → 81,0%."),
            ("Parytet 10-ch C++17 ↔ Python i domain shift:",
             "MAE ≤ 2,3e-7 (0/192k 1T==4T); przed wdrożeniem terenowym (GenX320, >3 m): rekalibracja τ na P=0 + fine-tuning (DSEC/RGB) + fallback 0 NN."),
        ],
        accent=VIOLET, bg=SOFT_VIOLET, title_size=9.0, body_size=7.3, space_after=2.5,
    )

    # =========================================================================
    # SLAJD 22: FIZYCZNY BENCHMARK HAILO-8 (AI HAT+) vs CPU RASPBERRY PI 5
    # =========================================================================
    s22_hw = prs.slides.add_slide(blank)
    add_header_footer(
        s22_hw, 22, "16. FIZYCZNY POMIAR NA KRZEMIE — RASPBERRY PI 5 + AI HAT+ (HAILO-8, 26 TOPS)",
        "CPU ARM64 vs Hailo-8 (.hef) + 1-procesowy HIL C++17 (libhailort DMA)",
        "Hailo DFC 3.34.0 (Single-Context, opt=1, 0 DDR) • HailoRT 4.23.0 • 16 KB Aligned DMA • PCIe Gen 3 • throttled=0x0",
    )

    add_picture_fit(
        s22_hw, REPO / "results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_hw_benchmark.png",
        0.42, 1.03, 9.05, 5.95, border=BORDER,
    )

    add_card(
        s22_hw, 9.60, 1.03, 3.32, 3.05,
        "Fizyczny krzem Hailo-8 (.hef)",
        [
            ("VGA 120×160 (1,50 MB, 0 DDR):",
             "0,74 ms HW (2 550 FPS) | 1,12 ms UINT8 b=1 (897 FPS) — 16,9× szybciej od CPU 4T (18,85 ms, 7,25 W)!"),
            ("GenX320 80×80 (1,44 MB, 0 DDR):",
             "0,32 ms HW (7 612 FPS) | 0,54 ms UINT8 b=1 (1 856 FPS) — 11,6× szybciej od CPU 4T (6,27 ms, 7,31 W)!"),
            ("Parytet krzemu INT8 vs ONNX FP32:",
             "64 Hold-Out: MAE=0,002, r=0,9998, zgoda 99,91–99,95%, cell-F1 48,96% / 51,27% (Δ=+0,11 pp!)."),
        ],
        accent=GREEN, bg=SOFT_GREEN, title_size=9.1, body_size=7.3, space_after=2.6,
    )

    add_card(
        s22_hw, 9.60, 4.19, 3.32, 2.79,
        "1-procesowy HIL 1.0× RT (C++ + NPU)",
        [
            ("GenX320 2T + Hailo-8 (docelowa):",
             "5,39–5,87 ms (2,57–3,90× RT), 100% ≤wlen, 0/42,6M dropów, 13–22% CPU, 26,6 MB RAM, 2,38–2,84 W, T_H8=43,3°C!"),
            ("GenX320 1T + Hailo-8 (1 rdzeń ARM!):",
             "8,07 ms (1,87× RT), 100% ≤wlen, 0 dropów, 16,2% CPU, 13,0 MB RAM, 2,59 W (3 rdzenie wolne!)."),
            ("Pełne VGA 4T + Hailo-8 (granica SoC):",
             "s14_03: 13,93 ms (1,66× RT); s13_01 (50Hz): 6,18 Mev/s (1,08× RT vs 6,27 0 NN) — fizyczny sufit CPU ~6,2 Mev/s."),
        ],
        accent=BLUE, bg=SOFT_BLUE, title_size=9.1, body_size=7.3, space_after=2.6,
    )

    # =========================================================================
    # SLAJD 23: PODSUMOWANIE I KOLEJNE KROKI (DARK NAVY CLOSING)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, NAVY)
    add_rect(s13, 0.0, 0.0, 0.22, 7.5, fill=GREEN)
    add_rect(s13, 0.22, 0.0, 0.06, 7.5, fill=VIOLET)

    add_text(s13, 0.85, 0.65, 11.5, 0.30, "PODSUMOWANIE STATUSU PRAC", size=11.0, bold=True, color=ACCENT_CYAN)
    add_text(s13, 0.85, 1.02, 11.6, 0.55, "Kompletny system czasu rzeczywistego (CPU + Hailo-8) — kolejne kroki", size=20.0, bold=True, color=WHITE)

    # Lewa karta: Co jest ukończone
    add_rect(s13, 0.85, 1.90, 5.65, 3.65, fill=SLATE_DARK, border=GREEN, border_pt=1.3, rounded=True)
    add_rect(s13, 0.85, 1.90, 5.65, 0.09, fill=GREEN)
    add_text(s13, 1.10, 2.12, 5.15, 0.35, "Ukończono i zweryfikowano", size=14.0, bold=True, color=GREEN)
    add_bullets(
        s13, 1.10, 2.52, 5.15, 2.95,
        [
            ("Bazowy tor 0 NN (DEV-10 + SOTA + Blind Hold-Out 9/9):", "MOV-7 F1 = 61,01%, fIoU = 43,29% (~2 770–4 850× szybciej od EMSGC); Hold-Out ALL-9: fIoU = 56,6% (100%+ Oracle GT), 0 różnic C++↔Python."),
            ("Wpięty w C++17 tor Hailo-8 (--hailo-hef, 16 KB DMA):", "Hold-Out ALL-9: F1 49,0→66,8% (+17,8 pp), ev-fIoU +3,4 pp, px-mIoU 21,6→30,8%, MOV-5 EmpFPR 0,91%; LOSO +13,8 pp (3/3 pokoje); parytet krzemu 99,91–99,95%."),
            ("Fizyczny 1-procesowy HIL 1.0× RT na RPi 5 + AI HAT+:", "GenX320 2T+H8: 5,39–5,87 ms (2,57–3,90× RT, 100% ≤wlen, 0 drop, 13–22% CPU, 26,6 MB, 2,38–2,84 W, 43°C); działa w RT nawet na 1T (8,07 ms, 13 MB)!"),
            ("Audyt v2 (N3/N4/N7/N8) i testy:", "Hold-Out SOTA (Hyb 60,4% > EMSGC 57,2%; 0 NN > VCMax), SLERP P95 −2,9°, wrażliwość γ=0,06 pp, 41/41 C++ + 44/44 Python (hailo_new_main)."),
        ],
        size=8.4, color=LIGHT_TEXT, lead_color=WHITE, space_after=3.2,
    )

    # Prawa karta: Kolejne kroki
    add_rect(s13, 6.85, 1.90, 5.65, 3.65, fill=SLATE_DARK, border=VIOLET, border_pt=1.3, rounded=True)
    add_rect(s13, 6.85, 1.90, 5.65, 0.09, fill=VIOLET)
    add_text(s13, 7.10, 2.12, 5.15, 0.35, "Plan końcowy (do obrony pracy)", size=14.0, bold=True, color=ACCENT_CYAN)
    add_bullets(
        s13, 7.10, 2.55, 5.15, 2.85,
        [
            ("1. Fizyczne spięcie sensorów LIVE (GenX320 MIPI + IMU):", "podpięcie Prophesee GenX320 (CAM0/1, Metavision SDK) + zewnętrznego IMU 1 kHz (boczny rozdzielacz GPIO SPI0/I2C1 pod AI HAT+ lub USB-A/C) do gotowego ImoPipeline."),
            ("2. Walidacja terenowa LIVE na robocie mobilnym:", "test na żywo w spoczynku (AFK + ZUPT), ruchu jednostajnym (v=const) i dynamicznej scenie 6-DoF w trybach 0 NN oraz --hailo-hef."),
            ("3. Redakcja pracy magisterskiej i opcjonalny Kierunek 2:", "przeniesienie kompletnych tabel (0 NN + Hailo-8 + HIL RPi 5) do tekstu mgr oraz ewentualny eksperyment z gęstym EV-FlowNet w Bloku 11."),
        ],
        size=9.1, color=LIGHT_TEXT, lead_color=WHITE, space_after=7.0,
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
