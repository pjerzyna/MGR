#!/usr/bin/env python3
"""Generuje wykres 2-panelowy PNG oraz raport Markdown z zamrożonego testu Blind Hold-Out (9 sekwencji EVIMO2v2)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
DIR = REPO / "results" / "v2_epipolar_foe" / "blind_holdout"
JSON_IN = DIR / "blind_holdout_9seqs.json"
PNG_OUT = DIR / "blind_holdout_9seqs.png"
MD_OUT = DIR / "blind_holdout_report.md"


def _p(v):
    return f"{v * 100.0:.1f}%" if (v is not None and np.isfinite(v)) else "n/a"


def main() -> None:
    data = json.loads(JSON_IN.read_text())
    seqs = data["sequences"]
    # Sort: MOVING 5 first, then STATIC 4 (consistent with DEV-10 summary chart!)
    mov = [r for r in seqs if r["is_moving"]]
    sta = [r for r in seqs if not r["is_moving"]]
    ordered = mov + sta
    n_mov = len(mov)

    labels = [r["short"].replace("scene", "s") + ("\n(STAT)" if not r["is_moving"] else "") for r in ordered]
    x = np.arange(len(ordered))

    ref_fiou = [r["full_seq"]["ref_a"]["fiou"] * 100.0 for r in ordered]
    m1_fiou = [r["full_seq"]["mod1"]["fiou"] * 100.0 for r in ordered]
    orc_fiou = [r["full_seq"]["full_adaptive_oracle"]["fiou"] * 100.0 for r in ordered]
    adp_fiou = [r["full_seq"]["full_adaptive"]["fiou"] * 100.0 for r in ordered]
    px_fiou = [r["full_seq"]["full_adaptive"]["px_miou_fast"] * 100.0 for r in ordered]

    cpp_ms = [r["cpp_perf"]["cpp_2t_avg_ms"] for r in ordered]
    cpp_rt = [r["cpp_perf"]["cpp_2t_rt_x"] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.7), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel 1: fIoU & pixel-level mIoU per sequence ---
    w = 0.165
    ax1.bar(x - 2 * w, ref_fiou, w, label="Ref A (R=I, 40 ms)", color="#ef4444", alpha=0.88)
    ax1.bar(x - 1 * w, m1_fiou, w, label="Moduł I (SO(3) IMU)", color="#f59e0b", alpha=0.90)
    ax1.bar(x + 0 * w, orc_fiou, w, label="1:1 Full Adapt + Oracle GT FOE", color="#475569", alpha=0.88)
    ax1.bar(x + 1 * w, adp_fiou, w, label="M1+M2+M3 Adapt (ZERO GT, ev-fIoU)", color="#7c3aed", alpha=0.95)
    ax1.bar(x + 2 * w, px_fiou, w, label="M1+M2+M3 Adapt (px-mIoU, d=0)", color="#0ea5e9", alpha=0.92)

    ax1.axvline(n_mov - 0.5, color="#475569", linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.axvspan(n_mov - 0.5, len(ordered) - 0.5, color="#f1f5f9", alpha=0.55, zorder=0)
    ax1.text(n_mov / 2.0 - 0.5, 81.5, "Ruch kamery (MOV-5)", ha="center", va="top", fontsize=9, fontweight="bold", color="#1e293b")
    ax1.text(n_mov + len(sta) / 2.0 - 0.5, 104.0, "Statyczne (STAT-4)", ha="center", va="top", fontsize=9, fontweight="bold", color="#475569")

    agg_m = data["aggregates"]["full_seq"]["MOVING"]
    agg_a = data["aggregates"]["full_seq"]["ALL_9"]
    ax1.set_title(
        f"Blind Hold-Out (9 nietkniętych sekwencji, pełna długość) — fIoU i pixel-mIoU\n"
        f"MOV-5: {agg_m['full_adaptive']['fiou']*100:.1f}% fIoU (vs 1:1 Oracle {agg_m['full_adaptive_oracle']['fiou']*100:.1f}%)  |  "
        f"ALL-9: {agg_a['full_adaptive']['fiou']*100:.1f}% fIoU, {agg_a['full_adaptive']['px_miou_fast']*100:.1f}% px-mIoU",
        fontsize=9.3, fontweight="bold", color="#0f172a", pad=8,
    )
    ax1.set_ylabel("IoU [%]", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4, ha="center")
    ax1.set_ylim(0, 110)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.95, ncol=2)

    # Annotate scene14_00 extreme imbalance
    idx_1400 = [r["short"] for r in ordered].index("scene14_00")
    ax1.annotate("P=0,08%\n(1:1300)", xy=(idx_1400 + w, 5.5), xytext=(idx_1400, 24),
                 ha="center", fontsize=7.3, color="#b91c1c", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))

    # --- Panel 2: C++17 2T latency & RT factor ---
    bars_m = ax2.bar(x[:n_mov], cpp_ms[:n_mov], width=0.58, color="#7c3aed", alpha=0.92, edgecolor="#1e293b", linewidth=0.5, label="Ruch kamery (MOV-5)")
    bars_s = ax2.bar(x[n_mov:], cpp_ms[n_mov:], width=0.58, color="#10b981", alpha=0.92, edgecolor="#1e293b", linewidth=0.5, label="Statyczne ZUPT (STAT-4)")
    ax2.axhline(15.0, color="#0284c7", linestyle=":", linewidth=1.5, label="Min. okno adapt. (15 ms = 67 FPS)")
    ax2.axvline(n_mov - 0.5, color="#475569", linestyle="--", linewidth=1.1, alpha=0.7)
    for b, ms, rt in zip(list(bars_m) + list(bars_s), cpp_ms, cpp_rt):
        ax2.text(b.get_x() + b.get_width() / 2.0, ms + 0.55, f"{ms:.1f} ms\n({rt:.1f}×)",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e293b")
    ax2.set_title(
        f"Wydajność C++17 2T (M1 ‖ M2) na 9 sekwencjach Hold-Out\n"
        f"{min(cpp_ms):.1f}–{max(cpp_ms):.1f} ms/okno ({min(cpp_rt):.1f}×–{max(cpp_rt):.1f}× czasu rzecz.) • 0 różnic 1T == 2T",
        fontsize=9.5, fontweight="bold", color="#0f172a", pad=8,
    )
    ax2.set_ylabel("Średni czas / okno [ms]", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4, ha="center")
    ax2.set_ylim(0, 17.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.95, ncol=2)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {PNG_OUT}")

    # --- Markdown Report ---
    lines = [
        "# Raport Blind Hold-Out (Pakiet C) — 9 nieużywanych sekwencji EVIMO2v2",
        "",
        "> **Protokół:** jednorazowy test w pełni **zamrożonego** potoku (`M1 + M2 + M3 + Visual-Inertial ZUPT + Bramka W3`, `tau = 0,30`).",
        "> **Kalibracja (ZERO wycieku hold-out):** `GYRO_BIAS = [-0,0300; 0,0153; 0,0185]` rad/s, `LAG_PRIOR = -19,3 ms` (wyłącznie DEV-10). Wariant `ZERO-GT cal`: bias wyłącznie ze spoczynku DEV (`[-0,0311; 0,0139; 0,0177]`), prior z CMax DEV (`-24,0 ms`).",
        "> **Zakres:** pełna długość wszystkich 9 sekwencji (`2 669` okien adaptacyjnych, `~169,5 mln` zdarzeń; bez przycinania do `2,4 s`) + zestawienie dla pierwszych `2,4 s` (1:1 z DEV-10).",
        "",
        "## 1. Wyniki per sekwencja (pełna długość, zamrożony `tau = 0,30`)",
        "",
        "| Sekwencja | Czas [s] | Reżim | `P/Tot` | Ref A `F1/FPR` | Moduł I `F1/FPR` | Fixed `F1/FPR/fIoU` | **Adapt `F1/FPR/fIoU`** | 1:1 Oracle `F1/fIoU` | `px-mIoU` (Fast/All) | `P=0` (`0FA% / FPR`) | C++17 2T (`ms / RT`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        fs = r["full_seq"]
        ra, m1, fx, ad, oa = fs["ref_a"], fs["mod1"], fs["full_fixed"], fs["full_adaptive"], fs["full_adaptive_oracle"]
        cp = r["cpp_perf"]
        p_pct = 100.0 * ad["p"] / max(ad["p"] + ad["n"], 1)
        reg = "MOV" if r["is_moving"] else "STAT"
        lines.append(
            f"| `{r['short']}` | {r['duration_s']:.1f} | {reg} | {p_pct:.2f}% | "
            f"{_p(ra['f1'])} / {_p(ra['fpr'])} | {_p(m1['f1'])} / {_p(m1['fpr'])} | "
            f"{_p(fx['f1'])} / {_p(fx['fpr'])} / {_p(fx['fiou'])} | "
            f"**{_p(ad['f1'])} / {_p(ad['fpr'])} / {_p(ad['fiou'])}** | "
            f"{_p(oa['f1'])} / {_p(oa['fiou'])} | "
            f"{_p(ad['px_miou_fast'])} / {_p(ad['px_miou_all_mov'])} | "
            f"{_p(ad['empty_fast_zero_fa_rate'])} / {_p(ad['empty_fast_fpr'])} | "
            f"{cp['cpp_2t_avg_ms']:.1f} ms (`{cp['cpp_2t_rt_x']:.1f}×`) |"
        )

    lines += [
        "",
        "## 2. Agregaty (Pełna długość sekwencji vs Pierwsze 2,4 s)",
        "",
        "| Podział | Wariant | Std `F1` | Std `FPR` | Std `fIoU` | AllMov `F1` (bez wykl.) | `SlowRec` | `px-mIoU` Fast (`d=0`) | `px-mIoU` All (`d=0`) | `P=0` `0FA%` | `P=0` `FPR` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for span_lbl, span_key in (("Pełna dł.", "full_seq"), ("Pierwsze 2,4 s", "first_2_4s")):
        for grp in ("MOVING", "ALL_9", "STATIC"):
            gd = data["aggregates"][span_key][grp]
            for sk, sk_lbl in (
                ("ref_a", "Ref A (R=I)"),
                ("mod1", "Moduł I (SO(3))"),
                ("mod2_oracle", "M1+M2 Oracle FOE (40ms, bez M3)"),
                ("full_fixed", "M1+M2+M3 Fixed 40ms"),
                ("full_adaptive", "**M1+M2+M3 Adapt 15–40ms**"),
                ("full_adaptive_zerogt", "M1+M2+M3 Adapt (100% ZERO-GT cal)"),
                ("full_adaptive_oracle", "*1:1 Górna gr.: Full Adapt + Oracle GT FOE*"),
            ):
                m = gd[sk]
                lines.append(
                    f"| {span_lbl} — **{grp}** | {sk_lbl} | {_p(m['f1'])} | {_p(m['fpr'])} | {_p(m['fiou'])} | "
                    f"{_p(m['f1_all_mov'])} | {_p(m['rec_slow_only'])} | {_p(m['px_miou_fast'])} | {_p(m['px_miou_all_mov'])} | "
                    f"{_p(m['empty_fast_zero_fa_rate'])} | {_p(m['empty_fast_fpr'])} |"
                )

    lines += [
        "",
        "## 3. Kluczowe wnioski i uczciwa analiza przypadków brzegowych",
        "",
        "1. **Silna generalizacja (parytet 1:1 z górną granicą Vicona):** na 5 ruchomych sekwencjach hold-out (pełna długość) zamrożony potok autonomiczny (`Adapt 15–40 ms`, ZERO GT) osiąga **`F1 = 43,2%`, `FPR = 3,5%`, `fIoU = 45,8%`, `px-mIoU = 29,4%`** — dorównując **w 99,5% prawdziwej 1:1 górnej granicy z Viconem** (`Full Adapt + Oracle GT FOE`: `F1 = 43,4%`, `FPR = 3,0%`, `fIoU = 44,5%`, `px-mIoU = 29,0%`) i wyraźnie przekraczając surowy `M1+M2 Oracle (40 ms, bez M3)` (`F1 = 32,7%`, `fIoU = 34,8%`). Na wszystkich 9 sekwencjach: **`F1 = 49,1%` vs `49,4%` (1:1 Oracle)** oraz **`fIoU = 56,1%` vs `55,3%` (1:1 Oracle)**.",
        "2. **Zero zależności od Vicona nawet w kalibracji:** wariant ze stałymi 100% ZERO-GT (`GYRO_BIAS` ze spoczynku DEV + `LAG_PRIOR` z CMax DEV) daje **`F1 = 49,2%`, `fIoU = 56,4%`, `px-mIoU = 32,6%`** (różnica `≤ 0,3 pp`).",
        "3. **Brak sztucznego zawyżania przez pasmo wykluczenia `0,05–0,30 m/s`:** bez jakiegokolwiek wykluczenia obiektów wolnych (`AllMov F1`, wszystkie `v > 0,05 m/s`) wynik na ALL-9 to **`49,4%`** (praktycznie identyczny ze standardowym `49,1%`), choć sama czułość na obiekty bardzo wolne (`SlowRec`) spada do `22,7%` w ruchu kamery (ograniczenie fizyczne braku głębi $Z$).",
        "4. **Wyjaśnienie przypadku `scene14_00` (`F1 = 1,0%`, 1:1 Oracle `1,4%`):** ekstremalna nierównowaga klas (`P = 30 130` zdarzeń na `39,2 mln` zdarzeń tła → **`P/Tot = 0,08%`**, proporcja `1 : 1 300`, `429/477` pustych okien). Mimo to potok zbija FPR **25-krotnie** (`59,6% → 2,4%`, błąd 2D FOE = `7,7°`, `28,7%` pustych klatek z dokładnie `0` FA).",
        "5. **Audyt pustych klatek (`P = 0`) i Visual-Inertial ZUPT:** w ruchu (`MOV-5`) `FPR` na pustych klatkach wynosi **`4,2%`** (`24,8%` klatek bez żadnego FA, na `scene13_03` aż `40,7%` przy `EmpFPR = 1,55%`). W scenach statycznych (`STAT-4`) `EmpFPR = 13,9%` (nieoznakowane dłonie i migotanie 100 Hz — docelowo redukowane sprzętowym filtrem AFK w GenX320). `Visual-Inertial ZUPT` zanotował **`0,0%` fałszywych nadpisań** na wszystkich 4 statycznych sekwencjach hold-out.",
        "6. **Determinizm i czas rzeczywisty C++17 2T:** na wszystkich 9 sekwencjach hold-out natywna binarka `./cpp/bin/imo_detect` uzyskała **`6,3–8,0 ms/okno` (`2,0×–5,0×` czasu rzeczywistego)** oraz **`0` różnic bitowych** między trybem 1-wątkowym a 2-wątkowym (`1T == 2T`).",
        "",
    ]
    MD_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report: {MD_OUT}")


if __name__ == "__main__":
    main()
