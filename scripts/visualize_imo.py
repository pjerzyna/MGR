#!/usr/bin/env python3
"""Generator 3-panelowych animacji porównawczych (WebP/GIF + klatka PNG) dla pełnego potoku M1+M2+M3 (ZERO GT).

Zastępuje dawny skrypt wyłącznie Modułu I i udostępnia spójny interfejs CLI dla dowolnej sekwencji EVIMO2:
  Panel 1: Surowe wideo DVS (brak jakiejkolwiek ingerencji)
  Panel 2: Tylko Moduł I (kompensacja rotacji SO(3) IMU + detekcja ON/OFF D_pol)
  Panel 3: Pełny potok SOTA (M1 + M2 FOE S² + AdaptNF + M3→M2 + DVS-SORT + Consolidate/Refine, ZERO GT)

Przykłady użycia:
  python scripts/visualize_imo.py --list
  python scripts/visualize_imo.py scene14_05
  python scripts/visualize_imo.py scene13_01 --slice-mode fixed --formats webp,png
  python scripts/visualize_imo.py scene13_05 scene14_04 --max-frames 80 --out-dir /tmp/demo_promotor
  python scripts/visualize_imo.py scene14_05 --live
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "tools"))

from pipeline_viz_core import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_DIR,
    PipelineVizConfig,
    discover_evimo2_sequences,
    export_demo,
    iter_pipeline_frames,
    load_sequence_data,
    resolve_sequence_path,
    summarize_records,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generator 3-panelowych wizualizacji pełnego potoku detekcji i śledzenia IMO (M1+M2+M3, ZERO GT)."
    )
    p.add_argument(
        "sequences", nargs="*",
        help="Skróty sekwencji (np. scene14_05, scene13_01, scene13_05) lub ścieżki katalogów EVIMO2.",
    )
    p.add_argument("--list", action="store_true", help="Wypisz wszystkie dostępne sekwencje EVIMO2 i zakończ.")
    p.add_argument("--live", action="store_true", help="Uruchom interaktywny odtwarzacz okienkowy PyQt6 zamiast eksportu do pliku.")
    p.add_argument("--slice-mode", choices=("adaptive", "fixed"), default="adaptive", help="Tryb okienkowania (domyślnie: adaptive 15–40 ms).")
    p.add_argument("--dt-min-ms", type=float, default=15.0, help="Minimalne okno Dual-Trigger [ms] (domyślnie: 15).")
    p.add_argument("--dt-max-ms", type=float, default=40.0, help="Maksymalne okno Dual-Trigger [ms] (domyślnie: 40).")
    p.add_argument("--n-target", type=int, default=60000, help="Docelowa liczba zdarzeń Dual-Trigger (domyślnie: 60000).")
    p.add_argument("--window-ms", type=float, default=40.0, help="Długość okna w trybie fixed [ms] (domyślnie: 40).")
    p.add_argument("--step-ms", type=float, default=40.0, help="Krok okna w trybie fixed [ms] (domyślnie: 40).")
    p.add_argument("--tau", type=float, default=0.30, help="Próg niespójności czasowej D_pol (domyślnie: 0.30).")
    p.add_argument("--start-frac", type=float, default=0.08, help="Ułamek czasu startu sekwencji [0..0.9] (domyślnie: 0.08).")
    p.add_argument("--t-start", type=float, default=None, help="Jawny czas startu [s] (nadpisuje --start-frac).")
    p.add_argument("--span", type=float, default=2.6, help="Czas trwania wycinka do wyrenderowania [s] (domyślnie: 2.6 s; <=0 oznacza do końca).")
    p.add_argument("--max-frames", type=int, default=75, help="Maks. liczba klatek w animacji (domyślnie: 75).")
    p.add_argument("--stride", type=int, default=1, help="Zapisuj co N-te okno (potok nadal przetwarza każde okno bez przerw).")
    p.add_argument("--fps", type=int, default=12, help="Klatkaż zapisanej animacji WebP/GIF (domyślnie: 12).")
    p.add_argument("--view", choices=("3panel", "full"), default="3panel", help="Układ: 3panel (Raw|M1|Full) lub full (powiększony M1+M2+M3).")
    p.add_argument("--no-gt", action="store_true", help="Ukryj zielony kontur referencyjny GT Vicon.")
    p.add_argument("--no-foe", action="store_true", help="Ukryj nakładkę wektorów pola FOE.")
    p.add_argument("--no-tracks", action="store_true", help="Ukryj ramki i ID śledzenia DVS-SORT.")
    p.add_argument(
        "--formats", default="webp,gif,png",
        help="Formaty wyjściowe oddzielone przecinkiem spośród: webp, gif, png (domyślnie: webp,gif,png).",
    )
    p.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help=f"Katalog docelowy (domyślnie: {DEFAULT_OUT_DIR}).",
    )
    return p


def main() -> int:
    args = build_arg_parser().parse_args()

    if args.list:
        seqs = discover_evimo2_sequences(DEFAULT_DATA_ROOT)
        print(f"Dostępne sekwencje EVIMO2 ({len(seqs)}):")
        for tag, sp, lbl in seqs:
            print(f"  {tag:12s}  ->  {lbl}  [{sp.relative_to(DEFAULT_DATA_ROOT.parents[3])}]")
        return 0

    seq_specs = args.sequences or ["scene14_05"]
    span_s = args.span if (args.span is not None and args.span > 0) else None
    cfg = PipelineVizConfig(
        slice_mode=args.slice_mode,
        dt_min_ms=args.dt_min_ms,
        dt_max_ms=args.dt_max_ms,
        n_target=args.n_target,
        window_ms=args.window_ms,
        step_ms=args.step_ms,
        tau=args.tau,
        t_start=args.t_start,
        start_frac=args.start_frac,
        span_s=span_s,
        max_frames=args.max_frames,
        stride=args.stride,
        use_gt_ref=not args.no_gt,
    )

    if args.live:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from play_imo_live import launch_player

        seq_path = resolve_sequence_path(seq_specs[0])
        return launch_player(
            seq_path,
            cfg,
            fps=args.fps,
            view_mode=args.view,
            show_foe=not args.no_foe,
            show_tracks=not args.no_tracks,
            show_gt=not args.no_gt,
            save_dir=args.out_dir,
        )

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    prefix = "comparison_3panel" if args.view == "3panel" else "full_pipeline"

    for spec in seq_specs:
        t0 = time.perf_counter()
        seq_path = resolve_sequence_path(spec)
        print(f"\n=== [{seq_path.name}] Ładowanie i Auto-Sync MAP-CMax (ZERO GT) ===", flush=True)
        seq = load_sequence_data(seq_path, use_gt_ref=cfg.use_gt_ref)
        print(
            f"    Auto-Sync: d = {seq.lag_s * 1e3:+.1f} ms | "
            f"Tryb: {cfg.slice_mode} ({cfg.dt_min_ms:.0f}–{cfg.dt_max_ms:.0f} ms) | τ = {cfg.tau:.2f}",
            flush=True,
        )

        records = []
        for rec, total_exp in iter_pipeline_frames(seq, cfg):
            records.append(rec)
            if len(records) % 15 == 0 or len(records) == total_exp:
                print(
                    f"    Klatka {len(records):3d}/{total_exp:3d} | t={rec.t_c:.2f}s ({rec.wlen_ms:.0f}ms {rec.trig_tag}) | "
                    f"FPR: {rec.fpr1:4.1f}%->{rec.fpr3:4.1f}% | Rec: {rec.rec3:4.1f}% | Ścieżki: {rec.n_m3_clusters}",
                    flush=True,
                )

        if not records:
            print(f"    [UWAGA] Brak okien do wyeksportowania dla {seq.tag}.")
            continue

        saved = export_demo(
            records,
            seq.title,
            args.out_dir,
            seq.tag,
            fps=args.fps,
            view_mode=args.view,
            show_foe=not args.no_foe,
            show_tracks=not args.no_tracks,
            show_gt=not args.no_gt,
            formats=formats,
            prefix=prefix,
        )
        stats = summarize_records(records)
        dt_total = time.perf_counter() - t0
        if stats["has_gt"]:
            print(
                f"    PODSUMOWANIE ({len(records)} kl. w {dt_total:.1f}s) | "
                f"M1: FPR={stats['m1_fpr']:.2f}% Rec={stats['m1_rec']:.1f}% F1={stats['m1_f1']:.1f}%  ->  "
                f"FULL: FPR={stats['m3_fpr']:.2f}% Rec={stats['m3_rec']:.1f}% F1={stats['m3_f1']:.1f}% "
                f"(redukcja FPR {stats['fpr_reduction']:.1f}×)",
                flush=True,
            )
        for fmt, path in saved.items():
            print(f"    -> [{fmt.upper()}] {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
