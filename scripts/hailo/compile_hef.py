#!/usr/bin/env python3
"""Kompilator modelu PI-RefineNet ONNX -> binarny plik .hef dla Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS).

Wymaga środowiska Hailo Dataflow Compiler (DFC >= 3.29 na Linux x86_64 lub w kontenerze Docker).
Obsługuje zarówno wariant VGA (120x160, EVIMO2) jak i GenX320 (80x80, 320x320 MIPI) —
kształt wejścia jest odczytywany automatycznie ze zbioru kalibracyjnego.

Użycie (VGA 120x160):
    python scripts/hailo/compile_hef.py \
        --onnx models/pi_refinenet_dev10_hailo.onnx \
        --calib data_cache/hailo_calib_256.npy \
        --out models/pi_refinenet_dev10_hailo8.hef \
        --hw-arch hailo8 \
        --parity-pack data_cache/hailo_parity_holdout_64.npz

Użycie (GenX320 80x80):
    python scripts/hailo/compile_hef.py \
        --onnx models/pi_refinenet_genx320_hailo.onnx \
        --calib data_cache/hailo_calib_genx320_256.npy \
        --out models/pi_refinenet_genx320_hailo8.hef \
        --hw-arch hailo8

Uwaga: Zbiory kalibracyjne zawierają WYŁĄCZNIE okna z DEV-10 (ZERO Hold-Out!).
Na wejściu DFC przyjmuje tensory NHWC [N, H, W, 10] w float32, dlatego skrypt automatycznie transponuje NCHW -> NHWC.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np


def _run_emulator_parity(runner, parity_pack: Path, out_json: Optional[Path]) -> None:
    """Opcjonalna weryfikacja numeryczna skwantyzowanego modelu HAR na emulatorze DFC (przed wgraniem na RPi 5)."""
    try:
        from hailo_sdk_client import InferenceContext
    except Exception as exc:
        print(f"  [Emulator] Pominięto (brak InferenceContext w tej wersji DFC: {exc})")
        return

    pack = np.load(parity_pack)
    x_nchw = pack["X_nchw"].astype(np.float32)  # [N, 10, H, W]
    ref_prob = pack["ref_prob_onnx"].astype(np.float32)  # [N, H, W]
    y_all = pack["Y_all"].astype(np.uint8)
    thr = float(pack["thr"])

    x_nhwc = np.ascontiguousarray(np.transpose(x_nchw, (0, 2, 3, 1)))  # [N, H, W, 10]
    print(f"  [Emulator] Weryfikacja DFC SDK_QUANTIZED na {x_nhwc.shape[0]} oknach Hold-Out...")

    t0 = time.perf_counter()
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
        raw_out = runner.infer(ctx, x_nhwc)
    if isinstance(raw_out, dict):
        q_out = next(iter(raw_out.values()))
    elif isinstance(raw_out, (list, tuple)):
        q_out = raw_out[0]
    else:
        q_out = raw_out
    q_prob = np.asarray(q_out, dtype=np.float32).squeeze(-1)  # [N, H, W]
    dt_s = time.perf_counter() - t0

    diff = np.abs(q_prob - ref_prob)
    mae = float(diff.mean())
    p95 = float(np.percentile(diff, 95))
    max_d = float(diff.max())
    agree = float(((q_prob >= thr) == (ref_prob >= thr)).mean() * 100.0)

    def _cell_f1(pred_b: np.ndarray, gt_b: np.ndarray) -> float:
        tp = int(np.sum(pred_b & gt_b))
        fp = int(np.sum(pred_b & ~gt_b))
        fn = int(np.sum(~pred_b & gt_b))
        return float(2 * tp / max(2 * tp + fp + fn, 1))

    gt_b = y_all > 0
    f1_ref = _cell_f1(ref_prob >= thr, gt_b)
    f1_emu = _cell_f1(q_prob >= thr, gt_b)

    print(
        f"  [Emulator] Czas: {dt_s:.1f}s | MAE={mae:.5f}, p95={p95:.5f}, max={max_d:.5f} | "
        f"Mask agree@{thr:.2f}: {agree:.2f}% | cell-F1: ONNX={f1_ref*100:.2f}% vs DFC-INT8={f1_emu*100:.2f}%"
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "n_windows": int(x_nhwc.shape[0]),
                    "thr": thr,
                    "mae_vs_onnx": mae,
                    "p95_abs_diff_vs_onnx": p95,
                    "max_abs_diff_vs_onnx": max_d,
                    "binary_mask_agreement_pct": agree,
                    "cell_f1_onnx_fp32": f1_ref,
                    "cell_f1_dfc_int8_emulator": f1_emu,
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Kompilacja PI-RefineNet ONNX -> Hailo-8 .hef")
    ap.add_argument("--onnx", type=Path, default=Path("models/pi_refinenet_dev10_hailo.onnx"))
    ap.add_argument("--calib", type=Path, default=Path("data_cache/hailo_calib_256.npy"))
    ap.add_argument("--out", type=Path, default=Path("models/pi_refinenet_dev10_hailo8.hef"))
    ap.add_argument("--model-name", type=str, default="pi_refinenet")
    ap.add_argument("--hw-arch", type=str, default="hailo8", choices=["hailo8", "hailo8l"])
    ap.add_argument(
        "--opt-level",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Domyślnie 1 (Equalization+BiasCorrection zachowujące wagi z PyTorch QAT: +16 dB SNR vs opt=2 L2-finetune).",
    )
    ap.add_argument(
        "--out-a16",
        action="store_true",
        help="Ustawia 16-bitową precyzję na końcowej warstwie conv13 (Sigmoid).",
    )
    ap.add_argument("--save-har", action="store_true", help="Zapisuje pośrednie pliki HAR (parsed + quantized).")
    ap.add_argument(
        "--parity-pack",
        type=Path,
        default=None,
        help="Opcjonalny plik .npz (z export_rpi5_parity_pack.py) do testu parytetu na emulatorze DFC.",
    )
    args = ap.parse_args()

    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as exc:
        raise SystemExit(
            "Brak pakietu 'hailo_sdk_client' (Hailo Dataflow Compiler).\n"
            "Pobierz wheel 'hailo_dataflow_compiler-*.whl' (Python 3.10, Linux x86_64) z Hailo Developer Zone\n"
            "(https://hailo.ai/developer-zone/software-downloads/), zainstaluj w osobnym środowisku conda:\n"
            "  conda create -n hailo_dfc python=3.10 -y && conda activate hailo_dfc\n"
            "  pip install ~/Downloads/hailo_dataflow_compiler-*.whl\n"
            "a następnie uruchom ponownie ten skrypt."
        ) from exc

    if not args.onnx.exists():
        raise SystemExit(f"Brak pliku ONNX: {args.onnx}")
    if not args.calib.exists():
        raise SystemExit(f"Brak zbioru kalibracyjnego: {args.calib}")

    calib_nchw = np.load(args.calib).astype(np.float32)  # [N, 10, H, W]
    if calib_nchw.ndim != 4 or calib_nchw.shape[1] != 10:
        raise SystemExit(f"Oczekiwano kształtu [N, 10, H, W], otrzymano {calib_nchw.shape}")
    _, c, h, w = calib_nchw.shape
    calib_nhwc = np.ascontiguousarray(np.transpose(calib_nchw, (0, 2, 3, 1)))  # [N, H, W, 10]

    t_start = time.perf_counter()
    runner = ClientRunner(hw_arch=args.hw_arch)

    print(f"[1/3] Parsowanie ONNX: {args.onnx} (arch={args.hw_arch}, input=[1,{c},{h},{w}])...")
    t0 = time.perf_counter()
    runner.translate_onnx_model(
        str(args.onnx),
        args.model_name,
        net_input_shapes={"physics_features": [1, c, h, w]},
    )
    t_parse = time.perf_counter() - t0
    if args.save_har:
        har_parsed = args.out.with_suffix(".parsed.har")
        runner.save_har(str(har_parsed))
        print(f"      Zapisano {har_parsed}")

    n_calib = int(calib_nhwc.shape[0])
    extra_a16 = (
        f"quantization_param([{args.model_name}/conv13], precision_mode=a16_w16)\n"
        if args.out_a16
        else ""
    )
    alls_script = f"""
model_optimization_flavor(optimization_level={args.opt_level}, compression_level=0)
model_optimization_config(calibration, calibset_size={n_calib})
{extra_a16}performance_param(compiler_optimization_level=max)
"""
    runner.load_model_script(alls_script)

    print(f"[2/3] Kwantyzacja INT8 (opt_level={args.opt_level}) z kalibracją {calib_nhwc.shape} (DEV-10 only)...")
    t0 = time.perf_counter()
    runner.optimize(calib_nhwc)
    t_opt = time.perf_counter() - t0
    if args.save_har:
        har_quant = args.out.with_suffix(".quantized.har")
        runner.save_har(str(har_quant))
        print(f"      Zapisano {har_quant}")

    if args.parity_pack is not None and args.parity_pack.exists():
        try:
            _run_emulator_parity(runner, args.parity_pack, args.out.with_suffix(".emulator_parity.json"))
        except Exception as exc:
            print(f"  [Emulator] Ostrzeżenie (nie przerywa kompilacji .hef): {exc}")

    print(f"[3/3] Kompilacja do {args.out}...")
    t0 = time.perf_counter()
    hef = runner.compile()
    t_comp = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(hef)
    total_s = time.perf_counter() - t_start
    print(
        f"Gotowe! Zapisano {args.out} ({args.out.stat().st_size / 1024:.1f} KB) "
        f"[parse={t_parse:.1f}s, opt={t_opt:.1f}s, compile={t_comp:.1f}s, total={total_s:.1f}s]."
    )


if __name__ == "__main__":
    main()
