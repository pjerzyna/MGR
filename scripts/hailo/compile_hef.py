#!/usr/bin/env python3
"""Kompilator modelu PI-RefineNet ONNX -> binarny plik .hef dla akceleratora Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS).

Wymaga środowiska Hailo Dataflow Compiler (DFC >= 3.29 / Hailo AI Software Suite na Linux x86_64 lub w kontenerze Docker).
Użycie:
    python scripts/hailo/compile_hef.py \
        --onnx models/pi_refinenet_dev10_hailo.onnx \
        --calib data_cache/hailo_calib_256.npy \
        --out models/pi_refinenet_dev10_hailo8.hef \
        --hw-arch hailo8

Uwaga: Zbiór kalibracyjny data_cache/hailo_calib_256.npy zawiera WYŁĄCZNIE okna z DEV-10 (ZERO Hold-Out!).
Na wejściu DFC przyjmuje tensory NHWC [N, 120, 160, 10] w float32, dlatego skrypt automatycznie transponuje NCHW -> NHWC.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Kompilacja PI-RefineNet ONNX -> Hailo-8 .hef")
    ap.add_argument("--onnx", type=Path, default=Path("models/pi_refinenet_dev10_hailo.onnx"))
    ap.add_argument("--calib", type=Path, default=Path("data_cache/hailo_calib_256.npy"))
    ap.add_argument("--out", type=Path, default=Path("models/pi_refinenet_dev10_hailo8.hef"))
    ap.add_argument("--hw-arch", type=str, default="hailo8", choices=["hailo8", "hailo8l"])
    ap.add_argument("--opt-level", type=int, default=2, choices=[0, 1, 2])
    args = ap.parse_args()

    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as exc:
        raise SystemExit(
            "Brak pakietu 'hailo_sdk_client' (Hailo Dataflow Compiler).\n"
            "Uruchom ten skrypt w oficjalnym kontenerze/venv Hailo AI Software Suite (x86_64 Linux),\n"
            "podając gotowy plik ONNX i kalibrację NPY wyeksportowane przez scripts/hailo/train_refine_net.py."
        ) from exc

    calib_nchw = np.load(args.calib).astype(np.float32)  # [N, 10, 120, 160]
    calib_nhwc = np.transpose(calib_nchw, (0, 2, 3, 1))  # [N, 120, 160, 10] (układ DFC)

    runner = ClientRunner(hw_arch=args.hw_arch)
    print(f"[1/3] Parsowanie ONNX: {args.onnx} (arch={args.hw_arch})...")
    runner.translate_onnx_model(
        str(args.onnx),
        "pi_refinenet",
        net_input_shapes={"physics_features": [1, 10, 120, 160]},
    )

    alls_script = f"""
model_optimization_flavor(optimization_level={args.opt_level}, compression_level=0)
performance_param(compiler_optimization_level=max)
"""
    runner.load_model_script(alls_script)

    print(f"[2/3] Kwantyzacja INT8 z kalibracją {calib_nhwc.shape} (DEV-10 only)...")
    runner.optimize(calib_nhwc)

    print(f"[3/3] Kompilacja do {args.out}...")
    hef = runner.compile()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(hef)
    print(f"Gotowe! Zapisano {args.out} ({args.out.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
