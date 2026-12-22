#!/usr/bin/env python3
"""Fizyczny benchmark wstępny na Raspberry Pi 5 + AI HAT+ (Hailo-8 26 TOPS) przed kompilacją DFC:
  1. Nasz docelowy model PI-RefineNet (ONNX: EVIMO2 VGA 120x160 oraz GenX320 80x80) na samym CPU ARM64 Cortex-A76
     (onnxruntime 1T / 2T / 4T) — mierzy realny czas inferencji, moc PMIC, CPU%, RAM oraz parytet ARM64 vs x86_64
     na 64 oknach Blind Hold-Out. Daje twarde porównanie CPU vs NPU do rozdziału o akceleracji!
  2. Fizyczny tor PCIe + krzem Hailo-8 (26 TOPS) na preinstalowanym modelu segmentacyjnym
     /usr/share/hailo-models/yolov5n_seg_h8.hef (5.3x cięższym obliczeniowo od PI-RefineNet VGA i 16x od GenX320):
     link PCIe Gen2/Gen3, `hailortcli benchmark`, latencja pojedynczej ramki batch=1 (InferVStreams UINT8),
     moc PMIC RPi 5, temperatura krzemu Hailo-8 i flagi `throttled`.

Uruchomienie na Raspberry Pi 5:
    python3 scripts/hailo/benchmark_rpi5_preliminary.py --out rpi5_preliminary_cpu_vs_hailo8.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Korzystamy ze wspólnych helperów telemetrii z benchmark_rpi5_hailo8.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_rpi5_hailo8 import (
    BackgroundTelemetry,
    _cell_metrics,
    _latency_stats,
    collect_hw_info,
    read_hailo_chip_temp,
    read_proc_rss_anon_mb,
    run_hailortcli_benchmark,
)


def benchmark_onnx_cpu(
    label: str,
    onnx_path: Path,
    parity_pack: Optional[Path],
    threads_list: List[int],
    warmup: int = 10,
    n_iters: int = 80,
) -> Dict[str, Any]:
    import onnxruntime as ort

    print(f"\n================================================================================")
    print(f"  CPU ARM64 BENCHMARK [{label}]: {onnx_path.name} (ONNXRuntime {ort.__version__})")
    print(f"================================================================================")

    pack = np.load(parity_pack) if (parity_pack is not None and parity_pack.exists()) else None
    if pack is not None:
        x_pool = np.ascontiguousarray(pack["X_nchw"].astype(np.float32))  # [N, 10, H, W]
    else:
        sess_tmp = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        shp = [int(d) for d in sess_tmp.get_inputs()[0].shape]
        x_pool = np.ascontiguousarray(np.random.default_rng(42).uniform(0, 1, size=(8, *shp[1:])).astype(np.float32))

    n_pool = x_pool.shape[0]
    n_cores = float(os.cpu_count() or 4)
    out: Dict[str, Any] = {
        "label": label,
        "onnx_path": str(onnx_path),
        "onnxruntime_version": ort.__version__,
        "input_shape_nchw": list(x_pool.shape[1:]),
        "by_threads": {},
    }

    parity_checked = False
    for nt in threads_list:
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(nt)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        for i in range(warmup):
            _ = sess.run([out_name], {in_name: x_pool[i % n_pool : (i % n_pool) + 1]})

        tel = BackgroundTelemetry(interval_s=0.25)
        times_ms: List[float] = []
        tel.start()
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        t_wall0 = time.perf_counter()
        for i in range(n_iters):
            idx = i % n_pool
            t0 = time.perf_counter()
            _ = sess.run([out_name], {in_name: x_pool[idx : idx + 1]})
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
        t_wall = time.perf_counter() - t_wall0
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        tel_sum = tel.stop()

        cpu_cores_pct = 100.0 * ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(t_wall, 1e-6)
        st = _latency_stats(times_ms)
        out["by_threads"][f"{nt}T"] = {
            "threads": nt,
            "latency": st,
            "host_cpu_pct_cores": round(cpu_cores_pct, 2),
            "host_cpu_pct_soc": round(cpu_cores_pct / n_cores, 2),
            "host_rss_anon_mb": read_proc_rss_anon_mb(),
            "telemetry_during_load": tel_sum,
        }
        pmic_m = tel_sum.get("pmic_w", {}).get("mean", "n/a")
        temp_m = tel_sum.get("temp_c", {}).get("max", "n/a")
        print(
            f"  [{nt}T] śr. {st['mean_ms']:6.2f} ms (p50={st['p50_ms']:5.2f}, p95={st['p95_ms']:5.2f}, max={st['max_ms']:5.2f} ms) "
            f"| {st['fps_single_frame']:5.1f} FPS | CPU={cpu_cores_pct/n_cores:4.1f}% SoC | PMIC={pmic_m} W | Tmax={temp_m} C"
        )

        # Raz weryfikujemy parytet ARM64 vs x86_64 na wszystkich 64 oknach Blind Hold-Out
        if not parity_checked and pack is not None:
            ref_prob = pack["ref_prob_onnx"].astype(np.float32)
            y_all = pack["Y_all"].astype(np.uint8)
            thr = float(pack["thr"])
            arm_prob = np.empty_like(ref_prob)
            for i in range(n_pool):
                arm_prob[i] = sess.run([out_name], {in_name: x_pool[i : i + 1]})[0][0, 0]
            diff = np.abs(arm_prob - ref_prob)
            out["arm64_vs_x86_parity"] = {
                "n_windows": int(n_pool),
                "mae": round(float(diff.mean()), 8),
                "max_abs_diff": round(float(diff.max()), 8),
                "binary_mask_agreement_pct": round(float(((arm_prob >= thr) == (ref_prob >= thr)).mean() * 100.0), 4),
                "cell_metrics_arm64": _cell_metrics(arm_prob >= thr, y_all > 0),
            }
            print(
                f"        Parytet ARM64 vs x86_64 ({n_pool} Hold-Out): max_diff={diff.max():.2e} | "
                f"agree={out['arm64_vs_x86_parity']['binary_mask_agreement_pct']:.2f}% | "
                f"cell-F1={out['arm64_vs_x86_parity']['cell_metrics_arm64']['f1_pct']:.2f}%"
            )
            parity_checked = True

    return out


def benchmark_precompiled_hailo8(hef_path: Path, warmup: int = 30, n_iters: int = 300, cli_seconds: int = 8) -> Dict[str, Any]:
    from hailo_platform import (
        ConfigureParams,
        FormatType,
        HEF,
        HailoStreamInterface,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
        VDevice,
    )

    print(f"\n================================================================================")
    print(f"  HAILO-8 (26 TOPS) FIZYCZNY TEST TORU PCIe+NPU: {hef_path.name} ({hef_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  (Uwaga: model referencyjny z /usr/share/hailo-models/ — górna granica latencji przed kompilacją DFC)")
    print(f"================================================================================")

    res: Dict[str, Any] = {
        "role": "reference_precompiled_h8_model",
        "hef_path": str(hef_path),
        "hef_size_mb": round(hef_path.stat().st_size / 1e6, 2),
    }

    hef = HEF(str(hef_path))
    in_infos = hef.get_input_vstream_infos()
    out_infos = hef.get_output_vstream_infos()
    res["inputs"] = [{"name": i.name, "shape": [int(x) for x in i.shape]} for i in in_infos]
    res["outputs"] = [{"name": o.name, "shape": [int(x) for x in o.shape]} for o in out_infos]
    print(f"  Wejścia : {res['inputs']}")
    print(f"  Wyjścia : {len(out_infos)} strumieni")

    print(f"  [1/2] Uruchamiam `hailortcli benchmark` ({cli_seconds} s)...")
    cli_res = run_hailortcli_benchmark(hef_path, time_to_run=cli_seconds)
    res["hailortcli_benchmark"] = cli_res
    for line in cli_res.get("stdout", "").splitlines():
        if any(k in line for k in ("FPS", "Latency", "Power", "Run", "Summary", "Network")):
            print(f"        {line}")

    temp_before = read_hailo_chip_temp()
    in_name = in_infos[0].name
    in_shape = tuple(int(x) for x in in_infos[0].shape)
    in_is_u16 = "UINT16" in str(in_infos[0].format.type)
    in_dtype = np.uint16 if in_is_u16 else np.uint8
    dummy_in = np.ascontiguousarray(np.random.default_rng(42).integers(0, 255, size=(1, *in_shape), dtype=in_dtype))
    n_cores = float(os.cpu_count() or 4)

    print(f"  [2/2] Pomiar pojedynczej ramki batch=1 [InferVStreams AUTO quantized DMA] ({warmup} warmup + {n_iters} ramek)...")
    with VDevice() as target:
        cfg = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
        ng = target.configure(hef, cfg)[0]
        ng_params = ng.create_params()
        in_p = InputVStreamParams.make(ng, quantized=True, format_type=FormatType.AUTO)
        out_p = OutputVStreamParams.make(ng, quantized=True, format_type=FormatType.AUTO)

        tel = BackgroundTelemetry(interval_s=0.25)
        lat_ms: List[float] = []
        with InferVStreams(ng, in_p, out_p) as pipe:
            with ng.activate(ng_params):
                for _ in range(warmup):
                    _ = pipe.infer({in_name: dummy_in})

                tel.start()
                ru0 = resource.getrusage(resource.RUSAGE_SELF)
                t_wall0 = time.perf_counter()
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    _ = pipe.infer({in_name: dummy_in})
                    t1 = time.perf_counter()
                    lat_ms.append((t1 - t0) * 1000.0)
                t_wall = time.perf_counter() - t_wall0
                ru1 = resource.getrusage(resource.RUSAGE_SELF)
                tel_sum = tel.stop()

    temp_after = read_hailo_chip_temp()
    cpu_cores_pct = 100.0 * ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(t_wall, 1e-6)
    st = _latency_stats(lat_ms)
    res["single_frame_uint8"] = {
        "latency": st,
        "host_cpu_pct_cores": round(cpu_cores_pct, 2),
        "host_cpu_pct_soc": round(cpu_cores_pct / n_cores, 2),
        "telemetry_during_load": tel_sum,
    }
    res["hailo_chip_temp_c"] = {"before": temp_before, "after": temp_after}

    print(
        f"  >>> WYNIK Hailo-8 [{hef_path.name}]:\n"
        f"      batch=1 UINT8 : śr. {st['mean_ms']:.3f} ms (p50={st['p50_ms']:.3f}, p95={st['p95_ms']:.3f}, max={st['max_ms']:.3f} ms) "
        f"| {st['fps_single_frame']:.1f} FPS | Host CPU={cpu_cores_pct/n_cores:.1f}% SoC\n"
        f"      PMIC RPi 5    : {tel_sum.get('pmic_w', {}).get('mean', 'n/a')} W | "
        f"SoC Temp={tel_sum.get('temp_c', {}).get('max', 'n/a')} C | "
        f"Hailo-8 Temp={temp_after['mean_c'] if temp_after else 'n/a'} C | "
        f"Throttled={tel_sum.get('throttled_unique', ['n/a'])}"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Wstępny fizyczny benchmark RPi 5: PI-RefineNet CPU vs tor Hailo-8")
    ap.add_argument("--onnx-vga", type=Path, default=Path("models/pi_refinenet_dev10_hailo.onnx"))
    ap.add_argument("--parity-vga", type=Path, default=Path("data_cache/hailo_parity_holdout_64.npz"))
    ap.add_argument("--onnx-genx320", type=Path, default=Path("models/pi_refinenet_genx320_hailo.onnx"))
    ap.add_argument("--parity-genx320", type=Path, default=Path("data_cache/hailo_parity_genx320_64.npz"))
    ap.add_argument("--ref-hef", type=Path, default=Path("/usr/share/hailo-models/yolov5n_seg_h8.hef"))
    ap.add_argument("--cpu-iters", type=int, default=80)
    ap.add_argument("--hailo-iters", type=int, default=300)
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=Path("rpi5_preliminary_cpu_vs_hailo8.json"))
    args = ap.parse_args()

    hw = collect_hw_info()
    print("================================================================================")
    print("  RASPBERRY PI 5 + AI HAT+ (HAILO-8) — BENCHMARK FIZYCZNY CPU vs TOR NPU")
    print("================================================================================")
    print(f"  Platforma : {hw.get('platform', 'n/a')} | Governor: {hw.get('cpu_governor', 'n/a')}")
    print(f"  HailoRT   : {hw.get('hailort_version', 'n/a')}")
    print(f"  PCIe      : {hw.get('lspci_hailo', 'brak')} -> {hw.get('pcie_link', 'n/a')}")

    print(f"\n>>> Pomiar spoczynkowy RPi 5 PMIC + temp. Hailo-8 ({args.idle_s:.0f} s)...")
    idle_hailo_t = read_hailo_chip_temp()
    tel_idle = BackgroundTelemetry(interval_s=0.25)
    tel_idle.start()
    time.sleep(args.idle_s)
    idle_sum = tel_idle.stop()
    idle_sum["hailo_chip_temp_c"] = idle_hailo_t
    print(
        f"    IDLE PMIC: {idle_sum.get('pmic_w', {}).get('mean', 'n/a')} W | "
        f"RPi5 SoC: {idle_sum.get('temp_c', {}).get('mean', 'n/a')} C | "
        f"Hailo-8: {idle_hailo_t['mean_c'] if idle_hailo_t else 'n/a'} C | "
        f"Throttled: {idle_sum.get('throttled_unique', ['n/a'])}"
    )

    cpu_results: Dict[str, Any] = {}
    has_ort = False
    try:
        import onnxruntime  # noqa: F401

        has_ort = True
    except ImportError:
        print("\n[INFO] Brak pakietu `onnxruntime` w aktywnym Pythonie — pomijam benchmark CPU ONNX.")
        print("       (Aby zmierzyć też PI-RefineNet na CPU RPi 5, utwórz venv z onnxruntime i uruchom ponownie.)")

    if has_ort:
        if args.onnx_vga.exists():
            cpu_results["pi_refinenet_vga_120x160"] = benchmark_onnx_cpu(
                label="PI-RefineNet EVIMO2 VGA 120x160 (0.667 GMAC)",
                onnx_path=args.onnx_vga,
                parity_pack=args.parity_vga,
                threads_list=[1, 2, 4],
                warmup=10,
                n_iters=args.cpu_iters,
            )
        if args.onnx_genx320.exists():
            cpu_results["pi_refinenet_genx320_80x80"] = benchmark_onnx_cpu(
                label="PI-RefineNet GenX320 80x80 (0.222 GMAC)",
                onnx_path=args.onnx_genx320,
                parity_pack=args.parity_genx320,
                threads_list=[1, 2, 4],
                warmup=10,
                n_iters=args.cpu_iters,
            )

    hailo_results: Dict[str, Any] = {}
    try:
        import hailo_platform  # noqa: F401

        if args.ref_hef.exists():
            hailo_results["yolov5n_seg_h8_ref"] = benchmark_precompiled_hailo8(
                hef_path=args.ref_hef,
                warmup=30,
                n_iters=args.hailo_iters,
                cli_seconds=8,
            )
        else:
            print(f"\n[INFO] Brak referencyjnego {args.ref_hef}.")
    except ImportError:
        print("\n[INFO] Brak modułu `hailo_platform` w tym środowisku Pythona.")

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "idle_baseline": idle_sum,
        "cpu_onnx_benchmarks": cpu_results,
        "hailo8_reference_benchmarks": hailo_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nZapisano raport do: {args.out}")


if __name__ == "__main__":
    main()
