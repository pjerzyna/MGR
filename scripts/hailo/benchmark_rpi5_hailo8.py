#!/usr/bin/env python3
"""Fizyczny benchmark akceleratora Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS) dla PI-RefineNet (.hef).

Uruchamiany bezpośrednio na Raspberry Pi 5 z zainstalowanym pakietem `hailo-all` (wymaga wyłącznie
`numpy` + `hailo_platform` + `hailortcli` + `vcgencmd` — ZERO PyTorch / ONNXRuntime na RPi 5!).

Mierzy:
  1. Identyfikację sprzętu: `hailortcli fw-control identify`, link PCIe (`lspci`), temp. RPi 5 i Hailo-8.
  2. Spoczynkowy baseline (5 s): moc PMIC RPi 5 [W], temp. SoC, flagi `throttled`, temp. Hailo-8.
  3. Oficjalny `hailortcli benchmark` (C++ HailoRT: maks. FPS, opóźnienie HW, opcjonalny czujnik mocy).
  4. Rzeczywistą latencję pojedynczej ramki (batch=1, 20 warmup + 500 ramek) w dwóch trybach:
     - `FLOAT32` API (`quantized=False, FormatType.FLOAT32`): pełna ścieżka NCHW->NHWC + kwantyzacja + PCIe DMA + NPU + dekwantyzacja.
     - `UINT8` API (`quantized=True, FormatType.UINT8`): bezpośredni bufor uint8 (odpowiednik C++17 `ImoPipeline` DMA).
  5. Dokładny parytet numeryczny FIZYCZNEGO krzemu Hailo-8 INT8 vs ONNX FP32 na 64 oknach Blind Hold-Out
     (`data_cache/hailo_parity_holdout_64.npz` / `hailo_parity_genx320_64.npz`):
     MAE, p95, max_diff, korelacja Pearsona r, zgodność maski binarnej @thr=0.35 oraz cell-F1 vs EVIMO2 GT!
  6. Telemetrię w tle podczas ciągłego obciążenia NPU: moc PMIC [W], CPU% procesu (`getrusage`), RAM (`RssAnon`), temp. i `throttled`.

Przykładowe użycie na Raspberry Pi 5:
    python3 scripts/hailo/benchmark_rpi5_hailo8.py \
        --hef models/pi_refinenet_dev10_hailo8.hef \
        --parity-pack data_cache/hailo_parity_holdout_64.npz \
        --hef-genx320 models/pi_refinenet_genx320_hailo8.hef \
        --parity-pack-genx320 data_cache/hailo_parity_genx320_64.npz \
        --out rpi5_hailo8_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RX_A = re.compile(r"([A-Z0-9_]+)_A\s+current\(\d+\)=([\d.]+)A")
RX_V = re.compile(r"([A-Z0-9_]+)_V\s+volt\(\d+\)=([\d.]+)V")
RX_T = re.compile(r"temp=([\d.]+)")


def _run_cmd(cmd: List[str], timeout: float = 30.0) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def read_rpi5_telemetry_once() -> Dict[str, Any]:
    """Jednorazowy odczyt PMIC [W], temperatury SoC i flag throttled (identyczny jak w run_rpi5_hil_benchmark.sh)."""
    rec: Dict[str, Any] = {}
    if shutil.which("vcgencmd") is None:
        return rec
    rc, out, _ = _run_cmd(["vcgencmd", "pmic_read_adc"], timeout=5.0)
    if rc == 0 and out:
        cur = {m.group(1): float(m.group(2)) for m in RX_A.finditer(out)}
        vol = {m.group(1): float(m.group(2)) for m in RX_V.finditer(out)}
        rails = {}
        tot_w = 0.0
        for k, i_a in cur.items():
            if k in vol:
                pw = i_a * vol[k]
                rails[k] = round(pw, 4)
                tot_w += pw
        rec["pmic_w"] = round(tot_w, 4)
        rec["vdd_core_w"] = round(rails.get("VDD_CORE", 0.0), 4)
        rec["ddr_w"] = round(rails.get("DDR_VDD2", 0.0) + rails.get("DDR_VDDQ", 0.0), 4)
        rec["ext5v_v"] = round(vol.get("EXT5V", 0.0), 4)
    rc, out, _ = _run_cmd(["vcgencmd", "measure_temp"], timeout=5.0)
    if rc == 0:
        m = RX_T.search(out)
        if m:
            rec["temp_c"] = float(m.group(1))
    rc, out, _ = _run_cmd(["vcgencmd", "get_throttled"], timeout=5.0)
    if rc == 0 and "=" in out:
        rec["throttled"] = out.split("=", 1)[1].strip()
    return rec


def read_proc_rss_anon_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return round(float(line.split()[1]) / 1024.0, 3)
    except OSError:
        pass
    return 0.0


def read_hailo_chip_temp() -> Optional[Dict[str, float]]:
    """Odczytuje temperaturę krzemu Hailo-8 (wywoływać poza aktywnym VDevice, by uniknąć konfliktu uchwytu)."""
    try:
        from hailo_platform import Device

        devs = Device.scan()
        if not devs:
            return None
        with Device(devs[0]) as dev:
            t = dev.control.get_chip_temperature()
            return {
                "ts0_c": round(float(t.ts0_temperature), 2),
                "ts1_c": round(float(t.ts1_temperature), 2),
                "mean_c": round(0.5 * (float(t.ts0_temperature) + float(t.ts1_temperature)), 2),
            }
    except Exception:
        return None


class BackgroundTelemetry:
    """Wątek próbkujący PMIC + temperaturę RPi 5 w trakcie obciążenia Hailo-8."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            rec = read_rpi5_telemetry_once()
            rec["t"] = round(time.monotonic() - t0, 3)
            self.samples.append(rec)
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return summarize_telemetry(self.samples)


def summarize_telemetry(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_samples": len(samples)}
    for key in ("pmic_w", "vdd_core_w", "ddr_w", "temp_c", "ext5v_v"):
        vals = [s[key] for s in samples if key in s]
        if vals:
            out[key] = {
                "mean": round(float(np.mean(vals)), 3),
                "min": round(float(np.min(vals)), 3),
                "max": round(float(np.max(vals)), 3),
            }
    th = sorted(set(s["throttled"] for s in samples if "throttled" in s))
    if th:
        out["throttled_unique"] = th
    return out


def collect_hw_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cpu_count": os.cpu_count(),
    }
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        info["platform"] = model_path.read_text(errors="ignore").replace("\x00", "").strip()
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        info["cpu_governor"] = gov_path.read_text().strip()

    rc, out, err = _run_cmd(["hailortcli", "fw-control", "identify"], timeout=10.0)
    info["hailort_identify_rc"] = rc
    info["hailort_identify"] = out if rc == 0 else err

    rc, out, _ = _run_cmd(["hailortcli", "--version"], timeout=5.0)
    if rc == 0:
        info["hailort_version"] = out

    rc, out, _ = _run_cmd(["bash", "-lc", "lspci | grep -i hailo || true"], timeout=5.0)
    if rc == 0 and out:
        info["lspci_hailo"] = out
        bdf = out.split()[0]
        # Odczyt z sysfs nie wymaga sudo i zawsze zwraca dokładną generację PCIe (np. 8.0 GT/s PCIe x1 = Gen3)
        pci_sys = Path("/sys/bus/pci/devices") / bdf
        if pci_sys.exists():
            spd = (pci_sys / "current_link_speed").read_text().strip() if (pci_sys / "current_link_speed").exists() else ""
            wid = (pci_sys / "current_link_width").read_text().strip() if (pci_sys / "current_link_width").exists() else ""
            if spd or wid:
                info["pcie_link"] = f"Speed {spd}, Width x{wid}"
        if "pcie_link" not in info:
            rc2, out2, _ = _run_cmd(["bash", "-lc", f"lspci -s {bdf} -vv 2>/dev/null | grep -E 'LnkCap:|LnkSta:' || true"], timeout=5.0)
            if rc2 == 0 and out2:
                info["pcie_link"] = out2

    return info


def run_hailortcli_benchmark(hef_path: Path, time_to_run: int = 8) -> Dict[str, Any]:
    """Uruchamia oficjalny benchmark C++ `hailortcli benchmark` (szczytowy FPS i opóźnienie HW)."""
    res: Dict[str, Any] = {}
    if shutil.which("hailortcli") is None:
        return {"error": "brak hailortcli w PATH"}

    cmd = ["hailortcli", "benchmark", str(hef_path), "--time-to-run", str(time_to_run)]
    rc, out, err = _run_cmd(cmd, timeout=float(time_to_run * 4 + 30))
    res["rc"] = rc
    res["stdout"] = out
    if err:
        res["stderr"] = err

    # Parsowanie kluczowych liczb z wyjścia hailortcli benchmark
    m_fps_hw = re.search(r"FPS\s*\(hw_only\)\s*=\s*([\d.]+)", out)
    m_fps_st = re.search(r"\(streaming\)\s*=\s*([\d.]+)", out)
    m_lat_hw = re.search(r"Latency\s*\(hw\)\s*=\s*([\d.]+)\s*ms", out)
    m_lat_ov = re.search(r"Overall\s+Latency\s*=\s*([\d.]+)\s*ms", out)
    m_pwr = re.search(r"Average\s+Power\s*=\s*([\d.]+)\s*W", out)
    if m_fps_hw:
        res["fps_hw_only"] = float(m_fps_hw.group(1))
    if m_fps_st:
        res["fps_streaming"] = float(m_fps_st.group(1))
    if m_lat_hw:
        res["latency_hw_ms"] = float(m_lat_hw.group(1))
    if m_lat_ov:
        res["latency_overall_ms"] = float(m_lat_ov.group(1))
    if m_pwr:
        res["hailo_chip_power_w"] = float(m_pwr.group(1))
    return res


def _latency_stats(times_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "fps_single_frame": round(float(1000.0 / max(np.mean(arr), 1e-9)), 2),
    }


def _cell_metrics(pred_b: np.ndarray, gt_b: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return {
        "f1_pct": round(100.0 * f1, 3),
        "precision_pct": round(100.0 * prec, 3),
        "recall_pct": round(100.0 * rec, 3),
        "cell_iou_pct": round(100.0 * iou, 3),
    }


def benchmark_single_hef(
    label: str,
    hef_path: Path,
    parity_pack: Optional[Path],
    warmup: int,
    n_iters: int,
    run_cli_bench: bool,
    cli_seconds: int,
) -> Dict[str, Any]:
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
    print(f"  BENCHMARK HAILO-8 [{label}]: {hef_path.name} ({hef_path.stat().st_size / 1024:.1f} KB)")
    print(f"================================================================================")

    result: Dict[str, Any] = {
        "label": label,
        "hef_path": str(hef_path),
        "hef_size_kb": round(hef_path.stat().st_size / 1024.0, 2),
    }

    hef = HEF(str(hef_path))
    in_infos = hef.get_input_vstream_infos()
    out_infos = hef.get_output_vstream_infos()
    in_info = in_infos[0]
    out_info = out_infos[0]
    in_name = in_info.name
    out_name = out_info.name
    in_shape = tuple(int(x) for x in in_info.shape)  # (H, W, C)
    out_shape = tuple(int(x) for x in out_info.shape)  # (H, W, 1)

    in_scale = float(in_info.quant_info.qp_scale)
    in_zp = float(in_info.quant_info.qp_zp)
    out_scale = float(out_info.quant_info.qp_scale)
    out_zp = float(out_info.quant_info.qp_zp)

    result["io_info"] = {
        "input_name": in_name,
        "input_shape_hwc": list(in_shape),
        "input_quant_scale": in_scale,
        "input_quant_zp": in_zp,
        "output_name": out_name,
        "output_shape_hwc": list(out_shape),
        "output_quant_scale": out_scale,
        "output_quant_zp": out_zp,
    }
    print(
        f"  Wejście : {in_name} {in_shape} (scale={in_scale:.6f}, zp={in_zp:.1f})\n"
        f"  Wyjście : {out_name} {out_shape} (scale={out_scale:.6f}, zp={out_zp:.1f})"
    )

    # 1. Oficjalny hailortcli benchmark (przed otwarciem VDevice, by nie blokować urządzenia)
    if run_cli_bench:
        print(f"  [1/4] Uruchamiam `hailortcli benchmark` ({cli_seconds} s)...")
        cli_res = run_hailortcli_benchmark(hef_path, time_to_run=cli_seconds)
        result["hailortcli_benchmark"] = cli_res
        if "fps_hw_only" in cli_res or "fps_streaming" in cli_res:
            print(
                f"        hailortcli: FPS(hw_only)={cli_res.get('fps_hw_only', 'n/a')}, "
                f"FPS(streaming)={cli_res.get('fps_streaming', 'n/a')}, "
                f"Lat(hw)={cli_res.get('latency_hw_ms', 'n/a')} ms, "
                f"Overall={cli_res.get('latency_overall_ms', 'n/a')} ms"
            )
        else:
            print(f"        hailortcli rc={cli_res.get('rc')} (szczegóły zapisane w JSON)")

    # Przygotuj realne tensory z paczki Hold-Out (albo syntetyczne jeśli brak paczki)
    pack_data = None
    if parity_pack is not None and parity_pack.exists():
        pack_data = np.load(parity_pack)
        x_nchw_f32 = pack_data["X_nchw"].astype(np.float32)  # [N, 10, H, W]
        x_nhwc_f32 = np.ascontiguousarray(np.transpose(x_nchw_f32, (0, 2, 3, 1)))  # [N, H, W, 10]
    else:
        rng = np.random.default_rng(42)
        x_nhwc_f32 = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(16, *in_shape)).astype(np.float32))

    assert x_nhwc_f32.shape[1:] == in_shape, f"Niezgodny kształt wejścia: pack={x_nhwc_f32.shape[1:]} vs hef={in_shape}"
    in_is_u16 = "UINT16" in str(in_info.format.type)
    in_max_q = 65535 if in_is_u16 else 255
    in_dtype = np.uint16 if in_is_u16 else np.uint8
    x_nhwc_u8 = np.ascontiguousarray(
        np.clip(np.round(x_nhwc_f32 / max(in_scale, 1e-12) + in_zp), 0, in_max_q).astype(in_dtype)
    )

    temp_before = read_hailo_chip_temp()

    with VDevice() as target:
        cfg = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
        network_group = target.configure(hef, cfg)[0]
        ng_params = network_group.create_params()

        # 2. Tryb FLOAT32 (wygodny API Python/C++ z automatyczną kwantyzacją/dekwantyzacją HailoRT)
        print(f"  [2/4] Pomiar pojedynczej ramki batch=1 [FLOAT32 API] ({warmup} warmup + {n_iters} ramek)...")
        in_p_f32 = InputVStreamParams.make(network_group, quantized=False, format_type=FormatType.FLOAT32)
        out_p_f32 = OutputVStreamParams.make(network_group, quantized=False, format_type=FormatType.FLOAT32)

        tel_f32 = BackgroundTelemetry(interval_s=0.2)
        lat_f32_infer_ms: List[float] = []
        lat_f32_full_ms: List[float] = []  # z transpozycją NCHW -> NHWC jak z C++/Python
        n_pool = x_nhwc_f32.shape[0]
        x_nchw_pool = np.ascontiguousarray(np.transpose(x_nhwc_f32, (0, 3, 1, 2)))

        with InferVStreams(network_group, in_p_f32, out_p_f32) as pipe:
            with network_group.activate(ng_params):
                for i in range(warmup):
                    _ = pipe.infer({in_name: x_nhwc_f32[i % n_pool : (i % n_pool) + 1]})

                tel_f32.start()
                ru0 = resource.getrusage(resource.RUSAGE_SELF)
                t_wall0 = time.perf_counter()
                for i in range(n_iters):
                    idx = i % n_pool
                    t0 = time.perf_counter()
                    # Pełna ścieżka z transpozycją [1, C, H, W] -> [1, H, W, C]
                    inp_nhwc = np.ascontiguousarray(np.transpose(x_nchw_pool[idx : idx + 1], (0, 2, 3, 1)))
                    t1 = time.perf_counter()
                    _ = pipe.infer({in_name: inp_nhwc})
                    t2 = time.perf_counter()
                    lat_f32_infer_ms.append((t2 - t1) * 1000.0)
                    lat_f32_full_ms.append((t2 - t0) * 1000.0)
                t_wall = time.perf_counter() - t_wall0
                ru1 = resource.getrusage(resource.RUSAGE_SELF)
                tel_f32_sum = tel_f32.stop()

                # 3. Dokładny parytet numeryczny na FIZYCZNYM krzemie Hailo-8 dla wszystkich 64 okien Blind Hold-Out
                parity_res: Optional[Dict[str, Any]] = None
                if pack_data is not None:
                    print(f"  [3/4] Weryfikacja parytetu FIZYCZNEGO krzemu Hailo-8 INT8 vs ONNX FP32 ({n_pool} okien Hold-Out)...")
                    ref_prob = pack_data["ref_prob_onnx"].astype(np.float32)  # [N, H, W]
                    y_all = pack_data["Y_all"].astype(np.uint8)
                    m2_mask = pack_data["m2_mask"].astype(np.uint8)
                    thr = float(pack_data["thr"])

                    hailo_prob = np.empty_like(ref_prob)
                    for i in range(n_pool):
                        y_out = pipe.infer({in_name: x_nhwc_f32[i : i + 1]})[out_name]
                        hailo_prob[i] = y_out[0, :, :, 0]

                    diff = np.abs(hailo_prob - ref_prob)
                    mae = float(diff.mean())
                    p95 = float(np.percentile(diff, 95))
                    max_d = float(diff.max())
                    corr = float(np.corrcoef(hailo_prob.ravel(), ref_prob.ravel())[0, 1])
                    agree_pct = float(((hailo_prob >= thr) == (ref_prob >= thr)).mean() * 100.0)

                    gt_b = y_all > 0
                    m_m2 = _cell_metrics(m2_mask > 0, gt_b)
                    m_onnx = _cell_metrics(ref_prob >= thr, gt_b)
                    m_hailo = _cell_metrics(hailo_prob >= thr, gt_b)

                    # Osobny test okien pustych P=0 (Zero-False-Alarm)
                    empty_idx = y_all.reshape(n_pool, -1).sum(axis=1) == 0
                    zfa_onnx = float(((ref_prob[empty_idx] >= thr).sum(axis=(1, 2)) == 0).mean() * 100.0) if np.any(empty_idx) else 0.0
                    zfa_hailo = float(((hailo_prob[empty_idx] >= thr).sum(axis=(1, 2)) == 0).mean() * 100.0) if np.any(empty_idx) else 0.0

                    parity_res = {
                        "n_windows": int(n_pool),
                        "n_empty_windows": int(np.sum(empty_idx)),
                        "thr": thr,
                        "mae_vs_onnx_fp32": round(mae, 6),
                        "p95_abs_diff_vs_onnx_fp32": round(p95, 6),
                        "max_abs_diff_vs_onnx_fp32": round(max_d, 6),
                        "pearson_r": round(corr, 6),
                        "binary_mask_agreement_pct": round(agree_pct, 4),
                        "cell_metrics_m2_baseline": m_m2,
                        "cell_metrics_onnx_fp32": m_onnx,
                        "cell_metrics_hailo8_silicon_int8": m_hailo,
                        "delta_cell_f1_silicon_vs_onnx_pp": round(m_hailo["f1_pct"] - m_onnx["f1_pct"], 3),
                        "empty_win_zero_fp_onnx_pct": round(zfa_onnx, 2),
                        "empty_win_zero_fp_hailo8_pct": round(zfa_hailo, 2),
                    }
                    print(
                        f"        Parytet krzemu: MAE={mae:.5f} | p95={p95:.5f} | r={corr:.5f} | "
                        f"Mask agree@{thr:.2f}={agree_pct:.2f}%\n"
                        f"        cell-F1 (64 Hold-Out): M2={m_m2['f1_pct']:.2f}% -> "
                        f"ONNX FP32={m_onnx['f1_pct']:.2f}% -> Hailo-8 INT8={m_hailo['f1_pct']:.2f}% "
                        f"(Δ={parity_res['delta_cell_f1_silicon_vs_onnx_pp']:+.3f} pp)"
                    )

        cpu_user = (ru1.ru_utime - ru0.ru_utime)
        cpu_sys = (ru1.ru_stime - ru0.ru_stime)
        cpu_cores_pct = 100.0 * (cpu_user + cpu_sys) / max(t_wall, 1e-6)
        n_cores = float(os.cpu_count() or 4)

        result["single_frame_float32"] = {
            "infer_only": _latency_stats(lat_f32_infer_ms),
            "with_nchw_to_nhwc": _latency_stats(lat_f32_full_ms),
            "host_cpu_pct_cores": round(cpu_cores_pct, 2),
            "host_cpu_pct_soc": round(cpu_cores_pct / n_cores, 2),
            "host_rss_anon_mb": read_proc_rss_anon_mb(),
            "telemetry_during_load": tel_f32_sum,
        }
        if parity_res is not None:
            result["silicon_parity_vs_onnx"] = parity_res

        # 4. Tryb natywny quantized (zero-copy DMA — maksymalna wydajność pod integrację C++17 `ImoPipeline`)
        print(f"  [4/4] Pomiar pojedynczej ramki batch=1 [AUTO quantized zero-copy API] ({warmup} warmup + {n_iters} ramek)...")
        in_p_u8 = InputVStreamParams.make(network_group, quantized=True, format_type=FormatType.AUTO)
        out_p_u8 = OutputVStreamParams.make(network_group, quantized=True, format_type=FormatType.AUTO)

        tel_u8 = BackgroundTelemetry(interval_s=0.2)
        lat_u8_ms: List[float] = []
        with InferVStreams(network_group, in_p_u8, out_p_u8) as pipe_u8:
            with network_group.activate(ng_params):
                for i in range(warmup):
                    _ = pipe_u8.infer({in_name: x_nhwc_u8[i % n_pool : (i % n_pool) + 1]})

                tel_u8.start()
                ru0 = resource.getrusage(resource.RUSAGE_SELF)
                t_wall0 = time.perf_counter()
                for i in range(n_iters):
                    idx = i % n_pool
                    t0 = time.perf_counter()
                    _ = pipe_u8.infer({in_name: x_nhwc_u8[idx : idx + 1]})
                    t1 = time.perf_counter()
                    lat_u8_ms.append((t1 - t0) * 1000.0)
                t_wall = time.perf_counter() - t_wall0
                ru1 = resource.getrusage(resource.RUSAGE_SELF)
                tel_u8_sum = tel_u8.stop()

        cpu_cores_u8 = 100.0 * ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(t_wall, 1e-6)
        result["single_frame_uint8"] = {
            "infer_only": _latency_stats(lat_u8_ms),
            "host_cpu_pct_cores": round(cpu_cores_u8, 2),
            "host_cpu_pct_soc": round(cpu_cores_u8 / n_cores, 2),
            "host_rss_anon_mb": read_proc_rss_anon_mb(),
            "telemetry_during_load": tel_u8_sum,
        }

    temp_after = read_hailo_chip_temp()
    result["hailo_chip_temp_c"] = {"before": temp_before, "after": temp_after}

    f32_st = result["single_frame_float32"]["infer_only"]
    u8_st = result["single_frame_uint8"]["infer_only"]
    print(
        f"  >>> WYNIK [{label}]:\n"
        f"      FLOAT32 batch=1 : śr. {f32_st['mean_ms']:.3f} ms (p50={f32_st['p50_ms']:.3f}, p95={f32_st['p95_ms']:.3f}, max={f32_st['max_ms']:.3f} ms) | {f32_st['fps_single_frame']:.1f} FPS | Host CPU={result['single_frame_float32']['host_cpu_pct_soc']:.1f}% SoC\n"
        f"      UINT8   batch=1 : śr. {u8_st['mean_ms']:.3f} ms (p50={u8_st['p50_ms']:.3f}, p95={u8_st['p95_ms']:.3f}, max={u8_st['max_ms']:.3f} ms) | {u8_st['fps_single_frame']:.1f} FPS | Host CPU={result['single_frame_uint8']['host_cpu_pct_soc']:.1f}% SoC\n"
        f"      PMIC RPi 5 (load): {tel_u8_sum.get('pmic_w', {}).get('mean', 'n/a')} W | SoC Temp={tel_u8_sum.get('temp_c', {}).get('max', 'n/a')} C | Hailo-8 Temp={temp_after['mean_c'] if temp_after else 'n/a'} C"
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Fizyczny benchmark Raspberry Pi AI HAT+ (Hailo-8) dla PI-RefineNet")
    ap.add_argument("--hef", type=Path, default=Path("models/pi_refinenet_dev10_hailo8.hef"))
    ap.add_argument("--parity-pack", type=Path, default=Path("data_cache/hailo_parity_holdout_64.npz"))
    ap.add_argument("--hef-genx320", type=Path, default=Path("models/pi_refinenet_genx320_hailo8.hef"))
    ap.add_argument("--parity-pack-genx320", type=Path, default=Path("data_cache/hailo_parity_genx320_64.npz"))
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--cli-seconds", type=int, default=8)
    ap.add_argument("--skip-cli", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("rpi5_hailo8_benchmark.json"))
    args = ap.parse_args()

    try:
        import hailo_platform  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Brak modułu Python `hailo_platform`!\n"
            "Zainstaluj oficjalny stos Raspberry Pi AI HAT+ na RPi 5:\n"
            "  sudo apt update && sudo apt install -y hailo-all && sudo reboot"
        ) from exc

    hw = collect_hw_info()
    print("================================================================================")
    print("  RASPBERRY PI 5 + AI HAT+ (HAILO-8 26 TOPS) — FIZYCZNY BENCHMARK PI-REFINENET")
    print("================================================================================")
    print(f"  Platforma : {hw.get('platform', 'n/a')} | Governor: {hw.get('cpu_governor', 'n/a')}")
    print(f"  HailoRT   : {hw.get('hailort_version', 'n/a')}")
    print(f"  PCIe      : {hw.get('lspci_hailo', 'brak!')}")
    if "pcie_link" in hw:
        for line in hw["pcie_link"].splitlines():
            print(f"              {line.strip()}")

    # Spoczynkowy baseline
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

    benchmarks: Dict[str, Any] = {}
    if args.hef.exists():
        benchmarks["evimo2_vga_120x160"] = benchmark_single_hef(
            label="EVIMO2 VGA 120x160",
            hef_path=args.hef,
            parity_pack=args.parity_pack if args.parity_pack.exists() else None,
            warmup=args.warmup,
            n_iters=args.iters,
            run_cli_bench=not args.skip_cli,
            cli_seconds=args.cli_seconds,
        )
    else:
        print(f"Ostrzeżenie: brak pliku {args.hef} — pomijam benchmark VGA.")

    if args.hef_genx320.exists():
        benchmarks["genx320_80x80"] = benchmark_single_hef(
            label="GenX320 MIPI 80x80",
            hef_path=args.hef_genx320,
            parity_pack=args.parity_pack_genx320 if args.parity_pack_genx320.exists() else None,
            warmup=args.warmup,
            n_iters=args.iters,
            run_cli_bench=not args.skip_cli,
            cli_seconds=args.cli_seconds,
        )

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "idle_baseline": idle_sum,
        "benchmarks": benchmarks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nZapisano pełny raport fizyczny do: {args.out}")


if __name__ == "__main__":
    main()
