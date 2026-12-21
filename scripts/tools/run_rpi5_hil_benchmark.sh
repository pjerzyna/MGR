#!/usr/bin/env bash
# Hardware-in-the-Loop (HIL) Real-Time Dataset Replay + Time-Series CPU%(t) / RAM(t) / PMIC Power(t) / Temp(t)
# Benchmark Suite for Raspberry Pi 5 (ARM64 Cortex-A76).
# Pure bash + Python 3 stdlib (zero external packages). Works on RPi 5 (with vcgencmd PMIC) and on PC x86.
set -euo pipefail

BIN="${HIL_BIN:-./cpp/build/hil_replay}"
OUT_DIR="${HIL_OUT_DIR:-rpi5_hil_logs}"
mkdir -p "$OUT_DIR"

if [[ ! -x "$BIN" ]]; then
  echo "Błąd: Brak binarki $BIN — najpierw skompiluj: cmake --build cpp/build -j4" >&2
  exit 1
fi

HAS_VCGENCMD=0
if command -v vcgencmd >/dev/null 2>&1; then
  HAS_VCGENCMD=1
fi

echo "================================================================================"
echo "  RASPBERRY PI 5 — HIL STREAMING + CPU(t)/RAM(t)/PMIC(t) + GENX320 (320x320)"
echo "================================================================================"
if [[ -r /proc/device-tree/model ]]; then
  echo "  Platforma : $(tr -d '\0' < /proc/device-tree/model)"
fi
echo "  Rdzenie   : $(nproc) | Governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
echo "  vcgencmd  : $([[ $HAS_VCGENCMD -eq 1 ]] && echo TAK || echo NIE)"
echo "  Wyniki    : $OUT_DIR/"
echo "================================================================================"

sample_telemetry() {
  local out_file="$1"
  local duration_s="${2:-0}" # 0 = run until killed or target PID exits
  local target_pid="${3:-0}" # 0 = system-only (idle baseline)
  python3 - "$out_file" "$duration_s" "$target_pid" "$HAS_VCGENCMD" << 'PYEOF'
import json, os, re, signal, subprocess, sys, time

out_path = sys.argv[1]
dur_s = float(sys.argv[2])
target_pid = int(sys.argv[3])
has_vc = int(sys.argv[4]) == 1

stop = False
def handle_sig(_s, _f):
    global stop
    stop = True

signal.signal(signal.SIGTERM, handle_sig)
signal.signal(signal.SIGINT, handle_sig)

rx_a = re.compile(r'([A-Z0-9_]+)_A\s+current\(\d+\)=([\d.]+)A')
rx_v = re.compile(r'([A-Z0-9_]+)_V\s+volt\(\d+\)=([\d.]+)V')
rx_t = re.compile(r'temp=([\d.]+)')

clk_tck = float(os.sysconf("SC_CLK_TCK"))
n_cores = float(os.cpu_count() or 1)

def read_pid_cpu_ticks(pid):
    with open(f"/proc/{pid}/stat", "r") as f:
        s = f.read()
    rp = s.rfind(")")
    if rp < 0:
        return None
    fields = s[rp + 2:].split()
    # fields[0] = state (field 3); fields[11] = utime (field 14); fields[12] = stime (field 15)
    return int(fields[11]) + int(fields[12])

def read_pid_mem(pid):
    res = {}
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                res["rss_anon_mb"] = round(float(line.split()[1]) / 1024.0, 3)
            elif line.startswith("VmRSS:"):
                res["vm_rss_mb"] = round(float(line.split()[1]) / 1024.0, 3)
            elif line.startswith("Threads:"):
                res["threads_os"] = int(line.split()[1])
    return res

samples = []
t0 = time.monotonic()
prev_ticks = None
prev_t = None

# Wstępny odczyt tików PID, by pierwsza próbka po 0.5 s miała już dokładne CPU%(t)
if target_pid > 0:
    try:
        prev_ticks = read_pid_cpu_ticks(target_pid)
        prev_t = time.monotonic()
    except OSError:
        pass

while not stop:
    now = time.monotonic()
    if dur_s > 0 and (now - t0) >= dur_s:
        break

    rec = {"t": round(now - t0, 3)}

    if target_pid > 0:
        try:
            cur_ticks = read_pid_cpu_ticks(target_pid)
            mem = read_pid_mem(target_pid)
            rec.update(mem)
            if cur_ticks is not None and prev_ticks is not None and prev_t is not None:
                dt = now - prev_t
                if dt > 0.05:
                    cpu_cores = 100.0 * ((cur_ticks - prev_ticks) / clk_tck) / dt
                    rec["cpu_pct_cores"] = round(max(0.0, cpu_cores), 2)
                    rec["cpu_pct_soc"] = round(max(0.0, cpu_cores / n_cores), 2)
            prev_ticks = cur_ticks
            prev_t = now
        except OSError:
            # Proces zakończył się
            break

    if has_vc:
        try:
            pmic = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True, stderr=subprocess.DEVNULL)
            cur = {m.group(1): float(m.group(2)) for m in rx_a.finditer(pmic)}
            vol = {m.group(1): float(m.group(2)) for m in rx_v.finditer(pmic)}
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
        except Exception:
            pass
        try:
            tout = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, stderr=subprocess.DEVNULL)
            m = rx_t.search(tout)
            if m:
                rec["temp_c"] = float(m.group(1))
        except Exception:
            pass
        try:
            th = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, stderr=subprocess.DEVNULL).strip()
            rec["throttled"] = th.split("=")[-1]
        except Exception:
            pass

    samples.append(rec)
    # 2 Hz (co 0.5 s)
    for _ in range(5):
        if stop:
            break
        time.sleep(0.1)

def stats(key):
    vs = [s[key] for s in samples if key in s]
    if not vs:
        return {"mean": 0.0, "max": 0.0, "min": 0.0}
    return {"mean": round(sum(vs) / len(vs), 3), "max": round(max(vs), 3), "min": round(min(vs), 3)}

throttled_vals = sorted({s["throttled"] for s in samples if "throttled" in s})
summary = {
    "n_samples": len(samples),
    "pmic_w": stats("pmic_w"),
    "vdd_core_w": stats("vdd_core_w"),
    "ddr_w": stats("ddr_w"),
    "temp_c": stats("temp_c"),
    "ext5v_v": stats("ext5v_v"),
    "cpu_pct_cores": stats("cpu_pct_cores"),
    "cpu_pct_soc": stats("cpu_pct_soc"),
    "rss_anon_mb": stats("rss_anon_mb"),
    "vm_rss_mb": stats("vm_rss_mb"),
    "throttled_unique": throttled_vals,
    "samples": samples,
}
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
PYEOF
}

run_case() {
  local tag="$1"
  shift
  echo ""
  echo ">>> [$tag] $*"
  "$BIN" "$@" --quiet --json "$OUT_DIR/${tag}_hil.json" > "$OUT_DIR/${tag}.log" 2>&1 &
  local app_pid=$!
  sample_telemetry "$OUT_DIR/${tag}_telemetry.json" 0 "$app_pid" &
  local tel_pid=$!

  local rc=0
  wait "$app_pid" || rc=$?
  kill -TERM "$tel_pid" 2>/dev/null || true
  wait "$tel_pid" 2>/dev/null || true

  grep -E "HIL REAL-TIME|Profil|Wątki|Czas obliczeń|Latencja|Wydajność|Obciążenie|Pamięć RAM|Zdrowie|Online Auto-Sync" "$OUT_DIR/${tag}.log" || cat "$OUT_DIR/${tag}.log"
  if [[ $rc -ne 0 ]]; then
    echo "Błąd: $tag zakończył się kodem $rc" >&2
    exit "$rc"
  fi
  sleep 1.5
}

# Auto-detekcja ścieżek sekwencji (RPi 5: data/scene13_01 vs PC: data/npz_left_camera_imo/...)
resolve_seq() {
  local short="$1"
  local full="$2"
  if [[ -d "data/$short" ]]; then
    echo "data/$short"
  elif [[ -d "$full" ]]; then
    echo "$full"
  else
    echo "Błąd: Nie znaleziono sekwencji $short ani $full" >&2
    exit 2
  fi
}

SEQ_1301=$(resolve_seq "scene13_01" "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000")
SEQ_1403=$(resolve_seq "scene14_03" "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_03_000000")

# 0. Pomiar spoczynkowy PMIC (baseline idle 6 s)
if [[ $HAS_VCGENCMD -eq 1 ]]; then
  echo ""
  echo ">>> [idle_baseline] Pomiar spoczynkowy PMIC + temperatura (6 s)..."
  sample_telemetry "$OUT_DIR/idle_baseline_telemetry.json" 6 0
  python3 - "$OUT_DIR/idle_baseline_telemetry.json" << 'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(
    f"  IDLE PMIC: {d['pmic_w']['mean']:.2f} W "
    f"(VDD_CORE: {d['vdd_core_w']['mean']:.2f} W, DDR: {d['ddr_w']['mean']:.2f} W) | "
    f"Temp: {d['temp_c']['mean']:.1f} C | Throttled: {d['throttled_unique']}"
)
PYEOF
fi

# 1. Pełne VGA 640x480 — scene13_01 (najcięższa, ~5.7 Mev/s; 3 pętle ≈ 20 s dla 2T, 2 pętle ≈ 13 s dla 4T)
run_case "vga_s13_01_2t" "$SEQ_1301" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 2 --loops 3 --no-auto-lag-online
run_case "vga_s13_01_4t" "$SEQ_1301" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online

# 2. Pełne VGA 640x480 — scene14_03 (6-DoF, 2 pętle ≈ 11 s ciągłego 1x RT)
run_case "vga_s14_03_2t" "$SEQ_1403" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 2 --loops 2 --no-auto-lag-online
run_case "vga_s14_03_4t" "$SEQ_1403" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online

# 3. Prophesee GenX320 320x320 — realistyczna gęstość (genx320_crop, domyślne threads=2 + async Auto-Sync!)
run_case "genx320_crop_s13_01_2t" "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 3
run_case "genx320_crop_s14_03_2t" "$SEQ_1403" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 2
run_case "genx320_crop_s13_01_1t" "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 1 --loops 2 --no-auto-lag-online

# 4. Prophesee GenX320 320x320 — stress test (100% zdarzeń VGA 5.7 Mev/s wciśnięte w 320x320!)
run_case "genx320_scale_s13_01_2t" "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_scale --threads 2 --loops 2 --no-auto-lag-online

# 5. Zbiorcza tabela wyników (JSON z pełnymi szeregami czasowymi + stdout)
echo ""
echo "================================================================================"
echo "  ZBIORCZA TABELA HIL — RASPBERRY PI 5 (1.0x RT, MIPI 2 ms + IMU 1 kHz)"
echo "================================================================================"
python3 - "$OUT_DIR" << 'PYEOF'
import json, pathlib, sys

out_dir = pathlib.Path(sys.argv[1])
idle_p = out_dir / "idle_baseline_telemetry.json"
idle_data = json.loads(idle_p.read_text()) if idle_p.exists() else None
idle_w = idle_data["pmic_w"]["mean"] if idle_data else 0.0

cases = [
    "vga_s13_01_2t",
    "vga_s13_01_4t",
    "vga_s14_03_2t",
    "vga_s14_03_4t",
    "genx320_crop_s13_01_2t",
    "genx320_crop_s14_03_2t",
    "genx320_crop_s13_01_1t",
    "genx320_scale_s13_01_2t",
]

print(f"Idle PMIC baseline: {idle_w:.2f} W\n")
hdr = f"{'Case':24s} | {'Res':7s} | {'T':2s} | {'Stream':6s} | {'Comp ms':7s} | {'p95':5s} | {'E2E p50/p95':11s} | {'<=w%':5s} | {'CPU%':6s} | {'Heap MB':7s} | {'PMIC W (dW)':12s} | {'T[C]':4s} | {'Drop':4s} | {'Pts':3s}"
print(hdr)
print("-" * len(hdr))

summary_all = {"idle_pmic_w": idle_w, "idle_telemetry": idle_data, "cases": {}}
for tag in cases:
    hf = out_dir / f"{tag}_hil.json"
    if not hf.exists():
        continue
    h = json.loads(hf.read_text())
    tf = out_dir / f"{tag}_telemetry.json"
    t = json.loads(tf.read_text()) if tf.exists() else None
    pmic_str = "n/a"
    temp_str = "n/a"
    n_pts = t["n_samples"] if t else 0
    if t and t["pmic_w"]["mean"] > 0:
        w = t["pmic_w"]["mean"]
        dw = w - idle_w
        pmic_str = f"{w:4.2f} (+{dw:4.2f})"
        temp_str = f"{t['temp_c']['max']:4.1f}"
    print(
        f"{tag:24s} | {h['width']}x{h['height']} | {h['threads']}T | "
        f"{h['stream_mev_s']:4.2f}M  | {h['compute_ms']['mean']:7.2f} | {h['compute_ms']['p95']:5.2f} | "
        f"{h['e2e_ms']['p50']:5.1f}/{h['e2e_ms']['p95']:5.1f} | {h['within_wlen_pct_ss']:5.1f} | "
        f"{h['cpu']['pct_soc']:5.1f}% | {h['memory_mb']['peak_rss_anon']:7.2f} | "
        f"{pmic_str:12s} | {temp_str:4s} | {h['health']['events_dropped']:4d} | {n_pts:3d}"
    )
    summary_all["cases"][tag] = {"hil": h, "telemetry": t}

(out_dir / "rpi5_hil_summary.json").write_text(json.dumps(summary_all, indent=2))
print(f"\nZapisano zbiorczy raport (z szeregami czasowymi CPU/RAM/PMIC) -> {out_dir / 'rpi5_hil_summary.json'}")
PYEOF
