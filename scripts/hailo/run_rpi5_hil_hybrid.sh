#!/usr/bin/env bash
# Łączny fizyczny benchmark HIL 1.0x RT w JEDNYM procesie C++17:
#   ImoPipeline (M1+M2+M3 na CPU ARM64) + PI-RefineNet (Hailo-8 26 TOPS via libhailort C++ DMA)
# Porównuje bezpośrednio 0 NN (CPU) vs CPU + Hailo-8 (.hef) z jednoczesną telemetrią PMIC / CPU% / RAM / Temp / Hailo-8 Temp.
set -euo pipefail

BIN="${HIL_BIN:-./cpp/build/hil_replay}"
OUT_DIR="${HIL_OUT_DIR:-rpi5_hil_hybrid_logs}"
HEF_VGA="${HEF_VGA:-models/pi_refinenet_dev10_hailo8.hef}"
HEF_GENX="${HEF_GENX:-models/pi_refinenet_genx320_hailo8.hef}"
mkdir -p "$OUT_DIR"

if [[ ! -x "$BIN" ]]; then
  echo "Błąd: Brak binarki $BIN — najpierw skompiluj: cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DEVIMO2_NATIVE_ARCH=ON && cmake --build cpp/build -j4" >&2
  exit 1
fi

HAS_VCGENCMD=0
if command -v vcgencmd >/dev/null 2>&1; then
  HAS_VCGENCMD=1
fi

echo "================================================================================"
echo "  RASPBERRY PI 5 + AI HAT+ (HAILO-8) — ŁĄCZNY BENCHMARK HIL 1.0x RT (C++17 + NPU)"
echo "================================================================================"
if [[ -r /proc/device-tree/model ]]; then
  echo "  Platforma : $(tr -d '\0' < /proc/device-tree/model)"
fi
echo "  Rdzenie   : $(nproc) | Governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
echo "  HEF VGA   : $HEF_VGA"
echo "  HEF GenX  : $HEF_GENX"
echo "  Wyniki    : $OUT_DIR/"
echo "================================================================================"

read_hailo_temp() {
  python3 - << 'PYEOF' 2>/dev/null || echo "n/a"
try:
    from hailo_platform import Device
    devs = Device.scan()
    if devs:
        with Device(devs[0]) as d:
            t = d.control.get_chip_temperature()
            print(f"{0.5*(t.ts0_temperature + t.ts1_temperature):.2f}")
    else:
        print("n/a")
except Exception:
    print("n/a")
PYEOF
}

sample_telemetry() {
  local out_file="$1"
  local duration_s="${2:-0}"
  local target_pid="${3:-0}"
  exec python3 - "$out_file" "$duration_s" "$target_pid" "$HAS_VCGENCMD" << 'PYEOF'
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
    return int(fields[11]) + int(fields[12])

def read_pid_mem(pid):
    res = {}
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                res["rss_anon_mb"] = round(float(line.split()[1]) / 1024.0, 3)
            elif line.startswith("VmRSS:"):
                res["vm_rss_mb"] = round(float(line.split()[1]) / 1024.0, 3)
    return res

samples = []
t0 = time.monotonic()
prev_ticks, prev_t = None, None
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
            rec.update(read_pid_mem(target_pid))
            if cur_ticks is not None and prev_ticks is not None and prev_t is not None:
                dt = now - prev_t
                if dt > 0.05:
                    cc = 100.0 * ((cur_ticks - prev_ticks) / clk_tck) / dt
                    rec["cpu_pct_cores"] = round(max(0.0, cc), 2)
                    rec["cpu_pct_soc"] = round(max(0.0, cc / n_cores), 2)
            prev_ticks, prev_t = cur_ticks, now
        except OSError:
            break
    if has_vc:
        try:
            pmic = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True, stderr=subprocess.DEVNULL)
            cur = {m.group(1): float(m.group(2)) for m in rx_a.finditer(pmic)}
            vol = {m.group(1): float(m.group(2)) for m in rx_v.finditer(pmic)}
            tot_w = sum(i_a * vol[k] for k, i_a in cur.items() if k in vol)
            rec["pmic_w"] = round(tot_w, 4)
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
            if "=" in th:
                rec["throttled"] = th.split("=", 1)[1]
        except Exception:
            pass
    samples.append(rec)
    time.sleep(0.5)

def stats(key):
    vs = [s[key] for s in samples if key in s]
    if not vs:
        return None
    return {"mean": round(sum(vs) / len(vs), 3), "max": round(max(vs), 3), "min": round(min(vs), 3)}

summary = {
    "n_samples": len(samples),
    "pmic_w": stats("pmic_w"),
    "temp_c": stats("temp_c"),
    "cpu_pct_soc": stats("cpu_pct_soc"),
    "rss_anon_mb": stats("rss_anon_mb"),
    "throttled_unique": sorted({s["throttled"] for s in samples if "throttled" in s}),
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
  local h8_before
  h8_before=$(read_hailo_temp)
  "$BIN" "$@" --quiet --json "$OUT_DIR/${tag}_hil.json" > "$OUT_DIR/${tag}.log" 2>&1 &
  local app_pid=$!
  sample_telemetry "$OUT_DIR/${tag}_telemetry.json" 0 "$app_pid" &
  local tel_pid=$!

  local rc=0
  wait "$app_pid" || rc=$?
  kill -TERM "$tel_pid" 2>/dev/null || true
  wait "$tel_pid" 2>/dev/null || true
  local h8_after
  h8_after=$(read_hailo_temp)

  if [[ ! -f "$OUT_DIR/${tag}_telemetry.json" ]]; then
    echo '{"n_samples": 0}' > "$OUT_DIR/${tag}_telemetry.json"
  fi
  python3 - "$OUT_DIR/${tag}_telemetry.json" "$h8_before" "$h8_after" << 'PYEOF'
import json, sys
p, tb, ta = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(p))
d["hailo_temp_c"] = {"before": tb, "after": ta}
json.dump(d, open(p, "w"), indent=2)
PYEOF

  grep -E "PODSUMOWANIE|Akcelerator|Czas obliczeń|Rozbicie|Latencja|Wydajność|Obciążenie|Pamięć RAM|Zdrowie" "$OUT_DIR/${tag}.log" || cat "$OUT_DIR/${tag}.log"
  echo "  Temp. krzemu Hailo-8     : przed=${h8_before} C -> po=${h8_after} C"
  if [[ $rc -ne 0 ]]; then
    echo "Błąd: $tag zakończył się kodem $rc — ostatnie linie logu:" >&2
    tail -n 30 "$OUT_DIR/${tag}.log" >&2
    exit "$rc"
  fi
  sleep 1.5
}

resolve_seq() {
  if [[ -d "data/$1" ]]; then echo "data/$1"
  elif [[ -d "$2" ]]; then echo "$2"
  else echo "Błąd: Brak sekwencji $1" >&2; exit 2; fi
}

SEQ_1301=$(resolve_seq "scene13_01" "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000")
SEQ_1403=$(resolve_seq "scene14_03" "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_03_000000")

# 0. Idle baseline (w podpowłoce, bo sample_telemetry używa exec python3)
echo ""
echo ">>> [idle_baseline] Pomiar spoczynkowy PMIC + temperatura (5 s)..."
( sample_telemetry "$OUT_DIR/idle_baseline_telemetry.json" 5 0 )

# 1. GenX320 320x320 (2T) — 0 NN vs CPU 2T + Hailo-8 (80x80)
run_case "genx320_s13_01_2t_0nn"   "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 3
run_case "genx320_s13_01_2t_hailo" "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 3 --hailo-hef "$HEF_GENX"
run_case "genx320_s14_03_2t_0nn"   "$SEQ_1403" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 2
run_case "genx320_s14_03_2t_hailo" "$SEQ_1403" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 2 --loops 2 --hailo-hef "$HEF_GENX"
run_case "genx320_s13_01_1t_hailo" "$SEQ_1301" --config configs/rpi5_genx320_mipi.json --profile genx320_crop --threads 1 --loops 2 --no-auto-lag-online --hailo-hef "$HEF_GENX"

# 2. Pełne VGA 640x480 (4T) — 0 NN vs CPU 4T + Hailo-8 (120x160): 67 Hz (dt_min=15ms) oraz 50 Hz (dt_min=20ms)
run_case "vga_s13_01_4t_0nn"       "$SEQ_1301" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online
run_case "vga_s13_01_4t_hailo"     "$SEQ_1301" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online --hailo-hef "$HEF_VGA"
run_case "vga_s13_01_4t_hailo_50hz" "$SEQ_1301" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online --dt-min-ms 20.0 --hailo-hef "$HEF_VGA"
run_case "vga_s14_03_4t_hailo"     "$SEQ_1403" --config configs/evimo2_prophesee_gen3.json --profile vga --threads 4 --loops 2 --no-auto-lag-online --hailo-hef "$HEF_VGA"

# 3. Zbiorcze podsumowanie JSON + tabela
python3 - "$OUT_DIR" << 'PYEOF'
import glob, json, os, sys
out_dir = sys.argv[1]
idle = json.load(open(os.path.join(out_dir, "idle_baseline_telemetry.json"))) if os.path.exists(os.path.join(out_dir, "idle_baseline_telemetry.json")) else {}
idle_w = (idle.get("pmic_w") or {}).get("mean")
cases = []
for p in sorted(glob.glob(os.path.join(out_dir, "*_hil.json"))):
    tag = os.path.basename(p).replace("_hil.json", "")
    hil = json.load(open(p))
    tel_p = os.path.join(out_dir, f"{tag}_telemetry.json")
    tel = json.load(open(tel_p)) if os.path.exists(tel_p) else {}
    cases.append({"case": tag, "hil": hil, "telemetry": tel})

summary = {"idle_baseline": idle, "cases": cases}
out_sum = os.path.join(out_dir, "rpi5_hil_hybrid_summary.json")
json.dump(summary, open(out_sum, "w"), indent=2)

print("\n" + "=" * 144)
print("  ZBIORCZA TABELA HIL 1.0x RT — JEDEN PROCES C++17 (CPU 0 NN vs CPU + HAILO-8 NPU)")
print("=" * 144)
if idle_w is not None:
    print(f"Idle PMIC SoC: {idle_w:.2f} W")
print(f"{'Case':<26} | {'Res':<7} | {'T':<2} | {'Mode':<6} | {'Comp ms':>7} | {'Hailo':>6} | {'E2E p50/p95':>11} | {'<=w%':>5} | {'CPU%':>5} | {'Heap':>6} | {'PMIC W':>6} | {'T_SoC/H8':>11} | {'Drop':>4}")
print("-" * 144)
for c in cases:
    h, t = c["hil"], c["telemetry"]
    mode = "HAILO8" if h.get("hailo", {}).get("enabled") else "0 NN"
    comp = h["compute_ms"]["mean"]
    h_ms = h["stages_ms"].get("hailo", 0.0)
    e50, e95 = h["e2e_ms"]["p50"], h["e2e_ms"]["p95"]
    wp = h["within_wlen_pct_ss"]
    cpu = h["cpu"]["pct_soc"]
    heap = h["memory_mb"]["peak_rss_anon"]
    pw = (t.get("pmic_w") or {}).get("mean")
    pw_s = f"{pw:.2f}" if pw is not None else "n/a"
    ts = (t.get("temp_c") or {}).get("max")
    th = (t.get("hailo_temp_c") or {}).get("after", "n/a")
    temp_s = f"{ts:.1f}/{th}" if ts is not None else f"n/a/{th}"
    drops = h["health"]["events_dropped"]
    print(f"{c['case']:<26} | {h['width']}x{h['height']:<3} | {h['threads']}T | {mode:<6} | {comp:7.2f} | {h_ms:6.2f} | {e50:5.1f}/{e95:5.1f} | {wp:5.1f} | {cpu:4.1f}% | {heap:5.1f}M | {pw_s:>6} | {temp_s:>11} | {drops:4d}")
print("=" * 144)
print(f"Zapisano zbiorczy raport: {out_sum}")
PYEOF
