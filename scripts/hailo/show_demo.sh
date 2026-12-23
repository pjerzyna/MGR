#!/usr/bin/env bash
# ==============================================================================
# Szybki pomost pokazowy 4-panelowej wizualizacji (Raw DVS | 0 NN | PI-RefineNet | GT)
# Użycie:
#   ./scripts/hailo/show_demo.sh                   # lista gotowych nagrań + ściąga
#   ./scripts/hailo/show_demo.sh play 15_01        # odtwórz MP4 (6-DoF Hold-Out)
#   ./scripts/hailo/show_demo.sh play 14_02        # odtwórz MP4 (ZUPT Hold-Out)
#   ./scripts/hailo/show_demo.sh img 15_01         # otwórz arkusz 1x4 PNG
#   ./scripts/hailo/show_demo.sh render scene15_03 [fps]  # wyrenderuj nową sekwencję
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VID_DIR="${REPO_DIR}/results/v2_epipolar_foe/hailo_refine/videos"
PY_BIN="/home/pawsooon/miniconda3/envs/embedded-ai/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="$(command -v python3)"
fi

resolve_short() {
  case "$1" in
    15_01|scene15_01) echo "scene15_dyn_test_01_000000" ;;
    14_02|scene14_02) echo "scene14_dyn_test_02_000000" ;;
    15_03|scene15_03) echo "scene15_dyn_test_03_000000" ;;
    13_03|scene13_03) echo "scene13_dyn_test_03_000000" ;;
    15_00|scene15_00) echo "scene15_dyn_test_00_000000" ;;
    15_06|scene15_06) echo "scene15_dyn_test_06_000000" ;;
    14_01|scene14_01) echo "scene14_dyn_test_01_000000" ;;
    *) echo "$1" ;;
  esac
}

CMD="${1:-help}"
case "${CMD}" in
  play|mp4)
    SEQ="$(resolve_short "${2:-15_01}")"
    FILE="${VID_DIR}/${SEQ}_4panel_comparison.mp4"
    if [[ ! -f "${FILE}" ]]; then
      echo "[INFO] Brak gotowego MP4 dla '${SEQ}' — renderuję automatycznie (18 FPS)..."
      "${PY_BIN}" "${REPO_DIR}/scripts/hailo/render_qualitative_video.py" --seq "${SEQ}" --fps 18
    fi
    echo "[OPEN] ${FILE}"
    xdg-open "${FILE}" >/dev/null 2>&1 &
    ;;
  img|png)
    SEQ="$(resolve_short "${2:-15_01}")"
    FILE="${VID_DIR}/${SEQ}_4panel_keyframes.png"
    if [[ ! -f "${FILE}" ]]; then
      echo "[INFO] Brak arkusza PNG dla '${SEQ}' — renderuję automatycznie..."
      "${PY_BIN}" "${REPO_DIR}/scripts/hailo/render_qualitative_video.py" --seq "${SEQ}" --fps 18
    fi
    echo "[OPEN] ${FILE}"
    xdg-open "${FILE}" >/dev/null 2>&1 &
    ;;
  render)
    SEQ="$(resolve_short "${2:?Podaj nazwę sekwencji, np. scene15_03 lub 13_03}")"
    FPS="${3:-18}"
    echo "[RENDER] ${SEQ} @ ${FPS} FPS..."
    "${PY_BIN}" "${REPO_DIR}/scripts/hailo/render_qualitative_video.py" --seq "${SEQ}" --fps "${FPS}"
    ;;
  list|help|*)
    echo "================================================================================"
    echo "  POMOST POKAZOWY 4-PANELOWY: Raw DVS | 0 NN (CPU) | PI-RefineNet (Hailo-8) | GT"
    echo "================================================================================"
    echo "Gotowe pliki w ${VID_DIR}:"
    ls -lh "${VID_DIR}" 2>/dev/null || echo "  (brak wyrenderowanych plików)"
    echo ""
    echo "Polecane komendy pokazowe:"
    echo "  ./scripts/hailo/show_demo.sh play 15_01       # 6-DoF MOV (F1: 67.2% -> 90.5%, ZFA: 0% -> 100%)"
    echo "  ./scripts/hailo/show_demo.sh play 14_02       # ZUPT STAT (F1: 40.5% -> 67.2%, ZFA: 2% -> 94%)"
    echo "  ./scripts/hailo/show_demo.sh img  15_01       # Arkusz 1x4 klatek kluczowych PNG (6-DoF)"
    echo "  ./scripts/hailo/show_demo.sh img  14_02       # Arkusz 1x4 klatek kluczowych PNG (ZUPT)"
    echo "  ./scripts/hailo/show_demo.sh render 15_03 18  # Wyrenderuj dowolną sekwencję Hold-Out (np. 15_03, 13_03, 15_00)"
    echo "================================================================================"
    ;;
esac
