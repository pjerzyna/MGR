#!/usr/bin/env python3
"""Lekki interaktywny odtwarzacz okienkowy (PyQt6) dla pełnego potoku detekcji i śledzenia IMO (M1+M2+M3, ZERO GT).

Funkcje do prezentacji na żywo u promotora:
  * Odtwarzanie na żywo z buforowaniem w tle (brak zamarzania interfejsu),
  * Pauza / wznowienie (`Spacja`) oraz skok dokładnie co 1 klatkę (`←` / `→`),
  * Natychmiastowe przewijanie suwakiem osi czasu po zbuforowanych oknach,
  * Przełączanie warstw na żywo (nawet na pauzie): Pole FOE (`F`), Ramki DVS-SORT (`T`), Kontur GT ref. (`G`), Widok 3-panelowy vs Powiększony (`V`),
  * Zmiana sekwencji EVIMO2, trybu okien (`Adaptive 15–40 ms` vs `Fixed 40 ms`) i progu `τ` bezpośrednio z paska narzędzi,
  * Zapis aktualnej klatki do PNG (`S`) i szybki eksport zbuforowanego klipu do WebP.

Przykłady uruchomienia:
  python scripts/play_imo_live.py
  python scripts/play_imo_live.py scene13_01 --slice-mode adaptive --tau 0.30
  python scripts/play_imo_live.py data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "tools"))

from pipeline_viz_core import (
    DEFAULT_DATA_ROOT,
    FrameRecord,
    PipelineVizConfig,
    SequenceData,
    compose_frame_pil,
    describe_sequence,
    discover_evimo2_sequences,
    export_demo,
    iter_pipeline_frames,
    load_sequence_data,
    resolve_sequence_path,
    short_seq_name,
    summarize_records,
)

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "DejaVu Sans", sans-serif;
    font-size: 12px;
}
QWidget#topBar, QWidget#ctrlBar, QWidget#overlayBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
}
QComboBox {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 22px;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #e6edf3;
    selection-background-color: #2563eb;
}
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 5px 11px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QPushButton:pressed {
    background-color: #1f6feb;
}
QPushButton#playBtn {
    background-color: #238636;
    border-color: #2ea043;
    min-width: 108px;
}
QPushButton#playBtn:hover {
    background-color: #2ea043;
}
QPushButton#saveBtn {
    background-color: #1f6feb;
    border-color: #388bfd;
}
QPushButton#saveBtn:hover {
    background-color: #388bfd;
}
QSlider::groove:horizontal {
    height: 7px;
    background: #21262d;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #7c3aed;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f0f6fc;
    border: 2px solid #7c3aed;
    width: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QCheckBox {
    spacing: 6px;
    padding: 2px 4px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #484f58;
    background: #0d1117;
}
QCheckBox::indicator:checked {
    background: #7c3aed;
    border-color: #a855f7;
}
QLabel#statusLbl {
    color: #8b949e;
    font-size: 11px;
}
"""


class PipelineWorker(QThread):
    """Wątek tła ładujący sekwencję i przetwarzający kolejne okna pełnym potokiem M1+M2+M3."""

    status_changed = pyqtSignal(str)
    sequence_loaded = pyqtSignal(object)
    frame_ready = pyqtSignal(object, int)
    finished_stream = pyqtSignal(bool)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        seq_path: Path,
        cfg: PipelineVizConfig,
        cached_seq: Optional[SequenceData] = None,
    ):
        super().__init__()
        self.seq_path = seq_path
        self.cfg = cfg
        self.cached_seq = cached_seq
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            seq = self.cached_seq
            if seq is None:
                self.status_changed.emit(
                    f"Ładowanie {short_seq_name(self.seq_path.name)} + Auto-Sync MAP-CMax (ZERO GT)..."
                )
                seq = load_sequence_data(self.seq_path, use_gt_ref=self.cfg.use_gt_ref)
                if self._cancel.is_set():
                    self.finished_stream.emit(True)
                    return
                self.sequence_loaded.emit(seq)

            mode_lbl = (
                f"Adaptive {self.cfg.dt_min_ms:.0f}–{self.cfg.dt_max_ms:.0f} ms"
                if self.cfg.slice_mode == "adaptive"
                else f"Fixed {self.cfg.window_ms:.0f} ms"
            )
            self.status_changed.emit(
                f"Przetwarzanie M1+M2+M3 [{mode_lbl}, τ={self.cfg.tau:.2f}, Auto-Sync={seq.lag_s*1e3:+.1f} ms]..."
            )
            for rec, total_expected in iter_pipeline_frames(seq, self.cfg, cancel_check=self._cancel.is_set):
                if self._cancel.is_set():
                    self.finished_stream.emit(True)
                    return
                self.frame_ready.emit(rec, total_expected)

            self.finished_stream.emit(self._cancel.is_set())
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class AspectImageLabel(QLabel):
    """Etykieta skalująca klatkę płynnie do rozmiaru okna z zachowaniem proporcji."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(720, 300)
        self.setStyleSheet("background-color: #0b0f17; border: 1px solid #21262d; border-radius: 6px;")
        self._pixmap: Optional[QPixmap] = None

    def set_frame_pixmap(self, pix: QPixmap) -> None:
        self._pixmap = pix
        self._apply_scaled()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled()

    def _apply_scaled(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        super().setPixmap(scaled)


class ImoLivePlayer(QMainWindow):
    def __init__(
        self,
        initial_seq: Path,
        base_cfg: PipelineVizConfig,
        *,
        base_fps: int = 12,
        view_mode: str = "3panel",
        show_foe: bool = True,
        show_tracks: bool = True,
        show_gt: bool = True,
        save_dir: Path = Path("/tmp/imo_live_snapshots"),
    ) -> None:
        super().__init__()
        self.setWindowTitle("EVIMO2 IMO Detector — Odtwarzacz na żywo (Pełny potok M1+M2+M3, ZERO GT)")
        self.resize(1500, 760)
        self.setStyleSheet(DARK_QSS)

        self.base_cfg = base_cfg
        self.base_fps = max(1, base_fps)
        self.save_dir = save_dir

        self.seq_cache: Dict[str, SequenceData] = {}
        self.records: List[FrameRecord] = []
        self.total_expected: int = 0
        self.current_idx: int = -1
        self.playing: bool = True
        self.buffering_done: bool = False
        self.worker: Optional[PipelineWorker] = None
        self._slider_dragging: bool = False
        self._updating_controls: bool = False

        # Lista dostępnych sekwencji (z ewentualnym dopisaniem ścieżki spoza data/)
        self.seq_entries: List[Tuple[str, Path, str]] = discover_evimo2_sequences(DEFAULT_DATA_ROOT)
        resolved_init = initial_seq.resolve()
        if all(p.resolve() != resolved_init for _, p, _ in self.seq_entries):
            self.seq_entries.insert(
                0, (short_seq_name(resolved_init.name), resolved_init, describe_sequence(resolved_init))
            )

        self.current_seq_path: Path = resolved_init
        self.current_seq_title: str = describe_sequence(resolved_init)

        self._build_ui(view_mode=view_mode, show_foe=show_foe, show_tracks=show_tracks, show_gt=show_gt)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self._update_timer_interval()

        # Start odtwarzania pierwszej sekwencji od razu po pokazaniu okna
        QTimer.singleShot(50, self._restart_stream)

    def _build_ui(self, *, view_mode: str, show_foe: bool, show_tracks: bool, show_gt: bool) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)
        vbox.setContentsMargins(10, 10, 10, 8)
        vbox.setSpacing(8)

        # --- 1. Górny pasek: Sekwencja + Tryb okien + Tau + Widok + Prędkość ---
        top_bar = QWidget()
        top_bar.setObjectName("topBar")
        top_l = QHBoxLayout(top_bar)
        top_l.setContentsMargins(10, 6, 10, 6)
        top_l.setSpacing(10)

        top_l.addWidget(QLabel("Sekwencja:"))
        self.seq_combo = QComboBox()
        self.seq_combo.setMinimumWidth(340)
        init_idx = 0
        for i, (_, sp, lbl) in enumerate(self.seq_entries):
            self.seq_combo.addItem(lbl, str(sp))
            if sp.resolve() == self.current_seq_path:
                init_idx = i
        self.seq_combo.setCurrentIndex(init_idx)
        self.seq_combo.currentIndexChanged.connect(self._on_pipeline_param_changed)
        top_l.addWidget(self.seq_combo, 1)

        top_l.addWidget(QLabel("Okna:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(
            f"Adaptive {self.base_cfg.dt_min_ms:.0f}–{self.base_cfg.dt_max_ms:.0f} ms (Dual-Trigger)", "adaptive"
        )
        self.mode_combo.addItem(f"Fixed {self.base_cfg.window_ms:.0f} ms", "fixed")
        self.mode_combo.setCurrentIndex(0 if self.base_cfg.slice_mode == "adaptive" else 1)
        self.mode_combo.currentIndexChanged.connect(self._on_pipeline_param_changed)
        top_l.addWidget(self.mode_combo)

        top_l.addWidget(QLabel("τ:"))
        self.tau_combo = QComboBox()
        for tval in (0.30, 0.50):
            self.tau_combo.addItem(f"{tval:.2f}", tval)
        if abs(self.base_cfg.tau - 0.50) < 0.05:
            self.tau_combo.setCurrentIndex(1)
        elif abs(self.base_cfg.tau - 0.30) > 0.05:
            self.tau_combo.addItem(f"{self.base_cfg.tau:.2f}", self.base_cfg.tau)
            self.tau_combo.setCurrentIndex(2)
        self.tau_combo.currentIndexChanged.connect(self._on_pipeline_param_changed)
        top_l.addWidget(self.tau_combo)

        top_l.addWidget(QLabel("Widok:"))
        self.view_combo = QComboBox()
        self.view_combo.addItem("3 panele: Raw | M1 | M1+M2+M3", "3panel")
        self.view_combo.addItem("Pełny M1+M2+M3 (powiększony)", "full")
        self.view_combo.setCurrentIndex(0 if view_mode == "3panel" else 1)
        self.view_combo.currentIndexChanged.connect(self._rerender_current)
        top_l.addWidget(self.view_combo)

        top_l.addWidget(QLabel("Tempo:"))
        self.speed_combo = QComboBox()
        for mult in (0.25, 0.5, 1.0, 2.0):
            self.speed_combo.addItem(f"{mult:g}×", mult)
        self.speed_combo.setCurrentIndex(2)  # 1.0x
        self.speed_combo.currentIndexChanged.connect(self._update_timer_interval)
        top_l.addWidget(self.speed_combo)

        vbox.addWidget(top_bar)

        # --- 2. Główny obszar obrazu ---
        self.canvas_lbl = AspectImageLabel()
        self.canvas_lbl.setText("Inicjalizacja potoku M1+M2+M3...")
        vbox.addWidget(self.canvas_lbl, 1)

        # --- 3. Pasek transportu (Play/Pause, ±1 klatka, Suwak osi czasu) ---
        ctrl_bar = QWidget()
        ctrl_bar.setObjectName("ctrlBar")
        ctrl_l = QHBoxLayout(ctrl_bar)
        ctrl_l.setContentsMargins(10, 6, 10, 6)
        ctrl_l.setSpacing(8)

        self.start_btn = QPushButton("⏮")
        self.start_btn.setToolTip("Pierwsza klatka (Home)")
        self.start_btn.clicked.connect(self._jump_start)
        ctrl_l.addWidget(self.start_btn)

        self.prev_btn = QPushButton("◀ -1")
        self.prev_btn.setToolTip("Poprzednia klatka (Strzałka w lewo)")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        ctrl_l.addWidget(self.prev_btn)

        self.play_btn = QPushButton("⏸ Pauza")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.setToolTip("Odtwarzaj / Pauza (Spacja)")
        self.play_btn.clicked.connect(self._toggle_play)
        ctrl_l.addWidget(self.play_btn)

        self.next_btn = QPushButton("+1 ▶")
        self.next_btn.setToolTip("Następna klatka (Strzałka w prawo)")
        self.next_btn.clicked.connect(lambda: self._step(+1))
        ctrl_l.addWidget(self.next_btn)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_changed)
        ctrl_l.addWidget(self.slider, 1)

        self.frame_info_lbl = QLabel("Klatka 0 / 0  |  Bufor: 0")
        self.frame_info_lbl.setMinimumWidth(250)
        self.frame_info_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        ctrl_l.addWidget(self.frame_info_lbl)

        vbox.addWidget(ctrl_bar)

        # --- 4. Pasek warstw, eksportu i statusu ---
        ov_bar = QWidget()
        ov_bar.setObjectName("overlayBar")
        ov_l = QHBoxLayout(ov_bar)
        ov_l.setContentsMargins(10, 5, 10, 5)
        ov_l.setSpacing(12)

        self.chk_foe = QCheckBox("Pole FOE [F]")
        self.chk_foe.setChecked(show_foe)
        self.chk_foe.stateChanged.connect(self._rerender_current)
        ov_l.addWidget(self.chk_foe)

        self.chk_tracks = QCheckBox("Ramki DVS-SORT [T]")
        self.chk_tracks.setChecked(show_tracks)
        self.chk_tracks.stateChanged.connect(self._rerender_current)
        ov_l.addWidget(self.chk_tracks)

        self.chk_gt = QCheckBox("Kontur GT ref. [G]")
        self.chk_gt.setChecked(show_gt and self.base_cfg.use_gt_ref)
        self.chk_gt.stateChanged.connect(self._rerender_current)
        ov_l.addWidget(self.chk_gt)

        self.chk_loop = QCheckBox("Pętla [L]")
        self.chk_loop.setChecked(True)
        ov_l.addWidget(self.chk_loop)

        ov_l.addStretch(1)

        self.save_png_btn = QPushButton("📷 Zapisz klatkę PNG [S]")
        self.save_png_btn.setObjectName("saveBtn")
        self.save_png_btn.clicked.connect(self._save_current_png)
        ov_l.addWidget(self.save_png_btn)

        self.export_webp_btn = QPushButton("🎬 Eksportuj WebP")
        self.export_webp_btn.clicked.connect(self._export_buffered_webp)
        ov_l.addWidget(self.export_webp_btn)

        vbox.addWidget(ov_bar)

        # Pasek statusu + ściągawka skrótów
        foot_l = QHBoxLayout()
        self.status_lbl = QLabel("Gotowy.")
        self.status_lbl.setObjectName("statusLbl")
        foot_l.addWidget(self.status_lbl, 1)

        hint_lbl = QLabel("Spacja: Pauza  |  ←/→: ±1 klatka  |  Home/End: Początek/Koniec  |  F/T/G/V: Warstwy  |  S: PNG  |  Q: Wyjście")
        hint_lbl.setObjectName("statusLbl")
        foot_l.addWidget(hint_lbl)
        vbox.addLayout(foot_l)

    def _current_cfg(self) -> PipelineVizConfig:
        return PipelineVizConfig(
            slice_mode=str(self.mode_combo.currentData()),
            dt_min_ms=self.base_cfg.dt_min_ms,
            dt_max_ms=self.base_cfg.dt_max_ms,
            n_target=self.base_cfg.n_target,
            n_min=self.base_cfg.n_min,
            window_ms=self.base_cfg.window_ms,
            step_ms=self.base_cfg.step_ms,
            tau=float(self.tau_combo.currentData()),
            blur=self.base_cfg.blur,
            t_start=self.base_cfg.t_start,
            start_frac=self.base_cfg.start_frac,
            span_s=self.base_cfg.span_s,
            max_frames=self.base_cfg.max_frames,
            stride=self.base_cfg.stride,
            use_gt_ref=self.base_cfg.use_gt_ref,
        )

    def _stop_worker(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(5000)
            self.worker = None

    def _restart_stream(self) -> None:
        self.timer.stop()
        self._stop_worker()

        self.current_seq_path = Path(str(self.seq_combo.currentData())).resolve()
        self.current_seq_title = describe_sequence(self.current_seq_path)
        self.records.clear()
        self.total_expected = 0
        self.current_idx = -1
        self.buffering_done = False

        self._updating_controls = True
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self._updating_controls = False
        self.frame_info_lbl.setText("Ładowanie...")
        self.canvas_lbl.setText(f"Ładowanie sekwencji {short_seq_name(self.current_seq_path.name)}...")

        cfg = self._current_cfg()
        cached = self.seq_cache.get(str(self.current_seq_path))
        self.worker = PipelineWorker(self.current_seq_path, cfg, cached_seq=cached)
        self.worker.status_changed.connect(self.status_lbl.setText)
        self.worker.sequence_loaded.connect(self._on_sequence_loaded)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.finished_stream.connect(self._on_stream_finished)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.start()

        if self.playing:
            self._update_timer_interval()
            self.timer.start()

    def _on_pipeline_param_changed(self) -> None:
        self._restart_stream()

    def _on_sequence_loaded(self, seq: SequenceData) -> None:
        self.seq_cache[str(seq.path.resolve())] = seq

    def _on_frame_ready(self, rec: FrameRecord, total_expected: int) -> None:
        self.records.append(rec)
        self.total_expected = max(total_expected, len(self.records))

        self._updating_controls = True
        self.slider.setMaximum(max(0, len(self.records) - 1))
        self._updating_controls = False

        # Pierwsza klatka: pokaż od razu!
        if self.current_idx < 0:
            self._show_frame(0)
        else:
            self._refresh_info_label()

    def _on_stream_finished(self, was_cancelled: bool) -> None:
        if was_cancelled:
            return
        self.buffering_done = True
        self.total_expected = len(self.records)
        if not self.records:
            self.status_lbl.setText("Brak okien spełniających kryteria dla wybranej sekwencji.")
            return
        s = summarize_records(self.records)
        if s["has_gt"]:
            self.status_lbl.setText(
                f"Zbuforowano {len(self.records)} klatek | "
                f"M1: FPR={s['m1_fpr']:.1f}% Rec={s['m1_rec']:.1f}% F1={s['m1_f1']:.1f}%  →  "
                f"Pełny M1+M2+M3: FPR={s['m3_fpr']:.1f}% Rec={s['m3_rec']:.1f}% F1={s['m3_f1']:.1f}% "
                f"(redukcja FPR {s['fpr_reduction']:.1f}×)"
            )
        else:
            self.status_lbl.setText(
                f"Zbuforowano {len(self.records)} klatek (tryb 100% bez GT — płynne przewijanie gotowe)."
            )
        self._refresh_info_label()

    def _on_worker_error(self, msg: str) -> None:
        self.status_lbl.setText(f"Błąd potoku: {msg}")
        self.canvas_lbl.setText(f"Błąd: {msg}")

    def _update_timer_interval(self) -> None:
        mult = float(self.speed_combo.currentData()) if hasattr(self, "speed_combo") else 1.0
        ms = max(16, int(round(1000.0 / (self.base_fps * max(mult, 0.1)))))
        self.timer.setInterval(ms)

    def _on_tick(self) -> None:
        if not self.playing or self._slider_dragging or not self.records:
            return
        nxt = self.current_idx + 1
        if nxt < len(self.records):
            self._show_frame(nxt)
        elif self.buffering_done:
            if self.chk_loop.isChecked():
                self._show_frame(0)
            else:
                self._set_playing(False)

    def _set_playing(self, state: bool) -> None:
        self.playing = state
        if state:
            self.play_btn.setText("⏸ Pauza")
            self._update_timer_interval()
            self.timer.start()
        else:
            self.play_btn.setText("▶ Odtwarzaj")
            self.timer.stop()

    def _toggle_play(self) -> None:
        if not self.playing and self.records and self.current_idx >= len(self.records) - 1 and self.buffering_done:
            self._show_frame(0)
        self._set_playing(not self.playing)

    def _step(self, delta: int) -> None:
        if not self.records:
            return
        self._set_playing(False)
        target = max(0, min(len(self.records) - 1, self.current_idx + delta))
        self._show_frame(target)

    def _jump_start(self) -> None:
        if self.records:
            self._show_frame(0)

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        if self.records:
            self._show_frame(self.slider.value())

    def _on_slider_changed(self, value: int) -> None:
        if self._updating_controls or not self.records:
            return
        self._show_frame(value)

    def _refresh_info_label(self) -> None:
        if 0 <= self.current_idx < len(self.records):
            rec = self.records[self.current_idx]
            buf_str = (
                f"Bufor: {len(self.records)}/{self.total_expected}"
                if not self.buffering_done
                else f"{len(self.records)} kl."
            )
            self.frame_info_lbl.setText(
                f"Klatka {self.current_idx + 1}/{max(self.total_expected, len(self.records))}  |  "
                f"t={rec.t_c:.2f}s ({rec.wlen_ms:.0f}ms)  |  {buf_str}"
            )

    def _compose_idx(self, idx: int):
        rec = self.records[idx]
        return compose_frame_pil(
            rec,
            view_mode=str(self.view_combo.currentData()),
            show_foe=self.chk_foe.isChecked(),
            show_tracks=self.chk_tracks.isChecked(),
            show_gt=self.chk_gt.isChecked(),
            seq_title=self.current_seq_title,
            frame_idx=idx,
            total_frames=max(self.total_expected, len(self.records)),
        )

    def _show_frame(self, idx: int) -> None:
        if not (0 <= idx < len(self.records)):
            return
        self.current_idx = idx
        pil_img = self._compose_idx(idx)
        raw_bytes = pil_img.tobytes("raw", "RGB")
        qimg = QImage(raw_bytes, pil_img.width, pil_img.height, 3 * pil_img.width, QImage.Format.Format_RGB888)
        self.canvas_lbl.set_frame_pixmap(QPixmap.fromImage(qimg))

        self._updating_controls = True
        self.slider.setValue(idx)
        self._updating_controls = False
        self._refresh_info_label()

    def _rerender_current(self) -> None:
        if 0 <= self.current_idx < len(self.records):
            self._show_frame(self.current_idx)

    def _save_current_png(self) -> None:
        if not (0 <= self.current_idx < len(self.records)):
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        rec = self.records[self.current_idx]
        tag = short_seq_name(self.current_seq_path.name)
        mode = str(self.mode_combo.currentData())
        out_p = self.save_dir / f"live_{tag}_{mode}_f{self.current_idx + 1:04d}_t{rec.t_c:.2f}s.png"
        self._compose_idx(self.current_idx).save(out_p)
        self.status_lbl.setText(f"Zapisano klatkę PNG: {out_p}")

    def _export_buffered_webp(self) -> None:
        if not self.records:
            return
        was_playing = self.playing
        self._set_playing(False)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        tag = short_seq_name(self.current_seq_path.name)
        mode = str(self.mode_combo.currentData())
        view = str(self.view_combo.currentData())
        self.status_lbl.setText(f"Eksportowanie {len(self.records)} klatek do WebP...")
        QApplication.processEvents()
        saved = export_demo(
            self.records,
            self.current_seq_title,
            self.save_dir,
            f"{tag}_{mode}",
            fps=self.base_fps,
            view_mode=view,
            show_foe=self.chk_foe.isChecked(),
            show_tracks=self.chk_tracks.isChecked(),
            show_gt=self.chk_gt.isChecked(),
            formats=("webp",),
            prefix=f"live_{view}",
        )
        wp = saved["webp"]
        self.status_lbl.setText(f"Wyeksportowano animację WebP ({wp.stat().st_size / 1e6:.2f} MB): {wp}")
        if was_playing:
            self._set_playing(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        k = event.key()
        if k == Qt.Key.Key_Space:
            self._toggle_play()
        elif k == Qt.Key.Key_Left:
            self._step(-1)
        elif k == Qt.Key.Key_Right:
            self._step(+1)
        elif k == Qt.Key.Key_Home:
            self._set_playing(False)
            self._jump_start()
        elif k == Qt.Key.Key_End and self.records:
            self._set_playing(False)
            self._show_frame(len(self.records) - 1)
        elif k == Qt.Key.Key_F:
            self.chk_foe.toggle()
        elif k == Qt.Key.Key_T:
            self.chk_tracks.toggle()
        elif k == Qt.Key.Key_G:
            self.chk_gt.toggle()
        elif k == Qt.Key.Key_L:
            self.chk_loop.toggle()
        elif k == Qt.Key.Key_V:
            self.view_combo.setCurrentIndex(1 - self.view_combo.currentIndex())
        elif k == Qt.Key.Key_S:
            self._save_current_png()
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        self._stop_worker()
        super().closeEvent(event)


def launch_player(
    seq_path: Path,
    cfg: PipelineVizConfig,
    *,
    fps: int = 12,
    view_mode: str = "3panel",
    show_foe: bool = True,
    show_tracks: bool = True,
    show_gt: bool = True,
    save_dir: Path = Path("/tmp/imo_live_snapshots"),
) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = ImoLivePlayer(
        seq_path,
        cfg,
        base_fps=fps,
        view_mode=view_mode,
        show_foe=show_foe,
        show_tracks=show_tracks,
        show_gt=show_gt,
        save_dir=save_dir,
    )
    win.show()
    return int(app.exec())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Interaktywny odtwarzacz okienkowy pełnego potoku detekcji i śledzenia IMO (M1+M2+M3, ZERO GT)."
    )
    p.add_argument(
        "sequence", nargs="?", default="scene14_05",
        help="Skrót (np. scene14_05, scene13_01, scene14_04) lub ścieżka katalogu sekwencji EVIMO2 (domyślnie: scene14_05).",
    )
    p.add_argument("--slice-mode", choices=("adaptive", "fixed"), default="adaptive", help="Tryb okienkowania (domyślnie: adaptive 15–40 ms).")
    p.add_argument("--dt-min-ms", type=float, default=15.0, help="Minimalne okno w trybie adaptive [ms] (domyślnie: 15).")
    p.add_argument("--dt-max-ms", type=float, default=40.0, help="Maksymalne okno w trybie adaptive [ms] (domyślnie: 40).")
    p.add_argument("--n-target", type=int, default=60000, help="Docelowa liczba zdarzeń Dual-Trigger (domyślnie: 60000).")
    p.add_argument("--window-ms", type=float, default=40.0, help="Długość okna w trybie fixed [ms] (domyślnie: 40).")
    p.add_argument("--step-ms", type=float, default=40.0, help="Krok okna w trybie fixed [ms] (domyślnie: 40).")
    p.add_argument("--tau", type=float, default=0.30, help="Próg niespójności czasowej D_pol (domyślnie: 0.30).")
    p.add_argument("--start-frac", type=float, default=0.08, help="Ułamek czasu startu sekwencji [0..0.9] (domyślnie: 0.08).")
    p.add_argument("--t-start", type=float, default=None, help="Jawny czas startowy [s] (nadpisuje --start-frac).")
    p.add_argument("--span", type=float, default=None, help="Maksymalny wycinek czasowy [s] (domyślnie do końca sekwencji / max-frames).")
    p.add_argument("--max-frames", type=int, default=120, help="Maks. liczba buforowanych klatek (domyślnie: 120).")
    p.add_argument("--stride", type=int, default=1, help="Wyświetlaj co N-te okno (potok nadal liczy każde okno ciągle!).")
    p.add_argument("--fps", type=int, default=12, help="Bazowe tempo odtwarzania 1.0x [kl./s] (domyślnie: 12).")
    p.add_argument("--view", choices=("3panel", "full"), default="3panel", help="Początkowy tryb widoku (domyślnie: 3panel).")
    p.add_argument("--no-gt", action="store_true", help="Nie ładuj masek GT Vicon (nawet jako zielonego konturu referencyjnego).")
    p.add_argument("--no-foe", action="store_true", help="Ukryj domyślnie nakładkę wektorów pola FOE.")
    p.add_argument("--no-tracks", action="store_true", help="Ukryj domyślnie ramki DVS-SORT.")
    p.add_argument("--save-dir", type=Path, default=Path("/tmp/imo_live_snapshots"), help="Katalog zapisu klatek PNG/WebP z przycisku w GUI.")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    seq_path = resolve_sequence_path(args.sequence)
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
        span_s=args.span,
        max_frames=args.max_frames,
        stride=args.stride,
        use_gt_ref=not args.no_gt,
    )
    return launch_player(
        seq_path,
        cfg,
        fps=args.fps,
        view_mode=args.view,
        show_foe=not args.no_foe,
        show_tracks=not args.no_tracks,
        show_gt=not args.no_gt,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
