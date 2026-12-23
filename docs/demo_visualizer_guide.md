# Pomost wizualizacyjno-pokazowy — Porównanie 4-panelowe (`Raw DVS` vs `0 NN` vs `PI-RefineNet` vs `GT`)

Ściągawka pokazowa do szybkiego odtwarzania gotowych nagrań wideo HD (`1320×1140`, H.264, natywne `640×480` na każdy panel) oraz generowania porównań dla dowolnej sekwencji EVIMO2 — na konsultacje z promotorem, pokazy laboratoryjne i obronę pracy magisterskiej.

---

## 1. Szybki start — 1 komenda (`show_demo.sh`)

```bash
# Lista gotowych nagrań i skrótów:
./scripts/hailo/show_demo.sh

# Odtworzenie gotowych wideo 2x2 HD (MP4):
./scripts/hailo/show_demo.sh play 15_01        # 6-DoF MOV (Blind Hold-Out)
./scripts/hailo/show_demo.sh play 14_02        # ZUPT STAT (Blind Hold-Out)

# Otwarcie arkuszy 1x4 klatek kluczowych (PNG):
./scripts/hailo/show_demo.sh img 15_01
./scripts/hailo/show_demo.sh img 14_02

# Wyrenderowanie nowej sekwencji (np. scene15_03, scene13_03, scene15_00):
./scripts/hailo/show_demo.sh render 15_03 18
```

## 2. Bezpośrednie komendy (`xdg-open` + `render_qualitative_video.py`)

```bash
# Odtworzenie gotowych nagrań:
xdg-open results/v2_epipolar_foe/hailo_refine/videos/scene15_dyn_test_01_000000_4panel_comparison.mp4
xdg-open results/v2_epipolar_foe/hailo_refine/videos/scene14_dyn_test_02_000000_4panel_comparison.mp4

# Wyrenderowanie dowolnej innej sekwencji (np. scene15_03, scene13_03, scene15_00):
/home/pawsooon/miniconda3/envs/embedded-ai/bin/python scripts/hailo/render_qualitative_video.py --seq scene15_03 --fps 18
```

---

## 3. Polecane sekwencje Blind Hold-Out (100% nietknięte w treningu)

| Skrót | Pełna nazwa sekwencji | Typ ruchu | Okna | `0 NN` (F1 / FPR / ZFA) | `PI-RefineNet + M3` (F1 / FPR / ZFA) | Co najlepiej widać na wideo? |
| :--- | :--- | :---: | ---: | :---: | :---: | :--- |
| **`15_01`** *(gotowe!)* | `scene15_dyn_test_01_000000` | **6-DoF MOV** | `149` | `67,2%` / `5,50%` / `0%` | **`90,5%`** / **`0,81%`** / **`100%`** | Silne eliminowanie czerwonych FA tła + idealne wypełnienie obiektu (tablica/autko/samolocik). |
| **`14_02`** *(gotowe!)* | `scene14_dyn_test_02_000000` | **ZUPT STAT** | `162` | `40,5%` / `17,17%` / `2%` | **`67,2%`** / **`6,06%`** / **`94%`** | Redukcja migotania statycznych krawędzi przy ZUPT + pełna maska obiektu (`IoU 14→25%`). |
| **`15_03`** | `scene15_dyn_test_03_000000` | **6-DoF MOV** | `231` | `73,6%` / `4,70%` / `31%` | **`84,8%`** / **`1,71%`** / **`89%`** | Dłuższa dynamiczna scena 6-DoF, wyraźnie mniej fałszywych ramek M3. |
| **`13_03`** | `scene13_dyn_test_03_000000` | **6-DoF MOV** | `693` | `49,7%` / `2,16%` / `41%` | **`82,4%`** / **`0,22%`** / **`98%`** | Największy skok F1 w 6-DoF (`+32,7 pp`) i redukcja FPR `10×` (`0,22%`!). |
| **`15_00`** | `scene15_dyn_test_00_000000` | **ZUPT STAT** | `230` | `32,6%` / `11,38%` / `0%` | **`83,9%`** / **`1,04%`** / **`96%`** | Rekordowy skok F1 (`+51,3 pp`) i `11×` mniej fałszywych alarmów w spoczynku. |

---

## 4. Jak czytać 4 panele (krótka legenda na pokaz)

1. **Lewy-górny — Czysty potok DVS (`Raw ON/OFF`):** surowe zdarzenia z kamery Prophesee Gen3 (`cyjan = ON`, `koral = OFF`), bez de-rotacji IMU i bez detekcji — pokazuje skalę szumu tła wywołanego ruchem własnym kamery 6-DoF.
2. **Prawy-górny — Bazowy `0 NN` (`M1 + M2 + M3 DVS-SORT` na CPU):** wyłącznie detekcje deterministycznego toru fizycznego (`zielony = TP`, `czerwony = FP`, żółte ramki `ID#` trackera M3).
3. **Lewy-dolny — Hybryda `PI-RefineNet QAT-INT8 + M3` (Hailo-8):** identyczna konwencja (`zielony = TP`, `czerwony = FP`, błękitne ramki `ID#`). Widać natychmiast: (a) wygaszenie czerwonych fałszywych alarmów tła na pustych klatkach `P=0`, (b) wypełnienie wnętrza poruszających się obiektów oraz (c) stabilne pojedyncze ścieżki M3 zamiast chmury fałszywych ramek.
4. **Prawy-dolny — Ground Truth (`EVIMO2 Vicon`):** referencyjna maska obiektów ruchomych (`złoty = Fast IMO > 0,3 m/s`, `błękitny = Slow IMO`).
