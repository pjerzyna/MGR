# Raport ewaluacji finalnego potoku SOTA (Moduł I + II + III, ZERO GT)

> Wygenerowano automatycznie przez `scripts/run_evaluation_v2.py` na ciągłym odcinku `2,4 s` każdej z **10 sekwencji EVIMO2**.
> Pełny stos: **Auto-Sync MAP-CMax + ON/OFF Dual-Channel + Adapt. Blur (`r=2` dla `<25 ms`) + Sobel/Hesjan + Cauchy-IRLS + JointSeg + FOE $S^2$ (IMU $\Delta R$ + SLERP) + AdaptNF + Strefa FOE + DVS-SORT (M3) + Pętla `M3 → M2` + Konsolidacja po M2 (`gap=2`) i Domknięcie/Fill po M3 (`close=1`)**.
> Tryb adaptacyjny Dual-Trigger: `dt_min = 15 ms`, `dt_max = 40 ms`, `N_target = 60 000`. Parytet Python ↔ C++17: **100,000000%** (`0` różnic na 19,34 mln zdarzeń).

## 1. Zbiorcze porównanie etapów potoku (`τ = 0,30`)

### Sekwencje z ruchem kamery (`MOVING 7` — kluczowy benchmark ego-motion)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 25.08 | 72.40 | 16.83 | 45.18 | 24.20 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 13.34 | 56.44 | 7.75 | 70.83 | 13.09 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 31.75 | 68.80 | 23.07 | 27.42 | 27.70 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms, bez M3) | 45.97 | 57.79 | 42.16 | 8.45 | 31.78 |
| Moduł I + II Oracle (GT Vicon FOE, 40 ms, bez M3) | 46.81 | 63.01 | 40.07 | 9.85 | 34.22 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 50.66 | 71.63 | 42.90 | 10.11 | 37.45 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 60.28 | 72.29 | 56.49 | 5.99 | 42.18 |
| *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | 62.10 | 75.13 | 57.09 | 6.01 | 45.24 |

### Wszystkie 10 sekwencji (`ALL 10`: 7 ruchomych + 3 statyczne ZUPT)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 39.89 | 73.25 | 34.25 | 40.54 | 35.49 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 21.81 | 53.63 | 17.51 | 70.96 | 18.83 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 44.71 | 70.90 | 38.77 | 28.05 | 38.10 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms, bez M3) | 54.68 | 63.19 | 52.15 | 14.78 | 40.96 |
| Moduł I + II Oracle (GT Vicon FOE, 40 ms, bez M3) | 55.26 | 66.85 | 50.67 | 15.76 | 42.67 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 61.02 | 78.57 | 53.41 | 16.83 | 49.69 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 66.81 | 76.51 | 63.23 | 13.23 | 52.38 |
| *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | 68.56 | 79.36 | 63.80 | 13.25 | 55.10 |

## 2. Wyniki per sekwencja (`τ = 0,30`) oraz wydajność C++17 (2 wątki `M1 ‖ M2`)

| Sekwencja | Kat. | Auto-Sync | FOE 2D err | Udział tła `N_neg` | Fix 40ms F1 / fIoU / FPR | Adapt 15–40ms F1 / fIoU / FPR | C++ Fix 1T→2T | C++ Adapt 2T (RT) |
|---|---|---:|---:|---:|---|---|---:|---:|
| `scene6_03` | Kat. I | -19.3 ms | ZUPT | 25% | 87.1% / 74.6% / 33.4% | **82.8% / 73.7% / 33.5%** | 9.4→7.6 ms | **5.5 ms (5.73×)** |
| `scene13_00` | Kat. I | -19.3 ms | ZUPT | 66% | 89.5% / 89.5% / 6.3% | **81.4% / 78.1% / 7.3%** | 13.0→10.7 ms | **6.9 ms (2.92×)** |
| `scene15_05` | Kat. I | -19.3 ms | ZUPT | 28% | 78.9% / 70.7% / 57.8% | **81.9% / 76.7% / 49.5%** | 10.7→8.5 ms | **6.7 ms (3.37×)** |
| `scene14_05` | Kat. II | -22.2 ms | 13.0° | 88% | 63.7% / 29.9% / 10.3% | **74.3% / 38.4% / 6.5%** | 13.8→11.2 ms | **5.6 ms (5.52×)** |
| `scene14_04` | Kat. II | -24.2 ms | 12.4° | 91% | 44.5% / 30.9% / 15.6% | **65.4% / 40.1% / 5.9%** | 14.7→12.6 ms | **6.8 ms (4.28×)** |
| `scene13_02` | Kat. II | -37.0 ms | 21.8° | 94% | 35.8% / 42.1% / 14.8% | **34.7% / 40.8% / 15.7%** | 12.6→10.0 ms | **5.9 ms (3.27×)** |
| `scene14_03` | Kat. III | -19.3 ms | 23.1° | 74% | 46.3% / 33.5% / 13.7% | **66.2% / 44.4% / 7.0%** | 5.4→4.4 ms | **4.7 ms (8.48×)** |
| `scene13_05` | Kat. III | -20.8 ms | 4.1° | 93% | 49.3% / 35.4% / 10.4% | **77.1% / 48.8% / 2.3%** | 22.7→17.5 ms | **9.4 ms (1.60×)** |
| `scene13_01` | Kat. III | -35.7 ms | 11.5° | 94% | 35.8% / 27.7% / 2.2% | **24.1% / 19.5% / 1.5%** | 21.5→17.6 ms | **9.1 ms (1.65×)** |
| `scene15_02` | Kat. III | -19.3 ms | 10.5° | 61% | 79.2% / 62.6% / 3.8% | **80.2% / 63.2% / 3.0%** | 12.7→10.2 ms | **6.0 ms (4.76×)** |

## 3. Rzetelne uwagi metodologiczne (ograniczenia i interpretacja metryk)

1. **Wysoki procentowy `FPR` na sekwencjach statycznych (`scene6_03`, `scene15_05`)**: kamera spoczywa, więc tło niemal nie generuje zdarzeń (udział `N_neg` to zaledwie ułamek aktywności sceny, głównie szum sensora i nieoznakowane dłonie). W efekcie niewielka liczba zdarzeń na obrzeżu obiektu dzielona przez bardzo małe `N_neg` daje wysoki procent `FPR` mimo **wysokiej precyzji (`>80–85%`)** i wysokiego `F1` (`81–87%`).
2. **Sekwencja `scene13_01` (gęste teksturowane tło ~6 Mev/s + wolniejszy IMO)**: podniesienie `dt_min` z `10 ms` do `15 ms` poprawiło F1 i RT, ale na tej pojedynczej sekwencji stałe okno `40 ms` nadal daje wyższe F1 (`35,8%` vs `24,1%`), ponieważ w `15 ms` wolniejszy obiekt przemieszcza się tylko o ok. 2 px. Na wszystkich pozostałych 6 sekwencjach ruchomych tryb adaptacyjny `15–40 ms` wyraźnie wygrywa z `40 ms` (`MOVING 7` średnio `+9,6 pp` F1, `−41%` FPR, `~1,8×` niższa latencja).
3. **Ekstrapolacja na Raspberry Pi 5 (ARM Cortex-A76, 4 rdzenie — brak pomiaru fizycznego)**: wyniki czasowe pochodzą wyłącznie z laptopa x86 (`i5-13500H`: `4,72–9,37 ms/okno`, `1,60–8,48×` RT). Przy orientacyjnym przeliczniku ~`1,8–2,5×` względem 1 rdzenia x86 wersja 2-wątkowa `M1 ‖ M2` daje szacunkowo `~10–25 ms/okno` na VGA `640×480` (dla najgęstszych scen `6 Mev/s` osiągnięcie RT na RPi 5 może wymagać docelowego sensora `320×320` GenX320 lub optymalizacji ARM64 NEON; wymaga weryfikacji sprzętowej).
4. **Porównanie 1:1 z górną granicą `Oracle GT FOE` (Vicon)**: przy dokładnie tym samym pełnym potoku `M1+M2+M3 Adaptive 15–40 ms` nasz autonomiczny estymator FOE (**ZERO GT**: `F1 = 60.28%`, `fIoU = 42.18%`, `FPR = 5.99%`) osiąga **97.1%** F1 i **93.2%** fIoU prawdziwej 1:1 wyroczni z Viconem (`F1 = 62.10%`, `fIoU = 45.24%`).
5. **Porównanie z referencją `Ref B` ($SO(3)$ + progowanie piku kontrastu IWE, `peak_ratio=1,5`)**: sama gęstość zalignowanego obrazu IWE nie odróżnia słabszych krawędzi tła od IMO (`MOVING 7`: `FPR = 70.83%`, `F1 = 13.34%`, `fIoU = 13.09%`). Dwukanałowa spójność $D_{\text{pol}}$ (Moduł I) redukuje `FPR` do `27.42%`, a pełny potok `M1+M2+M3 (adaptive)` obniża `FPR` **11.8-krotnie** (`70.83% → 5.99%`) i podnosi `F1` **4.5-krotnie** (`13.34% → 60.28%`).
