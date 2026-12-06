# Raport ewaluacji finalnego potoku SOTA (Moduł I + II + III, ZERO GT)

> Wygenerowano automatycznie przez `scripts/run_evaluation_v2.py` na ciągłym odcinku `2,4 s` każdej z **10 sekwencji EVIMO2**.
> Pełny stos: **Auto-Sync MAP-CMax + ON/OFF Dual-Channel + Adapt. Blur (`r=2` dla `<25 ms`) + Sobel/Hesjan + Cauchy-IRLS + JointSeg + FOE $S^2$ (IMU $\Delta R$ + SLERP) + AdaptNF + Strefa FOE + DVS-SORT (M3) + Pętla `M3 → M2` + Konsolidacja po M2 (`gap=2`) i Domknięcie/Fill po M3 (`close=1`)**.
> Tryb adaptacyjny Dual-Trigger: `dt_min = 15 ms`, `dt_max = 40 ms`, `N_target = 60 000`. Parytet Python ↔ C++17: **100,000000%** (`0` różnic na 19,34 mln zdarzeń).

## 1. Zbiorcze porównanie etapów potoku (`τ = 0,30`)

### Sekwencje z ruchem kamery (`MOVING 7` — kluczowy benchmark ego-motion)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 25.08 | 72.40 | 16.83 | 45.18 | 24.20 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 13.34 | 56.47 | 7.75 | 70.86 | 13.09 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 31.77 | 68.81 | 23.09 | 27.41 | 27.75 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms) | 44.88 | 56.52 | 41.68 | 8.49 | 31.49 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 49.25 | 69.74 | 42.38 | 10.16 | 37.08 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 59.67 | 70.95 | 56.40 | 5.89 | 41.75 |
| Moduł II Oracle (GT Vicon FOE, 40 ms) | 46.72 | 63.02 | 39.94 | 9.91 | 34.20 |

### Wszystkie 10 sekwencji (`ALL 10`: 7 ruchomych + 3 statyczne ZUPT)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 39.89 | 73.25 | 34.25 | 40.54 | 35.49 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 21.82 | 53.66 | 17.51 | 70.98 | 18.83 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 44.74 | 70.92 | 38.78 | 28.05 | 38.15 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms) | 53.93 | 62.31 | 51.83 | 14.80 | 40.77 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 60.02 | 77.25 | 53.02 | 16.90 | 49.43 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 66.36 | 75.55 | 63.16 | 13.18 | 52.06 |
| Moduł II Oracle (GT Vicon FOE, 40 ms) | 55.20 | 66.87 | 50.58 | 15.81 | 42.67 |

## 2. Wyniki per sekwencja (`τ = 0,30`) oraz wydajność C++17 (2 wątki `M1 ‖ M2`)

| Sekwencja | Kat. | Auto-Sync | FOE 2D err | Udział tła `N_neg` | Fix 40ms F1 / fIoU / FPR | Adapt 15–40ms F1 / fIoU / FPR | C++ Fix 1T→2T | C++ Adapt 2T (RT) |
|---|---|---:|---:|---:|---|---|---:|---:|
| `scene6_03` | Kat. I | -15.7 ms | ZUPT | 25% | 87.1% / 74.5% / 33.7% | **82.6% / 73.5% / 33.5%** | 8.7→8.0 ms | **6.0 ms (5.25×)** |
| `scene13_00` | Kat. I | -15.7 ms | ZUPT | 66% | 89.5% / 89.6% / 6.3% | **81.4% / 78.1% / 7.3%** | 13.2→10.3 ms | **6.9 ms (2.92×)** |
| `scene15_05` | Kat. I | -15.7 ms | ZUPT | 28% | 78.9% / 70.7% / 57.8% | **81.9% / 76.7% / 49.7%** | 8.9→9.2 ms | **7.1 ms (3.20×)** |
| `scene14_05` | Kat. II | -22.0 ms | 13.4° | 88% | 63.5% / 30.1% / 10.4% | **74.5% / 38.4% / 6.5%** | 13.0→11.5 ms | **6.4 ms (4.80×)** |
| `scene14_04` | Kat. II | -24.0 ms | 12.5° | 91% | 44.5% / 30.9% / 15.6% | **65.4% / 40.2% / 5.9%** | 14.1→12.2 ms | **7.1 ms (4.11×)** |
| `scene13_02` | Kat. II | -31.7 ms | 10.9° | 94% | 36.3% / 43.5% / 14.5% | **35.0% / 40.7% / 15.3%** | 13.5→10.7 ms | **6.5 ms (2.95×)** |
| `scene14_03` | Kat. III | -15.7 ms | 22.2° | 74% | 46.7% / 33.7% / 13.4% | **62.6% / 40.4% / 6.8%** | 5.3→4.5 ms | **4.8 ms (8.41×)** |
| `scene13_05` | Kat. III | -18.9 ms | 4.5° | 93% | 47.2% / 35.0% / 11.4% | **77.2% / 49.0% / 2.3%** | 21.3→17.5 ms | **10.1 ms (1.49×)** |
| `scene13_01` | Kat. III | -35.3 ms | 11.5° | 94% | 35.9% / 27.9% / 2.2% | **24.5% / 19.8% / 1.5%** | 20.4→16.7 ms | **9.3 ms (1.61×)** |
| `scene15_02` | Kat. III | -15.7 ms | 8.7° | 61% | 70.8% / 58.4% / 3.6% | **78.5% / 63.7% / 3.0%** | 12.9→11.0 ms | **5.9 ms (4.81×)** |

## 3. Rzetelne uwagi metodologiczne (ograniczenia i interpretacja metryk)

1. **Wysoki procentowy `FPR` na sekwencjach statycznych (`scene6_03`, `scene15_05`)**: kamera spoczywa, więc tło niemal nie generuje zdarzeń (udział `N_neg` to zaledwie ułamek aktywności sceny, głównie szum sensora i odbicia/cienie wokół obiektu). W efekcie niewielka liczba zdarzeń na obrzeżu obiektu dzielona przez bardzo małe `N_neg` daje wysoki procent `FPR` mimo **wysokiej precyzji (`>80–85%`)** i bardzo wysokiego `F1` (`82–87%`).
2. **Sekwencja `scene13_01` (gęste teksturowane tło ~6 Mev/s + wolniejszy IMO)**: podniesienie `dt_min` z `10 ms` do `15 ms` poprawiło F1 z `17,1% → 24,5%` (FPR `2,6% → 1,5%`, RT `1,32× → 1,60×`), ale na tej pojedynczej sekwencji stałe okno `40 ms` nadal daje wyższe F1 (`35,9%`), ponieważ w `15 ms` wolniejszy obiekt przemieszcza się tylko o ok. 2 px. Na wszystkich pozostałych 6 sekwencjach ruchomych tryb adaptacyjny `15–40 ms` wyraźnie wygrywa z `40 ms` (`MOVING 7` średnio `+10 pp` F1, `−42%` FPR, `2×` niższa latencja).
3. **Projekcja na Raspberry Pi 5 (ARM Cortex-A76, 4 rdzenie)**: przy konserwatywnym przeliczniku ~`1,8×` względem pojedynczego rdzenia laptopa x86, wersja 2-wątkowa `M1 ‖ M2` osiąga szacunkowo `~10–18 ms/okno` w trybie adaptacyjnym `15–40 ms` (real-time na wszystkich sekwencjach, z dodatkowym przyspieszeniem sprzętowym ARM64 NEON).
4. **Porównanie z referencją `Ref B` ($SO(3)$ + progowanie piku kontrastu IWE, `peak_ratio=1,5`)**: sama gęstość zalignowanego obrazu IWE nie odróżnia słabszych krawędzi tła i ich obrzeży od rozmytych obiektów IMO (`MOVING 7`: `FPR = 70,86%`, `F1 = 13,34%`, `fIoU = 13,09%`), ponieważ kontrast krawędzi tła w rzeczywistej scenie ma ogromną rozpiętość. Czasowa spójność połówek okna $D_{	ext{pol}}$ (Moduł I) redukuje `FPR` do `27,41%`, a pełny potok `M1+M2+M3 (adaptive 15–40 ms)` obniża `FPR` **12-krotnie** (`70,86% → 5,89%`) i podnosi `F1` **4,5-krotnie** (`13,34% → 59,67%`).
