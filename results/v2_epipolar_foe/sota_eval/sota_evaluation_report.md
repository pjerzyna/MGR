# Raport ewaluacji finalnego potoku SOTA (Moduł I + II + III, ZERO GT)

> Wygenerowano automatycznie przez `scripts/run_evaluation_v2.py` na ciągłym odcinku `2,4 s` każdej z **10 sekwencji EVIMO2**.
> Pełny stos SOTA: **Auto-Sync MAP-CMax + ON/OFF Dual-Channel + Adapt. Blur (`r=2` dla `<25 ms`) + Visual-Inertial GLRT ZUPT (Skog '10) + Benosman `3×3` OLS/$R^2$ (TNNLS '14) + Yuan Primal L2-SVM `3×3` Newton (ICCV '25) + Cauchy-IRLS + JointSeg + FOE $S^2$ (IMU $\Delta R$ + SLERP) + AdaptNF + Strefa FOE + Ray-Space 6D DVS-SORT (M3) + Pętla `M3 → M2` + Konsolidacja po M2 (`gap=2`) i Domknięcie/Fill po M3 (`close=1`)**.
> Tryb adaptacyjny Dual-Trigger: `dt_min = 15 ms`, `dt_max = 40 ms`, `N_target = 60 000`. Parytet Python ↔ C++17: **100,000000%** (`0` różnic na 19,34 mln zdarzeń).

## 1. Zbiorcze porównanie etapów potoku (`τ = 0,30`)

### Sekwencje z ruchem kamery (`MOVING 7` — kluczowy benchmark ego-motion)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 25.08 | 72.40 | 16.83 | 45.18 | 24.20 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 13.34 | 56.44 | 7.75 | 70.83 | 13.09 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 31.75 | 68.80 | 23.07 | 27.42 | 27.70 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms, bez M3) | 44.63 | 57.36 | 40.18 | 8.63 | 32.48 |
| Moduł I + II Oracle (GT Vicon FOE, 40 ms, bez M3) | 43.26 | 66.51 | 35.12 | 13.00 | 33.29 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 49.52 | 71.55 | 41.17 | 10.24 | 38.98 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 61.01 | 73.26 | 56.33 | 5.99 | 43.29 |
| *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | 61.84 | 75.09 | 56.29 | 6.01 | 45.58 |

### Wszystkie 10 sekwencji (`ALL 10`: 7 ruchomych + 3 statyczne ZUPT)

| Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---:|---:|---:|---:|---:|
| Ref A (brak kompensacji, $R=I$, 40 ms) | 39.89 | 73.25 | 34.25 | 40.54 | 35.49 |
| Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 21.81 | 53.63 | 17.51 | 70.96 | 18.83 |
| Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 44.71 | 70.90 | 38.77 | 28.05 | 38.10 |
| Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms, bez M3) | 53.73 | 62.89 | 50.75 | 14.91 | 41.45 |
| Moduł I + II Oracle (GT Vicon FOE, 40 ms, bez M3) | 52.77 | 69.29 | 47.20 | 17.96 | 42.02 |
| **Pełny M1+M2+M3 (fixed 40 ms, ZERO GT)** | 60.21 | 78.51 | 52.18 | 16.94 | 50.77 |
| **Pełny M1+M2+M3 (adaptive 15–40 ms, ZERO GT)** | 67.79 | 78.06 | 63.26 | 13.24 | 53.74 |
| *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | 68.38 | 79.34 | 63.24 | 13.25 | 55.34 |

## 2. Wyniki per sekwencja (`τ = 0,30`) oraz wydajność C++17 (2 wątki `M1 ‖ M2`)

| Sekwencja | Kat. | Auto-Sync | FOE 2D err | Udział tła `N_neg` | Fix 40ms F1 / fIoU / FPR | Adapt 15–40ms F1 / fIoU / FPR | C++ Fix 1T→2T | C++ Adapt 2T (RT) |
|---|---|---:|---:|---:|---|---|---:|---:|
| `scene6_03` | Kat. I | -19.3 ms | ZUPT | 25% | 87.1% / 74.6% / 33.5% | **82.8% / 73.7% / 33.5%** | 9.0→7.4 ms | **5.2 ms (6.09×)** |
| `scene13_00` | Kat. I | -19.3 ms | ZUPT | 66% | 89.5% / 89.5% / 6.3% | **86.2% / 83.9% / 7.4%** | 11.2→9.7 ms | **6.7 ms (2.98×)** |
| `scene15_05` | Kat. I | -19.3 ms | ZUPT | 28% | 78.9% / 70.7% / 57.8% | **81.9% / 76.7% / 49.5%** | 10.2→8.4 ms | **6.6 ms (3.43×)** |
| `scene14_05` | Kat. II | -22.2 ms | 11.0° | 88% | 59.8% / 29.2% / 12.4% | **74.3% / 37.4% / 6.5%** | 10.5→9.3 ms | **5.3 ms (5.77×)** |
| `scene14_04` | Kat. II | -24.2 ms | 13.4° | 91% | 44.7% / 30.2% / 14.3% | **65.3% / 40.1% / 5.6%** | 12.5→10.5 ms | **6.0 ms (4.90×)** |
| `scene13_02` | Kat. II | -37.0 ms | 9.5° | 94% | 36.2% / 41.3% / 14.5% | **35.2% / 40.4% / 15.3%** | 11.7→8.7 ms | **5.6 ms (3.46×)** |
| `scene14_03` | Kat. III | -19.3 ms | 37.8° | 74% | 60.4% / 49.9% / 12.3% | **67.7% / 46.4% / 7.1%** | 5.0→3.9 ms | **4.5 ms (8.85×)** |
| `scene13_05` | Kat. III | -20.8 ms | 7.6° | 93% | 47.6% / 35.4% / 11.3% | **76.4% / 48.5% / 2.5%** | 18.7→15.3 ms | **7.6 ms (1.97×)** |
| `scene13_01` | Kat. III | -35.7 ms | 11.7° | 94% | 23.2% / 20.1% / 3.1% | **26.5% / 23.7% / 1.9%** | 18.1→13.9 ms | **7.3 ms (2.05×)** |
| `scene15_02` | Kat. III | -19.3 ms | 7.1° | 61% | 74.8% / 66.7% / 3.9% | **81.6% / 66.6% / 3.0%** | 11.4→9.2 ms | **5.0 ms (5.63×)** |

## 3. Rzetelne uwagi metodologiczne (ograniczenia i interpretacja metryk)

1. **Wysoki procentowy `FPR` na sekwencjach statycznych (`scene6_03`, `scene15_05`)**: kamera spoczywa, więc tło niemal nie generuje zdarzeń (udział `N_neg` to zaledwie ułamek aktywności sceny, głównie szum sensora i nieoznakowane dłonie). W efekcie niewielka liczba zdarzeń na obrzeżu obiektu dzielona przez bardzo małe `N_neg` daje wysoki procent `FPR` mimo **wysokiej precyzji (`>80–85%`)** i wysokiego `F1` (`81–87%`).
2. **Sekwencja `scene13_01` (gęste teksturowane tło ~6 Mev/s + wolniejszy IMO)**: po wdrożeniu Benosman `3×3` OLS/$R^2$ i Yuan Primal L2-SVM tryb adaptacyjny `15–40 ms` przewyższa stałe `40 ms` również na `scene13_01` (`26,5%` vs `23,2%` F1; `23,7%` vs `20,1%` fIoU; `1,9%` vs `3,1%` FPR). Globalnie na `MOVING 7` tryb adaptacyjny daje **`+11,49 pp` F1** (`49,52% → 61.01%`), **`+4,31 pp` fIoU** (`38,98% → 43.29%`), **`−41,5%` FPR** (`10,24% → 5.99%`) i `~1,8×` niższą latencję.
3. **Wydajność sprzętowa PC x86 vs fizyczne Raspberry Pi 5**: na laptopie x86 (`i5-13500H`, `2T` Adaptive) wszystkie 10 sekwencji mieści się w **`4,52–7,62 ms/okno`** (**`1,97×–8,85× RT`**, o **`~19%` szybciej** na najcięższych scenach `scene13_05`/`scene13_01` dzięki zastąpieniu 320-pkt skanu Fibonacciego i Sobel+Hesjan przez 3×3 Newton L2-SVM i bezpierwiastkowy Benosman OLS). Poprzednia wersja silnika została zmierzona fizycznie na **Raspberry Pi 5 (4T)** na pełnych sekwencjach VGA (`11,57–12,79 ms/okno`, `1,20×–1,92× RT`, `6,88 Mev/s`, `56,0°C`, `throttled=0x0`); weryfikacja sprzętowa po 4 ulepszeniach SOTA na RPi 5 stanowi kolejny krok (oczekiwany dalszy spadek czasu Modułu II).
4. **Porównanie 1:1 z górną granicą `Oracle GT FOE` (Vicon)**: przy dokładnie tym samym pełnym potoku `M1+M2+M3 Adaptive 15–40 ms` nasz autonomiczny estymator FOE (**ZERO GT**: `F1 = 61.01%`, `fIoU = 43.29%`, `FPR = 5.99%`) osiąga **98.6%** F1 i **95.0%** fIoU prawdziwej 1:1 wyroczni z Viconem (`F1 = 61.84%`, `fIoU = 45.58%`).
5. **Porównanie z referencją `Ref B` ($SO(3)$ + progowanie piku kontrastu IWE, `peak_ratio=1,5`)**: sama gęstość zalignowanego obrazu IWE nie odróżnia słabszych krawędzi tła od IMO (`MOVING 7`: `FPR = 70.83%`, `F1 = 13.34%`, `fIoU = 13.09%`). Dwukanałowa spójność $D_{\text{pol}}$ (Moduł I) redukuje `FPR` do `27.42%`, a pełny potok `M1+M2+M3 (adaptive)` obniża `FPR` **11.8-krotnie** (`70.83% → 5.99%`) i podnosi `F1` **4.6-krotnie** (`13.34% → 61.01%`).
