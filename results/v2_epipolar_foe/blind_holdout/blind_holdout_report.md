# Raport Blind Hold-Out (Pakiet C) — 9 nieużywanych sekwencji EVIMO2v2

> **Protokół (audyt N1 + N2):** test **zamrożonego** potoku (`M1 + M2 + M3 + Visual-Inertial MV+ARE ZUPT + Bramka W3`, `tau = 0,30`) uruchomiony dwukrotnie: **`v1` (`dc4eef0`)** oraz **`v2` (`e483f2a`)** po formalnej podmianie 4 bloków rdzenia pod SOTA (`MV+ARE`, `Benosman OLS/R²`, `Yuan L2-SVM`, `Ray-Space KF`) podyktowanej wyłącznie literaturą — **bez żadnego strojenia pod Hold-Out** (w `v2` F1 na `MOV-5` wyniosło `42,6%` vs `43,2%` w `v1`, `ALL-9` `49,0%` vs `49,1%`, przy wzroście `ALL-9 fIoU` `56,1% → 56,6%` i `px-mIoU` `32,3% → 32,6%`).
> **Zakres rozłączności (N2):** podział jest rozłączny na poziomie **sekwencji/nagrań** (`DEV-10` vs `Hold-Out-9`); wszystkie 9 nagrań hold-out pochodzi z tych samych pokoi EVIMO2 (`scene13/14/15`), więc uogólnienie na zupełnie nowe otoczenie wymaga walidacji na żywych nagraniach z GenX320.
> **Kalibracja (ZERO wycieku hold-out):** `GYRO_BIAS = [-0,0300; 0,0153; 0,0185]` rad/s, `LAG_PRIOR = -19,3 ms` (wyłącznie DEV-10). Wariant `ZERO-GT cal`: bias wyłącznie ze spoczynku DEV (`[-0,0311; 0,0139; 0,0177]`), prior z CMax DEV (`-24,0 ms`).
> **Zakres:** pełna długość wszystkich 9 sekwencji (`2 669` okien adaptacyjnych, `~169,5 mln` zdarzeń; bez przycinania do `2,4 s`) + zestawienie dla pierwszych `2,4 s` (1:1 z DEV-10).

## 1. Wyniki per sekwencja (pełna długość, zamrożony `tau = 0,30`)

| Sekwencja | Czas [s] | Reżim | `P/Tot` | Ref A `F1/FPR` | Moduł I `F1/FPR` | Fixed `F1/FPR/fIoU` | **Adapt `F1/FPR/fIoU`** | 1:1 Oracle `F1/fIoU` | `px-mIoU` (Fast/All) | `P=0` (`0FA% / FPR`) | C++17 2T (`ms / RT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scene13_03` | 12.7 | MOV | 1.42% | 5.1% / 36.4% | 15.9% / 9.6% | 30.1% / 5.0% / 60.1% | **49.7% / 2.2% / 61.5%** | 53.9% / 60.1% | 42.6% / 30.3% | 40.7% / 2.1% | 5.0 ms (`3.5×`) |
| `scene14_00` | 7.9 | MOV | 0.08% | 0.1% / 59.6% | 0.2% / 32.8% | 0.1% / 8.0% / 0.3% | **0.9% / 3.1% / 4.2%** | 1.1% / 4.5% | 3.8% / 3.6% | 26.8% / 3.2% | 6.4 ms (`2.5×`) |
| `scene14_01` | 6.5 | MOV | 0.40% | 1.1% / 52.3% | 1.6% / 34.0% | 14.1% / 3.9% / 18.5% | **21.6% / 2.4% / 29.2%** | 23.1% / 29.3% | 26.1% / 24.4% | 19.8% / 2.3% | 5.9 ms (`3.6×`) |
| `scene15_01` | 3.3 | MOV | 9.16% | 45.0% / 10.5% | 55.0% / 6.0% | 68.2% / 5.5% / 69.1% | **67.2% / 5.5% / 68.4%** | 68.3% / 69.5% | 46.6% / 23.7% | 2.5% / 10.6% | 5.5 ms (`4.0×`) |
| `scene15_03` | 5.7 | MOV | 7.32% | 18.5% / 52.9% | 31.7% / 23.6% | 63.2% / 7.5% / 63.0% | **73.6% / 4.7% / 65.2%** | 73.4% / 65.2% | 27.2% / 22.6% | 29.2% / 3.0% | 5.5 ms (`4.4×`) |
| `scene14_02` | 5.3 | STAT | 8.33% | 29.6% / 24.8% | 32.9% / 19.9% | 38.1% / 19.8% / 50.6% | **40.5% / 17.2% / 56.0%** | 39.9% / 54.7% | 37.2% / 13.8% | 2.1% / 20.4% | 5.2 ms (`6.1×`) |
| `scene15_00` | 6.4 | STAT | 2.89% | 33.6% / 8.3% | 34.6% / 7.7% | 41.9% / 7.8% / 75.2% | **32.6% / 11.4% / 69.8%** | 33.0% / 69.8% | 21.9% / 9.1% | 0.0% / 11.3% | 5.3 ms (`5.2×`) |
| `scene15_04` | 9.2 | STAT | 6.84% | 49.6% / 10.2% | 62.1% / 5.3% | 71.8% / 4.4% / 62.4% | **72.6% / 4.4% / 64.2%** | 71.9% / 60.3% | 31.0% / 19.9% | 5.6% / 4.0% | 5.4 ms (`4.2×`) |
| `scene15_06` | 1.3 | STAT | 34.91% | 74.6% / 19.5% | 74.9% / 18.9% | 85.7% / 20.1% / 88.3% | **82.2% / 21.3% / 90.5%** | 82.2% / 90.5% | 57.2% / 46.9% | 3.8% / 19.7% | 5.7 ms (`5.3×`) |

## 2. Agregaty (Pełna długość sekwencji vs Pierwsze 2,4 s)

| Podział | Wariant | Std `F1` | Std `FPR` | Std `fIoU` | AllMov `F1` (bez wykl.) | `SlowRec` | `px-mIoU` Fast (`d=0`) | `px-mIoU` All (`d=0`) | `P=0` `0FA%` | `P=0` `FPR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pełna dł. — **MOVING** | Ref A (R=I) | 14.0% | 42.3% | 26.4% | 15.7% | 56.6% | 11.2% | 9.9% | 0.4% | 42.7% |
| Pełna dł. — **MOVING** | Moduł I (SO(3)) | 20.9% | 21.2% | 33.0% | 20.6% | 32.5% | 14.1% | 12.6% | 7.6% | 21.8% |
| Pełna dł. — **MOVING** | M1+M2 Oracle FOE (40ms, bez M3) | 28.9% | 6.8% | 34.8% | 26.9% | 28.4% | 18.6% | 14.7% | 10.8% | 7.1% |
| Pełna dł. — **MOVING** | M1+M2+M3 Fixed 40ms | 35.1% | 6.0% | 42.2% | 35.1% | 29.6% | 23.4% | 18.6% | 23.4% | 6.4% |
| Pełna dł. — **MOVING** | **M1+M2+M3 Adapt 15–40ms** | 42.6% | 3.6% | 45.7% | 40.3% | 23.7% | 29.3% | 20.9% | 23.8% | 4.2% |
| Pełna dł. — **MOVING** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 42.6% | 3.5% | 45.4% | 40.3% | 23.5% | 29.1% | 20.8% | 23.4% | 4.2% |
| Pełna dł. — **MOVING** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 44.0% | 3.3% | 45.7% | 40.8% | 20.0% | 29.7% | 20.6% | 26.3% | 3.9% |
| Pełna dł. — **ALL_9** | Ref A (R=I) | 28.6% | 30.5% | 37.7% | 34.9% | 53.8% | 17.0% | 14.1% | 0.5% | 29.9% |
| Pełna dł. — **ALL_9** | Moduł I (SO(3)) | 34.3% | 17.5% | 42.6% | 37.9% | 39.1% | 17.9% | 16.6% | 5.8% | 17.7% |
| Pełna dł. — **ALL_9** | M1+M2 Oracle FOE (40ms, bez M3) | 38.9% | 9.5% | 43.5% | 41.4% | 36.8% | 21.7% | 18.2% | 7.7% | 9.5% |
| Pełna dł. — **ALL_9** | M1+M2+M3 Fixed 40ms | 45.9% | 9.1% | 54.2% | 47.0% | 37.5% | 28.5% | 23.8% | 17.9% | 9.1% |
| Pełna dł. — **ALL_9** | **M1+M2+M3 Adapt 15–40ms** | 49.0% | 8.0% | 56.6% | 46.0% | 28.4% | 32.6% | 21.6% | 14.5% | 8.5% |
| Pełna dł. — **ALL_9** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 49.0% | 8.0% | 56.3% | 45.9% | 28.3% | 32.5% | 21.4% | 14.4% | 8.4% |
| Pełna dł. — **ALL_9** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 49.6% | 7.9% | 56.0% | 50.5% | 31.9% | 32.4% | 22.3% | 16.1% | 8.3% |
| Pełna dł. — **STATIC** | Ref A (R=I) | 46.9% | 15.7% | 51.9% | 58.9% | 50.3% | 24.4% | 19.4% | 0.7% | 14.0% |
| Pełna dł. — **STATIC** | Moduł I (SO(3)) | 51.1% | 12.9% | 54.6% | 59.5% | 47.4% | 22.6% | 21.7% | 3.5% | 12.5% |
| Pełna dł. — **STATIC** | M1+M2 Oracle FOE (40ms, bez M3) | 51.4% | 12.9% | 54.4% | 59.6% | 47.3% | 25.5% | 22.5% | 3.9% | 12.4% |
| Pełna dł. — **STATIC** | M1+M2+M3 Fixed 40ms | 59.4% | 13.0% | 69.1% | 62.0% | 47.3% | 34.9% | 30.3% | 10.9% | 12.4% |
| Pełna dł. — **STATIC** | **M1+M2+M3 Adapt 15–40ms** | 57.0% | 13.6% | 70.1% | 53.2% | 34.3% | 36.8% | 22.4% | 2.9% | 13.9% |
| Pełna dł. — **STATIC** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 57.0% | 13.5% | 69.9% | 52.9% | 34.3% | 36.7% | 22.2% | 3.1% | 13.8% |
| Pełna dł. — **STATIC** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 56.7% | 13.7% | 68.8% | 62.6% | 46.8% | 35.8% | 24.4% | 3.3% | 13.8% |
| Pierwsze 2,4 s — **MOVING** | Ref A (R=I) | 27.6% | 33.3% | 42.8% | 30.0% | 59.4% | 18.4% | 16.8% | 0.4% | 35.2% |
| Pierwsze 2,4 s — **MOVING** | Moduł I (SO(3)) | 35.3% | 24.3% | 52.3% | 34.2% | 38.4% | 23.3% | 22.0% | 1.4% | 24.8% |
| Pierwsze 2,4 s — **MOVING** | M1+M2 Oracle FOE (40ms, bez M3) | 35.4% | 12.4% | 52.6% | 33.9% | 36.6% | 26.8% | 22.2% | 3.8% | 13.0% |
| Pierwsze 2,4 s — **MOVING** | M1+M2+M3 Fixed 40ms | 41.0% | 13.5% | 66.0% | 41.2% | 49.4% | 34.3% | 29.2% | 10.9% | 14.3% |
| Pierwsze 2,4 s — **MOVING** | **M1+M2+M3 Adapt 15–40ms** | 41.6% | 10.2% | 69.5% | 40.2% | 42.7% | 42.4% | 30.4% | 11.9% | 11.0% |
| Pierwsze 2,4 s — **MOVING** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 41.6% | 10.3% | 69.4% | 40.1% | 42.6% | 42.3% | 30.4% | 11.9% | 11.2% |
| Pierwsze 2,4 s — **MOVING** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 41.5% | 9.8% | 68.9% | 39.7% | 40.9% | 42.5% | 29.7% | 15.0% | 10.9% |
| Pierwsze 2,4 s — **ALL_9** | Ref A (R=I) | 26.7% | 25.8% | 41.0% | 37.0% | 54.2% | 19.6% | 17.0% | 0.6% | 26.5% |
| Pierwsze 2,4 s — **ALL_9** | Moduł I (SO(3)) | 31.5% | 19.7% | 53.6% | 39.1% | 42.9% | 23.1% | 20.8% | 1.6% | 20.2% |
| Pierwsze 2,4 s — **ALL_9** | M1+M2 Oracle FOE (40ms, bez M3) | 31.4% | 13.0% | 45.8% | 38.8% | 41.8% | 24.3% | 21.1% | 3.1% | 13.5% |
| Pierwsze 2,4 s — **ALL_9** | M1+M2+M3 Fixed 40ms | 35.1% | 13.5% | 55.4% | 44.2% | 47.9% | 29.9% | 28.1% | 9.3% | 14.2% |
| Pierwsze 2,4 s — **ALL_9** | **M1+M2+M3 Adapt 15–40ms** | 37.2% | 11.8% | 66.7% | 39.0% | 36.4% | 42.8% | 24.8% | 8.0% | 12.6% |
| Pierwsze 2,4 s — **ALL_9** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 37.2% | 11.8% | 66.3% | 39.1% | 36.5% | 42.6% | 24.6% | 8.1% | 12.7% |
| Pierwsze 2,4 s — **ALL_9** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 37.0% | 11.6% | 62.7% | 42.4% | 42.0% | 41.1% | 25.8% | 10.4% | 12.6% |
| Pierwsze 2,4 s — **STATIC** | Ref A (R=I) | 25.5% | 16.3% | 39.2% | 45.7% | 50.2% | 20.8% | 17.1% | 0.8% | 15.6% |
| Pierwsze 2,4 s — **STATIC** | Moduł I (SO(3)) | 26.6% | 13.9% | 54.9% | 45.2% | 46.2% | 22.9% | 19.9% | 1.8% | 14.4% |
| Pierwsze 2,4 s — **STATIC** | M1+M2 Oracle FOE (40ms, bez M3) | 26.3% | 13.7% | 39.0% | 44.9% | 45.6% | 21.7% | 20.2% | 2.2% | 14.1% |
| Pierwsze 2,4 s — **STATIC** | M1+M2+M3 Fixed 40ms | 27.6% | 13.4% | 44.7% | 47.8% | 46.7% | 25.5% | 27.3% | 7.2% | 13.9% |
| Pierwsze 2,4 s — **STATIC** | **M1+M2+M3 Adapt 15–40ms** | 31.7% | 13.8% | 63.9% | 37.4% | 31.6% | 43.2% | 20.6% | 3.1% | 14.7% |
| Pierwsze 2,4 s — **STATIC** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 31.7% | 13.7% | 63.3% | 37.7% | 31.9% | 42.9% | 20.3% | 3.4% | 14.6% |
| Pierwsze 2,4 s — **STATIC** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | 31.4% | 13.8% | 56.4% | 45.7% | 42.8% | 39.6% | 22.8% | 4.6% | 14.7% |

## 3. Kluczowe wnioski, historia wersji (v1 vs v2) i weryfikacja strumieniowego C++17 (N8)

1. **Historia dwóch uruchomień Blind Hold-Out (`N1` — brak strojenia pod zbiór testowy):**
   - **`v1` (`dc4eef0`, przed formalizacją 4 bloków SOTA):** `MOV-5`: `F1 = 43,2%`, `FPR = 3,5%`, `fIoU = 45,8%`, `px-mIoU = 29,4%`; `ALL-9`: `F1 = 49,1%`, `FPR = 8,0%`, `fIoU = 56,1%`, `px-mIoU = 32,3%`; `STAT-4`: `F1 = 56,5%`, `fIoU = 69,0%`.
   - **`v2` (`e483f2a`, po formalnej wymianie 4 bloków SOTA, zamrożone ostatecznie):** `MOV-5`: **`F1 = 42,6%`**, **`FPR = 3,6%`**, **`fIoU = 45,7%`**, **`px-mIoU = 29,3%`** (`100,0%` fIoU 1:1 Oracle `45,7%`); `ALL-9`: **`F1 = 49,0%`**, **`FPR = 8,0%`**, **`fIoU = 56,6%`** (`+0,6 pp` nad 1:1 Oracle `56,0%`), **`px-mIoU = 32,6%`**; `STAT-4`: **`F1 = 57,0%`**, **`fIoU = 70,1%`**.
2. **Zero zależności od Vicona nawet w kalibracji:** wariant ze stałymi 100% ZERO-GT (`GYRO_BIAS` ze spoczynku DEV + `LAG_PRIOR` z CMax DEV) daje **`F1 = 49,0%`, `fIoU = 56,3%`, `px-mIoU = 32,5%`** (różnica `≤ 0,3 pp`).
3. **Brak sztucznego zawyżania przez pasmo wykluczenia `0,05–0,30 m/s`:** bez jakiegokolwiek wykluczenia obiektów wolnych (`AllMov F1`, wszystkie `v > 0,05 m/s`) wynik na `ALL-9` to **`46,0%`** (`MOV-5`: `40,3%`), a czułość na obiekty wolne (`SlowRec`) wynosi `23,7%` w ruchu kamery (ograniczenie fizyczne braku głębi $Z$).
4. **Wyjaśnienie przypadku `scene14_00` (`F1 = 0,9%`, 1:1 Oracle `1,1%`):** ekstremalna nierównowaga klas (`P = 30 130` zdarzeń na `39,2 mln` zdarzeń tła → **`P/Tot = 0,08%`**, proporcja `1 : 1 300`, `429/477` pustych okien). Mimo to potok zbija FPR **19-krotnie** (`59,6% → 3,1%`, `26,8%` pustych klatek z dokładnie `0` FA).
5. **Audyt pustych klatek (`P = 0`) i Visual-Inertial MV+ARE ZUPT:** w ruchu (`MOV-5`) `FPR` na pustych klatkach wynosi **`4,2%`** (`23,8%` klatek bez żadnego FA, na `scene13_03` aż `40,7%` przy `EmpFPR = 2,1%`). W scenach statycznych (`STAT-4`) `EmpFPR = 13,9%` (nieoznakowane dłonie i migotanie 100 Hz — docelowo redukowane sprzętowym filtrem AFK w GenX320 lub modułem `PI-RefineNet` na Hailo-8). `Visual-Inertial ZUPT` zanotował **`0,0%` fałszywych nadpisań** na wszystkich 4 statycznych sekwencjach hold-out.
6. **Zgodność wdrażanego silnika strumieniowego C++17 `ImoPipeline` z ocenianym Pythonem (`N8`, `audit_n8_cpp_streaming.json`):** uruchomienie rzeczywistego trybu strumieniowego (`--stream-eval`, paczki MIPI `2 ms` + IMU `1 kHz` + **online Auto-Sync**) na wszystkich 9 sekwencjach Hold-Out potwierdziło pełną spójność end-to-end:
   - **Python Offline (ref.):** `ALL-9 F1 = 49,0%`, `FPR = 8,02%`, `fIoU = 56,6%`, `AllMov F1 = 46,0%`, `px-mIoU = 21,6%` (`MOV-5`: `42,6%` / `3,58%` / `45,7%`).
   - **C++17 Streaming (`online Auto-Sync`, bias DEV-10):** `ALL-9 F1 = 47,9%`, `FPR = 8,53%`, `fIoU = 54,9%`, `AllMov F1 = 46,0%`, `px-mIoU = 20,8%` (`MOV-5`: `41,5%` / `3,58%` / `44,4%`).
   - **C++17 Streaming 100% online (`+ auto_gyro_bias_online`, ZERO stałych kalibracyjnych):** `ALL-9 F1 = 50,2%`, `fIoU = 55,3%`, `AllMov F1 = 46,6%` (`MOV-5`: `43,2%` / `3,15%` / `44,0%`; uwaga: pierwsze `0,8 s` konsumowane jest przez okno rozruchowe estymacji biasu).
   - Czas C++17 2T (PC x86): **`5,0–6,4 ms/okno` (`2,5×–6,1×` RT)**, **`0` różnic `1T == 2T`**.
7. **Bezpośrednie porównanie z rywalami SOTA na Blind Hold-Out 9/9 (`N3`, `audit_n3_holdout_sota.json`):**
   - **Pełne `2 629` okien (`ALL-9` / `MOV-5`):** `VCMax-IMU` (`14,2 ms`: `17,1% / 10,4% F1`, `41,1% / 42,2% FPR`, `38,7% / 25,0% fIoU`) vs **`Ours 0 NN`** (`49,0% / 42,6% F1`, `8,0% / 3,6% FPR`, `56,6% / 45,7% fIoU`) vs **`Ours Hybryda`** (`66,8% / 58,1% F1`, `2,8% / 1,2% FPR`, `59,9% / 50,1% fIoU`).
   - **Zbalansowana podpróbka 1:1 (`36` okien, `4/seq`):** na **`MOV-5`** beztreningowy `Ours 0 NN` wyprzedza nawet oficjalny `EMSGC` (`37,3% vs 36,6% F1`, `6,24% vs 6,37% FPR`, `29,8% vs 26,6% AllMov F1`) przy przyspieszeniu `~4 900×` (`~5,8 ms` vs `28,4 s`). Na **`STAT-4`** `EMSGC` osiąga świetne `83,0% F1 / 0,82% FPR` (vs `52,7% / 14,3%` `0 NN`), lecz **`Ours Hybryda`** wygrywa z `EMSGC` we wszystkich metrykach na `ALL-9` (`60,4% vs 57,2% F1`, `2,58% vs 3,90% FPR`, `41,7% vs 41,1% fIoU`, `55,9% vs 43,4% AllMov F1`).
