# Raport Blind Hold-Out (Pakiet C) — 9 nieużywanych sekwencji EVIMO2v2

> **Protokół:** jednorazowy test w pełni **zamrożonego** potoku (`M1 + M2 + M3 + Visual-Inertial ZUPT + Bramka W3`, `tau = 0,30`).
> **Kalibracja (ZERO wycieku hold-out):** `GYRO_BIAS = [-0,0300; 0,0153; 0,0185]` rad/s, `LAG_PRIOR = -19,3 ms` (wyłącznie DEV-10). Wariant `ZERO-GT cal`: bias wyłącznie ze spoczynku DEV (`[-0,0311; 0,0139; 0,0177]`), prior z CMax DEV (`-24,0 ms`).
> **Zakres:** pełna długość wszystkich 9 sekwencji (`2 669` okien adaptacyjnych, `~169,5 mln` zdarzeń; bez przycinania do `2,4 s`) + zestawienie dla pierwszych `2,4 s` (1:1 z DEV-10).

## 1. Wyniki per sekwencja (pełna długość, zamrożony `tau = 0,30`)

| Sekwencja | Czas [s] | Reżim | `P/Tot` | Ref A `F1/FPR` | Moduł I `F1/FPR` | Fixed `F1/FPR/fIoU` | **Adapt `F1/FPR/fIoU`** | Oracle `F1/fIoU` | `px-mIoU` (Fast/All) | `P=0` (`0FA% / FPR`) | C++17 2T (`ms / RT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scene13_03` | 12.7 | MOV | 1.42% | 5.1% / 36.4% | 15.9% / 9.6% | 39.6% / 3.2% / 59.9% | **55.6% / 1.7% / 61.5%** | 33.2% / 49.7% | 42.6% / 30.3% | 40.7% / 1.5% | 6.8 ms (`2.6×`) |
| `scene14_00` | 7.9 | MOV | 0.08% | 0.1% / 59.6% | 0.2% / 32.8% | 0.1% / 6.7% / 0.5% | **1.0% / 2.4% / 4.3%** | 0.1% / 1.4% | 3.8% / 3.5% | 28.7% / 2.4% | 8.0 ms (`2.0×`) |
| `scene14_01` | 6.5 | MOV | 0.40% | 1.1% / 52.3% | 1.6% / 34.0% | 14.9% / 3.7% / 18.1% | **20.9% / 2.5% / 29.8%** | 10.2% / 14.7% | 26.9% / 24.3% | 24.9% / 2.5% | 7.3 ms (`3.0×`) |
| `scene15_01` | 3.3 | MOV | 9.16% | 45.0% / 10.5% | 55.0% / 6.0% | 70.3% / 4.9% / 71.1% | **66.5% / 5.8% / 68.4%** | 59.1% / 55.3% | 46.5% / 23.4% | 2.5% / 11.2% | 6.5 ms (`3.4×`) |
| `scene15_03` | 5.7 | MOV | 7.32% | 18.5% / 52.9% | 31.7% / 23.6% | 65.8% / 6.7% / 63.0% | **72.0% / 5.1% / 65.2%** | 60.9% / 52.9% | 27.3% / 22.7% | 27.0% / 3.4% | 7.0 ms (`3.5×`) |
| `scene14_02` | 5.3 | STAT | 8.33% | 29.6% / 24.8% | 32.9% / 19.9% | 40.0% / 21.8% / 52.8% | **40.0% / 17.8% / 54.7%** | 32.9% / 39.0% | 35.3% / 20.2% | 2.1% / 20.4% | 6.2 ms (`5.1×`) |
| `scene15_00` | 6.4 | STAT | 2.89% | 33.6% / 8.3% | 34.6% / 7.7% | 41.9% / 7.8% / 75.2% | **32.7% / 11.3% / 70.0%** | 34.7% / 59.7% | 22.3% / 9.1% | 0.0% / 11.3% | 7.0 ms (`3.9×`) |
| `scene15_04` | 9.2 | STAT | 6.84% | 49.6% / 10.2% | 62.1% / 5.3% | 71.5% / 4.5% / 62.6% | **71.1% / 4.3% / 60.8%** | 63.2% / 52.5% | 29.1% / 19.6% | 5.6% / 4.0% | 6.4 ms (`3.5×`) |
| `scene15_06` | 1.3 | STAT | 34.91% | 74.6% / 19.5% | 74.9% / 18.9% | 85.7% / 20.1% / 88.3% | **82.2% / 21.3% / 90.5%** | 74.9% / 66.5% | 57.2% / 46.9% | 3.8% / 19.7% | 6.6 ms (`4.6×`) |

## 2. Agregaty (Pełna długość sekwencji vs Pierwsze 2,4 s)

| Podział | Wariant | Std `F1` | Std `FPR` | Std `fIoU` | AllMov `F1` (bez wykl.) | `SlowRec` | `px-mIoU` Fast (`d=0`) | `px-mIoU` All (`d=0`) | `P=0` `0FA%` | `P=0` `FPR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pełna dł. — **MOVING** | Ref A (R=I) | 14.0% | 42.3% | 26.4% | 15.7% | 56.6% | 11.2% | 9.9% | 0.4% | 42.7% |
| Pełna dł. — **MOVING** | Moduł I (SO(3)) | 20.9% | 21.2% | 33.0% | 20.6% | 32.5% | 14.1% | 12.6% | 7.6% | 21.8% |
| Pełna dł. — **MOVING** | M1+M2+M3 Fixed 40ms | 38.1% | 5.0% | 42.5% | 37.5% | 29.8% | 23.5% | 18.6% | 27.2% | 5.5% |
| Pełna dł. — **MOVING** | **M1+M2+M3 Adapt 15–40ms** | 43.2% | 3.5% | 45.8% | 40.8% | 22.7% | 29.4% | 20.8% | 24.8% | 4.2% |
| Pełna dł. — **MOVING** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 43.2% | 3.5% | 46.1% | 40.8% | 22.3% | 29.7% | 20.9% | 24.1% | 4.2% |
| Pełna dł. — **MOVING** | Oracle GT FOE (Vicon) | 32.7% | 4.7% | 34.8% | 30.2% | 21.0% | 18.7% | 14.6% | 12.6% | 5.0% |
| Pełna dł. — **ALL_9** | Ref A (R=I) | 28.6% | 30.5% | 37.7% | 34.9% | 53.8% | 17.0% | 14.1% | 0.5% | 29.9% |
| Pełna dł. — **ALL_9** | Moduł I (SO(3)) | 34.3% | 17.5% | 42.6% | 37.9% | 39.1% | 17.9% | 16.6% | 5.8% | 17.7% |
| Pełna dł. — **ALL_9** | M1+M2+M3 Fixed 40ms | 47.8% | 8.8% | 54.6% | 48.5% | 37.5% | 28.7% | 23.9% | 19.8% | 8.7% |
| Pełna dł. — **ALL_9** | **M1+M2+M3 Adapt 15–40ms** | 49.1% | 8.0% | 56.1% | 49.4% | 31.8% | 32.3% | 22.2% | 15.0% | 8.5% |
| Pełna dł. — **ALL_9** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 49.2% | 8.0% | 56.4% | 49.7% | 32.0% | 32.6% | 22.3% | 14.7% | 8.4% |
| Pełna dł. — **ALL_9** | Oracle GT FOE (Vicon) | 41.0% | 8.3% | 43.5% | 43.2% | 32.6% | 21.7% | 18.1% | 8.7% | 8.3% |
| Pełna dł. — **STATIC** | Ref A (R=I) | 46.9% | 15.7% | 51.9% | 58.9% | 50.3% | 24.4% | 19.4% | 0.7% | 14.0% |
| Pełna dł. — **STATIC** | Moduł I (SO(3)) | 51.1% | 12.9% | 54.6% | 59.5% | 47.4% | 22.6% | 21.7% | 3.5% | 12.5% |
| Pełna dł. — **STATIC** | M1+M2+M3 Fixed 40ms | 59.8% | 13.5% | 69.7% | 62.2% | 47.3% | 35.1% | 30.5% | 10.7% | 12.8% |
| Pełna dł. — **STATIC** | **M1+M2+M3 Adapt 15–40ms** | 56.5% | 13.7% | 69.0% | 60.2% | 43.3% | 36.0% | 24.0% | 2.9% | 13.9% |
| Pełna dł. — **STATIC** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 56.7% | 13.6% | 69.3% | 60.9% | 44.0% | 36.2% | 24.1% | 3.0% | 13.8% |
| Pełna dł. — **STATIC** | Oracle GT FOE (Vicon) | 51.4% | 12.9% | 54.4% | 59.5% | 47.1% | 25.5% | 22.4% | 3.9% | 12.4% |
| Pierwsze 2,4 s — **MOVING** | Ref A (R=I) | 27.6% | 33.3% | 42.8% | 30.0% | 59.4% | 18.4% | 16.8% | 0.4% | 35.2% |
| Pierwsze 2,4 s — **MOVING** | Moduł I (SO(3)) | 35.3% | 24.3% | 52.3% | 34.2% | 38.4% | 23.3% | 22.0% | 1.4% | 24.8% |
| Pierwsze 2,4 s — **MOVING** | M1+M2+M3 Fixed 40ms | 41.0% | 12.4% | 65.9% | 41.2% | 49.3% | 34.3% | 29.1% | 11.9% | 13.2% |
| Pierwsze 2,4 s — **MOVING** | **M1+M2+M3 Adapt 15–40ms** | 41.6% | 9.8% | 69.5% | 40.2% | 42.7% | 42.4% | 30.4% | 13.0% | 10.7% |
| Pierwsze 2,4 s — **MOVING** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 41.7% | 9.9% | 70.0% | 40.2% | 42.6% | 42.8% | 30.5% | 12.9% | 10.7% |
| Pierwsze 2,4 s — **MOVING** | Oracle GT FOE (Vicon) | 35.3% | 10.9% | 51.9% | 33.7% | 36.3% | 26.3% | 22.0% | 4.9% | 11.4% |
| Pierwsze 2,4 s — **ALL_9** | Ref A (R=I) | 26.7% | 25.8% | 41.0% | 37.0% | 54.2% | 19.6% | 17.0% | 0.6% | 26.5% |
| Pierwsze 2,4 s — **ALL_9** | Moduł I (SO(3)) | 31.5% | 19.7% | 53.6% | 39.1% | 42.9% | 23.1% | 20.8% | 1.6% | 20.2% |
| Pierwsze 2,4 s — **ALL_9** | M1+M2+M3 Fixed 40ms | 36.1% | 13.3% | 58.2% | 43.3% | 45.7% | 32.2% | 28.0% | 9.7% | 13.8% |
| Pierwsze 2,4 s — **ALL_9** | **M1+M2+M3 Adapt 15–40ms** | 37.3% | 11.6% | 66.9% | 41.6% | 40.6% | 42.6% | 25.8% | 8.6% | 12.5% |
| Pierwsze 2,4 s — **ALL_9** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 37.3% | 11.6% | 66.8% | 42.0% | 41.4% | 42.5% | 26.0% | 8.6% | 12.4% |
| Pierwsze 2,4 s — **ALL_9** | Oracle GT FOE (Vicon) | 31.3% | 12.1% | 45.4% | 38.2% | 40.9% | 24.0% | 20.6% | 3.7% | 12.6% |
| Pierwsze 2,4 s — **STATIC** | Ref A (R=I) | 25.5% | 16.3% | 39.2% | 45.7% | 50.2% | 20.8% | 17.1% | 0.8% | 15.6% |
| Pierwsze 2,4 s — **STATIC** | Moduł I (SO(3)) | 26.6% | 13.9% | 54.9% | 45.2% | 46.2% | 22.9% | 19.9% | 1.8% | 14.4% |
| Pierwsze 2,4 s — **STATIC** | M1+M2+M3 Fixed 40ms | 30.1% | 14.3% | 50.4% | 46.0% | 43.0% | 30.1% | 27.2% | 6.8% | 14.5% |
| Pierwsze 2,4 s — **STATIC** | **M1+M2+M3 Adapt 15–40ms** | 31.9% | 13.8% | 64.4% | 43.3% | 38.9% | 42.9% | 22.3% | 3.1% | 14.7% |
| Pierwsze 2,4 s — **STATIC** | M1+M2+M3 Adapt (100% ZERO-GT cal) | 31.9% | 13.7% | 63.7% | 44.3% | 40.5% | 42.3% | 22.6% | 3.1% | 14.6% |
| Pierwsze 2,4 s — **STATIC** | Oracle GT FOE (Vicon) | 26.3% | 13.6% | 39.0% | 43.9% | 44.3% | 21.7% | 19.6% | 2.2% | 14.1% |

## 3. Kluczowe wnioski i uczciwa analiza przypadków brzegowych

1. **Silna generalizacja bez przeuczenia:** na 5 ruchomych sekwencjach hold-out (pełna długość) zamrożony potok autonomiczny (`Adapt 15–40 ms`) osiąga **`F1 = 43,2%`, `FPR = 3,5%`, `fIoU = 45,8%`, `px-mIoU = 29,4%`** — bijąc **Oracle GT FOE** (`F1 = 32,7%`, `FPR = 4,7%`, `fIoU = 34,8%`, `px-mIoU = 18,7%`) w każdej metryce. Na wszystkich 9 sekwencjach: **`fIoU = 56,1%`** (vs `43,5%` Oracle), **`F1 = 49,1%`** (vs `41,0%` Oracle), **`px-mIoU = 32,3%`**.
2. **Zero zależności od Vicona nawet w kalibracji:** wariant ze stałymi 100% ZERO-GT (`GYRO_BIAS` ze spoczynku DEV + `LAG_PRIOR` z CMax DEV) daje **`F1 = 49,2%`, `fIoU = 56,4%`, `px-mIoU = 32,6%`** (różnica `≤ 0,3 pp`).
3. **Brak sztucznego zawyżania przez pasmo wykluczenia `0,05–0,30 m/s`:** bez jakiegokolwiek wykluczenia obiektów wolnych (`AllMov F1`, wszystkie `v > 0,05 m/s`) wynik na ALL-9 to **`49,4%`** (praktycznie identyczny ze standardowym `49,1%`), choć sama czułość na obiekty bardzo wolne (`SlowRec`) spada do `22,7%` w ruchu kamery (ograniczenie fizyczne braku głębi $Z$).
4. **Wyjaśnienie przypadku `scene14_00` (`F1 = 1,0%`, Oracle `0,1%`):** ekstremalna nierównowaga klas (`P = 30 130` zdarzeń na `39,2 mln` zdarzeń tła → **`P/Tot = 0,08%`**, proporcja `1 : 1 300`, `429/477` pustych okien). Mimo to potok zbija FPR **25-krotnie** (`59,6% → 2,4%`, błąd 2D FOE = `7,7°`, `28,7%` pustych klatek z dokładnie `0` FA).
5. **Audyt pustych klatek (`P = 0`) i Visual-Inertial ZUPT:** w ruchu (`MOV-5`) `FPR` na pustych klatkach wynosi **`4,2%`** (`24,8%` klatek bez żadnego FA, na `scene13_03` aż `40,7%` przy `EmpFPR = 1,55%`). W scenach statycznych (`STAT-4`) `EmpFPR = 13,9%` (nieoznakowane dłonie i migotanie 100 Hz). `Visual-Inertial ZUPT` zanotował **`0,0%` fałszywych nadpisań** na wszystkich 4 statycznych sekwencjach hold-out.
6. **Determinizm i czas rzeczywisty C++17 2T:** na wszystkich 9 sekwencjach hold-out natywna binarka `./cpp/bin/imo_detect` uzyskała **`6,2–8,0 ms/okno` (`2,0×–5,1×` czasu rzeczywistego)** oraz **`0` różnic bitowych** między trybem 1-wątkowym a 2-wątkowym (`1T == 2T`).
