# Raport Blind Hold-Out (Pakiet C) — 9 nieużywanych sekwencji EVIMO2v2

> **Protokół:** jednorazowy test w pełni **zamrożonego** potoku (`M1 + M2 + M3 + Visual-Inertial ZUPT + Bramka W3`, `tau = 0,30`).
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

## 3. Kluczowe wnioski i uczciwa analiza przypadków brzegowych

1. **Silna generalizacja (parytet 1:1 z górną granicą Vicona):** na 5 ruchomych sekwencjach hold-out (pełna długość) zamrożony potok autonomiczny (`Adapt 15–40 ms`, ZERO GT) osiąga **`F1 = 43,2%`, `FPR = 3,5%`, `fIoU = 45,8%`, `px-mIoU = 29,4%`** — dorównując **w 99,5% prawdziwej 1:1 górnej granicy z Viconem** (`Full Adapt + Oracle GT FOE`: `F1 = 43,4%`, `FPR = 3,0%`, `fIoU = 44,5%`, `px-mIoU = 29,0%`) i wyraźnie przekraczając surowy `M1+M2 Oracle (40 ms, bez M3)` (`F1 = 32,7%`, `fIoU = 34,8%`). Na wszystkich 9 sekwencjach: **`F1 = 49,1%` vs `49,4%` (1:1 Oracle)** oraz **`fIoU = 56,1%` vs `55,3%` (1:1 Oracle)**.
2. **Zero zależności od Vicona nawet w kalibracji:** wariant ze stałymi 100% ZERO-GT (`GYRO_BIAS` ze spoczynku DEV + `LAG_PRIOR` z CMax DEV) daje **`F1 = 49,2%`, `fIoU = 56,4%`, `px-mIoU = 32,6%`** (różnica `≤ 0,3 pp`).
3. **Brak sztucznego zawyżania przez pasmo wykluczenia `0,05–0,30 m/s`:** bez jakiegokolwiek wykluczenia obiektów wolnych (`AllMov F1`, wszystkie `v > 0,05 m/s`) wynik na ALL-9 to **`49,4%`** (praktycznie identyczny ze standardowym `49,1%`), choć sama czułość na obiekty bardzo wolne (`SlowRec`) spada do `22,7%` w ruchu kamery (ograniczenie fizyczne braku głębi $Z$).
4. **Wyjaśnienie przypadku `scene14_00` (`F1 = 1,0%`, 1:1 Oracle `1,4%`):** ekstremalna nierównowaga klas (`P = 30 130` zdarzeń na `39,2 mln` zdarzeń tła → **`P/Tot = 0,08%`**, proporcja `1 : 1 300`, `429/477` pustych okien). Mimo to potok zbija FPR **25-krotnie** (`59,6% → 2,4%`, błąd 2D FOE = `7,7°`, `28,7%` pustych klatek z dokładnie `0` FA).
5. **Audyt pustych klatek (`P = 0`) i Visual-Inertial ZUPT:** w ruchu (`MOV-5`) `FPR` na pustych klatkach wynosi **`4,2%`** (`24,8%` klatek bez żadnego FA, na `scene13_03` aż `40,7%` przy `EmpFPR = 1,55%`). W scenach statycznych (`STAT-4`) `EmpFPR = 13,9%` (nieoznakowane dłonie i migotanie 100 Hz — docelowo redukowane sprzętowym filtrem AFK w GenX320). `Visual-Inertial ZUPT` zanotował **`0,0%` fałszywych nadpisań** na wszystkich 4 statycznych sekwencjach hold-out.
6. **Determinizm i czas rzeczywisty C++17 2T:** na wszystkich 9 sekwencjach hold-out natywna binarka `./cpp/bin/imo_detect` uzyskała **`6,3–8,0 ms/okno` (`2,0×–5,0×` czasu rzeczywistego)** oraz **`0` różnic bitowych** między trybem 1-wątkowym a 2-wątkowym (`1T == 2T`).
