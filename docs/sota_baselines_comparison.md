# Bezpośrednie porównanie SOTA na EVIMO2v2 (`left_camera`): Nasz potok C++17 vs EMSGC vs VCMax

> **Cel dokumentu:** Rzetelne, kontrolowane porównanie naszego bezsieciowego potoku (`Moduł I + II + III`, czysty C++17 STL, ZERO Ground Truth) z dwoma klasycznymi / współczesnymi algorytmami State-of-the-Art z nurtu maksymalizacji kontrastu (CMax):
> 1. **EMSGC** — Zhou et al. (*IEEE TNNLS 2021/2023*), **100% niezmodyfikowany oficjalny kod C++** ([`baselines/emsgc/`](../baselines/emsgc/)),
> 2. **VCMax** — Yamaki, Shiba, Gallego & Aoki (*IEEE/CVF CVPRW 2025*, `arXiv:2504.18447`), **wierna reprodukcja analityczna w C++17** ([`baselines/vcmax/vcmax_repro.cpp`](../baselines/vcmax/vcmax_repro.cpp)) — ponieważ oficjalne repozytorium autorów zawiera na ten moment wyłącznie plik `README.md`.
>
> Wszystkie metody zostały uruchomione na **tych samych 10 sekwencjach EVIMO2v2 `left_camera` (`640×480`)**, na **tych samych 100 oknach czasowych (`40 ms`)**, zmierzone **tym samym skryptem metryk** ([`scripts/benchmark_sota_baselines.py`](../scripts/benchmark_sota_baselines.py)) i **tym samym zegarem CPU** (`std::chrono::high_resolution_clock`, sekwencyjnie bez rywalizacji o rdzenie).

---

## 1. Podsumowanie faktów (Executive Summary)

Na wspólnym zbiorze **7 sekwencji z ruchem kamery (`MOVING 7`, 70 okien 40 ms)** oraz pełnym zbiorze **10 sekwencji (`ALL 10`, 100 okien 40 ms)** na procesorze **`13th Gen Intel Core i5-13500H`** (finalny silnik po wszystkich 4 ulepszeniach SOTA: Skog MV+ARE, Benosman OLS/$R^2$, Yuan L2-SVM, Ray-Space KF):

1. **Jakość segmentacji (bez żadnego GT):**
   - W trybie w pełni nienadzorowanym (**ZERO GT**) nasz potok `Ours M1+M2+M3 (fixed 40 ms, τ=0,30)` osiąga na `MOVING 7` **`56,8% F1`**, **`44,3% fIoU (d=6)`**, **`32,2% IoU raw (d=0)`** przy **`8,33% FPR`** (a w wariancie `τ=0,50`: **`1,89% FPR`** przy `56,9% F1`), zaś główny wariant adaptacyjny **`Ours adaptive (15–40 ms)`** na pełnych `2,4 s` uzyskuje **`61,0% F1`**, **`43,2% fIoU`**, **`34,7% IoU raw`** przy **`5,99% FPR`**.
   - Oficjalny **EMSGC (nienadzorowany: największy klaster = tło)** uzyskuje na tych samych oknach `MOVING 7` **`40,4% F1`**, **`39,9% fIoU (d=6)`**, **`19,3% IoU raw (d=0)`** przy **`18,78% FPR`**.
   - Gdy damy **EMSGC wyrocznię doboru klastrów (`oracle-match`)**, eliminując niejednoznaczność ID klastrów wieloruchowych, EMSGC osiąga wyższe `fIoU (d=6)` na 70 oknach `MOVING 7` (`48,1%` vs `44,3%` fixed) i wyższy `Recall` (`84,3%` vs `74,1%`), nadal jednak ustępując naszemu potokowi w `F1` (`47,9%` vs `56,8%` / `61,0%` adapt), `FPR` (`20,09%` vs `8,33%` / `5,99%` adapt) i surowym `IoU raw` (`21,8%` vs `32,2%` / `34,7%`). Na podzbiorze `HUA-5` nasz **`Ours adaptive` (`6,0 ms`) wyprzedza nawet `EMSGC (oracle)` w `fIoU (d=6)` (`51,2%` vs `50,2%`)** i niemal go wyrównuje w surowym `fIoU (d=0)` (`39,1%` vs `39,7%` w `27,7 s`)!
   - **VCMax (CVPRW '25 repro, bez mapy głębi GT)** uzyskuje na `MOVING 7` **`32,0% fIoU`** (`26,0% F1`, `38,6% FPR`) w trybie 4-DoF CMax oraz **`31,1% fIoU`** (`26,6% F1`, `34,9% FPR`) z naszym żyroskopem IMU $SO(3)$. Działa dobrze na scenach bez silnej paralaksy (`scene15_02`: `52,6–54,8% fIoU`, `scene6_03`: `75,3% fIoU`), ale bez głębi GT traci skuteczność przy złożonym ruchu 6-DoF (`scene13_01`: `14,3–15,5% fIoU`).
2. **Czas obliczeń na tym samym CPU (przewaga rzędu 36×–4 850×):**
   - `Ours (fixed 40 ms, 2T C++17)`: **`9,6 ms/okno`** (`10,2 ms` na `MOVING 7`, `RT = 0,24×` — pełny czas rzeczywisty).
   - `Ours (adaptive 15–40 ms, 2T C++17)`: **`5,9 ms/okno`** (`5,8 ms` na `MOVING 7`, `RT = 0,15×`).
   - `VCMax-IMU (C++17 repro)`: **`20,4 ms/okno`** (`RT = 0,51×` — czas rzeczywisty, ale `FPR = 34,9%` na `MOVING 7`).
   - `VCMax-CMax (4-DoF C++17 repro)`: **`347,0 ms/okno`** (`RT = 8,67×` — ok. `36×` wolniej od `fixed`, `~59×` wolniej od `adaptive`).
   - `EMSGC (oficjalny C++)`: **`25 855 ms/okno`** (`28 208 ms` na `MOVING 7`, `RT = 646×` — **ok. `2 770×` wolniej** od naszego wariantu `fixed` i **`~4 850×` wolniej** od `adaptive` na `MOVING 7`, mimo obcięcia gęstych okien EMSGC do `30 000` zdarzeń; ablacja bez obcięcia poniżej wykazuje wzrost czasu do `221,6 s/okno` przy pogorszeniu `FPR` o `+9,8 pp`!).
3. **Obszary, w których rywale wypadają lepiej lub równo (rzetelne zastrzeżenia):**
   - W scenach statycznych (`STATIC 3 ZUPT`) zarówno **VCMax (`FPR = 14,8–16,6%`)**, jak i **EMSGC (`FPR = 15,5–22,1%`)** generują znacznie mniej fałszywych alarmów niż nasz próg `τ=0,30` (`FPR = 31,6%`), choć nasz potok utrzymuje wyższy `Recall` (`96,9%`), `fIoU` (`87,0%`) i surowe `IoU raw` (`71,1%` — na `scene13_00` `76,3%` vs `75,2%` EMSGC).
   - Na pojedynczych sekwencjach EMSGC potrafi nas wyprzedzić w wybranych metrykach: `scene14_04` (`36,6%` unsup / `42,0%` oracle vs `28,6%` fIoU fixed), `scene13_02` (`75,4%` vs `65,3%` na pojedynczym trafionym oknie z 10), `scene14_03` (`48,8%` oracle vs `45,1%`) i `scene15_05` (`88,9%` oracle vs `80,7%` fIoU). Z kolei na `scene15_02` nasz potok (`68,0%`) wyprzedza nawet `EMSGC oracle` (`65,9%`).

---

## 2. Metodologia i warunki równego porównania

| Element protokołu | Wartość / definicja |
|---|---|
| **Platforma sprzętowa** | `13th Gen Intel(R) Core(TM) i5-13500H` (12 rdzeni / 16 wątków), Linux |
| **Dane wejściowe** | 10 sekwencji **EVIMO2v2 `left_camera`** (Prophesee Gen3 VGA **`640×480`** + IMU 6-osiowe): 3 statyczne (`Kat. I`: `scene6_03`, `scene13_00`, `scene15_05`), 3 rotacyjne (`Kat. II`: `scene14_05`, `scene14_04`, `scene13_02`), 4 ze złożonym ruchem 6-DoF i paralaksą (`Kat. III`: `scene14_03`, `scene13_05`, `scene13_01`, `scene15_02`). |
| **Okna czasowe** | **10 równomiernie rozłożonych okien `40 ms` per sekwencja** (z dopasowaniem do klatki GT ≤ 20 ms) w odcinku `2,4 s` → **100 identycznych okien `[i0, i1)`** dla wszystkich metod. Dodatkowo raportujemy wiersz kontrolny `ours_fixed_full24s_tau03` (wszystkie ~510 okien z `2,4 s`) w celu sprawdzenia obciążenia próbkowaniem. |
| **Metryki (Protokół `d=6, excl`)** | Zgodny z głównym ewaluatorem projektu (`regions_for_frame(slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)`): obiekty szybkie `v > 0,3 m/s` (dylatacja 6 px) jako klasa pozytywna, tło ściśle statyczne `~excl` jako negatywna. Raportujemy: `F1`, `Recall`, `Precision`, `FPR`, `fIoU` (średnia per klatka z `P > 0`). |
| **Metryki (Protokół surowy `d=0, v>0,05`)** | Zero dylatacji (`dilate_px=0`), zero pasa wykluczenia — wszystkie obiekty ruchome `v > 0,05 m/s` lub `ω > 1,0 rad/s` vs reszta sceny. Raportujemy `IoU raw (pooled)` oraz `fIoU raw` (średnia per klatka). |
| **Pomiar czasu** | Ten sam zegar `std::chrono::high_resolution_clock` w natywnych binarkach C++17, uruchamianych **sekwencyjnie bez obciążenia tła**. Dla EMSGC mierzono wyłącznie jądro algorytmu (`graph + gmm + seg`, bez wczytywania `.npy` i zapisu na dysk). |
| **Surowe dane JSON** | [`results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json`](../results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json) |

### Kluczowe uwagi metodologiczne (pełna transparentność)

1. **Różnica dostępnych sensorów (DVS vs DVS+IMU):**
   - Nasz potok i `VCMax-IMU` korzystają z **kamery zdarzeniowej + skalibrowanego żyroskopu IMU** (z autonomicznym Auto-Sync, ZERO GT).
   - **EMSGC** oraz **`VCMax-CMax`** to algorytmy **czysto wizyjne (tylko DVS, bez IMU)** — estymują ruch tła wyłącznie ze zdarzeń (4-DoF CMax), co jest fizycznie trudniejsze przy gwałtownej rotacji 3D. Włączenie `VCMax-IMU` pozwala osobno oddzielić wpływ posiadania żyroskopu od samego mechanizmu segmentacji.
2. **EMSGC — niezmodyfikowany kod upstream i limit `30 000` zdarzeń:**
   - Uruchamiano 100% niezmodyfikowany kod `HKUST-Aerial-Robotics/EMSGC` (commit `770d5273`). Podczas testów wykryto błąd wielowątkowości (data race) w upstreamowej funkcji `initGmmPoolUndistortion_hyperthread` (36 wątków wpisuje do jednej `std::map` bez mutexa, powodując losowy `SIGABRT`); adapter [`emsgc_evimo2_runner.cpp`](../baselines/emsgc_runner/emsgc_evimo2_runner.cpp) obchodzi ten wyścig przez lokalne mapy per wątek scalane po `join()` bez jakiejkolwiek zmiany matematyki EMSGC.
   - Użyto oficjalnych parametrów z `cfg/evimo/box/seq00.yaml` (`BracketRow/Col=6`, `LAMBDA_smooth=30`, `LAMBDA_label=8000`, `4-DoF`, `division_exponent=5`) z limitem `30 000` zdarzeń/okno (z oficjalnego `cfg/evimo/table/seq01.yaml`), który w teście wstępnym dał EMSGC wyraźnie lepsze `fIoU` niż `15 000` (`57,7%` vs `30,7%` na `scene14_05`). Gdy okno miało `> 30 000` zdarzeń (gęste sceny VGA mają do `235 000`), próbkowano równomiernie `30 000` zdarzeń do grafu MRF, a pozostałe zdarzenia okna dziedziczyły etykietę najbliższego sklasyfikowanego piksela. Nasz potok oraz VCMax przetwarzają **100% wszystkich zdarzeń**.
3. **VCMax — wierna reprodukcja C++17 i brak głębi GT:**
   - Oficjalne repo `aoki-media-lab/event_based_segmentation_vcmax` (commit `511b8f24`) zawiera wyłącznie `README.md` (brak kodu). Plik [`baselines/vcmax/vcmax_repro.cpp`](../baselines/vcmax/vcmax_repro.cpp) implementuje dokładnie Algorytm 1, równ. (3)–(8) (analityczny gradient wariancji IWE równoważny PyTorch autograd + próg Otsu) oraz filtrację Gaussa na IWE residuów z **Sekcji 8 / Rys. 9** pracy ($\sigma = 5{,}0$, skalowany próg `0,35 × max`, który znacząco podniósł jakość VCMax względem surowego Otsu na gęstych oknach EVIMO2v2).
   - Wynik `0,84 IoU` z Tabeli 3 pracy Yamakiego CVPRW '25 dotyczy 3 wyselekcjonowanych wycinków (`0,76 s`) przy użyciu **wyroczni: mapy głębi GT $Z(\mathbf{x})$ i pozy Vicona** (Sekcja 4.4 i Rys. 5). Tutaj oceniamy VCMax bez głębi GT.
4. **Kontrola próbkowania (100 okien vs pełne 2,4 s) — pełna spójność z finalnym silnikiem po 4 ulepszeniach SOTA:**
   - Wszystkie wiersze `Ours` i `VCMax-IMU` zostały odświeżone na **dokładnie tym samym finalnym silniku** ze wszystkimi 4 formalnymi ulepszeniami SOTA (**Skog '10 MV+ARE**, **Benosman '14 `3×3` OLS/$R^2$**, **Yuan '25 Primal L2-SVM**, **Ray-Space 6D KF**), przy zachowaniu zamrożonych wyników `EMSGC` i `VCMax-CMax` z dokładnie tych samych 100 okien. Na podzbiorze 70 okien `MOVING 7` wariant `ours_fixed_tau03` osiąga `44,3% fIoU` (`56,8% F1`), podczas gdy na pełnych ~385 oknach z `2,4 s` uzyskuje `39,1% fIoU` (`49,5% F1`), a główny wariant `ours_adaptive_tau03` na pełnych `2,4 s` osiąga **`61,0% F1`**, **`43,2% fIoU`**, **`5,99% FPR`** w **`5,8 ms/okno`** (`−22%` szybciej niż przed ulepszeniami SOTA). Różnica między 70 oknami a pełnymi `2,4 s` w `fixed` wynika głównie z `scene13_02`, gdzie wśród 10 równomiernie rozstawionych okien przypadło tylko `1/10` okno z szybkim ruchem `v > 0,3 m/s`. Ponieważ wszystkie algorytmy oceniano na **dokładnie tych samych 100 oknach**, relacja między metodami jest w pełni rzetelna.

---

## 3. Wyniki zbiorcze (Tabele porównawcze)

### Tabela 1. `MOVING 7` — 7 sekwencji z ruchem kamery (`70` identycznych okien 40 ms)

| Metoda | Sensory / GT | F1 (`d=6`) | Recall | Precision | FPR (`d=6`) | fIoU (`d=6, excl`) | IoU raw (`d=0`, pool / frame) | Czas CPU [ms/okno] | Wsp. RT (`40 ms`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,30)** | DVS + IMU (0 GT) | **56,8%** | 74,1% | 47,8% | 8,33% | 44,3% | **32,2%** / 26,9% | **10,2 ms** *(1T: 12,8)* | **0,25×** |
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,50)** | DVS + IMU (0 GT) | **56,9%** | 49,8% | **70,2%** | **1,89%** | 35,0% | 32,1% / 21,2% | **10,2 ms** *(1T: 12,8)* | **0,25×** |
| **EMSGC — unsupervised** *(oficjalny C++)* | DVS (0 GT) | 40,4% | 70,1% | 30,1% | 18,78% | 39,9% | 19,3% / 23,8% | 28 208,4 ms | 705,2× |
| **EMSGC — oracle-match** *(oficjalny C++)* | DVS + *oracle ID* | 47,9% | **84,3%** | 37,3% | 20,09% | **48,1%** | 21,8% / **28,4%** | 28 208,4 ms | 705,2× |
| **VCMax-CMax** *(4-DoF repro CVPRW '25)* | DVS (0 GT) | 26,0% | 63,2% | 18,0% | 38,64% | 32,0% | 15,6% / 22,3% | 380,7 ms | 9,52× |
| **VCMax-IMU** *($SO(3)$ repro CVPRW '25)* | DVS + IMU (0 GT) | 26,6% | 59,8% | 19,1% | 34,92% | 31,1% | 14,3% / 21,3% | 21,7 ms | 0,54× |
| *Kontrola: Ours `fixed 40 ms` pełne 2,4 s (τ=0,30)* | DVS + IMU (0 GT) | *49,5%* | *71,6%* | *41,1%* | *10,25%* | *39,1%* | *29,8% / 26,9%* | *10,2 ms* | *0,25×* |
| *Kontrola: Ours `adaptive 15–40 ms` pełne 2,4 s* | DVS + IMU (0 GT) | ***61,0%*** | *73,2%* | *56,3%* | *5,99%* | *43,2%* | ***34,7% / 30,4%*** | ***5,8 ms*** | ***0,15×*** |

---

### Tabela 2. `ALL 10` (wszystkie 10 sekwencji, `100` okien) oraz `STATIC 3` (spoczynek ZUPT, `30` okien)

#### A. Wszystkie 10 sekwencji (`ALL 10`)

| Metoda | F1 (`d=6`) | Recall | Precision | FPR (`d=6`) | fIoU (`d=6, excl`) | IoU raw (`d=0`, pool / frame) | Czas CPU [ms/okno] | Wsp. RT (`40 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,30)** | **66,8%** | 80,9% | 58,9% | 15,31% | 57,1% | **43,9%** / **39,2%** | **9,6 ms** *(1T: 12,1)* | **0,24×** |
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,50)** | 63,5% | 56,9% | **75,2%** | **7,43%** | 44,3% | 38,2% / 28,5% | **9,6 ms** *(1T: 12,1)* | **0,24×** |
| **EMSGC — unsupervised** *(oficjalny C++)* | 49,9% | 69,6% | 45,5% | 19,78% | 46,8% | 28,5% / 30,8% | 25 854,6 ms | 646,4× |
| **EMSGC — oracle-match** *(oficjalny C++)* | 60,9% | **87,1%** | 52,9% | 18,70% | **59,6%** | 34,1% / 37,1% | 25 854,6 ms | 646,4× |
| **VCMax-CMax** *(4-DoF repro CVPRW '25)* | 35,8% | 60,0% | 34,3% | 32,02% | 39,1% | 23,2% / 29,8% | 347,0 ms | 8,67× |
| **VCMax-IMU** *($SO(3)$ repro CVPRW '25)* | 37,5% | 57,9% | 36,7% | 28,87% | 38,2% | 22,4% / 28,5% | 20,4 ms | 0,51× |
| *Kontrola: Ours `fixed 40 ms` pełne 2,4 s* | *60,2%* | *78,5%* | *52,1%* | *16,95%* | *50,8%* | *41,5% / 38,8%* | *9,6 ms* | *0,24×* |
| *Kontrola: Ours `adaptive 15–40 ms` pełne 2,4 s* | ***67,8%*** | *78,0%* | *63,2%* | *13,23%* | *53,7%* | *43,8% / **40,7%*** | ***5,9 ms*** | ***0,15×*** |

#### B. Wyłącznie 3 sekwencje statyczne (`STATIC 3 ZUPT`: `scene6_03`, `scene13_00`, `scene15_05`)

| Metoda | F1 (`d=6`) | Recall | Precision | FPR (`d=6`) | fIoU (`d=6, excl`) | IoU raw (`d=0`, pool / frame) | Czas CPU [ms/okno] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,30)** | 90,3% | **96,9%** | 84,7% | 31,60% | **87,0%** | **71,1%** / **68,0%** | **8,1 ms** |
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,50)** | 78,9% | 73,5% | 86,9% | 20,36% | 65,9% | 52,3% / 45,6% | **8,1 ms** |
| **EMSGC — unsupervised** *(oficjalny C++)* | 72,2% | 68,5% | 81,5% | 22,13% | 62,9% | 50,1% / 47,2% | 20 362,5 ms |
| **EMSGC — oracle-match** *(oficjalny C++)* | **91,2%** | 93,5% | **89,2%** | 15,46% | 86,5% | 62,9% / 57,5% | 20 362,5 ms |
| **VCMax-CMax** *(4-DoF repro CVPRW '25)* | 58,9% | 52,5% | 72,4% | 16,58% | 55,6% | 41,0% / 47,4% | 268,1 ms |
| **VCMax-IMU** *($SO(3)$ repro CVPRW '25)* | 62,8% | 53,6% | 77,7% | **14,76%** | 55,0% | 41,2% / 45,2% | 17,2 ms |

---

### Tabela 3. Podzbiór `HUA-5` — Opcja B: Zestawienie 1:1 przeciwko Hua et al. (`arXiv:2507.14500`, 2025)

Podzbiór 5 sekwencji **EVIMO2v2** (`scene13_00`, `scene14_05`, `scene14_04`, `scene14_03`, `scene13_05`) to bezpośredni punkt styku z pracą **Z. Hua, D. Yuan & C. Fermüller (`arXiv:2507.14500`, 2025 — *Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow*)** (preprint rozwijający fundament cheiralności Normal Flow z **Fermüller & Aloimonos, IJCV 1995** oraz warunek dodatniej głębokości z **Yuan et al., ICCV 2025**), która również łączy kamerę zdarzeniową `640×480` z IMU w zadaniu segmentacji IMO bez mapy głębi — ale na wejściu używa **nadzorowanej sieci neuronowej `VecKM Flow` na GPU** (Yuan et al., ICCV 2025) zamiast naszego deterministycznego estymatora na CPU.

#### A. Podsumowanie zbiorcze na `HUA-5` (`50` dopasowanych okien 40 ms + kontrolne `adaptive 15–40 ms` pełne `2,4 s`)

| Metoda | Typ / Wymagania | F1 (`d=6`) | FPR (`d=6`) | fIoU (`d=6, excl`) | IoU raw (`d=0`, pool / frame) | Czas CPU [ms/okno] |
|---|---|---:|---:|---:|---:|---:|
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,30)** | Bez NN, CPU C++17, IMU | 65,7% | 9,50% | 47,9% | 43,1% / 38,4% | **9,6 ms** |
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,50)** | Bez NN, CPU C++17, IMU | **68,9%** | **2,27%** | 42,6% | **44,7%** / 33,7% | **9,6 ms** |
| **Ours `M1+M2+M3` (`adaptive 15–40 ms`, pełne 2,4 s)** | Bez NN, CPU C++17, IMU | **74,0%** | 5,81% | **51,2%** | **47,6%** / 39,1% | **6,0 ms** |
| **EMSGC — unsupervised** *(oficjalny C++)* | Bez NN, CPU C++, DVS | 44,9% | 21,69% | 43,1% | 27,6% / 34,0% | 27 674,6 ms |
| **EMSGC — oracle-match** *(oficjalny C++)* | Bez NN, CPU C++, + *oracle ID* | 52,8% | 21,94% | 50,2% | 32,8% / **39,7%** | 27 674,6 ms |
| **VCMax-CMax** *(4-DoF repro CVPRW '25)* | Bez NN, CPU C++17, DVS | 28,5% | 39,36% | 32,6% | 16,6% / 26,9% | 358,4 ms |
| **VCMax-IMU** *($SO(3)$ repro CVPRW '25)* | Bez NN, CPU C++17, IMU | 29,6% | 35,45% | 31,2% | 16,6% / 25,9% | 21,2 ms |
| **Hua et al. (`arXiv:2507.14500`, 2025)** *(z publikacji)* | **Sieć GPU `VecKM Flow`** + IMU | *—* | *—* | *—* | **77,4%** *(surowe event IoU)* | *offline GPU (brak RT)* |

#### B. Rozbicie 1:1 per sekwencja `HUA-5` — surowe `fIoU (d=0, v>0,05)` (zero dylatacji, zero pasa wykluczenia)

| Sekwencja `HUA-5` | Typ ruchu | VCMax-IMU *(CPU, 21,2 ms)* | EMSGC unsup *(CPU, 27,7 s)* | **Ours adapt** *(CPU, **6,0 ms**)* | EMSGC oracle *(CPU, 27,7 s)* | **Hua '25** *(GPU `VecKM`, brak RT)* |
|---|---|---:|---:|---:|---:|---:|
| **`scene13_00`** | Spoczynek (ZUPT) | 48,2% | **74,5%** | 67,1% *(d=6: 83,9%)* | **74,5%** | **82,2%** |
| **`scene14_05`** | Dominująca rotacja | 19,2% | 21,9% | **30,1%** *(d=6: 37,4%)* | 23,2% | **75,7%** |
| **`scene14_04`** | Rotacja + mały ruch | 19,6% | 21,8% | 26,2% *(d=6: 40,1%)* | **26,3%** | **73,4%** |
| **`scene14_03`** | Ruch złożony 6-DoF | 21,4% | 28,5% | 31,6% *(d=6: 46,4%)* | **38,7%** | **79,6%** |
| **`scene13_05`** | Złożony 6-DoF + duże IMO | 21,2% | 23,3% | **40,6%** *(d=6: 48,5%)* | 35,5% | **76,2%** |
| **Średnia `HUA-5`** | **5 sekwencji** | **25,9%** | **34,0%** | **39,1%** *(pooled: 47,6%, d=6: **51,2%**)* | **39,7%** | **77,4%** |

![Zestawienie HUA-5: Klasyczne CPU vs Sieć GPU Hua '25](../results/v2_epipolar_foe/sota_eval/hua5_comparison.png)

> **Kluczowa interpretacja połączenia Opcji A + Opcji B:**
> 1. **Pasmo metod bez sieci neuronowych i bez głębi GT:** na dokładnie tych samych 5 sekwencjach `HUA-5` **wszystkie** testowane algorytmy klasyczne na CPU lądują w wąskim przedziale **`25,9%–39,7%`** surowego `fIoU (d=0)` (`VCMax-IMU`: `25,9%`, `VCMax-CMax`: `26,9%`, `EMSGC unsup`: `34,0%`, **`Ours adapt`: `39,1%` w `6,0 ms` na PC x86**, `EMSGC oracle`: `39,7%` w `27,7 s`). Pokazuje to jasno, że luka do **`77,4%`** z pracy Hua et al. **nie wynika z defektu naszego algorytmu**, lecz jest realnym kosztem rezygnacji z nadzorowanej sieci neuronowej `VecKM Flow` na GPU na rzecz deterministycznego estymatora Normal Flow na CPU (Benosman `3×3` OLS/$R^2$ + Yuan Primal L2-SVM — **zweryfikowanego na fizycznym Raspberry Pi 5: `11,2–12,2 ms/okno`, `1,24×–1,99× RT`, `99,5%` okien `≤ wlen` w pełnym VGA `640×480`**).
> 2. **Uczciwe zastrzeżenia dla zestawienia z publikacją Hua (`arXiv:2507.14500`):** (a) autorzy nie precyzują w tekście, czy korzystali ze strumienia `left_camera` Prophesee czy `samsung_mono` (obie kamery mają `640×480` na tym samym statywie, przy czym wbudowany 6-osiowy IMU znajduje się w `left_camera`); (b) wyniki Hua pochodzą bezpośrednio z tabeli w publikacji (inna długość wycinków czasowych i iteracyjna nadsegmentacja offline na GPU bez raportowanego czasu obliczeń); (c) na statycznej `scene13_00` warto odnotować również wynik lekkiej nadzorowanej sieci CNN **Jiang et al. (VISAPP 2024)**: `77,9%` IoU (`80,0%` F1) vs nasze beztreningowe `67,1%` raw / `83,9%` `fIoU (d=6)`.

---

## 4. Wyniki szczegółowe per sekwencja (wszystkie 10 sekwencji EVIMO2v2)

Format komórek jakościowych: **`fIoU (d=6)` / `IoU raw (d=0, pool)`** (`FPR d=6`).

| Sekwencja | Kat. | Śr. $N$/okno | Ours `fix τ=0,30` | Ours `fix τ=0,50` | EMSGC (`unsup`) | EMSGC (`oracle`) | VCMax-CMax | VCMax-IMU |
|---|---|---:|---|---|---|---|---|---|
| **`scene6_03`** | I (ZUPT) | 50 tys. | **88,7%** / **67,9%** *(39,9%)* | 51,7% / 38,7% *(20,5%)* | 37,2% / 29,5% *(23,1%)* | 82,9% / 54,4% *(22,7%)* | 75,3% / 58,6% *(6,9%)* | 56,5% / 49,2% *(**6,1%**)* |
| **`scene13_00`** *(H5)* | I (ZUPT) | 121 tys. | **91,7%** / **76,3%** *(4,0%)* | 74,8% / 60,9% *(**2,3%**)* | 87,6% / 75,2% *(5,6%)* | 87,6% / 75,2% *(5,6%)* | 54,1% / 40,8% *(19,6%)* | 53,8% / 38,4% *(14,0%)* |
| **`scene15_05`** | I (ZUPT) | 69 tys. | 80,7% / **69,0%** *(50,9%)* | 71,3% / 57,1% *(38,2%)* | 63,7% / 45,5% *(37,8%)* | **88,9%** / 59,2% *(**18,1%**)* | 37,4% / 23,8% *(23,3%)* | 54,5% / 35,9% *(24,1%)* |
| **`scene14_05`** *(H5)* | II (Rot.) | 132 tys. | 30,3% / **42,2%** *(6,5%)* | 25,7% / 34,9% *(**3,4%**)* | 30,8% / 17,2% *(33,6%)* | **33,1%** / 14,5% *(43,3%)* | 24,6% / 10,4% *(48,0%)* | 26,0% / 14,1% *(39,9%)* |
| **`scene14_04`** *(H5)* | II (Rot.) | 137 tys. | 28,6% / 25,9% *(11,8%)* | 25,7% / **27,4%** *(**2,5%**)* | 36,6% / 18,2% *(19,0%)* | **42,0%** / 18,9% *(19,6%)* | 29,1% / 8,2% *(42,8%)* | 26,9% / 8,0% *(40,3%)* |
| **`scene13_02`** | II (Rot.) | 101 tys. | 65,3% / 35,3% *(7,9%)* | 39,5% / 32,5% *(**2,4%**)* | **75,4%** / **38,0%** *(8,5%)* | **75,4%** / **38,0%** *(8,5%)* | 47,0% / 8,4% *(36,3%)* | 46,3% / 7,2% *(34,2%)* |
| **`scene14_03`** *(H5)* | III (6-DoF) | 68 tys. | 45,1% / 37,2% *(11,1%)* | 38,6% / **46,7%** *(**0,8%**)* | 34,9% / 16,2% *(42,4%)* | **48,8%** / 34,4% *(12,5%)* | 29,8% / 11,5% *(42,8%)* | 25,4% / 10,9% *(38,3%)* |
| **`scene13_05`** *(H5)* | III (6-DoF) | 185 tys. | 44,0% / 33,9% *(14,1%)* | **48,1%** / **53,7%** *(**2,4%**)* | 25,9% / 11,1% *(7,8%)* | 39,7% / 21,0% *(28,8%)* | 25,3% / 11,9% *(43,5%)* | 23,8% / 11,8% *(44,8%)* |
| **`scene13_01`** | III (6-DoF) | 221 tys. | 28,9% / 17,3% *(3,0%)* | 17,9% / 6,6% *(**0,5%**)* | 20,0% / **17,6%** *(9,3%)* | **31,7%** / 11,7% *(26,2%)* | 15,5% / 5,7% *(47,3%)* | 14,3% / 6,7% *(39,6%)* |
| **`scene15_02`** | III (6-DoF) | 144 tys. | **68,0%** / 33,7% *(3,9%)* | 49,6% / 23,3% *(**1,3%**)* | 55,7% / 16,6% *(10,7%)* | 65,9% / 14,1% *(1,8%)* | 52,6% / **53,2%** *(9,8%)* | 54,8% / 41,5% *(7,4%)* |

---

## 5. Profil czasowy i budżet czasu rzeczywistego (ten sam CPU `i5-13500H`)

| Sekwencja | Śr. $N$/okno | Ours `adapt 2T` [ms] | Ours `fix 2T` [ms] | Ours `fix 1T` [ms] | VCMax-IMU [ms] | VCMax-CMax [ms] | EMSGC [ms] *(graph / gmm / seg)* | Przyspieszenie Ours `fix` vs EMSGC |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `scene6_03` | 50 tys. | 5,4 | 7,2 | 8,9 | 14,8 | 261,2 | 16 208 *(46 / 13 474 / 2 688)* | 2 248× |
| `scene13_00` | 121 tys. | 6,8 | 9,0 | 12,1 | 20,4 | 341,2 | 24 676 *(77 / 18 984 / 5 615)* | 2 742× |
| `scene15_05` | 69 tys. | 6,5 | 8,1 | 9,9 | 16,4 | 202,0 | 20 204 *(42 / 17 119 / 3 042)* | 2 488× |
| `scene14_05` | 132 tys. | 5,1 | 9,1 | 11,6 | 21,0 | 379,2 | 26 638 *(59 / 22 200 / 4 380)* | 2 914× |
| `scene14_04` | 137 tys. | 5,9 | 10,2 | 12,1 | 22,0 | 324,1 | 29 987 *(65 / 23 743 / 6 178)* | 2 946× |
| `scene13_02` | 101 tys. | 5,0 | 9,3 | 11,9 | 18,5 | 302,7 | 26 989 *(69 / 20 951 / 5 970)* | 2 902× |
| `scene14_03` | 68 tys. | 4,2 | 4,0 | 5,2 | 17,4 | 254,1 | 25 682 *(49 / 21 964 / 3 669)* | 6 421× |
| `scene13_05` | 185 tys. | 8,3 | 15,6 | 19,1 | 25,1 | 493,6 | 31 390 *(80 / 25 426 / 5 884)* | 2 017× |
| `scene13_01` | 221 tys. | 7,1 | 14,1 | 18,4 | 26,3 | 547,0 | 31 516 *(82 / 25 216 / 6 218)* | 2 243× |
| `scene15_02` | 144 tys. | 5,2 | 9,0 | 11,8 | 21,7 | 364,5 | 25 256 *(65 / 20 745 / 4 446)* | 2 794× |
| **Średnia `ALL 10`** | **123 tys.** | **5,9 ms** | **9,6 ms** | **12,1 ms** | **20,4 ms** | **347,0 ms** | **25 855 ms** *(63 / 20 982 / 4 809)* | **2 704×** |
| **Średnia `MOVING 7`** | **141 tys.** | **5,8 ms** | **10,2 ms** | **12,8 ms** | **21,7 ms** | **380,7 ms** | **28 208 ms** *(67 / 22 892 / 5 249)* | **2 771×** |

### 5.1. Ablacja kontrolna limitu zdarzeń EMSGC (`--max-events 30k` vs `60k` vs `full ~235k`)

Aby rzetelnie sprawdzić, czy limit `30 000` zdarzeń na okno (zaczerpnięty z oficjalnego `cfg/evimo/table/seq01.yaml`) nie pokrzywdził algorytmu EMSGC względem naszego potoku (który przetwarza 100% zdarzeń), wykonano bezpośrednią ablację na **4 najgęstszych oknach ruchomych EVIMO2v2** (`scene14_05`, `scene13_05`, `scene13_01`, `scene15_02`, po `~235 000` zdarzeń/okno; surowe dane: `results/v2_epipolar_foe/sota_eval/physical_validation_gaps.json`):

| Limit zdarzeń EMSGC | Śr. czas CPU [s/okno] | Wsp. RT (`40 ms`) | Śr. liczba klastrów $K$ | `EMSGC unsup` fIoU / F1 / FPR | `EMSGC oracle` fIoU |
|---|---:|---:|---:|---|---:|
| **`30 000`** *(domyślny z benchmarku)* | **88,2 s** | 2 206× | `3,8` (`3–5`) | `23,1%` / `30,9%` / **`44,0%`** | `42,4%` |
| **`60 000`** (`2×` więcej zdarzeń) | 117,5 s | 2 936× | `4,5` (`3–7`) | `25,1%` / `34,5%` / `52,1%` | `42,5%` |
| **`full (~235 400)`** (`100%` zdarzeń) | **221,6 s** *(~3,7 min!)* | **5 539×** | **`11,3`** (`9–17`) | `25,3%` / `35,7%` / **`53,8%`** *(`+9,8 pp` gorzej!)* | `53,1%` |

- **Wniosek empiryczny:** usunięcie limitu `30k` **NIE ratuje autonomicznego `EMSGC Unsupervised`**: przy pełnym strumieniu `~235k` zdarzeń czas rośnie do **`221,6 s/okno` (`5 540×` wolniej od RT!)**, a model 4-DoF ulega silnej nadsegmentacji tła na **`9–17` klastrów**, co podbija `FPR` o **`+9,8 pp`** (`44,0% → 53,8%`) i psuje regułę największego klastra (np. na `scene13_01` fIoU spada z `68,3% → 51,2%`, na `scene14_05` z `7,0% → 2,5%`). Zyskuje wyłącznie wariant z wyrocznią (`EMSGC Oracle-Match`: `42,4% → 53,1%`), bo wyrocznia GT może ręcznie wybrać podzbiór spośród `9–17` fragmentów. Limit `30 000` był więc uczciwym i korzystnym punktem pracy dla autonomicznego EMSGC.

### Skąd bierze się `25,9 s/okno` w EMSGC na VGA (`640×480`)?
- **`81%` czasu (`20,98 s`)** pochłania inicjalizacja puli 36 modeli 4-DoF (`initGmmPoolUndistortion`), która dla każdego podobszaru `6×6` wykonuje wielopoziomowe przeszukiwanie siatki 4D ($5 \times 81$ ewaluacji pełnego obrazu `640×480` z rozmyciem Gaussa) + optymalizację GSL Nelder-Mead — na matrycy VGA mającej `3,41×` więcej pikseli niż oryginalne EV-IMO v1 (`346×260`).
- **`18,6%` czasu (`4,81 s`)** pochłania iteracyjna minimalizacja energii MRF przez cięcie grafu Boykova-Kolmogorova (`alpha-expansion`, 5 iteracji EM).
- **`0,2%` czasu (`63 ms`)** to triangulacja Delaunaya i budowa grafu.

### 5.2. Walidacja sprzętowa na fizycznym Raspberry Pi 5 (ARM64 Cortex-A76, pełne sekwencje VGA)

Po wdrożeniu 4-rdzeniowej deterministycznej puli wątków C++17 (`PersistentThreadPool`), optymalizacji pamięciowych pod LPDDR4X i `2 MB` L3 oraz 4 formalnych ulepszeń SOTA (`Skog MV+ARE + Benosman OLS/R² + Yuan L2-SVM + Ray-Space KF`), przeprowadzono pomiar **na fizycznym Raspberry Pi 5** (`4× ARM Cortex-A76 2,4 GHz`, Active Cooler, `-DEVIMO2_NATIVE_ARCH=ON`) na **4 pełnych sekwencjach EVIMO2v2 (`--max-windows 0`, łącznie `882` okna po warmupie, `69,21 mln` zdarzeń, `15,61 s` danych VGA `640×480`)**:

| Pełna sekwencja (`640×480` VGA) | Okien / Zdarzeń | `1T` [ms] (RT) | `2T` [ms] (RT) | `3T` [ms] (RT) | **`4T` średnia** | **`4T` p50 / p95 / max** | **`4T` RT factor** | **`4T` Przepustowość** | Okna `≤ wlen` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scene13_00` (`1,56 s`) | `78` / `5,02 M` | 19,34 (1,04×) | 13,12 (1,53×) | 13,38 (1,50×) | **11,51 ms** | 11,30 / 13,50 / 13,82 ms | **1,74× RT** | 5,59 Mev/s | `78/78` (`100,0%`) |
| `scene14_03` (`5,42 s`) | `244` / `16,41 M` | 19,54 (1,14×) | 12,94 (1,72×) | 12,81 (1,74×) | **11,17 ms** | 11,60 / 13,98 / 15,27 ms | **1,99× RT** | 6,02 Mev/s | `243/244` (`99,6%`) |
| `scene13_05` (`2,18 s`) | `133` / `10,85 M` | 21,18 (0,77×) | 14,27 (1,15×) | 14,10 (1,16×) | **12,24 ms** | 11,77 / 14,61 / 15,68 ms | **1,34× RT** | 6,67 Mev/s | `130/133` (`97,7%`) |
| `scene13_01` (`6,45 s`) | `427` / `36,92 M` | 21,73 (0,69×) | 14,22 (1,06×) | 14,05 (1,07×) | **12,13 ms** | 11,97 / 14,08 / **14,78 ms** | **1,24× RT** | **7,13 Mev/s** | **`427/427` (`100,0%`!)** |
| **Łącznie (`15,61 s`)** | **`882` / `69,21 M`** | **20,84 ms** | **13,78 ms (`1,28×`)** | **13,64 ms (`1,30×`)** | **11,84 ms** | — | **`1,50×` RT** (`10,44 s`) | **6,63 Mev/s** | **`878/882` (`99,5%`!)** |

![Benchmark sprzętowy na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png)

- **Wniosek sprzętowy (batch + HIL `1.0× RT`):** finalny potok `M1+M2+M3` utrzymuje czas rzeczywisty na fizycznym Raspberry Pi 5 w pełnym VGA `640×480` już na niemal identycznych czasowo profilach **`2T` (`1,06–1,72× RT`, 2 wolne rdzenie)** i **`3T` (`1,07–1,74× RT`, 1 dedykowany rdzeń I/O dla MIPI/IMU/OS)**, a w `4T` osiąga **`1,24×–1,99× RT`** (`1,50×` łącznie, **`99,5%` okien `≤ wlen`**, **`100,0%` na `scene13_01`** z `max = 14,78 ms`, **`7,13 Mev/s`**, **`54,3°C`**, **`throttled=0x0`**, `0` różnic bitowych `1T == 2T == 4T`). W 3-wątkowym teście strumieniowym **HIL `1.0× RT`** (`MIPI 2 ms + IMU 1 kHz`, po zamianie bufora wejściowego na `std::deque<RawEvent>`) docelowy profil **Prophesee GenX320 (`320×320`, `"threads": 2`)** osiągnął **`4,41–5,12 ms/okno` (`2,94–4,76× RT`, `100,0% ≤ wlen`, `0` dropów)**, latencję End-to-End **`6,4–7,2 ms`**, obciążenie **`11,4–19,7%` CPU całego SoC** (`>3` wolne rdzenie), płaską stertę **`21–25 MB` RAM** (`11,4 MB` w `1T`), pobór mocy PMIC **`2,11–2,40 W` (`+0,48..+0,77 W` ponad `1,63 W` idle)**, `throttled=0x0` i działający w locie `Online Auto-Sync ASYNC` (oraz `100,0% ≤ wlen` i `0` dropów nawet w teście stresowym `5,73 Mev/s` w `320×320` z wydajnością `12,44 Mev/s`).

![Porównanie profili HIL na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png)

---

## 6. Rzetelna dyskusja: mocne strony i ograniczenia każdego podejścia

### A. Nasz potok `M1+M2+M3` (C++17 STL, DVS + IMU, ZERO GT)
- **Mocne strony potwierdzone eksperymentem:**
  - Najlepszy kompromis **jakość ↔ czas rzeczywisty**: jako jedyny osiąga jednocześnie `RT ≤ 0,25×` (`5,8–10,2 ms`) na pełnym strumieniu zdarzeń VGA i wysoką precyzję na ruchu 6-DoF (`FPR = 1,89–8,33%`, `F1 = 56,8–56,9%` fixed / `61,0%` adapt na `MOVING 7`).
  - Najsilniejsza przewaga ujawnia się w **Kat. III (silna paralaksa 6-DoF bez głębi)** — np. `scene13_05` (`48,1%` przy τ=0,50 vs `25,9%` EMSGC unsup / `25,3%` VCMax), `scene15_02` (`68,0%` vs `55,7%` / `65,9%` oracle) oraz `scene13_01` (`28,9%` vs `20,0%` EMSGC unsup / `15,5%` VCMax), co wprost potwierdza zasadność filtracji Normal Flow + cheiralności epipolarnej FOE.
- **Zidentyfikowane ograniczenia:**
  - W scenach statycznych (`STATIC 3 ZUPT`) próg `τ=0,30` generuje podwyższony `FPR` (`31,6%`, szczególnie `scene15_05`: `50,9%` i `scene6_03`: `39,9%`) na obrzeżach wolno poruszających się obiektów i szumie tła — wyraźnie wyżej niż VCMax (`14,8–16,6%`) i EMSGC oracle (`15,5%`).
  - W scenach z bardzo małym kontrastem obiektu lub ruchem wzdłuż promienia FOE (`scene14_04`, `scene14_05`) `fIoU (d=6)` w wariancie `fixed 40 ms` (`28,6–30,3%`) ustępuje wielomodelowemu dopasowaniu EMSGC (`33,1–42,0%`).

### B. EMSGC (Zhou et al., IEEE TNNLS 2021/2023 — oficjalny C++)
- **Mocne strony potwierdzone eksperymentem:**
  - Potrafi segmentować sceny **bez IMU** wyłącznie z geometrii ruchu w płaszczyźnie obrazu (4-DoF CMax + MRF), osiągając bardzo wysoki `Recall` (`84,3%` oracle / `70,1%` unsup na `MOVING 7`) i **wyprzedzając nasz wariant `fixed 40 ms` w `fIoU (d=6)` (`48,1%` vs `44,3%` na `MOVING 7`)** w wariancie `oracle-match` (choć na `HUA-5` nasz `Ours adaptive` wygrywa w `fIoU d=6`: `51,2%` vs `50,2%`).
  - Na oknach czysto statycznych bez obiektu ruchomego zazwyczaj zwraca poprawnie `1` klaster (zero fałszywych obiektów), co jest elegancką własnością kary MDL (`LAMBDA_label`).
- **Zidentyfikowane ograniczenia:**
  - **Złożoność obliczeniowa uniemożliwiająca pracę online/embedded:** `25,9 s/okno` (przy limicie `30k` zdarzeń; do **`221,6 s/okno`** przy pełnym strumieniu `~235k`) na 16-wątkowym procesorze laptopowym (`i5-13500H`) oznacza `~650–5 540×` wolniej od czasu rzeczywistego.
  - **Niejednoznaczność klastra tła w trybie w pełni autonomicznym (`unsupervised`):** gdy obiekt ruchomy generuje więcej zdarzeń niż tło (`scene6_03`, `scene15_05`, `scene13_05`), prosta reguła „największy klaster = tło” odwraca etykiety, obniżając `fIoU` z `82,9%` do `37,2%` (`scene6_03`) i z `48,1%` do `39,9%` (`MOVING 7`).
  - **Nadsegmentacja paralaksy 6-DoF:** model 4-DoF nie opisuje paralaksy głębi — w `scene14_03`, `scene14_05` i `scene13_01` tło na różnych głębokościach jest rozbijane na osobne klastry ruchu, podnosząc `FPR` do `19–42%` (a bez limitu `30k` nawet do `9–17` klastrów i `53,8%` średniego FPR).

### C. VCMax (Yamaki et al., CVPRW 2025 — reprodukcja C++17 z `arXiv:2504.18447`)
- **Mocne strony potwierdzone eksperymentem:**
  - Bardzo prosta i elegancka koncepcja (pierwsza wariacja kontrastu IWE bez budowy grafu MRF). W wariancie `VCMax-IMU` działa w czasie rzeczywistym (`20,4 ms/okno`, `RT = 0,51×`).
  - W scenach o wyraźnej separacji ruchu i niskiej paralaksie tła (`scene6_03`: `75,3% fIoU`, `FPR 6,9%`; `scene15_02`: `52,6–54,8% fIoU`, `FPR 7,4–9,8%`) daje czyste, zwarte maski obiektów.
  - Optymalizator 4-DoF CMax osiąga wysokie wyostrzenie tła (`średni FWL = 1,77` na `MOVING 7`, do `2,32` na `scene13_05`).
- **Zidentyfikowane ograniczenia (w trybie bez głębi GT):**
  - **Kluczowa zależność od mapy głębi GT przy paralaksie 6-DoF:** bez głębi $Z(\mathbf{x})$ (którą autorzy wykorzystali w Tabeli 3 z Vicona) zarówno 4-DoF CMax, jak i IMU $SO(3)$ pozostawiają rozmycie paralaksy tła — a dla pierwszej wariacji $\left\|\partial \mathcal{L}/\partial \mathbf{x}_k\right\|$ rozmyte tło bliskie wygląda identycznie jak rozmyte IMO. Skutkuje to wysokim `FPR` (`34,9–38,6%` na `MOVING 7`) i spadkiem `fIoU` do `14–30%` w Kat. III.
  - W trybie czysto wizyjnym (`VCMax-CMax`) iteracyjna optymalizacja Adama (`~55–80` iteracji na `640×480`) zajmuje `347 ms/okno` w zoptymalizowanym C++17 (w oryginalnej pracy w Pythonie: `10,27 s` już dla 4 tys. zdarzeń), przekraczając budżet czasu rzeczywistego niemal `9×`.

---

## 7. Odtworzenie wyników

```bash
# 1. Kompilacja naszego potoku C++17 (czysty STL)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j$(nproc)

# 2. Kompilacja oficjalnego EMSGC (w środowisku emsgc_bench)
export PKG_CONFIG_PATH="$HOME/miniconda3/envs/emsgc_bench/lib/pkgconfig:$PKG_CONFIG_PATH"
cmake -S baselines/emsgc_runner -B baselines/emsgc_runner/build -DCMAKE_BUILD_TYPE=Release
cmake --build baselines/emsgc_runner/build -j$(nproc)

# 3. Kompilacja reprodukcji C++17 VCMax
mkdir -p baselines/vcmax/build
g++ -std=c++17 -O3 -fno-math-errno -Wall -Wextra -Icpp/include \
  baselines/vcmax/vcmax_repro.cpp -o baselines/vcmax/build/vcmax_repro

# 4. Uruchomienie pełnego benchmarku 10 sekwencji (100 dopasowanych okien 40 ms)
python3 scripts/benchmark_sota_baselines.py --n-wins 10 --emsgc-max-events 30000

# 5. Regeneracja wykresów porównawczych (Opcja A + Opcja B HUA-5)
python3 scripts/tools/plot_sota_baselines.py
python3 scripts/tools/plot_hua5_comparison.py

# 6. Ślepy test generalizacji Blind Hold-Out (9 nieużywanych sekwencji, pełna długość)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 scripts/run_blind_holdout_eval.py
python3 scripts/tools/plot_blind_holdout.py
```

---

## 8. Ślepy test generalizacji (Blind Hold-Out — 9 nieużywanych sekwencji EVIMO2v2)

Po zamrożeniu wszystkich progów oraz przeliczeniu stałych kalibracyjnych wyłącznie z DEV-10 (`GYRO_BIAS = [-0,0300; 0,0153; 0,0185]` rad/s, `LAG_CONST_S = -19,3 ms`) przeprowadzono ślepy test na **9 dotychczas nietkniętych sekwencjach EVIMO2v2** (`scene13_03`, `14_00`, `14_01`, `14_02`, `15_00`, `15_01`, `15_03`, `15_04`, `15_06`; uwaga `N2`: rozłączne nagrania pochodzące z tych samych pokoi `scene13/14/15` EVIMO2 co `DEV-10`) w pełnej długości (`2 669` okien adaptacyjnych, `~169,5 mln` zdarzeń). Zgodnie z audytem `N1` raportujemy jawnie oba uruchomienia: **`v1` (`dc4eef0`)** przed wymianą 4 bloków SOTA (`MOV-5`: `43,2% F1`, `3,5% FPR`, `45,8% fIoU`; `ALL-9`: `49,1% F1`, `8,0% FPR`, `56,1% fIoU`) oraz **`v2` (`e483f2a`)** po wymianie 4 bloków SOTA (zmiana wynikała wyłącznie z literatury, nie z Hold-Out):

- **MOVING 5 (`13_03`, `14_00`, `14_01`, `15_01`, `15_03`):** zamrożony `M1+M2+M3 Adaptive (ZERO GT)` po 4 ulepszeniach SOTA (`v2`) uzyskuje **`F1 = 42,6%`**, **`FPR = 3,6%`**, **`ev-fIoU = 45,7%`**, **`px-mIoU (d=0) = 29,3%`** — osiągając **`96,8%` F1 (`42,6%` vs `44,0%`)**, **`100,0%` fIoU (`45,7%` vs `45,7%`)** i **`98,7%` px-mIoU (`29,3%` vs `29,7%`)** względem **prawdziwej 1:1 górnej granicy z Viconem** (`Full Adapt + Oracle GT FOE`), oraz obniżając FPR `12×` względem `Ref A` (`42,3%`). (Dla porównania, surowy `M1+M2 Oracle 40 ms` bez M3 ma `F1 = 28,9%`, `fIoU = 34,8%`, `px-mIoU = 18,6%`.)
- **ALL 9 (pełna długość):** **`F1 = 49,0%`**, **`FPR = 8,0%`**, **`ev-fIoU = 56,6%`**, **`AllMov F1 (0 wykluczeń) = 46,0%`**, **`px-mIoU Fast/All (d=0) = 32,6% / 21,6%`** (wobec 1:1 Oracle: `49,6% F1`, `56,0% fIoU`, `32,4% px-mIoU` — **`+0,6 pp` fIoU i `+0,2 pp` px-mIoU powyżej 1:1 Oracle!**). Wariant w 100% bez GT nawet w kalibracji (`GYRO_BIAS` ze spoczynku DEV + `LAG` z CMax DEV) uzyskuje **`F1 = 49,0%`, `fIoU = 56,3%`, `px-mIoU = 32,5%`**.
- **Strumieniowy silnik C++17 `ImoPipeline` na Hold-Out-9 (`N8`, `2 ms` MIPI + `1 kHz` IMU + online Auto-Sync):** `ALL-9 F1 = 47,9%`, `AllMov F1 = 46,0%`, `fIoU = 54,9%`, `px-mIoU All = 20,8%` (`MOV-5`: `41,5% F1`, `3,58% FPR`); wariant 100% online (`+ auto_gyro_bias_online`) osiąga `ALL-9 F1 = 50,2%` (`MOV-5`: `43,2%`, `FPR = 3,15%`).
- **Wydajność i determinizm C++17 2T:** **`5,04–6,41 ms/okno` (`2,53×–6,13×` RT)** (`−15..−26%` szybciej po ulepszeniach SOTA) oraz **`0` różnic `1T == 2T`** na wszystkich 9 sekwencjach. Szczegóły per sekwencja i audyt pustych klatek `P = 0`: `results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md`.

### 8.1. Bezpośrednie porównanie z rywalami SOTA (`VCMax` + oficjalny `EMSGC` C++) na NIEWIDZIANYM Blind Hold-Out 9/9 (Audyt `N3`)

Aby wyeliminować ryzyko przewagi zbioru rozwojowego `DEV-10`, uruchomiono rywali SOTA bezpośrednio na **niewidzianym Blind Hold-Out 9/9** (sekwencyjnie bez rywalizacji wątków, [`audit_n3_holdout_sota.json`](../results/v2_epipolar_foe/blind_holdout/audit_n3_holdout_sota.json)): `VCMax-IMU` na **wszystkich `2 629` oknach adaptacyjnych** oraz `VCMax-CMax` i oficjalny `EMSGC` C++ (`max_events=30k`) na **36 zbalansowanych oknach** (`4/seq`: `2` aktywne `P>0` + `2` pozostałe):

| Protokół (Blind Hold-Out 9/9) | Metoda | `MOV-5` F1 / FPR / fIoU | `STAT-4` F1 / FPR / fIoU | `ALL-9` F1 / FPR / fIoU | `AllMov F1` (`ALL-9`) | Czas CPU [ms/okno] |
|---|---|---:|---:|---:|---:|---:|
| **PEŁNY (`2 629` ok.)** | `VCMax-IMU` (Auto-Sync, 0 GT) | 10,4% / 42,19% / 25,0% | 25,5% / 39,74% / 55,9% | 17,1% / 41,10% / 38,7% | 26,5% | 14,2 ms |
| **PEŁNY (`2 629` ok.)** | **`Ours 0 NN`** (beztreningowy, 0 GT) | **42,6% / 3,58% / 45,7%** | **57,0% / 13,57% / 70,1%** | **49,0% / 8,02% / 56,6%** | **46,0%** | **~5,8 ms** |
| **PEŁNY (`2 629` ok.)** | **`Ours Hybryda`** (`PI-RefineNet+M3`) | **58,1% / 1,18% / 50,1%** | **77,7% / 4,76% / 72,3%** | **66,8% / 2,77% / 59,9%** | **61,6%** | **~6 ms + 1,1 ms H8** |
| **Podpróbka (`36` ok.)** | `VCMax-CMax` (4-DoF, 0 IMU, 0 GT) | 18,4% / 44,86% / 21,9% | 29,6% / 33,99% / 47,0% | 23,4% / 40,03% / 33,1% | 20,1% | 211,4 ms |
| **Podpróbka (`36` ok.)** | `VCMax-IMU` (Auto-Sync, 0 GT) | 17,5% / 41,34% / 21,8% | 31,6% / 33,46% / 48,4% | 23,8% / 37,84% / 33,6% | 19,6% | 14,2 ms |
| **Podpróbka (`36` ok.)** | `EMSGC Official` (unsup = oracle) | 36,6% / 6,37% / 28,8% | **83,0% / 0,82% / 56,5%** | 57,2% / 3,90% / 41,1% | 43,4% | **28 941,0 ms** |
| **Podpróbka (`36` ok.)** | **`Ours 0 NN`** (beztreningowy, 0 GT) | **37,3% / 6,24%** / 27,8% | 52,7% / 14,30% / 41,9% | 44,2% / 9,82% / 34,1% | 36,4% | **~5,8 ms** |
| **Podpróbka (`36` ok.)** | **`Ours Hybryda`** (`PI-RefineNet+M3`) | **46,2% / 1,12% / 37,1%** | 78,1% / 4,41% / 47,5% | **60,4% / 2,58% / 41,7%** | **55,9%** | **~6 ms + 1,1 ms H8** |

- **Wniosek na niewidzianym zbiorze:** na wszystkich `2 629` oknach nasz beztreningowy **`Ours 0 NN`** dystansuje `VCMax-IMU` (`+31,9 pp F1` i `5,1× ↓ FPR` na `ALL-9`; `+32,2 pp F1` i `11,8× ↓ FPR` na `MOV-5`). Na zbalansowanej podpróbce 1:1 w **ruchu 6-DoF (`MOV-5`)** **`Ours 0 NN`** wyprzedza nawet oficjalny `EMSGC` w F1 (`37,3%` vs `36,6%`), FPR (`6,24%` vs `6,37%`) i `AllMov F1` (`29,8%` vs `26,6%`) przy przyspieszeniu **`~4 900×`** (`5,8 ms` vs `28,4 s`). Z kolei w **spoczynku (`STAT-4`)** `EMSGC` (`29,7 s/okno`) osiąga świetne `83,0% F1 / 0,82% FPR` (kara MDL bezbłędnie wycina tło na oknach adaptacyjnych), wyraźnie wyprzedzając `0 NN` (`52,7% / 14,30%`), natomiast nasz wariant hybrydowy **`Ours Hybryda (PI-RefineNet+M3)`** niweluje tę przewagę w czasie rzeczywistym i wygrywa z `EMSGC` we wszystkich metrykach na `ALL-9` (`60,4% vs 57,2% F1`, `2,58% vs 3,90% FPR`, `41,7% vs 41,1% fIoU`, **`55,9% vs 43,4% AllMov F1`**).

---

## 9. Rozszerzenie hybrydowe CPU + akcelerator AI Hailo-8 (`PI-RefineNet` QAT-INT8)

Na gałęzi `hailo_new_main` zweryfikowano — najpierw bezwyciekowo na EVIMO2 (w tym z pełnym M3 DVS-SORT i `480×640 px-mIoU`), a następnie na **fizycznym krzemie Raspberry Pi 5 + AI HAT+ (Hailo-8 `26 TOPS`, `HailoRT 4.23.0`, `DFC 3.34.0`, PCIe Gen 3 `8,0 GT/s`, wpięte bezpośrednio w `ImoPipeline` przez `libhailort` 16 KB DMA)** — opcjonalny wariant heterogeniczny łączący deterministyczną fizykę na CPU (`M1 + M2 → 10-kanałowy tensor`, ZERO GT, parytet Python ↔ C++17 `MAE ≤ 2,34e-7`) z ultralekką siecią rafinacji [`PI-RefineNet`](../cpp/include/hailo_refiner.hpp) (`341k` param., Single-Context INT8 `.hef`, `0,0 Mbps` DDR) przed trackerem `M3 DVS-SORT`:

| Protokół bezwyciekowy | Wariant | Std F1 | FPR ↓ | ev-fIoU | AllMov F1 | `px-mIoU` / `cell-mIoU` | `P=0` EmpFPR ↓ | `P=0` ZFA ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Protokół A: Blind Hold-Out `ALL-9`** (`2 629` ok., E2E) | `0 NN` CPU (`M1+M2+M3`) | 49,0% | 8,02% | 56,6% | 46,0% | 21,6% *(px)* | 8,52% | 14,5% |
| **Protokół A: Blind Hold-Out `ALL-9`** | **`PI-RefineNet` QAT-INT8 + M3** | **66,8%** *(+17,8 pp)* | **2,77%** *(2,9× ↓)* | **59,9%** *(+3,4 pp)* | **61,6%** *(+15,5 pp)* | **30,8%** *(+9,2 pp)* | **1,28%** *(6,7× ↓)* | **81,0%** *(5,6× ↑)* |
| **Protokół A: Blind Hold-Out `MOV-5`** *(6-DoF)* | `0 NN` → **`PI-RefineNet` QAT + M3** | `42,6%` → **`58,1%`** | `3,58%` → **`1,18%`** | `45,7%` → **`50,1%`** | `40,3%` → **`53,4%`** | `20,9%` → **`26,1%`** | `4,22%` → **`0,91%`** | `23,8%` → **`82,7%`** |
| **Protokół A: Blind Hold-Out `STAT-4`** *(ZUPT)* | `0 NN` → **`PI-RefineNet` QAT + M3** | `57,0%` → **`77,7%`** | `13,57%` → **`4,76%`** | `70,1%` → **`72,3%`** | `53,2%` → **`71,8%`** | `22,4%` → **`36,7%`** | `13,89%` → **`1,74%`** | `2,9%` → **`78,9%`** |
| **Protokół B: 3-Fold Cross-Scene LOSO (`18` sekw.)** | `0 NN` → **`PI-RefineNet` QAT** *(0 wsp. scen/nagrań)* | `53,8%` → **`67,6%`** *(+13,8 pp)* | `7,11%` → **`2,77%`** *(2,6× ↓)* | `51,0%` → **`54,5%`** *(+3,5 pp)* | `50,6%` → **`58,6%`** | `24,2%` → **`30,9%`** *(cell)* | `7,09%` → **`1,43%`** *(5,0× ↓)* | — |

- **Weryfikacja braku przeuczenia i test Zero-Shot Cross-Camera:** zysk nad `0 NN` jest niemal identyczny na treningu (`dev10_train`: `+17,9 pp`) i na ślepym Hold-Out (`+17,4 pp`), a na drugiej fizycznej kamerze `right_camera` (nigdy niewidzianej w treningu, `scene15_01`, `153` ok.) model zero-shot podnosi `F1: 45,8% → 60,0% (+14,2 pp)`, `ev-fIoU: 58,2% → 68,0%`, `px-mIoU: 22,6% → 34,2%`, `ZFA: 0% → 81%`. Uwaga metodologiczna: w Protokole B sceny `scene13/14/15` mają rozłączne konfiguracje i nagrania, lecz współdzielą pulę rekwizytów laboratoryjnych Vicon (zob. analiza *domain shift* w `docs/project_summary.md` §7.4).

- **Fizyczny pomiar na Raspberry Pi 5 + AI HAT+ (Hailo-8 `26 TOPS`, `rpi5_hailo8_benchmark.json` + 1-procesowy HIL `rpi5_hil_hybrid_summary.json`):**
  - **EVIMO2 VGA `120×160` (`pi_refinenet_dev10_hailo8.hef`, `1 504,3 KB`):** **`0,742 ms` HW** (`2 550 FPS`), **`1,115 ms` `UINT8` b=1** (`897 FPS`, **`16,9×` vs CPU `4T` `18,85 ms` / `51,4×` vs `1T`**, PMIC `2,23 W` vs `7,25 W`), parytet krzemu (64 Hold-Out): **`99,954%`** zgody, `r = 0,99979`, `cell-F1 = 48,96%` vs ONNX `48,85%` (`Δ = +0,105 pp`). W 1-procesowym HIL `4T + Hailo-8`: `13,93 ms` (`scene14_03`, `1,66× RT`) oraz `18,58 ms` przy `50 Hz` (`scene13_01`, `6,18 Mev/s` = `1,08× RT` vs `6,27 Mev/s` `0 NN`).
  - **GenX320 `80×80` (`pi_refinenet_genx320_hailo8.hef`, `1 444,8 KB`):** **`0,316 ms` HW** (`7 612 FPS`), **`0,539 ms` `UINT8` b=1** (`1 856 FPS`, **`11,6×` vs CPU `4T` `6,27 ms` / `36,6×` vs `1T`**, PMIC `1,98 W` vs `7,31 W`), parytet krzemu: **`99,913%`**, `r = 0,99978`, `ΔF1 = +0,113 pp`. W 1-procesowym HIL **`2T + Hailo-8`**: **`5,39–5,87 ms` (`2,57–3,90× RT`, `100,0% ≤ wlen`, `0 / 42,6M` dropów, `13–22%` CPU, `2,38–2,84 W`, `T_H8 = 43,3 °C`, `throttled=0x0`)**, a w **`1T + Hailo-8`**: **`8,07 ms` (`1,87× RT`, `0` dropów, `13,0 MB` RAM)**.
- Pełne raporty JSON i wykresy: `results/v2_epipolar_foe/hailo_refine/{pi_refinenet_eval,blind_holdout_hybrid_e2e,rpi5_preliminary_cpu_vs_hailo8,rpi5_hailo8_benchmark,rpi5_hil_hybrid_summary}.json`, `pi_refinenet_eval_summary.png`, `pi_refinenet_qualitative.png`, `rpi5_hailo8_hw_benchmark.png`.

![Wyniki PI-RefineNet (Blind Hold-Out 9/9 + 3-Fold Cross-Scene LOSO)](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval_summary.png)

![Fizyczny benchmark Raspberry Pi 5 CPU vs AI HAT+ Hailo-8 (26 TOPS)](../results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_hw_benchmark.png)
