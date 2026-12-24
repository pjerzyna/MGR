# Synteza projektu: Fuzja kamery zdarzeniowej (DVS) i IMU do detekcji oraz śledzenia obiektów poruszających się niezależnie (IMO)

> **Praca magisterska:** *Event camera and IMU data fusion for the detection of independently moving objects* (AGH, Paweł Jerzyna)  
> **Zakres dokumentu:** Kompletna, techniczna synteza całego projektu — problem fizyczny, precyzyjny opis działania potoku (Bloki 0–16), rygorystyczne rozgraniczenie mechanizmów **autorskich**, **zainspirowanych literaturą State-of-the-Art (SOTA)** oraz **klasycznych**, architektura dwusilnikowa Python $\leftrightarrow$ C++17, fizyczna walidacja sprzętowa na Raspberry Pi 5 oraz bezkompromisowa analiza ograniczeń i otwartych wyzwań.  
> **Dokumenty uzupełniające:** szczegółowy wywód równań i fiszki obronowe w [`pipeline_deep_dive.md`](pipeline_deep_dive.md), pełne tabele porównawcze SOTA w [`sota_baselines_comparison.md`](sota_baselines_comparison.md), słownik skrótów w [`glossary_acronyms.md`](glossary_acronyms.md).

---

## Spis treści

1. [Karta projektu i cztery zasady inżynierskie](#1-karta-projektu-i-cztery-zasady-inżynierskie)
2. [Problem fizyczny i 3-warstwowa dekompozycja](#2-problem-fizyczny-i-3-warstwowa-dekompozycja)
3. [Precyzyjny opis działania systemu (Bloki 0–16)](#3-precyzyjny-opis-działania-systemu-bloki-016)
   - [3.1. Tor wspólny: Kalibracja, Auto-Sync, Okienkowanie i Kompensacja $SO(3)$ (Bloki 0–4)](#31-tor-wspólny-kalibracja-auto-sync-okienkowanie-i-kompensacja-so3-bloki-04)
   - [3.2. Moduł I: Detekcja kandydatów IMO metodą Dual-Channel ON/OFF (Bloki 5–8)](#32-moduł-i-detekcja-kandydatów-imo-metodą-dual-channel-onoff-bloki-58)
   - [3.3. Moduł II: Autonomiczny filtr paralaksy — Visual-Inertial ZUPT, FOE $S^2$, Cheiralność i `M3 → M2` (Bloki 9–13)](#33-moduł-ii-autonomiczny-filtr-paralaksy--visual-inertial-zupt-foe-s2-cheiralność-i-m3--m2-bloki-913)
   - [3.4. Moduł III: Konsolidacja, Tracker DVS-SORT i rekonstrukcja masek (Bloki 14–16)](#34-moduł-iii-konsolidacja-tracker-dvs-sort-i-rekonstrukcja-masek-bloki-1416)
4. [Taksonomia pochodzenia mechanizmów: Autorskie vs Inspiracje SOTA vs Klasyka](#4-taksonomia-pochodzenia-mechanizmów-autorskie-vs-inspiracje-sota-vs-klasyka)
   - [4.1. Mechanizmy autorskie (własny wkład badawczy i inżynierski)](#41-mechanizmy-autorskie-własny-wkład-badawczy-i-inżynierski)
   - [4.2. Mechanizmy zainspirowane artykułami State-of-the-Art (SOTA)](#42-mechanizmy-zainspirowane-artykułami-state-of-the-art-sota)
   - [4.3. Klasyczne bloki matematyczne i algorytmiczne](#43-klasyczne-bloki-matematyczne-i-algorytmiczne)
5. [Architektura oprogramowania i inżynieria wydajności C++17 (ARM64 / Raspberry Pi 5)](#5-architektura-oprogramowania-i-inżynieria-wydajności-c17-arm64--raspberry-pi-5)
6. [Fizyczna walidacja sprzętowa na Raspberry Pi 5 (ARM64 Cortex-A76)](#6-fizyczna-walidacja-sprzętowa-na-raspberry-pi-5-arm64-cortex-a76)
7. [Wariant hybrydowy CPU + akcelerator AI Hailo-8 (`PI-RefineNet` QAT-INT8)](#7-wariant-hybrydowy-cpu--akcelerator-ai-hailo-8-pi-refinenet-qat-int8)
8. [Rzetelna analiza ograniczeń, słabych stron i otwartych wyzwań](#8-rzetelna-analiza-ograniczeń-słabych-stron-i-otwartych-wyzwań)
9. [Bibliografia i mapa dokumentacji](#9-bibliografia-i-mapa-dokumentacji)

---

## 1. Karta projektu i cztery zasady inżynierskie

Celem projektu jest zaprojektowanie, formalna weryfikacja oraz implementacja w czasie rzeczywistym **w pełni deterministycznego, bezsieciowego systemu detekcji i śledzenia obiektów poruszających się niezależnie (IMO — *Independently Moving Objects*)** z poruszającej się kamery zdarzeniowej (DVS) sprzężonej z 6-osiowym modułem inercyjnym (IMU), przystosowanego do pracy na wbudowanej platformie jednopłytkowej klasy **Raspberry Pi 5** bez akceleratora GPU.

| Atrybut | Specyfikacja zweryfikowana w repozytorium |
|---|---|
| **Zbiór walidacyjny** | **EVIMO2v2** (`left_camera`: Prophesee Gen3 VGA `640×480` + wbudowany 6-osiowy IMU `~1000 Hz`): **10 sekwencji rozwojowych (DEV-10)** + **9 nietkniętych sekwencji testowych (Blind Hold-Out, `2 669` okien, `~169,5 mln` zdarzeń)** |
| **Platforma docelowa** | **Raspberry Pi 5** (`4× ARM Cortex-A76 2,4 GHz`, `2 MB` L3, Active Cooler) — zweryfikowana fizycznie na pełnym VGA `640×480` po wszystkich 4 ulepszeniach SOTA (**batch:** `4T` `11,17–12,24 ms/okno`, `1,24×–1,99× RT`, `99,5%` okien `≤ wlen`, do `7,13 Mev/s`, `54,3°C`, `throttled=0x0`; `2T`/`3T` `12,81–14,27 ms`, `1,06×–1,74× RT`) oraz w **strumieniowym teście HIL `1.0× RT`** (`MIPI 2 ms + IMU 1 kHz`): profil **Prophesee GenX320 `320×320` (`2T`)** osiąga **`4,41–5,12 ms` (`2,94–4,76× RT`, `100,0% ≤ wlen`, `0` dropów)**, E2E **`6,4–7,2 ms`**, **`11,4–19,7%` CPU SoC**, **`24,8–25,3 MB`** sterty RAM i **`2,11–2,40 W` PMIC (`+0,48..+0,77 W` ponad `1,63 W` idle)** |
| **Architektura kodu** | Dwa równoważne silniki bazowe `0 NN`: prototyp badawczy w **Pythonie / NumPy** ([`python/evimo2/`](../python/evimo2/)) + produkcyjny silnik w **czystym C++17 STL** ([`cpp/include/`](../cpp/include/)) bez OpenCV, Eigen i SciPy; ponadto wpięty bezpośrednio w `ImoPipeline` (`--hailo-hef`, opcjonalne `libhailort`, 16 KB DMA) moduł hybrydowy **CPU + Hailo-8 (`26 TOPS`)** [`PI-RefineNet`](../cpp/include/hailo_refiner.hpp) (`341k` param., `Single-Context INT8 .hef`, **`0,32–0,74 ms` HW** / **`0,54–1,12 ms` UINT8 DMA**, parytet krzemu `99,91–99,95%`, łączny 1-procesowy HIL GenX320 `2T`: **`5,39–5,87 ms`, `0` dropów**) |
| **Weryfikacja numeryczna** | **100,000000% parytetu bitowego** Python $\leftrightarrow$ C++17 (`0` różnic na `233 144` zdarzeniach w `test_numerics` oraz na `19,34 mln` zdarzeń w pełnym przebiegu; 10-kanałowy tensor `PI-RefineNet`: `MAE ≤ 2,34e-7`, `1T == 4T` `0/192 000` różnic) oraz **`1T == 2T == 4T`** (`0` różnic na 3 pełnych sekwencjach EVIMO2 na PC i `69,21 mln` zdarzeń na RPi 5); **`41/41`** sekcji testowych C++17 (`36` funkcji, `ctest`, `ASan+UBSan`, `hailort=ON` na RPi 5) i **`44/44`** testów Python (`pytest`) |

Całość projektu podlega **czterem nienaruszalnym zasadom inżynierskim**:

1. **100% ZERO Ground Truth w torze runtime:** system przechwytywania ruchu Vicon (`dataset_mask.npz`, `dataset_cam_velocity.npy`) jest ściśle odizolowany w skryptach ewaluacji offline. W runtime potok korzysta wyłącznie z surowego strumienia zdarzeń DVS, surowego żyroskopu i akcelerometru IMU oraz parametrów kalibracji kamery.
2. **Dwa jasno rozdzielone paradygmaty (beztreningowy rdzeń `0 NN` vs opcjonalna sieć nadzorowana `PI-RefineNet`):** bazowy silnik `M1 + M2 + M3` jest w **100% beztreningowy (*unsupervised*, 0 NN)** — bez kosztu GPU, z pełną interpretowalnością i zerowym ryzykiem przesunięcia domenowego. Opcjonalny moduł `PI-RefineNet` na Hailo-8 (`--hailo-hef`, gałąź `hailo_new_main`) jest **modelem nadzorowanym (*supervised offline* wyłącznie na maskach GT z `DEV-10`, ZERO-GT w runtime)** — w dokumentacji oba paradygmaty są zawsze jawnie rozdzielone.
3. **Zero zależności zewnętrznych w silniku C++17:** wszystkie operacje — od odwracania dystorsji RadTan i całkowania $SO(3)$, przez estymację FOE na $S^2$, po 6-stanowy filtr Kalmana w formie Josepha, algorytm węgierski $O(M^3)$ i pulę wątków `PersistentThreadPool` — napisano w czystym standardzie C++17 STL.
4. **Rygor rozdziału danych i uczciwego benchmarkingu (audyt v2 `N1–N9`):** kalibracja (`GYRO_BIAS`, `LAG_PRIOR`) i strojenie progów odbywały się wyłącznie na `DEV-10`; 9 pozostałych sekwencji (rozłącznych na poziomie nagrań) służy jako zamrożony ślepy test Hold-Out (uruchomiony w `v1` przed formalizacją SOTA oraz w `v2` po wymianie 4 bloków z literatury, bez strojenia pod Hold-Out — obie wersje podane jawnie). Porównania z wyrocznią (`1:1 Oracle GT FOE`) i metodami SOTA (`VCMax`, `EMSGC`) wykonano na identycznych oknach zarówno na `DEV-10`, jak i na **niewidzianym `Hold-Out-9`**.

---

## 2. Problem fizyczny i 3-warstwowa dekompozycja

### 2.1. Fizyka kamery DVS i zjawisko „tonięcia” IMO w tle

Każdy piksel kamery zdarzeniowej (DVS) niezależnie monitoruje logarytm natężenia światła i generuje asynchroniczne zdarzenie $e_i = (x_i, y_i, t_i, p_i)$ w momencie przekroczenia progu kontrastu $C$:

$$\Delta \ln I(x_i, y_i, t_i) = \ln I(x_i, y_i, t_i) - \ln I(x_i, y_i, t_i - \Delta t_i) = p_i \cdot C, \qquad p_i \in \{-1\text{ (OFF)},\; +1\text{ (ON)}\}$$

Gdy kamera jest nieruchoma, zdarzenia powstają niemal wyłącznie na obiektach ruchomych. Gdy jednak kamera porusza się w przestrzeni 3D z 6 stopniami swobody (prędkość kątowa $\boldsymbol{\omega} \in \mathbb{R}^3$ oraz liniowa $\mathbf{v}_{\text{cam}} \in \mathbb{R}^3$), **każda statyczna krawędź otoczenia generuje strumień zdarzeń** — w zbiorze EVIMO2v2 (Prophesee Gen3 VGA) natężenie strumienia sięga **`~6,0 Mev/s`** (co jest sufitem akwizycji tego zbioru). W takich warunkach zdarzenia pochodzące od niezależnie poruszających się obiektów (IMO) stanowią typowo **5–15%**, a w skrajnych sekwencjach (np. `scene14_00`) zaledwie **0,08%** wszystkich zdarzeń.

### 2.2. Fundamentalne równanie rozkładu przepływu i dowód z eksperymentu Oracle 3D

Kluczem architektonicznym projektu jest klasyczne równanie pola ruchu pozornego punktu statycznego tła o współrzędnych obrazowych $(u, v)$ i nieznanej dodatniej głębi $Z(u, v) > 0$:

$$\dot{\mathbf{u}}_{\text{tło}}(u, v) = \underbrace{\mathbf{J}_{\text{rot}}(u, v)\,\boldsymbol{\omega}}_{\substack{\text{Składowa rotacyjna } SO(3) \\ \textbf{NIE zależy od głębi } Z}} \;+\; \underbrace{\frac{1}{Z(u, v)}\,\mathbf{J}_{\text{trans}}(u, v)\,\mathbf{v}_{\text{cam}}}_{\substack{\text{Paralaksa translacyjna} \\ \textbf{ZALEŻY od nieznanej głębi } Z(u, v)}}$$

Równanie to naturalnie rozbija problem na **trzy wyspecjalizowane warstwy fizyczne**:

1. **Warstwa 1 — Moduł I (Analityczne usunięcie rotacji $SO(3)$ + Detekcja niespójności $D_{\text{pol}}$):**  
   Składowa obrotowa nie zależy od $Z$, więc można ją **dokładnie i analitycznie** wycofać samym żyroskopem IMU. Po de-rotacji krawędzie statyczne w czystym obrocie pokrywają się w pierwszej i drugiej połówce okna, natomiast ruchome IMO rozjeżdżają się w czasie — wykrywa to dwukanałowa mapa niespójności ON/OFF $D_{\text{pol}}$.
   - **Dlaczego Moduł I nie wystarcza (eksperyment Oracle 3D):** formalny test wyroczni 3D ([`results/archive/todo_oracle/oracle_experiment_proof.md`](../results/archive/todo_oracle/oracle_experiment_proof.md)) udowodnił, że nawet przy idealnej kompensacji rotacji sam Moduł I zatrzymuje się na precyzji **`19–37%`** (średni `FPR = 27,42%` na `MOVING 7`), a dopisanie kompensacji translacji 3D z głębią GT skokowo podnosi precyzję z **`37% → 81%`**. Głównym źródłem fałszywych alarmów po Module I jest więc **paralaksa translacyjna bliskiego tła**, a nie błąd żyroskopu.

2. **Warstwa 2 — Moduł II (Autonomiczna filtracja paralaksy bez głębi $Z$):**  
   Bez LiDAR-u, stereo i Vicona nie znamy $Z(u, v)$, więc nie możemy odjąć wektora paralaksy piksel po pikselu. Ponieważ jednak $Z > 0$ jest dodatnim skalarem, **kierunek i zwrot** ruchu pozornego każdego punktu tła są w pełni zadane przez pojedynczy punkt na sferze jednostkowej — znormalizowany kierunek translacji kamery $\hat{\mathbf{v}} = \mathbf{v}_{\text{cam}} / \|\mathbf{v}_{\text{cam}}\| \in S^2$ (punkt zbiegu **FOE — *Focus of Expansion***). Z **prawa cheiralności przepływu normalnego** każdy wektor normalny krawędzi statycznej $\mathbf{n}_i$ musi leżeć w dodatniej półpłaszczyźnie kierunku epipolarnego ($\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} \ge 0$). Pozwala to w jednym kroku: (a) wyestymować $\hat{\mathbf{v}} \in S^2$ wyłącznie ze zdarzeń tła oraz (b) odfiltrować klastry paralaksy tła, przepuszczając klastry naruszające cheiralność (IMO).

3. **Warstwa 3 — Moduł III (Spójność międzyklatkowa DVS-SORT + Sprzężenie zwrotne `M3 → M2` + Rekonstrukcja masek):**  
   Pojedyncze okno podlega fragmentacji krawędziowej obiektów bez tekstury w środku, 1-klatkowym migotaniom szumu oraz chwilowemu wejściu obiektu w **geometryczną ślepą plamę epipolarną** (ruch dokładnie wzdłuż promienia od FOE). Moduł III scala fragmenty po M2 bez dodawania pikseli tła, śledzi obiekty 6-stanowym filtrem Kalmana z kompensacją rotacji IMU-CMC, wycina migotania 1-klatkowe, domyka i wypełnia maski wyłącznie na potwierdzonych obiektach oraz bezpiecznie podtrzymuje istniejące ścieżki przez krótką ślepą plamę pętlą `M3 → M2`.

![Finalny schemat blokowy potoku (Bloki 0–16)](pipeline_block_diagram_sota.png)

---

## 3. Precyzyjny opis działania systemu (Bloki 0–16)

### 3.1. Tor wspólny: Kalibracja, Auto-Sync, Okienkowanie i Kompensacja $SO(3)$ (Bloki 0–4)

- **Pliki źródłowe:** [`python/evimo2/calibration.py`](../python/evimo2/calibration.py), [`geometry.py`](../python/evimo2/geometry.py), [`rotcomp.py`](../python/evimo2/rotcomp.py) oraz [`cpp/include/calibration.hpp`](../cpp/include/calibration.hpp), [`camera.hpp`](../cpp/include/camera.hpp), [`rotcomp.hpp`](../cpp/include/rotcomp.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp).

#### Blok 0 — Model kalibracji żyroskopu i bezpieczny rozruch strumieniowy
Surowy wektor prędkości kątowej żyroskopu $\boldsymbol{\omega}_{\text{raw}}$ (częstotliwość `~1000 Hz`) jest transformowany do układu optycznego kamery wzorem:

$$\boldsymbol{\omega}_{\text{cam}}(t) = \mathbf{R}_{\text{imu}\to\text{cam}}\,\big(\boldsymbol{\omega}_{\text{raw}}(t + d_{\text{sync}}) - \mathbf{b}_g\big)$$

- Dla kamery Prophesee Gen3 w EVIMO2 wyznaczono metodą SVD Kabscha i zweryfikowano bootstrapem blokowym (`axis_std < 0,21°`, residuum względne `5,4%` vs `16,0%` dla odwróconej konwencji B, potwierdzone testem niezmienniczości wektora grawitacji w świecie):
  - $\mathbf{R}_{\text{imu}\to\text{cam}} = \text{diag}(-1,\; -1,\; +1)$ (obrót $180^\circ$ wokół osi optycznej $Z$),
  - $\mathbf{b}_g = [-0{,}0300;\; +0{,}0153;\; +0{,}0185]^T\text{ rad/s}$ (wyłącznie ze zbioru DEV-10; wariant 100% ZERO-GT ze spoczynku DEV daje $[-0{,}0311;\; +0{,}0139;\; +0{,}0177]^T\text{ rad/s}$),
  - prior opóźnienia czasowego $d_0 = -19{,}3\text{ ms}$ (mediana wyłącznie z DEV-10; wariant CMax DEV daje $-24{,}0\text{ ms}$).
- **Wdrożenie na fizycznym robocie (`ImoPipeline`):** klasa strumieniowa obsługuje opcjonalny automatyczny pomiar $\mathbf{b}_g$ z początkowego okna spoczynku (`0,5–1,0 s`, funkcja `estimate_static_gyro_bias` z dwustopniową bramką bezruchu: $\max \sigma(\boldsymbol{\omega}) \le 0{,}03\text{ rad/s}$, $\sigma(\|\mathbf{a}\|) \le 0{,}15\text{ m/s}^2$, $\|\mathbf{b}_g\| \le 0{,}50\text{ rad/s}$, wstecznym przeliczeniem zbuforowanych próbek IMU oraz timeoutem `2,5 s`), bezpiecznie zsynchronizowany z `auto_lag_online` (bez kolizji startowej; kroczący bufor `sync_ev_buf_` z decymacją `2×` odporny na strumienie `> 1 Mev/s`; wyzwalacz oparty na przyspieszeniu kątowym $\|\dot{\boldsymbol{\omega}}\|\ge 2{,}5\text{ rad/s}^2$; asynchroniczny wątek tła `auto_lag_async` nieblokujący pętli RT; atomowe `lag_s_` i obsługa obu znaków `max(t_end, t_end + lag_s)`). Każde wyjście `PipelineOutput` udostępnia telemetrię **`PipelineHealth`** (dropy, sortowanie niemonotonicznych paczek, detekcja skoku zegara `> 0,5 s`, luki IMU). Dla mniejszego sensora **Prophesee GenX320 (`320×320`)** profil [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json) spina konfigurację live z JSON i geometrycznie przeskalowuje progi oraz wariancje Kalmana (`n_target=20000`, `blur=2`, `min_cells=6`, `joint_min_imo_cells=40`, `merge_gap=1`, `track_instant_events=1200`, `track_max_dist=24 px`, `gate_max_dist=18 px`, `gate_cover_dist_px=24 px`, `track_noise_scale=0,5`, `threads=2` — 2 rdzenie compute + 2 wolne rdzenie dla MIPI CSI-2, IMU `1 kHz`, logiki robota i OS).

#### Blok 0b — Jednorazowa inicjalizacja: `UndistortLUT` $O(1)$ + Auto-Sync MAP-CMax (ZERO GT)
W rzeczywistych układach DVS+IMU zegary i tory filtrowania obu sensorów wykazują zmienny offset (w EVIMO2 od `−6 ms` do `−35 ms`). Aby uniknąć ręcznego strojenia i jakiegokolwiek użycia Vicona, przy starcie wykonywany jest jednorazowo (`~180–240 ms` w C++17, `0 ms` w pętli runtime) algorytm **Auto-Sync MAP-CMax**:

1. **Selekcja okien wysokiej informacji Fishera:** przesunięcie czasowe $d$ jest obserwowalne wyłącznie przy zmiennej prędkości kątowej ($\mathbf{I}_{\text{Fisher}}(d) \propto \|\dot{\boldsymbol{\omega}}\|^2$; dla $\boldsymbol{\omega}=\text{const}$ zmiana $d$ nie zmienia rotacji). Wybieranych jest maks. `12` rozłącznych okien (`wlen = 60 ms`, `min_sep = 100 ms`, $\ge 4000$ zdarzeń, podpróbkowanie do `12 000` zdarzeń/okno) o przyspieszeniu kątowym $\|\dot{\boldsymbol{\omega}}\| \ge 2{,}5\text{ rad/s}^2$.
2. **Bramka pobudzenia #1:** jeśli znaleziono `< 3` okna lub $\max\|\boldsymbol{\omega}\| < 0{,}30\text{ rad/s}$ (`low_excitation`), system bezpiecznie wraca do $d_0 = -19{,}3\text{ ms}$.
3. **Dwukanałowy kontrast ON/OFF IWE:** dla kandydata $d \in [-50;\; +30]\text{ ms}$ wyliczana jest suma wariancji zde-rotowanych obrazów zdarzeń osobno dla obu polaryzacji:
   $$J_m(d) = \text{Var}\!\big(\text{IWE}_m^+(d)\big) + \text{Var}\!\big(\text{IWE}_m^-(d)\big)$$
4. **Odporna agregacja medianowa i bramka #2:** każda krzywa jest normowana swoją medianą $\tilde{J}_m$, po czym agregowana medianą po oknach $\bar{J}(d) = \text{median}_m(J_m(d)/\tilde{J}_m)$ (eliminacja wpływu okien zdominowanych przez duży IMO). Jeśli rozpiętość kontrastu $\max\bar{J} - \min\bar{J} < 0{,}03$ (`low_contrast`), również następuje fallback do $d_0$.
5. **Optymalizacja Coarse-to-Fine z regularyzacją MAP:**
   $$S_{\text{MAP}}(d) = \bar{J}(d) - w_{\text{prior}}\left(\frac{d - d_0}{\sigma_0}\right)^2, \qquad d_0 = -19{,}3\text{ ms},\; \sigma_0 = 25\text{ ms},\; w_{\text{prior}} = 0{,}04$$
   Przeszukiwanie zgrubne (`4 ms`, 21 pkt) $\to$ dokładne (`1 ms`, 9 pkt) $\to$ analityczna interpolacja paraboliczna sub-ms (`delta ∈ [-0,5; +0,5] ms`).

#### Blok 1 — Hybrydowe okienkowanie Bounded Adaptive Dual-Trigger (`15–40 ms`)
Okno otwierane w $t_0$ zamyka się natychmiast po spełnieniu pierwszego z dwóch warunków:

$$\Big(N \ge N_{\text{target}} \;\land\; \Delta t \ge \Delta t_{\min}\Big) \;\;\lor\;\; \Big(\Delta t \ge \Delta t_{\max} \;\land\; N \ge N_{\min}\Big)$$

z domyślnymi parametrami VGA: **`dt_min = 15 ms`**, **`dt_max = 40 ms`**, **`N_target = 60 000`**, **`N_min = 5 000`** (`25–67 FPS`).
- **Uzasadnienie eksperymentalne (optimum Pareto `dt_min = 15 ms`):** krótsze `dt_min = 10 ms` w gęstym tle (`scene13_01`, `~6 Mev/s`) zamykało okno zbyt wcześnie — wolny IMO przesuwał się o `< 1,5 px` i ginął (`F1 = 17,1%`). Z kolei stałe `40 ms` gromadziło w szybkim ruchu ponad `220 000` zdarzeń (długie smugi paralaksy i nieliniowość ruchu). Próg `15 ms` wraz z pełnym stosem SOTA daje globalne maksimum na `MOVING 7`: **`F1 = 61,01%`** (`fIoU = 43,29%`, `FPR = 5,99%`) vs **`49,52%`** dla stałych `40 ms` (**`+11,49 pp` F1**, **`+4,31 pp` fIoU** i **`−41,5%` FPR**; nawet na `scene13_01` adaptacja wygrywa `26,5%` vs `23,2%`).

#### Blok 2 — Korekcja dystorsji RadTan przez `UndistortLUT` $O(1)$
Obrót promienia $\mathbf{b}' = \mathbf{M}\,\mathbf{b}$ obowiązuje wyłącznie w geometrii rzutowej *pinhole* na płaszczyźnie $z = 1$. Model dystorsji radialno-tangencjalnej Browna–Conrady'ego ($k_1, k_2, k_3, p_1, p_2$) jest odwracany `8` iteracjami punktu stałego jednorazowo przy starcie dla wszystkich `640×480 = 307 200` pikseli całkowitoliczbowych do kompaktowej tablicy `UndistortLUT::Bearing2D` (`16 B/px`, `4,91 MB`, błąd numeryczny względem pełnej inwersji $1{,}1 \times 10^{-16}$). W runtime każde zdarzenie wykonuje pojedynczy odczyt $O(1)$ zwracający promień $\mathbf{b}_i = (x_i, y_i, 1)^T$.

#### Bloki 3–4 — Całkowanie na grupie Liego $SO(3)$ i sfuzjonowany warping do $t_c$
1. **Siatka `1 ms`:** okno dzielone jest na $N_{\text{st}} = \max(2, \text{round}(\text{wlen}/0{,}001))$ kroków (`15..40`). W połowie każdego kroku interpolujemy liniowo $\boldsymbol{\omega}_k = \boldsymbol{\omega}_{\text{cam}}(t_{\text{mid},k} + d_{\text{sync}})$ i rekurencyjnie całkujemy obrót wzorem Rodriguesa:
   $$\mathbf{R}_g[0] = \mathbf{I}_3, \qquad \mathbf{R}_g[k+1] = \mathbf{R}_g[k] \cdot \exp\!\big([\boldsymbol{\omega}_k \Delta t_k]_\times\big)$$
2. **Prekomputacja węzłów i fuzja `warp()`:** dla chwili odniesienia $t_{\text{ref}} \approx t_c$ wyznaczamy $\mathbf{M}_{\text{grid}}[k] = \mathbf{R}_g[k_{\text{ref}}]^T \mathbf{R}_g[k]$. Dla posortowanych zdarzeń kursor monotoniczny `ki` znajduje przedział w zamortyzowanym czasie $O(1)$, a sub-milisekundowy obrót $\delta t_i = t_i - g_{k_i} \in [0, 1\text{ ms}]$ ($\theta^2 < 10^{-3}$) wykonywany jest **wektorowym wzorem Rodriguesa z rozwinięciem Taylora 4. rzędu** (błąd $< 10^{-13}$, zero wywołań `sin`/`cos`, bez alokacji `vector<Mat3>`, przyspieszenie **`4,8–5,5×`**):
   $$\alpha = 1 - \frac{\theta^2}{6} + \frac{\theta^4}{120}, \qquad \beta = \frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720}$$
   $$\mathbf{b}_{\text{rot},i} = \mathbf{b}_i + \alpha(\mathbf{r}_i \times \mathbf{b}_i) + \beta\big(\mathbf{r}_i \times (\mathbf{r}_i \times \mathbf{b}_i)\big), \qquad \mathbf{b}_i' = \mathbf{M}_{\text{grid}}[k_i]\,\mathbf{b}_{\text{rot},i}$$
3. **Rzutowanie *pinhole*:** $x_{w,i} = f_x (b'_{x,i}/b'_{z,i}) + c_x$, $y_{w,i} = f_y (b'_{y,i}/b'_{z,i}) + c_y$.

---

### 3.2. Moduł I: Detekcja kandydatów IMO metodą Dual-Channel ON/OFF (Bloki 5–8)

- **Pliki źródłowe:** [`python/evimo2/detector.py`](../python/evimo2/detector.py), [`cpp/include/detector.hpp`](../cpp/include/detector.hpp).

#### Blok 5 — Dwukanałowa akumulacja biliniowa połówek okna ($E^\pm, L^\pm$)
Zdarzenia zde-rotowane dzielimy względem środka okna $t_c$ na połówkę wczesną ($E: t_i < t_c$) i późną ($L: t_i \ge t_c$), **osobno dla polaryzacji `ON (+)` i `OFF (−)`**, budując cztery ciągłe mapy gęstości $E^+, E^-, L^+, L^- \in \mathbb{R}^{H \times W}$ za pomocą **akumulacji biliniowej** (*bilinear splatting*).
- **Dlaczego separacja ON/OFF jest kluczowa:** w wariancie agnostycznym krawędź natarcia (`ON`) w połówce $E$ i krawędź spływu (`OFF`) w połówce $L$ przesuwającego się obiektu mogą nałożyć się w tym samym pikselu i wzajemnie się znieść ($|E-L| \approx 0$). Separacja kanałów daje wówczas $D_{\text{pol}} = 1{,}0$, przy jednoczesnym zachowaniu $D_{\text{pol}} \approx 0$ na krawędzi tła o stałej polaryzacji.
- **Ablacja A/B Bilinear vs Nearest-Neighbor:** test kontrolny na `MOVING 7` udowodnił, że zamiana na `rint` (NN) skraca sam splatting zaledwie o `~0,20 ms` (okno `60k` zdarzeń), natomiast pogarsza `FPR` na `7/7` sekwencji (`5,89% → 6,40%`, `Precision −2,27 pp`) i **spłaszcza krzywą kontrastu Auto-Sync MAP-CMax niemal dwukrotnie (`0,067 → 0,035`)**, wywołując błędne fallbacki synchronizacji na `2/5` aktywnych sekwencji (`błąd do 8,6 ms`).

#### Blok 6 — Wspólna normalizacja i adaptacyjny podwójny Box Blur (`2× Box Blur`)
1. Mapy wczesne dzielone są przez łączną sumę zdarzeń pierwszej połówki $n_E = \sum(E^+ + E^-)$, a późne przez $n_L = \sum(L^+ + L^-)$ (odporność na nagłą zmianę gęstości zdarzeń wewnątrz okna; okno z $n_E < 1$ lub $n_L < 1$ jest odrzucane).
2. Każda z 4 map wygładzana jest dwukrotnym filtrem pudełkowym 2D (`mode="edge"`, jądro trójkątne w $O(1)$/piksel) o **adaptacyjnym promieniu**:
   $$r_{\text{eff}} = \begin{cases} r_{\text{base}} - 1 = 2 \;\;(5\times 5,\;\text{zasięg } \pm 4\text{ px}), & \text{gdy } \text{wlen} < 25\text{ ms} \land r_{\text{base}} \ge 3 \\ r_{\text{base}} = 3 \;\;(7\times 7,\;\text{zasięg } \pm 6\text{ px}), & \text{w przeciwnym razie} \end{cases}$$
   W krótkich oknach adaptacyjnych (`15 ms`) wolny IMO przesuwa się o `2–4 px`, więc `r=3` rozmywał jego obie połówki w jedną plamę. Adaptacja do `r=2` przyniosła **`+12,05 pp` F1** i **`+43%` czułości na wolne IMO** na `10/10` sekwencji bez straty precyzji.

#### Bloki 7–8 — Mapa niespójności $D_{\text{pol}}$, dyskretyzacja `4×4 px` i CCL
$$S(x, y) = E^+ + E^- + L^+ + L^-, \qquad D_{\text{pol}}(x, y) = \frac{|E^+ - L^+| + |E^- - L^-|}{S(x, y) + \varepsilon} \in [0, 1], \qquad \varepsilon = 10^{-12}$$

1. **Progowanie pikselowe:** $m(x, y) = (D_{\text{pol}} \ge \tau) \land (S \ge \text{support}\cdot \overline{S})$, domyślnie **`τ = 0,30`**, `support = 1,0` (alternatywnie konserwatywne `τ = 0,50` dla minimalnego FPR). W przeciwieństwie do progowania piku gęstości IWE (`Ref B`, `FPR = 70,83%`), miara $D_{\text{pol}}$ jest niezmiennicza względem bezwzględnej siły kontrastu krawędzi.
2. **Siatka komórek `4×4 px` (`160×120` dla VGA; `80×80` dla GenX320):** komórka aktywna przy $\ge 30\%$ ($\ge 5/16$) aktywnych pikseli (`16×` mniejszy koszt CCL i morfologii).
3. **8-spójne CCL:** odrzucenie mikro-szumu poniżej `min_cells = 8` komórek (`< 128 px²`).
4. **Krytyczna zasada projektowa — brak morfologicznego domknięcia przed M2:** eksperyment z `close=1` w Bloku 8 załamał F1 na `scene13_01` z **`29,7% → 2,5%`** (`MOVING 7`: `49,2% → 41,5%`), ponieważ dylatacja przed cheiralnością skleja krawędź IMO z pobliską paralaksą tła w jeden klaster zdominowany przez wektory tła.

---

### 3.3. Moduł II: Autonomiczny filtr paralaksy — Visual-Inertial ZUPT, FOE $S^2$, Cheiralność i `M3 → M2` (Bloki 9–13)

- **Pliki źródłowe:** [`python/evimo2/epipolar.py`](../python/evimo2/epipolar.py), [`cpp/include/epipolar.hpp`](../cpp/include/epipolar.hpp).

#### Blok 9 — Hybrydowa bramka stacjonarności Visual-Inertial ZUPT (`MV + ARE`, Skog et al., *IEEE TBME* 2010 + W1)
Rozwiązuje naraz dwa przeciwstawne zagrożenia fizyczne: (a) ***object hijacking*** w spoczynku (gdy tło nie emituje zdarzeń i estymator FOE uznałby duży IMO za ruch kamery, wycinając go), oraz (b) **ślepotę czystego IMU na ruch jednostajny prostoliniowy** ($\mathbf{v} = \text{const} \implies \boldsymbol{\omega} \approx 0,\; \dot{\mathbf{v}} = 0$ z I zasady Newtona).

1. **Statystyczny detektor 3D `MV + ARE` (suma *Acceleration Moving Variance* + *Angular Rate Energy*, Skog et al., *IEEE TBME* 2010)** w oknie $\pm 100\text{ ms}$ wokół $t_c$:
   $$T_{\text{ZUPT}} = \frac{1}{N}\sum_{k=1}^N \left(\frac{\|\mathbf{a}_k - \bar{\mathbf{a}}\|^2}{\sigma_a^2} + \frac{\|\boldsymbol{\omega}_k\|^2}{\sigma_\omega^2}\right) < \gamma, \qquad \sigma_a = 0{,}07\text{ m/s}^2,\; \sigma_\omega = 0{,}04\text{ rad/s},\; \gamma = 2{,}5 \text{ (z DEV-10)}$$
   W przeciwieństwie do naiwnego progu skalarnej normy $\sigma(\|\mathbf{a}\|)$ (ślepego na czysty przechył 3D, przy którym $\|\mathbf{a}_k\| \equiv g$) oraz pełnego SHOE/GLRT ze sztywnym $g = 9{,}807\text{ m/s}^2$ (karzącego stały bias skali akcelerometru, w EVIMO2 `~+0,07 m/s²`), 3D statystyka **MV+ARE** z lokalną średnią $\bar{\mathbf{a}}$ jest **jednocześnie niezmiennicza na bias grawitacji i czuła na 3D przechył wektora $\mathbf{a}_k$**. (Analiza wrażliwości N7 w §6.2 potwierdza skrajną niewrażliwość na dobór $\gamma$: w całym paśmie $\gamma \in [1{,}0;\; 6{,}0]$ rozpiętość F1 wynosi `0,06 pp`.)
2. **Wizualne nadpisanie dla ruchu jednostajnego (`visual_motion_overrides_zupt`):** jeśli `imu_stat == true`, weryfikujemy wynik Przebiegu 1 estymacji FOE (w trybie wielowątkowym wyliczany bez narzutu). Bramka ZUPT zostaje nadpisana, gdy cała scena i jej brzegi wykazują silny, globalnie spójny przepływ:
   $$\text{override} \iff \text{foe.valid} \;\land\; (\text{tile\_cov} \ge 0{,}72) \;\land\; (\text{border\_cov} \ge 0{,}625) \;\land\; (\text{inlier} \ge 0{,}80) \;\land\; (\text{med\_grad\_t} \ge 0{,}022)$$
3. Gdy `stationary = imu_stat && !override == true`: następuje **bypass Modułu II** (przepuszczenie wszystkich kandydatów M1) oraz **reset stanu wygładzania FOE na $S^2$**. Na wszystkich **7/7 statycznych sekwencjach EVIMO2** (3 DEV + 4 Hold-Out) mechanizm uzyskał **`0,0%` fałszywych nadpisań**, a na Hold-Out `STATIC 4` podniósł `fIoU` o **`+1,10 pp`** (`69,03% → 70,12%`).

#### Bloki 10–11 — Znormalizowane SAE ON/OFF (`320×240`) i dokładne dopasowanie płaszczyzny OLS `3×3` + $R^2$ (Benosman et al., *IEEE TNNLS* 2014)
1. **Znormalizowana powierzchnia czasu zdarzeń (SAE)** w pół-rozdzielczości (`320×240` dla VGA), osobno dla kanałów `ON` i `OFF`, z znormalizowaną konwolucją `2× BoxBlur(r=2)`:
   $$T_{\text{norm}}^\pm(x, y) = \frac{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} \frac{t_i - t_c}{\text{wlen}}\right)}{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} 1\right)} \in [-0{,}5;\; +0{,}5], \qquad \text{valid} \iff \text{cnt}_s \ge \max(\overline{\text{cnt}_s},\; 0{,}5)$$
   Dzielenie przez `wlen` czyni gradient $\nabla T_{\text{norm}}$ **bezwymiarowym i niezmienniczym względem długości okna adaptacyjnego (`15–40 ms`)**.
2. **Ekstrakcja przepływu normalnego metodą dokładnego OLS `3×3` z testem $R^2$** (siatka `stride = 4` dla FOE, pełna gęstość na maskach klastrów):
   - Pełne wsparcie `3×3` (wszystkie 9 sąsiadów musi być `valid`, co odcina artefakty na granicach okluzji).
   - Ponieważ na symetrycznej siatce $\Delta x, \Delta y \in \{-1, 0, +1\}$ kolumny macierzy planu $[1, \Delta x, \Delta y]$ są dokładnie ortogonalne ($\sum \Delta x^2 = \sum \Delta y^2 = 6$), **dokładne dopasowanie lokalnej płaszczyzny OLS** $T(\Delta x, \Delta y) = p_x \Delta x + p_y \Delta y + t_0$ sprowadza się do formy zamkniętej:
     $$p_x = \frac{(t_{02}+t_{12}+t_{22}) - (t_{00}+t_{10}+t_{20})}{6}, \qquad p_y = \frac{(t_{20}+t_{21}+t_{22}) - (t_{00}+t_{01}+t_{02})}{6}$$
   - **Algebraiczny, bezpierwiastkowy test planarności $R^2$** (odrzuca narożniki, skrzyżowania, siodła i szum **bez ani jednego `sqrt` i dzielenia**):
     $$SS_{\text{reg}} = 6\,(p_x^2 + p_y^2), \qquad SS_T = \sum_{k=1}^9 t_k^2 - \frac{1}{9}\left(\sum_{k=1}^9 t_k\right)^2, \qquad R^2 = \frac{SS_{\text{reg}}}{SS_T} \ge R_{\min}^2 \;\iff\; 6(p_x^2 + p_y^2) \ge R_{\min}^2 \cdot SS_T$$
     gdzie **$R_{\min}^2 = 0{,}80$** w estymacji FOE (tylko czyste płaszczyzny zboczy krawędzi) oraz **$R_{\min}^2 = 0{,}65$** przy ocenie klastrów (większa gęstość na małych IMO). W kodzie zachowano również opcjonalny tryb *legacy* Sobel+Hesjan (`use_benosman_plane = false`) do bezpośredniej ablacji.

#### Blok 12 — Autonomiczny estymator FOE: Primal L2-SVM `3×3` Newton (Yuan et al., *ICCV* 2025) + Cauchy-IRLS + SLERP $S^2$
Dla punktu statycznego tła o znormalizowanych współrzędnych $x = (u-c_x)/f_x$, $y = (v-c_y)/f_y$ i translacji $\mathbf{v}_{\text{cam}} = (v_x, v_y, v_z)$ wektor cheiralny $\mathbf{a}_i = [-n_{x,i} f_x,\; -n_{y,i} f_y,\; n_{x,i} f_x x_i + n_{y,i} f_y y_i]^T$ spełnia z **prawa cheiralności dodatniej głębokości** ($Z > 0$): $\mathbf{a}_i^T \mathbf{v}_{\text{cam}} > 0$, a równoważnie dla kierunku epipolarnego $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}}(\hat{\mathbf{v}}) = \cos\alpha_i \ge 0$.

1. **Równoważenie przestrzenne (`8×6 = 48` makrokafelków):** $w_{\text{base},i} = 1 / N_{\text{tile}(i)}$ — nawet bardzo gęsty bliski IMO obejmujący kilka kafelków ma ograniczony udział w funkcji celu i nie porywa FOE.
2. **Solver maksymalnego marginesu dodatniej głębokości — Primal L2-SVM `3×3` Newton (Yuan et al., *ICCV* 2025):** zamiast 320-punktowego skanu sfery Fibonacciego rozwiązujemy bezpośrednio wypukły problem maksymalizacji marginesu cheiralności (ważony liniowy L2-SVM bez wyrazu wolnego):
   $$\min_{\mathbf{w}\in\mathbb{R}^3}\;\frac{1}{2}\|\mathbf{w}\|^2 + \frac{C}{2}\sum_i w_{\text{eff},i}\,\max\!\big(0,\; 1 - \tilde{\mathbf{a}}_i^T \mathbf{w}\big)^2, \qquad \tilde{\mathbf{a}}_i = \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|},\quad C = 20{,}0$$
   Funkcja celu jest gładka ($C^1$, kawałkami kwadratowa) i ściśle wypukła w $\mathbb{R}^3$. Dokładny krok Newtona z **zamkniętą inwersją macierzy kofaktorów `3×3`** + *backtracking* Armijo (maks. `12` iteracji, typowo `4–6`) zwraca globalne optimum $\hat{\mathbf{v}} = \mathbf{w}/\|\mathbf{w}\| \in S^2$ przy **`~60×` mniejszej liczbie operacji FLOP** niż 320-punktowy skan Fibonacciego (zachowany w kodzie pod flagą `use_max_margin_svm = false`).
3. **Cauchy-IRLS ze strefą martwą (`2` iteracje):** otacza wypukły solver L2-SVM odpornym przeważaniem, tłumiąc *outliery* z dużych IMO bez karania krawędzi tła przy granicy stożka cheiralności ($d_i \in [-0{,}25;\; 0]$):
   $$r_i = \frac{1}{1 + \left(\frac{\max(0,\; -d_i - 0{,}25)}{0{,}35}\right)^2}, \qquad w_{\text{IRLS},i} = w_{\text{base},i} \cdot r_i$$
   Zbieżność przedwczesna przy zmianie kąta $< 0{,}1^\circ$. Na zbiorze `DEV-10 MOVING 7` zastąpienie skanu Fibonacciego przez `Benosman OLS + Yuan L2-SVM + Cauchy-IRLS` **obniżyło błąd 3D FOE o `−10,48°` (`33,63° → 23,15°`) i zredukowało jitter FOE o `−54,5%` (`21,27° → 9,67°`)**!
4. **Bezstronna wiarygodność i bramka obserwowalności translacji (W3):** odsetek inlierów `inlier_frac` liczony jest **wyłącznie na pierwotnych wagach `w_base`** (nigdy na `w_irls`, które tłumi outliery). Estymacja jest uznawana za wiarygodną wtedy i tylko wtedy, gdy:
   $$\text{tile\_cov} \ge 0{,}50 \;\land\; \text{border\_cov} \ge 0{,}35 \;\land\; \text{med\_grad\_t} \ge 0{,}015 \;\land\; \text{inlier\_frac} \ge 0{,}72$$
   Bramka `border_cov` (24 zewnętrzne kafelki) + `med_grad_t` odcina scentrowane IMO podczas czystej rotacji oraz globalne płaskie migotanie.
5. **Czasowe wygładzanie FOE na $S^2$ z kompensacją rotacji IMU (`FoeTemporalSmoother`):** poprzedni wektor $\mathbf{v}_{\text{smooth,prev}}$ jest najpierw obracany do bieżącego układu kamery ($\mathbf{v}_{\text{pred}} = \text{norm}(\Delta R \cdot \mathbf{v}_{\text{smooth,prev}})$), a następnie łączony geodezyjną interpolacją $\text{SLERP}_{S^2}$ z adaptacyjnym $\alpha = 1 - (1 - \alpha_{\text{base}})^{\Delta t / 0{,}040}$ ($\alpha_{\text{base}} \in [0{,}35;\; 0{,}75]$ rosnące z `inlier_frac`). Przy nagłym zwrocie $> 55^\circ$ lub ZUPT następuje natychmiastowy reset; **`max_coast_windows = 0`** (brak „dryfowania” FOE na nieważnych oknach).
6. **Estymacja rozkładu tła bieżącego okna (`BackgroundFlowStats`):** pomiar niepewności kątowej FOE $\delta_{\text{FOE}} = 5^\circ + 10^\circ(1-\text{conf}) \in [5^\circ, 15^\circ]$, średniej $\mu_{\text{bg}} \in [0{,}45;\; 0{,}78]$, rozrzutu $\sigma_{\text{bg}} \in [0{,}18;\; 0{,}42]$ oraz szumowego odsetka naruszeń $p_{\text{bg}} \in [0{,}02;\; 0{,}22]$.

#### Blok 13 — Adaptacyjna filtracja cheiralna, Strefa FOE, Joint Segmentation i Pętla `M3 → M2`
1. **Dokładna maska klastra:** wektory Normal Flow (ON i OFF) zbierane są wyłącznie wewnątrz dokładnej maski komórek `lab == cid` (z dylatacją `1` komórki = `4 px`), a nie z prostokątnego bounding boxa (który w rogach zawiera tło).
2. **Sferyczna strefa niepewności wokół osobliwości FOE:** w punkcie odległym kątowo o $\psi_i$ od FOE błąd kierunku epipolarnego spełnia $\sin\Delta\phi_i = \min(1,\; \sin\delta_{\text{FOE}} / \max(\sin\psi_i, 10^{-6}))$. Każdy wektor otrzymuje wagę wiarygodności $w_i = \cos\Delta\phi_i$, a jego lokalny margines naruszenia rozszerza się do $d_i < -\max(0{,}05;\; 0{,}6\sin\Delta\phi_i)$.
3. **Statystycznie adaptacyjne progi testu hipotezy (z korektą korelacji przestrzennej):** po `2× BoxBlur(r=2)` sąsiednie piksele SAE są przestrzennie skorelowane, stąd efektywna liczba niezależnych prób wynosi $n_{\text{ind}} = \max(1{,}0,\; W_{\text{eff}} / 8{,}0)$ (`corr_cell_size = 8,0`):
   $$\tau_{\text{dot}} = \text{clip}_{[0{,}15;\,0{,}48]}\!\left(\mu_{\text{bg}} - 0{,}26 - 1{,}5\,\frac{\sigma_{\text{bg}}}{\sqrt{n_{\text{ind}}}}\right), \qquad \tau_{\text{viol}} = \text{clip}_{[0{,}08;\,0{,}45]}\!\left(p_{\text{bg}} + 0{,}08 + 2{,}0\,\sqrt{\frac{p_{\text{bg}}(1 - p_{\text{bg}})}{n_{\text{ind}}}}\right)$$
   Klaster przechodzi jako **IMO**, gdy $\text{vfrac} \ge \tau_{\text{viol}} \lor \text{mdot} < \tau_{\text{dot}}$ (lub awaryjnie ma $< 4$ efektywnych wektorów). Silne, pewne detekcje dostają flagę `strong_imo`.
4. **Joint Segmentation (2. przebieg FOE):** jeśli silne, **nie-ratowane** klastry IMO zajmują $\ge 120$ komórek (`~1 920 px²` na VGA; `40` na GenX320), budowana jest maska wykluczenia `imo_grid`, wektory Normal Flow z tej maski są usuwane i estymacja FOE wraz z finalną filtracją powtarzane są na czystym tle. W teście syntetycznym z obiektem zajmującym `38%` kadru zbija to błąd FOE z **`62,5° → 0,1°`**.
5. **Pętla zwrotna `M3 → M2` (Track-Assisted Epipolar Gating):** przed M2 tracker DVS-SORT generuje niemutujące predykcje potwierdzonych ścieżek (z kompensacją rotacji IMU-CMC). Odrzucony klaster może zostać **ekskluzywnie 1-do-1** uratowany wyłącznie przy jednoczesnym spełnieniu **5 twardych bezpieczników przeciw *lock-in* na tle**:
   - wcześniejsze samoistne dowody cheiralności (`epipolar_hits >= 2`; `>= 3` przy czystym ruchu radialnym z `IoU >= 0,35`),
   - limit maksymalnie 2 kolejnych ratunków bez samoistnego dowodu (`consec_rescues < 2`),
   - kontrola skali ($\max(A_{\text{cl}}/A_{\text{tr}}, A_{\text{tr}}/A_{\text{cl}}) \le 2{,}5$) i limit powierzchni klastra `≤ 25%` kadru,
   - zgodność geometryczna (`IoU >= 0,20` lub dystans centroidu `<= 36 px` dla klastrów blisko-epipolarnych; `IoU >= 0,35` dla czysto radialnych),
   - **zakaz sprzężenia dodatniego:** klaster uratowany (`track_rescued = true`) nie zwiększa `epipolar_hits` ani `intrinsic_hits` i nie wchodzi do maski wykluczenia w JointSeg Pass 2.

---

### 3.4. Moduł III: Konsolidacja, Tracker DVS-SORT i rekonstrukcja masek (Bloki 14–16)

- **Pliki źródłowe:** [`python/evimo2/detector.py`](../python/evimo2/detector.py), [`tracker.py`](../python/evimo2/tracker.py) oraz [`cpp/include/detector.hpp`](../cpp/include/detector.hpp), [`tracker.hpp`](../cpp/include/tracker.hpp).

#### Blok 14 — Post-M2 Konsolidacja fragmentów + Centroid ważony zdarzeniami + $SO(3)$ IMU-CMC z Jacobianem prędkości
1. **Konsolidacja bez dodawania pikseli tła (`consolidate_imo_clusters`, `merge_gap_cells = 2`):** tymczasowa maska `dilate(imo_mask, 2)` służy wyłącznie do uruchomienia CCL, po czym scalone identyfikatory rzutowane są z powrotem **wyłącznie na pierwotne komórki `imo_mask`**. Jednolity obiekt z krawędzią natarcia i spływu odzyskuje pojedyncze ID (`fragmentacja 1,52 → 1,04`, liczba unikalnych ID trackera spada o **`−57%`**, `248 → 106`). Flagi propagują się bezpiecznie: `strong` przez `OR`, `rescued` przez `AND`.
2. **Centroid ważony zdarzeniami (`min_events = 10`) i projekcja na płaszczyznę promieni ($z=1$):** zamiast niestabilnego geometrycznego środka bboxa wyliczany jest środek masy zdarzeń $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz ciasny obrys $(w, h)$, po czym pomiar rzutowany jest do **znormalizowanej przestrzeni promieni** $x_n = (\bar{x}_{\text{ev}}-c_x)/f_x$, $y_n = (\bar{y}_{\text{ev}}-c_y)/f_y$, $w_n = w/f_x$, $h_n = h/f_y$ `[rad]`.
3. **Natywne $SO(3)$ IMU-CMC z dokładnym Jacobianem rzutowym prędkości:** całkowany jest względny obrót $\Delta R = R_{wc}(t_{\text{curr}})^T R_{wc}(t_{\text{prev}})$ (krok `2 ms`). Przed asocjacją obracany jest nie tylko promień pozycji $\mathbf{r}' = \Delta R \cdot [x_n, y_n, 1]^T$ ($x_n' = r'_x/r'_z,\; y_n' = r'_y/r'_z$), ale również **wektor prędkości kątowej obiektu** przez dokładną pochodną rzutowania perspektywicznego:
   $$\dot{\mathbf{r}}' = \Delta R \cdot \begin{bmatrix} v_{x,n} \\ v_{y,n} \\ 0 \end{bmatrix}, \qquad v'_{x,n} = \frac{\dot{r}'_x - x_n' \dot{r}'_z}{r'_z}, \qquad v'_{y,n} = \frac{\dot{r}'_y - y_n' \dot{r}'_z}{r'_z}$$
   Zapewnia to pełną poprawność fizyczną nawet przy dużym przechyleniu (*roll*) wokół osi optycznej $Z$.

#### Blok 15 — Blokowo-rozsprzęgnięty 6-stanowy Filtr Kalmana w przestrzeni promieni (Ray-Space) + Algorytm Węgierski $O(M^3)$
1. **Wektor stanu 6D w znormalizowanej przestrzeni promieni (`[rad, rad/s]`):**
   $$\mathbf{x} = \begin{bmatrix} x_n & v_{x,n} & y_n & v_{y,n} & w_n & h_n \end{bmatrix}^T, \qquad \mathbf{z} = \begin{bmatrix} x_{n,\text{det}} & y_{n,\text{det}} & w_{n,\text{det}} & h_{n,\text{det}} \end{bmatrix}^T$$
   Przeniesienie stanu z pikseli do bezwymiarowych kątów `[rad, rad/s]` (skalowanych fizycznie przez ogniskową odniesienia $f_{\text{ref}} = 555\text{ px}$) czyni cały filtr Kalmana **z natury w 100% niezmienniczym na zmianę rozdzielczości matrycy i ogniskowej obiektywu** (np. `640×480` Prophesee Gen3 vs `320×320` GenX320 — zweryfikowane w teście z dokładnością `< 10⁻¹²` bez ręcznego skalowania kowariancji!). Nadal brak pochodnych $\dot{w}_n, \dot{h}_n$ (*random walk* przeciw „oddychaniu” ramek), a macierze $F, H, Q, R, P_0$ są ściśle blokowo-diagonalne (`2×2`, `2×2`, `1×1`, `1×1`), więc filtr rozwiązuje 4 niezależne bloki bez odwracania macierzy `4×4`. Szum procesu skalowany jest krokiem $\Delta t_n = \max(\Delta t / 0{,}033,\; 0{,}25)$ (`q_pos_rad2 = 4/555²`, `q_vel_rad2 = 4000/555²`, `q_sz_rad2 = 6/555²`, `r_pos_rad2 = 9/555²`, `r_sz_rad2 = 16/555²`, reset po luce `> 0,25 s`).
2. **Globalnie optymalna asocjacja (Kuhn–Munkres $O(M^3)$):** napisana od zera w C++17 i NumPy (bez SciPy), z bramką kątową `IoU >= 0,15 ∨ dist_rad <= max_dist_rad` (`max_dist_rad = 48/555 ≈ 0,0865 rad ≈ 5,0°`) i kosztem hybrydowym:
   $$C_{t,d} = 0{,}7\,(1 - \text{IoU}_{t,d}) + 0{,}3\,\min\!\left(\frac{\text{dist}_{\text{rad},t,d}}{\text{max\_dist\_rad}},\; 1{,}0\right)$$

#### Blok 16 — Aktualizacja Josepha, Histereza i Post-M3 Domknięcie masek
1. **Aktualizacja kowariancji w formie Josepha:** $\mathbf{P}_{\text{new}} = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$ gwarantuje symetrię i dodatnią określoność przy wielogodzinnej pracy.
2. **Histereza narodzin i wygaszania:** ścieżka staje się potwierdzona (`confirmed`), gdy ma `intrinsic_hits > 0` oraz (`hits >= 2` **lub** nagły duży obiekt `last_events >= 3500` na VGA / `1200` na GenX320); przeżywa chwilową okluzję do `max_age = 3` okien. Eliminuje 1-klatkowe migotania szumu i paralaksy.
3. **Post-M3 Morfologiczne domknięcie i wypełnienie dziur (`refine_confirmed_mask`, `close_r = 1`, `fill = true`):** wykonywane wyłącznie na potwierdzonych klastrach IMO, osobno dla każdego `cid` w ciasnym prostokącie ROI (`< 0,7 ms` w C++17). Zamyka puste wnętrze obiektu między krawędzią natarcia a spływu bez sklejania z wyciętym już tłem, podnosząc **`fIoU` o `+6,1 do +9,2 pp`** oraz **`F1` o `+5,5 pp`**.

---

## 4. Taksonomia pochodzenia mechanizmów: Autorskie vs Inspiracje SOTA vs Klasyka

Jednym z głównych wniosków wewnętrznego audytu naukowego projektu jest konieczność **kryształowo czystego rozdzielenia** tego, co jest własnym wkładem badawczym i inżynierskim autora, od tego, co zostało zaczerpnięte jako inspiracja z literatury SOTA lub stanowi klasyczne narzędzie matematyczne.

### 4.1. Mechanizmy autorskie (własny wkład badawczy i inżynierski)

| # | Mechanizm autorski | Precyzyjny zakres autorski i rozwiązywany problem | Pliki źródłowe | Zmierzony efekt / dowód |
|---|---|---|---|---|
| **1** | **Dwukanałowa mapa niespójności dwóch połówek okna $D_{\text{pol}}$ + adaptacyjny promień rozmycia** | Osobna akumulacja $E^+, E^-, L^+, L^-$ ze wspólną normalizacją połówek i formułą $D_{\text{pol}} = (\lvert E^+-L^+\rvert + \lvert E^--L^-\rvert)/(S+\varepsilon)$, sprzężona z adaptacją `r=2` dla `wlen < 25 ms`. Usuwa wzajemne znoszenie krawędzi ON/OFF oraz rozlewanie wolnych IMO w krótkich oknach. | [`detector.py`](../python/evimo2/detector.py), [`detector.hpp`](../cpp/include/detector.hpp) | `+12,05 pp` F1 i `+43%` czułości na wolne IMO (`10/10` sekw.); redukcja FPR o `43,4 pp` względem `Ref B (IWE Peak)`. |
| **2** | **Lekka adaptacja online Auto-Sync IMU–DVS metodą 1D MAP-CMax + bezpieczny rozruch `auto_gyro_bias_online`** | 1-wymiarowy, szybki wariant bezwzorcowej synchronizacji czasowej CMax (por. ciągłoczasowy offline `RTEI-Calib`, Li et al., *IEEE TIM* 2025): selekcja 12 okien wg informacji Fishera ($\lVert\dot{\boldsymbol{\omega}}\rVert\ge 2{,}5\text{ rad/s}^2$), dwukanałowa wariancja IWE ON/OFF, normalizacja i agregacja medianowa (odporność na IMO), prior MAP wokół $d_0$, coarse→fine→parabola, dwie bramki fallback + autokalibracja `gyro_bias` ze spoczynku i asynchroniczny wątek tła `auto_lag_async`. | [`rotcomp.py`](../python/evimo2/rotcomp.py), [`rotcomp.hpp`](../cpp/include/rotcomp.hpp), [`calibration.hpp`](../cpp/include/calibration.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp) | Jednorazowo `180–240 ms` na starcie, `0 ms` w runtime; zero zależności od Vicona (`+0,1..+0,3 pp` w Blind Hold-Out 100% ZERO-GT cal). |
| **3** | **Hybrydowa bramka Visual-Inertial ZUPT (`MV + ARE`, W1)** | Połączenie statystycznej sumy detektorów 3D **MV + ARE** (**Skog et al., *IEEE TBME* 2010**, $\gamma=2{,}5$ z DEV-10; niezmiennicza na bias $g$ i czuła na 3D przechył) z autorskim wizyjnym nadpisaniem pełnokadrowo-brzegowej spójności przepływu (`tile_cov >= 0,72`, `border_cov >= 0,625`, `inlier >= 0,80`, `med_grad_t >= 0,022`). Eliminuje fizyczną ślepotę czystego IMU na jazdę ze stałą prędkością ($\mathbf{v}=\text{const}$) przy zachowaniu ochrony przed *object hijacking*. | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | `0,0%` fałszywych nadpisań na `7/7` statycznych EVIMO2 (`STATIC 4 fIoU +1,10 pp`); deterministyczne wykrycie ruchu bocznego (`v/Z >= 0,25 s⁻¹`, `0,63°–1,97°`) oraz ruchu na wprost `forward_Z` (`v/Z = 0,60 s⁻¹`, `0,11°–4,30°`; wrażliwość $\gamma \in [1..6]$: `0,06 pp`). |
| **4** | **Znormalizowane ON/OFF SAE (`320×240`) sprzężone z bezpierwiastkowym OLS `3×3` / $R^2$ (Benosman '14)** | Autorska normalizacja czasu $T_{\text{norm}}^\pm = (t - t_c)/\text{wlen}$ osobno dla ON/OFF (niezmienniczość względem zmiennego `wlen` okien adaptacyjnych) połączona z formalnym, dokładnym dopasowaniem lokalnej płaszczyzny OLS `3×3` (**Benosman et al., *IEEE TNNLS* 2014**) w postaci algebraicznej bez `sqrt`/dzielenia ($6(p_x^2+p_y^2)\ge R_{\min}^2 SS_T$, $R_{\min}^2=0{,}80/0{,}65$; zachowany tryb *legacy* Sobel+Hesjan). | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | `+1,12 pp` fIoU na `MOVING 7` (`42,18% → 43,29%`), szybszy od Sobel+Hesjan i odblokowuje wizualne nadpisanie `forward_Z` (`tCov 0,69 → 0,83`). |
| **5** | **Kompozycja autonomicznego solvera FOE na $S^2$: Primal L2-SVM (Yuan '25) + Cauchy-IRLS + JointSeg** | Złożenie formalnego wypukłego solvera maksymalnego marginesu dodatniej głębokości (**Primal L2-SVM `3×3` Newton** z kofaktorami + Armijo, **Yuan et al., *ICCV* 2025**) z autorską otoczką odpornościową: równoważeniem `48` makrokafelków, 2-iteracyjnym **Cauchy-IRLS ze strefą martwą `0,25`**, bezstronną wiarygodnością na `w_base` + bramką obserwowalności W3 (`border_cov`, `med_grad_t`), rotacyjnie kompensowanym **SLERP na $S^2$** z resetem `55°` oraz 2. przebiegiem po wycięciu silnych nie-ratowanych IMO. | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | Błąd 3D FOE na `DEV-10 MOVING 7` spada o **`−10,48°`** (`33,63° → 23,15°`), jitter spada o **`−54,5%`** (`21,27° → 9,67°`), **`~60×` mniej FLOP** w Bloku 12; osiąga **`98,6%`** (DEV-10) i **`98,7%`** (Hold-Out ALL-9) F1 1:1 wyroczni Vicona! |
| **6** | **Cheiralność po dokładnej masce klastra + sferyczna strefa niepewności FOE + adaptacyjne progi Z-testu** | Zbieranie wektorów wyłącznie na dokładnej masce komórek `lab == cid` (nie z bboxa), sferyczna strefa niepewności ($\sin\Delta\phi_i$, waga $\cos\Delta\phi_i$, lokalny margines) oraz adaptacyjne progi $\tau_{\text{dot}}, \tau_{\text{viol}}$ skalibrowane do zmierzonego `BackgroundFlowStats` z korektą korelacji przestrzennej (`corr_cell_size = 8,0`). | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | Redukcja FPR z `27,4% → 5,99%` na `MOVING 7` (i `21,2% → 3,58%` na `Hold-Out MOV-5`) przy zachowaniu wysokiego Recall. |
| **7** | **Ekskluzywna pętla zwrotna 1-do-1 `M3 → M2` (Track-Assisted Epipolar Gating)** | Niemutująca predykcja potwierdzonych ścieżek z IMU-CMC zasilająca Moduł II z **5 twardymi bezpiecznikami przeciw *lock-in* na tle** (`epipolar_hits >= 2/3`, `consec_rescues < 2`, `area_ratio <= 2,5`, `<= 25%` FOV, brak zwrotnego zaliczania trafień i brak wejścia do JointSeg). | [`epipolar.hpp`](../cpp/include/epipolar.hpp), [`tracker.hpp`](../cpp/include/tracker.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp) | Podtrzymuje ciągłość śledzenia podczas przejścia przez ślepą plamę epipolarną (np. `112` podtrzymań w pełnej `scene13_01` bez wzrostu FPR na tle). |
| **8** | **Adaptacja DVS-SORT w znormalizowanej przestrzeni promieni (Ray-Space 6D KF) z sekwencją `M2 → Merge → M3 → Refine`** | Kolejność architektoniczna: bezpikselowa konsolidacja `consolidate_imo_clusters` po M2 (`−57%` ID, `1,52 → 1,04` fragm.), **6-stanowy KF w przestrzeni promieni `[xn, vxn, yn, vyn, wn, hn]` `[rad, rad/s]`** (z natury niezmienniczy na rozdzielczość i ogniskową, random walk dla $w_n, h_n$, forma Josepha), centroid ważony zdarzeniami, **natywne $SO(3)$ IMU-CMC z dokładnym Jacobianem prędkości** oraz ROI-bounded `refine_confirmed_mask` dopiero po potwierdzeniu M3. | [`tracker.py`](../python/evimo2/tracker.py), [`tracker.hpp`](../cpp/include/tracker.hpp), [`detector.hpp`](../cpp/include/detector.hpp) | Dokładna (`< 10⁻¹²`) niezmienniczość przy zmianie sensora `0,5×` (VGA $\leftrightarrow$ GenX320), poprawny obrót prędkości przy *roll* `90°`, `+6,1..+9,2 pp` fIoU z `refine`. |
| **9** | **Dwusilnikowa architektura bitowo identyczna (Python $\leftrightarrow$ C++17 STL) + optymalizacja pod hierarchię pamięci ARM64 / RPi 5** | Zero zewnętrznych bibliotek w C++, klasa strumieniowa `ImoPipeline`, autorska pula wątków [`PersistentThreadPool`](../cpp/include/thread_pool.hpp) z adaptacyjnym spinem na `steady_clock` i protokołem Dekkera, fuzja L1D *in-place* `double_box_blur` (`3,5×` mniej ruchu LPDDR4X), fuzja `combine + 38 KB uint16_t cell_mask` bez pełnoklatkowego `D`, 16 B `UndistortLUT::Bearing2D` i współdzielony `NormalFlowCache`. | [`cpp/include/`](../cpp/include/), [`cpp/tests/test_numerics.cpp`](../cpp/tests/test_numerics.cpp) | `0` różnic bitowych (`Python == C++ 1T == 2T == 4T`); realny czas rzeczywisty na fizycznym **RPi 5** w pełnym VGA (`4T`: **`1,24×–1,99× RT`**, **`99,5%` okien `≤ wlen`**, **`7,13 Mev/s`**; `2T`/`3T`: `1,06×–1,74× RT`). |

---

### 4.2. Mechanizmy zainspirowane artykułami State-of-the-Art (SOTA)

| Praca naukowa (SOTA) | Rola w literaturze / co nas zainspirowało | Czym nasza implementacja istotnie się różni (adaptacja / przeprojektowanie) |
|---|---|---|
| **Falanga, Kleber & Scaramuzza**, *Dynamic Obstacle Avoidance for Quadrotors with Event Cameras*, **Science Robotics 2020** | **Najbliższy pierwowzór architektoniczny dla Modułów I i III:** fuzja DVS + IMU (de-rotacja żyroskopem), progowanie residuum czasowego po de-rotacji, klastrowanie oraz śledzenie filtrem Kalmana do unikania przeszkód w locie. | Rozszerzamy tę bazę o dwukanałową niespójność połówek ON/OFF $D_{\text{pol}}$ (zamiast obrazu średniego znacznika czasu), online Auto-Sync MAP-CMax, kompletny **Moduł II (autonomiczna filtracja paralaksy 6-DoF bez głębi)** oraz pętlę `M3 → M2`. |
| **Fermüller & Aloimonos**, *Qualitative Egomotion*, **IJCV 1995** | **Właściwy fundament matematyczny Modułu II:** twierdzenie, że kierunek translacji kamery (FOE) można wyznaczyć bezpośrednio ze **wzorców znaków przepływu normalnego** (biliniowość / półpłaszczyzny cheiralne przy dodatniej głębi $Z > 0$), bez odtwarzania pełnego przepływu optycznego. | Przekładamy teorię jakościowego egomotion na szybki, odporny solver na $S^2$ dla zdarzeniowych SAE ON/OFF z 48 kafelkami, deadzone Cauchy-IRLS, SLERP z IMU, bramką obserwowalności W3 i adaptacyjnymi testami hipotezy dla segmentacji IMO. |
| **Skog, Händel, Nilsson & Rantakokko**, *Zero-Velocity Detection—An Algorithm Evaluation*, **IEEE TBME 2010** | **Fundament statystycznej detekcji spoczynku (ZUPT):** detektory **MV** (*Acceleration Moving Variance*), **ARE** (*Angular Rate Energy*) oraz **SHOE/GLRT** łączące wariancję akcelerometru i energię żyroskopu. | Wdrożony w Bloku 9 jako **suma detektorów 3D `MV + ARE`** ($\|\mathbf{a}_k-\bar{\mathbf{a}}\|^2/\sigma_a^2 + \|\boldsymbol{\omega}_k\|^2/\sigma_\omega^2 < \gamma$, $\gamma=2{,}5$ z DEV-10; w odróżnieniu od pełnego SHOE/GLRT nie zakłada znanej skali $|g|$), sprzężony z autorskim wizyjnym nadpisaniem dla ruchu jednostajnego ($\mathbf{v}=\text{const}$). |
| **Benosman et al.**, *Event-Based Visual Flow*, **IEEE TNNLS 2014** | Koncepcja powierzchni aktywnych zdarzeń (**SAE**) oraz wyznaczania przepływu normalnego jako gradientu lokalnej płaszczyzny dopasowanej metodą najmniejszych kwadratów do powierzchni czasu zdarzeń. | Wdrożony **bezpośrednio** w Bloku 11 w formie zamkniętego **OLS `3×3` z bezpierwiastkowym testem $R^2 \ge 0{,}80 / 0{,}65$** na znormalizowanym ON/OFF SAE `320×240` (z zachowaniem trybu *legacy* Sobel+Hesjan do ablacji). |
| **Gallego et al.**, *A Unifying Contrast Maximization Framework for Event Cameras* (**CVPR 2018**) & *Event-Based Vision: A Survey* (**IEEE TPAMI 2022**); **Li et al.**, `RTEI-Calib` (**IEEE TIM 2025**) | Paradygmat **Contrast Maximization (CMax)** — wariancja obrazu zde-rotowanych zdarzeń (IWE) jako miara ostrości dopasowania ruchu; **Li et al. (2025)** bezpośrednio wykorzystują CMax do bezwzorcowej kalibracji czasowo-rotacyjnej DVS–IMU. | Zamiast ciężkiej ciągłoczasowej optymalizacji B-splajnów offline (`RTEI-Calib`) lub wieloparametrowego CMax w każdej klatce (`EMSGC/VCMax`), uruchamiamy **lekki 1D skan online MAP-CMax** (ON/OFF + agregacja medianowa + `auto_lag_async`, `~200 ms`, `0 ms` w runtime). |
| **Liu & Delbrück**, *Adaptive Time-Slice Block-Matching Optical Flow Algorithm for Dynamic Vision Sensors (ABMOF)*, **BMVC 2018** (por. przegląd **Gehrig et al., IJCV 2020**) | Motywacja przejścia ze stałych okien czasowych na **adaptacyjne wycinki zdarzeniowe** (*adaptive time-slice* / stała liczba zdarzeń) dla stabilizacji informacji przy zmiennej dynamice sceny. | Wprowadzamy twarde ograniczenie z obu stron (**Bounded Adaptive Dual-Trigger** `15–40 ms`, `N_target=60k`, `N_min=5k`) oraz wyznaczamy na krzywej Pareto `dt_min = 15 ms` z adaptacją promienia rozmycia `r=2` poniżej `25 ms`. |
| **Mitrokhin et al.**, *Event-Based Moving Object Detection and Tracking (EV-IMO)*, **IROS 2018** | Idea segmentacji IMO jako residuum czasowego po kompensacji ruchu kamery oraz sformułowanie problemu i zbioru EV-IMO. | Rezygnujemy z estymacji ego-motion z samego obrazu na rzecz dokładnej de-rotacji $SO(3)$ z IMU + autonomicznej cheiralności FOE na EVIMO2v2 VGA. |
| **Ren et al.**, *Motion and Structure from Event-based Normal Flow*, **ECCV 2024** | Współczesne potwierdzenie i motywacja naukowa wykorzystania **zdarzeniowego Normal Flow** do geometrii ruchu bez wyznaczania gęstego przepływu optycznego. | *Precyzyjne sprostowanie:* nasz filtr Sobel `3×3` + Hesjan **nie** pochodzi z tej pracy (Ren et al. rozwiązują inne równania geometrii ciągłej); praca stanowi dla nas współczesny kontekst użycia Normal Flow. |
| **Yuan, Burner, Wu, Liu, Chen, Aloimonos & Fermüller**, *Learning Normal Flow Directly From Event Neighborhoods*, **ICCV 2025** | Formalizacja **warunku dodatniej głębokości (cheiralności)** $\rho_i(\mathbf{v}) = n_i(\mathbf{g}_i^T \mathbf{A}_i \mathbf{v}) > 0$ dla zdarzeniowego normal flow + IMU oraz rozwiązanie kierunku translacji jako **problemu maksymalnego marginesu (liniowy SVC bez wyrazu wolnego)**. | Wdrożony **bezpośrednio** w Bloku 12 jako dokładny **Primal L2-SVM `3×3` Newton** z kofaktorami + Armijo (`~60×` mniej FLOP od skanu 320 pkt, `−10,48°` błędu 3D FOE), otoczony autorską warstwą odporności (48 kafelków + deadzone Cauchy-IRLS + JointSeg), bez sieci neuronowej `VecKM Flow` na GPU. |
| **Hua, Yuan & Fermüller**, *Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow*, **`arXiv:2507.14500` (2025, preprint)** | **Kluczowa inspiracja dla Joint Segmentation (Pass 2)** i punkt odniesienia na podzbiorze `HUA-5`: połączenie kamery DVS + IMU, cheiralności Normal Flow oraz naprzemiennej segmentacji IMO i estymacji ruchu bez mapy głębi. *(Cytowane ściśle jako preprint arXiv, bez niepotwierdzonej afiliacji CVPR.)* | Hua et al. opierają się na **nadzorowanej sieci neuronowej `VecKM Flow` na GPU** i wieloetapowej segmentacji offline (brak czasu rzeczywistego). My zastępujemy sieć neuronową deterministycznym estymatorem CPU w C++17 (`12 ms` na RPi 5), jawnie kwantyfikując koszt jakościowy na `HUA-5` (`39,1%` vs `77,4%`). |
| **Bewley et al.**, *Simple Online and Realtime Tracking (SORT)* (**ICIP 2016**) & **Aharon et al.**, *BoT-SORT* (**2022**) | Lekki szkielet śledzenia *tracking-by-detection* (filtr Kalmana + algorytm węgierski + histereza narodzin/wygaszania) oraz ogólna koncepcja **CMC** (*Camera Motion Compensation*) przed asocjacją. | Zamiast wizyjnego dopasowania cech obrazu z BoT-SORT wdrażamy bezpośrednie **IMU-CMC z żyroskopu** ($\Delta R$), usuwamy pochodne $\dot{w}, \dot{h}$ (6D zamiast 7D/8D), wprowadzamy czas ciągły $\Delta t$, formę Josepha, centroid zdarzeniowy i pętlę zwrotną `M3 → M2`. |
| **Furgale et al.**, *Unified Temporal and Spatial Calibration for Multi-Sensor Systems (Kalibr)*, **IROS 2013** | Kontekst znaczenia kalibracji przesunięcia czasowego między kamerą a IMU w systemach wizyjno-inercyjnych. | Zastępujemy offline'ową optymalizację B-splajnów na wzorcu kalibracyjnym lekkim, bezwzorcowym **Auto-Sync MAP-CMax** uruchamianym na dowolnej scenie z ruchem obrotowym. |
| **Zhou et al.**, *EMSGC* (**IEEE TNNLS 2021/2023**) & **Yamaki et al.**, *VCMax* (**CVPRW 2025**, `arXiv:2504.18447`) | Bezpośredni konkurenci klasyczni (0 NN) z nurtu maksymalizacji kontrastu, zaimplementowani i uruchomieni w kontrolowanym benchmarku 1:1 na EVIMO2v2. | Pokazujemy empirycznie ograniczenia obu nurtów w czasie rzeczywistym bez głębi GT (`EMSGC`: `25,9–221,6 s/okno` i nadsegmentacja 4-DoF; `VCMax`: `34,9–38,6%` FPR bez głębi GT), uzasadniając przewagę naszego podejścia fizyczno-cheiralnego. |

---

### 4.3. Klasyczne bloki matematyczne i algorytmiczne

Następujące elementy stanowią ugruntowane, podręcznikowe narzędzia matematyczne i algorytmiczne, zaimplementowane w projekcie od zera w czystym C++17 STL (bez bibliotek zewnętrznych):

- Model dystorsji soczewki **Browna–Conrady'ego (RadTan)** i jego iteracyjne odwracanie metodą punktu stałego.
- Algebra grupy Liego **$SO(3)$** i macierzowy/wektorowy **wzór Rodriguesa** (z rozwinięciem Taylora 4. rzędu).
- Rozwiązanie problemu Wahby / **algorytm Kabscha (SVD)** do wyznaczania macierzy ekstrinsyków $R_{\text{imu}\to\text{cam}}$.
- **Akumulacja biliniowa**, dwukrotny **Box Blur 2D**, **regresja płaszczyzny OLS `3×3` / $R^2$** (oraz *legacy* Sobel `3×3`), **8-spójne CCL** oraz klasyczne operacje morfologiczne (`dilate`, `close`, 4-spójne `fill_holes`).
- **Optymalizacja Newtona `3×3`** z inwersją kofaktorów i *backtrackingiem* Armijo dla Primal L2-SVM (oraz *legacy* siatka **spirali Fibonacciego** na $S^2$) oraz **interpolacja sferyczna SLERP** na $S^2$.
- **Dyskretny filtr Kalmana** ze stabilną numerycznie **aktualizacją kowariancji w formie Josepha**.
- **Algorytm Węgierski (Kuhna–Munkresa)** o złożoności $O(M^3)$ do globalnie optymalnego przydziału liniowego.

---

## 5. Architektura oprogramowania i inżynieria wydajności C++17 (ARM64 / Raspberry Pi 5)

### 5.1. Struktura kodu i API strumieniowe

- **Silnik referencyjny Python (`python/evimo2/`):** [`calibration.py`](../python/evimo2/calibration.py), [`geometry.py`](../python/evimo2/geometry.py), [`rotcomp.py`](../python/evimo2/rotcomp.py), [`detector.py`](../python/evimo2/detector.py), [`epipolar.py`](../python/evimo2/epipolar.py), [`tracker.py`](../python/evimo2/tracker.py), [`kinematics.py`](../python/evimo2/kinematics.py).
- **Silnik produkcyjny C++17 STL (`cpp/include/`):** [`camera.hpp`](../cpp/include/camera.hpp), [`calibration.hpp`](../cpp/include/calibration.hpp), [`config.hpp`](../cpp/include/config.hpp), [`events.hpp`](../cpp/include/events.hpp), [`rotcomp.hpp`](../cpp/include/rotcomp.hpp), [`detector.hpp`](../cpp/include/detector.hpp), [`epipolar.hpp`](../cpp/include/epipolar.hpp), [`tracker.hpp`](../cpp/include/tracker.hpp), [`thread_pool.hpp`](../cpp/include/thread_pool.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp), [`viz.hpp`](../cpp/include/viz.hpp).
- **Aplikacje i narzędzia:** natywny CLI/benchmark [`cpp/apps/imo_detect/main.cpp`](../cpp/apps/imo_detect/main.cpp), podgląd [`cpp/apps/viewer/main.cpp`](../cpp/apps/viewer/main.cpp), interaktywny odtwarzacz live [`scripts/play_imo_live.py`](../scripts/play_imo_live.py), ewaluatory [`scripts/run_evaluation_v2.py`](../scripts/run_evaluation_v2.py), [`scripts/benchmark_sota_baselines.py`](../scripts/benchmark_sota_baselines.py), [`scripts/run_blind_holdout_eval.py`](../scripts/run_blind_holdout_eval.py).
- **Interfejs strumieniowy `evimo2::ImoPipeline`:** zaprojektowany bezpośrednio pod podpięcie sterownika MIPI CSI-2 (Metavision SDK / V4L2) oraz wątku I2C/SPI IMU (`push_imu(ImuSample)`, `push_events(const RawEvent*, size_t)`, `try_pop_window(PipelineOutput&)`), z konfiguracją z pliku JSON ([`configs/evimo2_prophesee_gen3.json`](../configs/evimo2_prophesee_gen3.json), [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json)).

### 5.2. Cztery fale optymalizacji pod Raspberry Pi 5 (przełamanie ściany LPDDR4X)

Na 4-rdzeniowym procesorze ARM64 Cortex-A76 z `2 MB` współdzielonej pamięci podręcznej L3 kluczowym wąskim gardłem pełnego potoku VGA `640×480` nie były same operacje zmiennoprzecinkowe, lecz **przepustowość pamięci LPDDR4X**. Przełamano ją czterema falami optymalizacji przy zachowaniu **`0` różnic bitowych (`1T == 2T == 4T == Python`)**:

1. **Fuzja `warp()` (`rotcomp.hpp`):** brak alokacji tablicy `vector<Mat3>`, monotoniczny kursor `ki`, wektorowy Rodrigues z aproksymacją Taylora 4. rzędu (`4,8–5,5×` szybciej).
2. **Fuzja pamięciowa L1D w `double_box_blur` (`detector.hpp`, `epipolar.hpp`):** połączenie `buf *= scale` oraz dwóch przebiegów `BoxBlur` *in-place* z dwoma buforami pierścieniowymi w L1D (`30–41 KB/rdzeń`, `__restrict__` $\to$ wektoryzacja ARM64 NEON / x86 AVX2). Usunięto pełnoklatkowy bufor `4,92 MB` i zredukowano ruch RAM rozmycia **`3,5×`** (`34,4 MB → 9,84 MB`, `0 ULP` różnicy); całe SAE mieści się w `2 MB` L3 RPi 5.
3. **Fuzja `combine + row_sum + 38 KB uint16_t cell_mask` + 16 B LUT (`detector.hpp`, `camera.hpp`):** dla kadrów o wymiarach podzielnych przez 4 (`640×480`, `320×320`) pomija alokację i zapis pełnoklatkowej mapy `float D` (`1,23 MB`), wyznacza $\overline{S}$ z `480` sum wierszy bez ponownego odczytu `S` i pakuje `D >= tau` w maskę `uint16_t` (`38 KB` w L1), dzięki czemu downsampling `4×4` omija 85–95% klatki (**~50% mniejszy ruch LPDDR4X w Module I**). Rozmiar `UndistortLUT` zmniejszono z `24 B/px` (`7,37 MB`) do `16 B/px` (`4,91 MB`, `−33%`) przy pełnej precyzji `double`.
4. **Deterministyczna 4-rdzeniowa pula wątków [`PersistentThreadPool`](../cpp/include/thread_pool.hpp) + współdzielony `NormalFlowCache`:** czysty C++17 STL bez OpenMP/TBB, zero alokacji per wywołanie, ograniczone zegarem `steady_clock` aktywne oczekiwanie (`~250 µs` z wykrywaniem wywłaszczenia OS i `0%` CPU w spoczynku), protokół Dekkera `seq_cst` oraz `InWorkerGuard`. Równolegle wykonywane są: `undistort`, `warp`, 4-kanałowy `residual_map`, przypisanie etykiet zdarzeniom, 4-strefowy rozrzut `SAE ON/OFF`, (opcjonalny) 320-pkt skan Fibonacciego / Cauchy-IRLS / `bg_stats` (z uporządkowaną redukcją `0 ULP`), współdzielona między Pass 1 i Pass 2 prekalkulacja `NormalFlowCache` (Benosman OLS `3×3` + $R^2$) na unii komórek klastrów oraz dynamiczny *work-stealing* klastrów. Dodatkowo zastąpienie 320-pkt skanu Fibonacciego przez `3×3` Newton L2-SVM zmniejszyło liczbę operacji FLOP w Bloku 12 o **`~60×`**.

---

## 6. Fizyczna walidacja sprzętowa na Raspberry Pi 5 (ARM64 Cortex-A76)

Pomiar wykonany bezpośrednio na fizycznym **Raspberry Pi 5** (`4× ARM Cortex-A76 2,4 GHz`, Active Cooler, `-DCMAKE_BUILD_TYPE=Release -DEVIMO2_NATIVE_ARCH=ON`) dla finalnego silnika ze wszystkimi **4 ulepszeniami SOTA** (`Skog MV+ARE + Benosman OLS/R² + Yuan L2-SVM + Ray-Space KF`) na **4 pełnych sekwencjach EVIMO2v2 (`--max-windows 0`, pełne VGA `640×480`, łącznie `882` okna po warmupie, `69 205 047` zdarzeń, `15,61 s` ciągłego materiału)**:

| Pełna sekwencja (`640×480` VGA) | Okien / Zdarzeń | `1T` [ms] (RT) | `2T` [ms] (RT) | `3T` [ms] (RT) | **`4T` średnia** | **`4T` p50 / p95 / max** | **`4T` RT factor** | **`4T` Przepustowość** | Okna `≤ wlen` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scene13_00` (`1,56 s`) | `78` / `5,02 M` | 19,34 (1,04×) | 13,12 (1,53×) | 13,38 (1,50×) | **11,51 ms** | 11,30 / 13,50 / 13,82 ms | **1,74× RT** | 5,59 Mev/s | `78/78` (`100,0%`) |
| `scene14_03` (`5,42 s`) | `244` / `16,41 M` | 19,54 (1,14×) | 12,94 (1,72×) | 12,81 (1,74×) | **11,17 ms** | 11,60 / 13,98 / 15,27 ms | **1,99× RT** | 6,02 Mev/s | `243/244` (`99,6%`) |
| `scene13_05` (`2,18 s`) | `133` / `10,85 M` | 21,18 (0,77×) | 14,27 (1,15×) | 14,10 (1,16×) | **12,24 ms** | 11,77 / 14,61 / 15,68 ms | **1,34× RT** | 6,67 Mev/s | `130/133` (`97,7%`) |
| `scene13_01` (`6,45 s`, najcięższa) | `427` / `36,92 M` | 21,73 (0,69×) | 14,22 (1,06×) | 14,05 (1,07×) | **12,13 ms** | 11,97 / 14,08 / **14,78 ms** | **1,24× RT** | **7,13 Mev/s** | **`427/427` (`100,0%`!)** |
| **Łącznie (`15,61 s`)** | **`882` / `69,21 M`** | **20,84 ms** | **13,78 ms (`1,28×`)** | **13,64 ms (`1,30×`)** | **11,84 ms** | — | **`1,50×` RT** (`10,44 s`) | **6,63 Mev/s** | **`878/882` (`99,5%`!)** |

- **Rozbicie etapów w `4T` na najcięższej `scene13_01` (`12,13 ms`):** `undistort 2,09 ms` + `warp 0,77 ms` + `detect 5,46 ms` + `epipolar 2,67 ms` (spadek o `−27%` w 1T dzięki `Benosman OLS + Yuan L2-SVM`!) + `track 1,15 ms`. Maksymalna latencja na `427` oknach spadła z **`20,69 → 14,78 ms`** (**`100,0%` okien `≤ 15 ms`!**), a łączna liczba przekroczeń budżetu zmalała **17-krotnie** (`72/882 → 4/882`).
- **Projekt pod pracę z prawdziwą kamerą MIPI CSI-2 + IMU (`threads = 2`):** już na **`2T`** (`1,06–1,72× RT`, łącznie `1,28×`) oraz niemal identycznym czasowo **`3T`** (`1,07–1,74× RT`, łącznie `1,30×`) pełne VGA mieści się w czasie rzeczywistym, pozostawiając **1–2 wolne rdzenie** dla sterownika kamery MIPI (dekoder EVT), wątku IMU `1 kHz` i systemu Linux bez zjawiska *oversubscription* przy barierze. Zbliżony wynik `2T` vs `3T` wynika wprost z kwantyzacji 4-kanałowego `residual_map` i 4-buforowego `SAE` ($\lceil 4/2 \rceil = \lceil 4/3 \rceil = 2$ fale vs $\lceil 4/4 \rceil = 1$ fala w `4T`). Dlatego w profilu [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json) domyślnie ustawiono **`"threads": 2`** (2 rdzenie compute + 2 wolne rdzenie I/O/OS).
- **Stabilność i determinizm:** temperatura po ciągłym obciążeniu `45,0°C → 54,3°C` (`−1,7°C` chłodniej niż przed ulepszeniami SOTA), **`throttled=0x0`** na każdym punkcie kontrolnym, **`1T == 2T == 4T`** z `0` różnic bitowych na wszystkich `882` oknach oraz **`41/41`** testów jednostkowych zaliczonych bezpośrednio na ARM64 (z `hailort=ON`).
- **Odniesienie PC x86 (`i5-13500H`):** na pełnych 10 sekwencjach DEV-10 (`2T` Adaptive) **`4,52–7,62 ms/okno`** (**`1,97×–8,85× RT`**), na `4T` `scene13_05`: **`6,24 ms` (`13,67 Mev/s`, `2,40× RT`)**, a na wszystkich 9 sekwencjach Blind Hold-Out (`2T`): **`5,04–6,41 ms/okno` (`2,53×–6,13× RT`)**.
- **Zapas pod GenX320 (`320×320`):** matryca ma `3×` mniej pikseli niż VGA, więc z domyślnym `"threads": 2` zapas czasu na RPi 5 (przy 2 całkowicie wolnych rdzeniach) na sterownik MIPI CSI-2, IMU i logikę robota jest wielokrotny.

![Benchmark sprzętowy na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png)

### 6.1. Weryfikacja strumieniowa HIL (`1.0× RT`, moc PMIC, CPU/RAM i profil Prophesee GenX320 `320×320`)

Aby zweryfikować zachowanie potoku w warunkach odpowiadających pracy z fizyczną kamerą zdarzeniową i IMU — zanim sensor zostanie podpięty po MIPI CSI-2 — zbudowano 3-wątkowy harness **HIL Real-Time Dataset Replay** ([`cpp/apps/hil_replay/main.cpp`](../cpp/apps/hil_replay/main.cpp) + skrypt telemetryczny [`scripts/tools/run_rpi5_hil_benchmark.sh`](../scripts/tools/run_rpi5_hil_benchmark.sh)). Dwa dedykowane wątki I/O odtwarzają nagrania EVIMO2 z tempem zegara ściennego **`1.0× RT`** w paczkach **`MIPI 2 ms` (`500 Hz`)** i **`IMU ~1 kHz`** bezpośrednio do kolejki `ImoPipeline::push_events()` / `push_imu()`, podczas gdy wątek główny konsumuje okna przez `try_pop_window()` (z równoległym logowaniem `2 Hz` obciążenia CPU z `/proc/PID/stat`, czystej pamięci sterty `RssAnon` z `/proc/PID/status` bez cache `mmap` plików `.npy`, mocy elektrycznej SoC z `vcgencmd pmic_read_adc` oraz temperatury/throttlingu).

Pomiary na fizycznym **Raspberry Pi 5 Model B Rev 1.1** (`Governor: ondemand`, spoczynkowy pobór PMIC **`1,63 W`**, `VDD_CORE = 0,45 W`, `DDR = 0,03 W`, `throttled = 0x0` we wszystkich 8 przebiegach):

| Przypadek HIL (`1.0× RT`) | Rozdz. / T | Strumień | Comp śr. (p95) [ms] | E2E p50 / p95 [ms] | Okna `≤ wlen` | CPU SoC | Sterta `RssAnon` | PMIC [W] ($\Delta$W) | `T_max` | Dropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`genx320_crop_s13_01_2t`** *(docelowy + ASYNC Sync)* | `320×320` `2T` | `2,14 Mev/s` | **5,12** (6,39) | **7,2 / 8,9** | **`100,0%`** (`1224/1224`) | **19,7%** | 24,8 MB (`21,2` ss) | **2,40 W (+0,77 W)** | `54,3°C` | **0** |
| **`genx320_crop_s14_03_2t`** *(docelowy + ASYNC Sync)* | `320×320` `2T` | `1,17 Mev/s` | **4,41** (6,25) | **6,4 / 8,5** | **`100,0%`** (`476/476`) | **11,4%** | 25,3 MB (`21,0` ss) | **2,11 W (+0,48 W)** | `53,8°C` | **0** |
| **`genx320_crop_s13_01_1t`** *(1 rdzeń!)* | `320×320` `1T` | `2,14 Mev/s` | **6,60** (7,86) | **8,6 / 10,3** | **`100,0%`** (`878/878`) | **13,9%** | **11,4 MB** | **2,48 W (+0,85 W)** | `53,8°C` | **0** |
| **`genx320_scale_s13_01_2t`** *(stres: 100% VGA w 320²)* | `320×320` `2T` | `5,73 Mev/s` | **6,91** (7,83) | **9,6 / 11,0** | **`100,0%`** (`881/881`) | **27,4%** | 19,1 MB | **3,02 W (+1,39 W)** | `54,3°C` | **0** |
| `vga_s14_03_4t` | `640×480` `4T` | `2,87 Mev/s` | 12,31 (15,89) | 21,7 / 65,6 | `75,0%` (`375/500`) | 46,4% | 34,0 MB | 3,28 W (+1,65 W) | `56,5°C` | **0** |
| `vga_s13_01_4t` | `640×480` `4T` | `5,73 Mev/s` | 13,94 (16,20) | 29,7 / 86,0 | `77,7%` (`678/873`) | 80,5% | 35,5 MB | 4,55 W (+2,92 W) | `58,2°C` | `0,32%` (`243k`) |
| `vga_s14_03_2t` | `640×480` `2T` | `2,87 Mev/s` | 13,21 (17,15) | 42,2 / 90,2 | `63,0%` (`307/487`) | 28,9% | 37,7 MB | 3,18 W (+1,55 W) | `56,5°C` | `3,37%` (`1,12M`) |
| `vga_s13_01_2t` | `640×480` `2T` | `5,73 Mev/s` | 14,73 (17,38) | 73,5 / 90,4 | `57,4%` (`732/1275`) | 49,5% | 35,1 MB | 3,92 W (+2,29 W) | `56,5°C` | `3,17%` (`3,62M`) |

- **Kluczowe znalezisko inżynierskie z fizycznego HIL (diagnostyka i usunięcie sztormu LPDDR4X):** pierwszy przebieg HIL na fizycznym RPi 5 ujawnił defekt niewidoczny w testach batch i na PC x86 — wcześniejsza kolejka `std::vector<RawEvent>` z `compact_events_locked(true)` w `push_events()` po dotknięciu limitu `500 000` zdarzeń na `VGA 2T` wykonywała `memmove` `7,8 MB × 500 Hz = ~3,9 GB/s`, zjadając dodatkowy pełny rdzeń CPU (`267,9%` na `2T`), podbijając moc DDR `21×` (`0,02 → 0,42 W`) i spowalniając wszystkie etapy `2,1×` (`31,06 ms`, `53,6%` dropów, `E2E p50 = 318,8 ms`). Zastąpienie wektora kolejką **`std::deque<RawEvent>`** (`O(k)` zwalnianie bloków 512 B z **zerowym `memmove` ogona**) oraz przeniesienie `slice_ev_` do pola wielokrotnego użytku zredukowało czas obliczeń **`2,11×` (`31,06 → 14,73 ms`, `1,02× RT`)**, ścięło `E2E p50` **`4,34×` (`318,8 → 73,5 ms`)**, zrzuciło CPU do **`197,9%`** (`49,5%` SoC) i zmniejszyło dropy **`16,9×` (`53,6% → 3,17%`)**.
- **Pełna gotowość pod docelową kamerę Prophesee GenX320 (`320×320`):** wszystkie 4 scenariusze `320×320` (w tym `1T` na jednym rdzeniu oraz test stresowy `genx320_scale` z pełnymi `5,73 Mev/s` i mocą obliczeniową `12,44 Mev/s`!) osiągają **`100,0%` okien `≤ wlen` i `0` dropów**. W docelowym `2T` potok zajmuje tylko **`11,4–19,7%` CPU SoC** (zostawiając ponad **3 wolne rdzenie**), zużywa płaskie **`21–25 MB`** sterty RAM (zero wycieków przez `20 s` i `>42 mln` zdarzeń; **`11,4 MB`** w `1T`), pobiera **`+0,48..+0,77 W`** ponad spoczynek i z powodzeniem domyka w tle asynchroniczny `Online Auto-Sync` (`d = -7,26 ms` / `-14,13 ms`, CMax OK).
- **Uczciwe zastrzeżenie metodologiczne:** test `hil_replay` realizuje rygorystyczne odtwarzanie w czasie rzeczywistym (*Processor-in-the-Loop / Real-Time Dataset Replay*) bez fizycznego sterownika jądra MIPI CSI-2 i bez obciążenia magistrali I2C/SPI; pomiary mocy pochodzą z wewnętrznego ADC kontrolera PMIC SoC (nie obejmują strat zasilacza 5 V ani poboru samej matrycy GenX320).

![Porównanie profili HIL na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png)

![Szeregi czasowe telemetrii HIL 2 Hz (CPU, RAM, PMIC, Temp) na Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hil_timeseries.png)

### 6.2. Weryfikacja audytu metodologicznego v2 (`N1`, `N3`, `N4`, `N7`, `N8`, `N9`)

W odpowiedzi na niezależny audyt metodologiczny v2 rdzenia algorytmu (z poszanowaniem zamrożenia progów na Hold-Out `N1` — bez zmian w logice detekcji) wykonano serię eksperymentów weryfikacyjnych oraz poprawki higieniczne:

1. **Jawna historia 2 uruchomień Blind Hold-Out (`N1`) i uwaga o podziale scen (`N2`):**
   - Zamiast mylącego określenia „jednorazowy”, raportujemy wprost oba uruchomienia na 9 sekwencjach Blind Hold-Out (`2 629–2 669` okien): **`v1` (`dc4eef0`)** przed wymianą 4 bloków SOTA (`MOV-5`: `43,2% F1`, `3,5% FPR`, `45,8% fIoU`; `ALL-9`: `49,1% F1`, `8,0% FPR`, `56,1% fIoU`) oraz **`v2` (`e483f2a`)** po wymianie na formalne bloki z literatury (`MOV-5`: `42,6% F1`, `3,6% FPR`, `45,7% fIoU`; `ALL-9`: `49,0% F1`, `8,0% FPR`, **`56,6% fIoU`**, `STAT-4`: `56,5% → 57,0% F1`, `69,0% → 70,1% fIoU`). Zmiana `v1 → v2` wynikała wyłącznie z literatury, nie ze strojenia na Hold-Out. Wszystkie 9 sekwencji Hold-Out są rozłącznymi nagraniami, lecz pochodzą z tych samych pokoi `scene13/14/15` EVIMO2 co `DEV-10`.

2. **Jakość rzeczywistego strumieniowego silnika C++17 `ImoPipeline` na Blind Hold-Out 9/9 (`N8`):**
   Dotychczasowe metryki na Hold-Out-9 pochodziły z offline'owego silnika Python (parytet bitowy na pojedynczych oknach to `0` różnic, ale strumień online zawiera paczki `2 ms` MIPI + `1 kHz` IMU + wyznaczanie `Auto-Sync` w locie). Uruchomienie rzeczywistego strumienia [`imo_detect --stream-eval`](../cpp/apps/imo_detect/main.cpp) ([`audit_n8_cpp_streaming.json`](../results/v2_epipolar_foe/blind_holdout/audit_n8_cpp_streaming.json)) potwierdza pełną spójność:

| Silnik / tryb na Blind Hold-Out (`ALL-9` / `MOV-5`) | `ALL-9` F1 | `ALL-9` FPR | `ALL-9` fIoU | `AllMov F1` | `px-mIoU` All | `MOV-5` F1 | `MOV-5` FPR | `MOV-5` fIoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python Offline** (referencja, `2 629` ok.) | 49,0% | 8,02% | 56,6% | 46,0% | 21,6% | 42,6% | 3,58% | 45,7% |
| **C++17 Streaming `ImoPipeline`** (`2 ms` MIPI + **online Auto-Sync**) | **47,9%** | 8,53% | 54,9% | **46,0%** | 20,8% | **41,5%** | **3,58%** | 44,4% |
| **C++17 Streaming 100% online** (`+ auto_gyro_bias_online`) | **50,2%** | 9,10% | 55,3% | **46,6%** | 20,6% | **43,2%** | **3,15%** | 44,0% |

   *(Dodatkowo `N9`: w [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json) włączono domyślnie `"auto_gyro_bias_online": true`, a do `PipelineHealth` dodano flagę ostrzegawczą `uncalibrated_gyro_bias_warn`, gdyby wyłączono autokalibrację przy zerowym wektorze `gyro_bias`.)*

3. **Ablacja `FoeTemporalSmoother` (`SLERP + reset 55°`, `N4`) na `DEV-10`:**
   Porównanie `OFF` vs `ON` na 10 sekwencjach `DEV-10` ([`audit_n4_n7_results.json`](../results/v2_epipolar_foe/sota_eval/audit_n4_n7_results.json)):
   - **`MOV-7`:** `OFF` (`F1 = 61,01%`, `FPR = 5,95%`, `fIoU = 43,55%`, błąd FOE med/`P95` = `23,9° / 42,3°`) → **`ON`** (**`F1 = 61,01%`**, `FPR = 5,99%`, `fIoU = 43,29%`, błąd FOE med/`P95` = **`22,9° / 39,4°`** — spadek ogona **`P95` o `−2,9°`** przy zerowej stracie F1!).
   - **`scene13_02`** (szybkie zwroty kamery): reset `55°` całkowicie zablokował dawną degradację (`F1 = 35,2% == 35,2%`, `fIoU = 40,4% == 40,4%`) i obniżył medianę błędu FOE o **`−5,2°`** (`19,6° → 14,4°`). Największe zyski `P95`: `scene14_04` (`−7,9°`), `scene13_01` (`−5,4°`, `F1 +1,14 pp`), `scene15_02` (`−3,4°`), `scene14_05` (`−3,3°`).

4. **Analiza wrażliwości 5 kluczowych progów na `DEV-10` (`N7`):**
   Zmiana jednego progu naraz (`OAT`, `200` przebiegów sekwencji) dowodzi braku „przeostrzenia” i potwierdza szerokie płaskowyże stabilności:
   - **`MV+ARE γ ∈ [1,0..6,0]`** (`6×` rozrzut!): rozpiętość `MOV-7 F1` zaledwie **`0,06 pp`** (`61,01%..60,95%`).
   - **`gate_min_epipolar_hits ∈ {1, 2*, 3, 4}`:** rozpiętość **`0,32 pp`** (`61,15%..60,83%`).
   - **`adapt_delta_dot ∈ [0,18..0,34]` (`±31%`):** rozpiętość **`0,33 pp`** (`60,68%..61,01%`).
   - **`FOE min_inlier_frac ∈ [0,60..0,84]`:** płaskowyż `60,94–61,34%` w `[0,60..0,72*]` (nominał `0,72` = maks. `ALL-10 67,79%`); spadek dopiero od `≥ 0,78`.
   - **`tau ∈ [0,20..0,40]`:** gładki kompromis Recall/Precision, płaskowyż `fIoU = 43,3–43,7%` przy `0,30*–0,35` (`F1 = 61,0–63,8%`).

![Analiza wrażliwości 5 kluczowych progów na DEV-10 (Audyt N7)](../results/v2_epipolar_foe/sota_eval/audit_n7_sensitivity.png)

5. **Bezstronne porównanie SOTA (`VCMax` + oficjalny `EMSGC` C++) na NIEWIDZIANYM Blind Hold-Out 9/9 (`N3`, [`audit_n3_holdout_sota.json`](../results/v2_epipolar_foe/blind_holdout/audit_n3_holdout_sota.json)):**
   Aby całkowicie wyeliminować „przewagę własnego boiska” (porównanie na `DEV-10`), uruchomiono `VCMax-IMU` na **wszystkich `2 629` oknach Hold-Out-9** oraz `VCMax-CMax` i oficjalny `EMSGC` C++ (sekwencyjnie bez rywalizacji wątków, `max_events=30k`) na **36 zbalansowanych oknach Hold-Out-9** (`4/seq`: `2` aktywne `P>0` + `2` pozostałe, zero wyboru pod wynik):

| Protokół na Blind Hold-Out 9/9 | Metoda | `MOV-5` F1 / FPR / fIoU | `STAT-4` F1 / FPR / fIoU | `ALL-9` F1 / FPR / fIoU | `AllMov F1` (`ALL-9`) | Czas CPU [ms/okno] |
|---|---|---:|---:|---:|---:|---:|
| **PEŁNY (`2 629` ok.)** | `VCMax-IMU` (Auto-Sync, 0 GT) | 10,4% / 42,19% / 25,0% | 25,5% / 39,74% / 55,9% | 17,1% / 41,10% / 38,7% | 26,5% | 14,2 ms |
| **PEŁNY (`2 629` ok.)** | **`Ours 0 NN`** (beztreningowy, 0 GT) | **42,6% / 3,58% / 45,7%** | **57,0% / 13,57% / 70,1%** | **49,0% / 8,02% / 56,6%** | **46,0%** | **~5,8 ms** |
| **PEŁNY (`2 629` ok.)** | **`Ours Hybryda`** (`PI-RefineNet+M3`) | **58,1% / 1,18% / 50,1%** | **77,7% / 4,76% / 72,3%** | **66,8% / 2,77% / 59,9%** | **61,6%** | **~6 ms + 1,1 ms H8** |
| **1:1 Podpróbka (`36` ok.)** | `VCMax-CMax` (4-DoF, 0 IMU, 0 GT) | 18,4% / 44,86% / 21,9% | 29,6% / 33,99% / 47,0% | 23,4% / 40,03% / 33,1% | 20,1% | 211,4 ms |
| **1:1 Podpróbka (`36` ok.)** | `VCMax-IMU` (Auto-Sync, 0 GT) | 17,5% / 41,34% / 21,8% | 31,6% / 33,46% / 48,4% | 23,8% / 37,84% / 33,6% | 19,6% | 14,2 ms |
| **1:1 Podpróbka (`36` ok.)** | `EMSGC Official` (unsup = oracle*) | 36,6% / 6,37% / 28,8% | **83,0% / 0,82% / 56,5%** | 57,2% / 3,90% / 41,1% | 43,4% | **28 941,0 ms** *(~29 s!)* |
| **1:1 Podpróbka (`36` ok.)** | **`Ours 0 NN`** (beztreningowy, 0 GT) | **37,3% / 6,24%** / 27,8% | 52,7% / 14,30% / 41,9% | 44,2% / 9,82% / 34,1% | 36,4% | **~5,8 ms** (`~4 900× ↑`) |
| **1:1 Podpróbka (`36` ok.)** | **`Ours Hybryda`** (`PI-RefineNet+M3`) | **46,2% / 1,12% / 37,1%** | 78,1% / 4,41% / 47,5% | **60,4% / 2,58% / 41,7%** | **55,9%** | **~6 ms + 1,1 ms H8** |

   - **Kluczowe wnioski z `N3` na Hold-Out-9:** (a) na całym zbiorze `2 629` okien beztreningowy **`Ours 0 NN`** miażdży `VCMax-IMU` (`+32,2 pp F1`, `11,8×` niższe FPR i `+20,7 pp fIoU` na `MOV-5`); (b) w ruchu 6-DoF (`MOV-5`) **`Ours 0 NN`** wyprzedza nawet oficjalny **`EMSGC`** w F1 (`37,3%` vs `36,6%`), FPR (`6,24%` vs `6,37%`) i `AllMov F1` (`29,8%` vs `26,6%`) przy przyspieszeniu **`~4 900×`** (`5,8 ms` vs `28,4 s`); (c) **uczciwa przewaga EMSGC w spoczynku (`STAT-4`):** dzięki karze MDL (`LAMBDA_label`) na oknach adaptacyjnych `EMSGC` daje znakomite `83,0% F1 / 0,82% FPR` w spoczynku (i `unsup == oracle`, bo bez przeładowania `220k` nie dzieli tła na wiele klastrów), pokonując beztreningowe `0 NN` (`52,7% / 14,3%` — migotanie 100 Hz); (d) nasz **`Ours Hybryda (PI-RefineNet+M3)`** zamyka tę lukę w czasie rzeczywistym, wygrywając z `EMSGC` we **wszystkich metrykach na `ALL-9`** (`60,4% vs 57,2% F1`, `2,58% vs 3,90% FPR`, `41,7% vs 41,1% fIoU`, **`55,9% vs 43,4% AllMov F1`**) i na `MOV-5` (`+9,6 pp F1`, `5,7× ↓ FPR`, `+8,3 pp fIoU`) w czasie **`~4 500×` krótszym**.

---

## 7. Wariant hybrydowy CPU + akcelerator AI Hailo-8 (`PI-RefineNet` QAT-INT8)

Obecny deterministyczny, w **100% beztreningowy (*unsupervised*)** silnik `0 NN` na samym CPU Raspberry Pi 5 pozostaje pancernym fundamentem bazowym projektu (`4,4–5,1 ms`, `2,1–2,4 W`, pełna interpretowalność i brak ryzyka przesunięcia domenowego). Jako opcjonalne rozszerzenie **nadzorowane (*supervised offline* wyłącznie na maskach GT ze zbioru treningowego `DEV-10`, przy zachowaniu 100% ZERO-GT w czasie inferencji)** wykorzystujące sprzętowy akcelerator **Raspberry Pi AI HAT+ (Hailo-8, `26 TOPS` INT8)** — dostępne na gałęzi głównej `hailo_new_main` (aktywowane wyłącznie flagą `--hailo-hef <plik.hef>`, `0` narzutu bez flagi) — zaprojektowano i bezwyciekowo zweryfikowano **architekturę heterogeniczną Physics-Informed (`CPU [M1+M2] → Hailo-8 [PI-RefineNet INT8] → CPU [M3 DVS-SORT]`)**.

### 7.1. Jak działa sieć `PI-RefineNet`: cel fizyczny, 10 kanałów wejściowych i architektura Mini-UNet

**Cel i intuicja fizyczna (dlaczego NIE uczymy „czarnej skrzynki” na surowych pikselach?):**
Klasyczne detektory neuronowe karmione surowymi zdarzeniami łatwo przeuczają się do wyglądu obiektów i tła pokoju, a przy tym wymagają ciężkich sieci (`10–50 GOPS`). W `PI-RefineNet` całą ciężką matematykę geometrii epipolarnej wykonuje wcześniej deterministyczny tor `M1 + M2` na CPU (`Undistort LUT → Warp SO(3) z IMU → niespójność D_pol → Benosman 3×3 Normal Flow → Yuan Primal L2-SVM FOE`). Sieć neuronowa dostaje już **abstrakcyjne mapy fizyczne** w siatce komórek `4×4 px` i uczy się rozwiązywać **dwa bardzo konkretne zadania geometryczno-przestrzenne**, z którymi lokalne progi heurystyczne `M2` radzą sobie gorzej:
1. **Odróżnianie spójnej plamy naruszeń geometrii epipolarnej od rozproszonego szumu tła:** niezależny obiekt (IMO) tworzy przestrzennie zwartą wyspę o podwyższonym $D_{\text{pol}}$, spójnym układzie krawędzi wiodącej/spływowej oraz silnych naruszeniach cheiralności ($\mathbf{u}_{\text{epi}}\cdot\mathbf{n} < 0$), podczas gdy resztkowa paralaksa, drobne błędy de-rotacji IMU oraz migotanie statycznych krawędzi w spoczynku (`ZUPT`) mają charakter cienkich, rozproszonych artefaktów krawędziowych.
2. **Domykanie i wypełnianie wnętrza obiektu (problem konturowej natury DVS):** kamera zdarzeniowa generuje zdarzenia głównie na krawędziach o wysokim kontraście, przez co środek jednolitego obiektu bywa „pusty” (fragmentacja na kilka klastrów w `0 NN`). Dzięki wieloskalowemu polu recepcyjnemu `PI-RefineNet` łączy krawędź wiodącą ze spływową w jedną spójną maskę obiektu, co dodatkowo skraca czas pracy trackera `M3 DVS-SORT` aż `5×` (redukcja fałszywych ścieżek z `8 008 → 200`).

**10-kanałowy tensor wejściowy (`[gh, gw, 10]`, 100% ZERO GT, wszystkie kanały ograniczone do `[0, 1]` lub `[-1, 1]` pod kwantyzację `INT8`):**
Składany na CPU w jednoprzebiegowej, fuzjowanej pętli `4T` w rejestrach ([`hailo_refiner.hpp`](../cpp/include/hailo_refiner.hpp) ↔ [`refine_features.py`](../python/evimo2/refine_features.py), parytet `MAE ≤ 2,34e-7`, `1T == 4T` `0/192k` różnic) i zapisywany bezpośrednio po kwantyzacji `UINT8` do 16 KB-wyrównanego bufora DMA PCIe:

| Indeks | Nazwa kanału | Wzór / definicja (komórka `4×4 px`) | Zakres | Rola fizyczna — **dlaczego ten kanał jest potrzebny?** |
| :---: | :--- | :--- | :---: | :--- |
| **Ch 0** | `D_pol_mean` | $\operatorname{mean}_{4\times 4}(D_{\text{pol}})$ | `[0, 1]` | Ciągły sygnał niespójności M1 *przed* twardym progiem $\tau$ — pozwala sieci odzyskać słabsze fragmenty i wolniejsze obiekty utracone przy progowaniu. |
| **Ch 1** | `D_pol_max` | $\max_{4\times 4}(D_{\text{pol}})$ | `[0, 1]` | Ostry pik niespójności na cienkiej krawędzi obiektu (szczególnie małych IMO, które w średniej komórkowej ulegają rozmyciu). |
| **Ch 2** | `log_S_norm` | $\operatorname{clip}\!\big(\ln(1 + S_{\text{cell}} / \bar{S}) / 3{,}5,\; 0, 1\big)$ | `[0, 1]` | Względna log-gęstość zdarzeń (znormalizowana przez bieżącą średnią okna $\bar{S}$) — uniezależnia sieć od bezwzględnej częstości zdarzeń i pokazuje kontekst struktury sceny. |
| **Ch 3** | `early_late_bal` | $(L - E) / (L + E + 2)$ | `[-1, 1]` | Znakowany bilans połówek okna: krawędź wiodąca (`+1`) vs spływowa (`-1`) — pozwala sieci rozpoznać kierunek ruchu bryły i zamknąć jej wnętrze pomiędzy krawędziami. |
| **Ch 4** | `sae_grad_mag` | $\operatorname{clip}(\overline{\|\nabla T\|} / 0{,}15,\; 0, 1)$ | `[0, 1]` | Amplituda gradientu płaszczyzny czasu Benosman `3×3` OLS ($R^2 \ge 0{,}65$) — wskazuje wiarygodny, gładki ruch optyczny (odróżnia ruch od chaotycznego szumu pikseli). |
| **Ch 5** | `cheir_viol_frac` | odsetek próbek z $\mathbf{u}_{\text{epi}}\cdot\mathbf{n} < -0{,}05$ | `[0, 1]` | Gęsta, bezprogowa mapa lokalnych naruszeń cheiralności względem autonomicznego FOE — główny sygnał fizyczny odróżniający ruch niezależny od paralaksy 3D. |
| **Ch 6** | `epi_dot_mean` | $\operatorname{clip}(\overline{\mathbf{u}_{\text{epi}}\cdot\mathbf{n}},\; -1, 1)$ | `[-1, 1]` | Ciągła zgodność kierunku Normal Flow z polem epipolarnym (`+1` tło/paralaksa, `-1` silne IMO, `~0` ślepa plama lub ZUPT) — uczy sieć „pewności” geometrii w każdym pikselu. |
| **Ch 7** | `m1_cand_mask` | binarna maska kandydatów `M1` ($\ge 8$ kom.) | `{0, 1}` | Informuje sieć, które obszary przeszły klasteryzację niespójności M1 *przed* filtracją epipolarną M2 (umożliwia ratowanie obiektów niesłusznie odrzuconych przez M2). |
| **Ch 8** | `m2_imo_mask` | binarna maska potwierdzona przez `M2` | `{0, 1}` | Silny priorytet geometryczny po `IRLS + JointSeg` (podczas treningu poddawany losowemu **dropoutowi**, żeby sieć nie kopiowała ślepo błędów M2!). |
| **Ch 9** | `is_moving_cam` | flaga z bramki Skog MV+ARE ZUPT + ważnego FOE | `{0, 1}` | Przełącza kontekst pracy sieci: przy `1` (ruch 6-DoF) sieć polega głównie na kanałach epipolarnych Ch 5–6; przy `0` (spoczynek ZUPT) tłumi migotanie krawędzi tła w oparciu o Ch 0–4. |

**Architektura wzorowana na Mini-UNet ([`PIRefineNet`](../python/evimo2/refine_net.py), `base_ch = 16`, `341 233` parametrów treningowych / `340 689` po złożeniu `Conv+BN` ≈ `333 KB` w INT8):**

| Blok sieci | Operacje (`Conv+BN+ReLU6` + struktura) | Rozdzielczość VGA / GenX320 | Kanały we → wy | Liczba param. | Rola w architekturze |
| :--- | :--- | :---: | :---: | ---: | :--- |
| **`enc1`** | `DoubleConv 3×3` (`d=1`) | `120×160` / `80×80` | `10 → 16 → 16` | `3 808` | Ekstrakcja lokalnych cech krawędziowych i niespójności |
| **`enc2`** | `MaxPool(2)` + `DoubleConv 3×3` | `60×80` / `40×40` | `16 → 32 → 32` | `13 952` | Agregacja lokalnych klastrów i tekstury przepływu |
| **`enc3`** | `MaxPool(2)` + `DoubleConv 3×3` | `30×40` / `20×20` | `32 → 64 → 64` | `55 552` | Kontekst średnioskalowy (oddzielenie obiektu od szumu krawędzi) |
| **`bottleneck`** | `MaxPool(2)` + `DoubleConv 3×3` (`c2: dilation=2`) | `15×20` / `10×10` | `64 → 96 → 96` | `138 624` | **Szerokie pole recepcyjne (`~45%` kadru!)** — widzi globalny kształt bryły i spójność tła |
| **`dec3`** | `Upsample(×2 nearest)` + `Concat(e3)` + `Conv 3×3` | `30×40` / `20×20` | `160 → 64` | `92 288` | Odbudowa kształtu obiektu z zachowaniem kontekstu globalnego |
| **`dec2`** | `Upsample(×2 nearest)` + `Concat(e2)` + `Conv 3×3` | `60×80` / `40×40` | `96 → 32` | `27 712` | Wygładzenie wnętrza maski i eliminacja dziur po konturach DVS |
| **`dec1`** | `Upsample(×2 nearest)` + `Concat(e1)` + `DoubleConv` | `120×160` / `80×80` | `48 → 16 → 16` | `9 280` | Ostra rekonstrukcja granic obiektu w pełnej rozdzielczości siatki `4×4 px` |
| **`head`** | `Conv 1×1` + `Sigmoid` (LUT na Hailo-8) | `120×160` / `80×80` | `16 → 1` | `17` | Mapa prawdopodobieństwa `P(IMO) ∈ [0, 1]` (próg `τ_nn = 0,35` z Val) |
| **SUMA** | **W pełni konwolucyjna (0 warstw FC)** | **`0,667` / `0,222 GMAC`** | **`10 → 1`** | **`341 233`** | **`~333 KB` w INT8 · Single-Context na Hailo-8 (`0,0 Mbps` DDR!)** |

**Dlaczego wybrano architekturę wzorowaną na Mini-UNet (a nie np. ResNet/MobileNet-FPN lub ViT)?**
1. **Wieloskalowy kontekst + zamykanie dziur:** wąskie gardło (`1/8` rozdzielczości + konwolucja dylatowana `dilation=2`) obejmuje polem recepcyjnym blisko połowę kadru, więc sieć „widzi” jednocześnie przednią i tylną krawędź dużego obiektu i wypełnia jego środek, a zarazem rozpoznaje izolowane migotanie tła jako fałszywy alarm.
2. **Ostre granice dzięki połączeniom skróconym (`Skip Connections`):** połączenia `e1, e2, e3 → d1, d2, d3` przenoszą dokładną lokalizację krawędzi zdarzeń prosto do dekodera bez rozmywania konturów.
3. **Pełna niezmienniczość translacyjna i wielorozdzielczość (0 warstw gęstych `FC`):** te same wagi (wyuczone konwolucyjnie) działają bez żadnych zmian architektonicznych zarówno na matrycy EVIMO2 VGA (`120×160`, `0,667 GMAC`), jak i na docelowym sensorze GenX320 (`80×80`, `0,222 GMAC` — `3×` mniej operacji).
4. **Projekt *Hardware-Aware* pod Hailo-8 (Single-Context):** zastąpienie kosztownej transponowanej konwolucji (`ConvTranspose2d`) przez `Upsample(nearest)` + `Conv 3×3`, użycie `ReLU6` (ograniczony zakres aktywacji `[0, 6]` idealny pod kwantyzację asymetryczną `UINT8`), dokładne składanie `Conv+BN` (`błąd ≤ 1,31e-7`) oraz ograniczenie grafu do **7 natywnych operatorów Hailo-8** (`Conv`, `Clip/ReLU6`, `MaxPool`, `Resize/nearest`, `Concat`, `Constant`, `Sigmoid`) sprawia, że cały model mieści się w wewnętrznej pamięci SRAM układu Hailo-8 (`11–12%` SRAM, `0,0 Mbps` DDR, `0,32–0,74 ms` HW).

- **Trening i kwantyzacja QAT INT8 ([`train_refine_net.py`](../scripts/hailo/train_refine_net.py), [`compile_hef.py`](../scripts/hailo/compile_hef.py)):** hybrydowa funkcja straty `0,55 · EventWeighted-FocalBCE + 0,45 · Batch-SoftDice` (bezpieczna dla pustych klatek `P=0`), fizycznie ścisłe augmentacje (odbicia H/V — niezmienniczość skalarna $\mathbf{u}_{\text{epi}}\cdot \mathbf{n}$, skalowanie, **dropout kanału M2** oraz wstrzykiwanie fałszywego szumu tła na `P=0`), fine-tuning **QAT INT8** oraz kompilacja w **Hailo DFC 3.34.0** (`opt_level=1`, `calibset_size=256` wyłącznie z `DEV-10`) do [`pi_refinenet_dev10_hailo8.hef`](../models/pi_refinenet_dev10_hailo8.hef) (`1 504,3 KB`) i [`pi_refinenet_genx320_hailo8.hef`](../models/pi_refinenet_genx320_hailo8.hef) (`1 444,8 KB`).
- **Integracja C++17 `libhailort`:** `CMakeLists.txt` automatycznie wykrywa `libhailort` na RPi 5 (`EVIMO2_ENABLE_HAILO=1`, testy `[41/41] hailort=ON`), zachowując na PC bez `libhailort` 100% czysty `C++17 STL`.

### 7.2. Podwójna weryfikacja ZERO data leakage, luka generalizacji i test Zero-Shot Cross-Camera

Aby wykluczyć zarówno wyciek okien z sekwencji testowych (oraz potencjalny wyciek lewa↔prawa kamera stereo — cały trening i walidacja pochodziły wyłącznie z rozłącznych nagrań `left_camera`), jak i przeuczenie do konkretnej konfiguracji sceny EVIMO2 (`scene13/14/15`), model zweryfikowano w **dwóch rygorystycznych protokołach bezwyciekowych** (`4 954` adaptacyjnych okien z `19` sekwencji `left_camera`, pełny tor końcowy z rzeczywistym trackerem `M3 DVS-SORT` i gęstym `480×640 px-mIoU` w [`blind_holdout_hybrid_e2e.json`](../results/v2_epipolar_foe/hailo_refine/blind_holdout_hybrid_e2e.json)) oraz uzupełniającym **teście zero-shot na drugiej fizycznej kamerze (`right_camera`)**:

**Protokół A — ścisły podział po sekwencjach (`Train: 8 DEV-10`, `Val: 2 DEV-10` → `Test: 9 nietkniętych sekwencji Blind Hold-Out, 2 629 okien`, `tau_nn = 0,35` z Val):**

| Grupa (Blind Hold-Out E2E) | Wariant | Std F1 | FPR ↓ | ev-fIoU | AllMov F1 | SlowRec | `px-mIoU` (All / Fast) | `P=0` EmpFPR ↓ | `P=0` ZFA ↑ *(0 FA)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ALL-9`** (`9` sekw.) | `0 NN` Bazowy (`M1+M2+M3` CPU) | 49,0% | 8,02% | 56,6% | 46,0% | 28,4% | 21,6% / 32,6% | 8,52% | 14,5% |
| **`ALL-9`** | `PI-RefineNet` **QAT-INT8** (sam) | 66,1% | 2,90% | **60,1%** | 61,3% | **39,8%** | **30,9%** / **34,1%** | 1,42% | 76,5% |
| **`ALL-9`** | **`PI-RefineNet` QAT-INT8 + M3 DVS-SORT** | **66,8%** *(+17,8 pp)* | **2,77%** *(2,9× ↓)* | **59,9%** *(+3,4 pp)* | **61,6%** *(+15,5 pp)* | **39,6%** *(+11,1 pp)* | **30,8%** *(+9,2 pp)* / **34,0%** | **1,28%** *(6,7× ↓)* | **81,0%** *(5,6× ↑)* |
| **`MOV-5`** *(6-DoF)* | `0 NN` Bazowy (`M1+M2+M3` CPU) | 42,6% | 3,58% | 45,7% | 40,3% | 23,7% | 20,9% / 29,3% | 4,22% | 23,8% |
| **`MOV-5`** | **`PI-RefineNet` QAT-INT8 + M3 DVS-SORT** | **58,1%** *(+15,5 pp)* | **1,18%** *(3,0× ↓)* | **50,1%** *(+4,4 pp)* | **53,4%** *(+13,1 pp)* | **25,0%** *(+1,3 pp)* | **26,1%** *(+5,2 pp)* / **33,1%** *(+3,8 pp)* | **0,91%** *(4,6× ↓)* | **82,7%** *(3,5× ↑)* |
| **`STAT-4`** *(ZUPT)* | `0 NN` Bazowy (`M1+M2+M3` CPU) | 57,0% | 13,57% | 70,1% | 53,2% | 34,3% | 22,4% / **36,8%** | 13,89% | 2,9% |
| **`STAT-4`** | **`PI-RefineNet` QAT-INT8 + M3 DVS-SORT** | **77,7%** *(+20,7 pp)* | **4,76%** *(2,9× ↓)* | **72,3%** *(+2,2 pp)* | **71,8%** *(+18,6 pp)* | **57,7%** *(+23,4 pp)* | **36,7%** *(+14,3 pp)* / 35,2% | **1,74%** *(8,0× ↓)* | **78,9%** *(27× ↑!)* |

**Protokół B — 3-Fold Cross-Scene LOSO (`18` sekwencji, ZERO wspólnych konfiguracji sceny/nagrań między treningiem a testem; uwaga metodologiczna: `scene13/14/15` w EVIMO2 mają odrębne ułożenia sceny i trajektorie, lecz korzystają z tej samej puli rekwizytów laboratoryjnych Vicon ID `6, 9, 11, 14, 22, 23, 24`):**

| Niewidziana scena testowa | Wariant | Std F1 | FPR ↓ | ev-fIoU | AllMov F1 | `P=0` EmpFPR ↓ | `cell-mIoU` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`scene15`** (`7` seq, `1 290` ok.) | `0 NN` → **`PI-RefineNet` QAT** | `69,4%` → **`83,1%`** *(+13,7 pp)* | `9,93%` → **`3,47%`** | `72,6%` → `70,0%` | `64,2%` → **`65,6%`** | `9,86%` → **`1,92%`** | `28,1%` → **`33,8%`** |
| **`scene14`** (`6` seq, `1 560` ok.) | `0 NN` → **`PI-RefineNet` QAT** | `39,6%` → **`54,1%`** *(+14,5 pp)* | `6,41%` → **`3,15%`** | `33,2%` → **`44,0%`** *(+10,8 pp)* | `35,7%` → **`49,7%`** | `6,69%` → **`1,38%`** | `19,0%` → **`29,8%`** |
| **`scene13`** (`5` seq, `2 072` ok.) | `0 NN` → **`PI-RefineNet` QAT** | `49,0%` → **`62,1%`** *(+13,1 pp)* | `4,00%` → **`1,36%`** | `42,3%` → **`45,5%`** *(+3,2 pp)* | `49,3%` → **`59,4%`** | `3,69%` → **`0,80%`** | `25,1%` → **`28,2%`** |
| **Łącznie LOSO (`18` sekw.)** | **`0 NN` → `PI-RefineNet` QAT** | **`53,8%` → `67,6%`** *(+13,8 pp)* | **`7,11%` → `2,77%`** *(2,6× ↓)* | **`51,0%` → `54,5%`** *(+3,5 pp)* | **`50,6%` → `58,6%`** *(+8,0 pp)* | **`7,09%` → `1,43%`** *(5,0× ↓)* | **`24,2%` → `30,9%`** *(+6,7 pp)* |
| **Łącznie LOSO `MOV` (6-DoF)** | **`0 NN` → `PI-RefineNet` QAT** | **`48,3%` → `58,7%`** *(+10,4 pp)* | **`3,90%` → `1,89%`** *(2,1× ↓)* | **`39,5%` → `44,0%`** *(+4,5 pp)* | **`44,0%` → `51,9%`** *(+7,9 pp)* | **`4,26%` → `1,54%`** *(2,8× ↓)* | **`21,4%` → `28,4%`** *(+7,0 pp)* |

**Weryfikacja braku przeuczenia (Train vs Val vs Hold-Out vs LOSO) oraz test Zero-Shot Cross-Camera (`right_camera`):**
- **Luka generalizacji (siatka `120×160`):** `dev10_train` (`8` seq, `1 938` ok.): `0 NN 60,4%` → `QAT 78,3%` (**`ΔF1 = +17,9 pp`**) | `dev10_val` (`2` seq, `387` ok.): `62,3% → 86,7%` (**`+24,4 pp`**) | **`blind_holdout`** (`9` seq, `2 629` ok.): `49,3% → 66,8%` (**`ΔF1 = +17,4 pp`**) | **`3-Fold LOSO`** (`18` seq): `53,8% → 67,6%` (**`+13,8 pp`**). Niemal identyczny zysk nad beztreningowym `0 NN` na treningu (`+17,9 pp`) i na ślepym Hold-Out (`+17,4 pp`, różnica `0,5 pp`) dowodzi braku klasycznego przeuczenia do nagrań treningowych.
- **Test Zero-Shot na drugiej fizycznej kamerze (`right_camera/scene15_01`, `153` ok. — inna kalibracja `cx/cy` przesunięte o `23 px`, inny szum sensora, nigdy niewidziana w treningu):** `0 NN` (`F1 = 45,8%`, `ev-fIoU = 58,2%`, `px-mIoU = 22,6%`, `ZFA = 0%`) → **`PI-RefineNet + M3` (`F1 = 60,0%` `+14,2 pp`, `ev-fIoU = 68,0%` `+9,8 pp`, `px-mIoU = 34,2%`, `ZFA = 81%`)**.
- **Kluczowe wnioski i uczciwa granica Kierunku 1:** (1) `PI-RefineNet` poprawia wszystkie główne metryki naraz w `ALL-9`, `MOV-5` (6-DoF), `STAT-4` (ZUPT) oraz na każdej z 3 scen w LOSO; (2) na pustych klatkach w ruchu `MOV-5` `EmpFPR` spada poniżej 1% (`0,91%`, `ZFA = 82,7%`), a w `STAT-4` `ZFA` rośnie 27-krotnie (`2,9% → 78,9%`); (3) na skrajnie mikroskopijnych obiektach (`scene14_00`: `0,09%` kadru) rafinacja po M1+M2 nie odtworzy obiektu nieobecnego w rzadkim sygnale wejściowym $D_{\text{pol}}$ i `Benosman 3×3` — w przyszłości tę barierę może przełamać **Kierunek 2** (`EV-FlowNet` INT8 na Hailo-8 w Bloku 11).

![Wyniki ilościowe PI-RefineNet (Protokół A Blind Hold-Out + Protokół B 3-Fold Cross-Scene LOSO)](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval_summary.png)

![Wizualizacja jakościowa PI-RefineNet QAT-INT8 na niewidzianym zbiorze Blind Hold-Out](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_qualitative.png)

### 7.3. Fizyczna kompilacja `.hef`, parytet krzemu i łączny benchmark 1-procesowy HIL `1.0× RT` (RPi 5 + Hailo-8)

Oba skompilowane modele **`.hef`** (`Hailo DFC 3.34.0`, `opt_level=1`, `calibset_size=256`, Single-Context INT8) zweryfikowano na fizycznym **Raspberry Pi 5 Model B Rev 1.1 + Raspberry Pi AI HAT+ (`Hailo-8 26 TOPS`, `HailoRT 4.23.0`, PCIe Gen 3 `8,0 GT/s x1`)** — najpierw w izolowanym teście CPU vs NPU ([`rpi5_preliminary_cpu_vs_hailo8.json`](../results/v2_epipolar_foe/hailo_refine/rpi5_preliminary_cpu_vs_hailo8.json), [`rpi5_hailo8_benchmark.json`](../results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_benchmark.json)), a następnie w **jednym procesie C++17 HIL `1.0× RT` (`ImoPipeline` + `libhailort` 16 KB DMA, [`rpi5_hil_hybrid_summary.json`](../results/v2_epipolar_foe/hailo_refine/rpi5_hil_hybrid_summary.json))**:

**A. Izolowana inferencja `PI-RefineNet` — CPU ARM64 Cortex-A76 vs fizyczny Hailo-8 (`26 TOPS`):**

| Wariant `PI-RefineNet` | Wykonanie (RPi 5) | Latencja śr. (`p95`) | Szczyt FPS | Przyspieszenie vs CPU `4T` / `1T` | CPU SoC RPi 5 | PMIC SoC RPi 5 | `T_max` SoC / Hailo-8 |
|---|---|---:|---:|---:|---:|---:|---:|
| **VGA `120×160`** (`0,667 GMAC`) | CPU ARM64 `1T` / `2T` / `4T` (ORT) | `57,29` / `30,16` / `18,85 ms` | `17,5` / `33,2` / `53,0` | `1,0×` / `3,0×` *(4T)* | `25` / `50` / **`99,6%`** | `3,27` / `4,56` / **`7,25 W`** | `56,5 °C` / — |
| **VGA `120×160`** (`.hef` `1,50 MB`) | **Hailo-8 `FLOAT32` (b=1)** | `1,420 ms` (`1,457`) | `704,4` | `13,3×` / `40,3×` | `15,5%` *(704 FPS)* | `2,47 W` | `49,9 °C` / `49,5 °C` |
| **VGA `120×160`** (`.hef` `1,50 MB`) | **Hailo-8 `UINT8` (b=1)** | **`1,115 ms`** (`1,156`) | **`896,8`** | **`16,9×`** / **`51,4×`** | **`9,8%`** *(897 FPS)* | **`2,23 W`** | `49,9 °C` / **`49,5 °C`** |
| **VGA `120×160`** (`.hef` `1,50 MB`) | **Hailo-8 `HW` (`hailortcli`)** | **`0,742 ms`** | **`2 549,8`** | **`25,4×`** / **`77,2×`** | — | — | `throttled=0x0` |
| **GenX320 `80×80`** (`0,222 GMAC`) | CPU ARM64 `1T` / `2T` / `4T` (ORT) | `19,70` / `10,42` / `6,27 ms` | `50,8` / `95,9` / `159,5` | `1,0×` / `3,1×` *(4T)* | `25` / `50` / **`99,3%`** | `3,40` / `4,31` / **`7,31 W`** | `55,4 °C` / — |
| **GenX320 `80×80`** (`.hef` `1,44 MB`) | **Hailo-8 `FLOAT32` (b=1)** | `0,627 ms` (`0,664`) | `1 595,5` | `10,0×` / `31,4×` | `16,2%` *(1595 FPS)* | `3,02 W` | `49,4 °C` / `51,2 °C` |
| **GenX320 `80×80`** (`.hef` `1,44 MB`) | **Hailo-8 `UINT8` (b=1)** | **`0,539 ms`** (`0,573`) | **`1 855,8`** | **`11,6×`** / **`36,6×`** | **`12,7%`** *(1856 FPS)* | **`1,98 W`** | `48,3 °C` / **`51,2 °C`** |
| **GenX320 `80×80`** (`.hef` `1,44 MB`) | **Hailo-8 `HW` (`hailortcli`)** | **`0,316 ms`** | **`7 612,5`** | **`19,8×`** / **`62,3×`** | — | — | `throttled=0x0` |

- **Parytet fizycznego krzemu Hailo-8 INT8 vs ONNX FP32 (`64` okna ze wszystkich `9/9` sekwencji Blind Hold-Out):**
  - **VGA `120×160`:** `MAE = 0,00196`, **`Pearson r = 0,99979`**, zgodność maski `@0,35` = **`99,954%`**, `cell-F1`: `M2 (0 NN) = 21,80%` → `ONNX FP32 = 48,85%` → **fizyczny Hailo-8 INT8 = `48,96%` (`Δ = +0,105 pp`)**, puste `P=0` ZFA: `84,21% == 84,21%`.
  - **GenX320 `80×80`:** `MAE = 0,00220`, **`Pearson r = 0,99978`**, zgodność maski `@0,35` = **`99,913%`**, `cell-F1`: `M2 = 27,02%` → `ONNX FP32 = 51,16%` → **fizyczny Hailo-8 INT8 = `51,27%` (`Δ = +0,113 pp`)**, puste `P=0` ZFA: `86,67% == 86,67%`.

**B. Pełny, jednoprzepływowy HIL `1.0× RT` w JEDNYM procesie C++17 (`ImoPipeline` + `libhailort` 16 KB DMA, `throttled=0x0`, Idle PMIC `1,68 W`):**

| Scenariusz HIL (`1.0× RT`, 1 proces C++17) | Rozdzielczość | Wątki / Tryb | Czas śr. (`hailo` / `track`) | E2E `p50 / p95` | `× RT` (`≤ wlen`) | CPU SoC | Sterta RAM | PMIC [W] | `T_SoC / T_H8` | **Dropy zdarzeń** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`GenX320 s14_03`** *(6-DoF)* | `320×320` | `2T` `0 NN` | `4,60 ms` (`0,00 / 0,44`) | `6,5 / 8,9 ms` | `4,57×` (`100,0%`) | `11,8%` | `25,0 MB` | `2,46 W` | `51,6 / 43,1°C` | **`0`** |
| **`GenX320 s14_03`** *(6-DoF)* | `320×320` | **`2T + Hailo-8`** | **`5,39 ms`** (`1,29 / 0,08`) | **`7,3 / 9,6 ms`** | **`3,90×` (`100,0%`)** | **`13,3%`** | **`26,6 MB`** | **`2,38 W`** | `52,1 / 43,0°C` | **`0`** *(13,5M ev)* |
| **`GenX320 s13_01`** *(6-DoF gęste)* | `320×320` | `2T` `0 NN` | `4,92 ms` (`0,00 / 0,41`) | `7,0 / 8,9 ms` | `3,06×` (`100,0%`) | `19,0%` | `25,3 MB` | `2,53 W` | `52,1 / 43,6°C` | **`0`** |
| **`GenX320 s13_01`** *(6-DoF gęste)* | `320×320` | **`2T + Hailo-8`** | **`5,87 ms`** (`1,33 / 0,09`) | **`7,9 / 9,7 ms`** | **`2,57×` (`100,0%`)** | **`21,8%`** | **`26,3 MB`** | **`2,84 W`** | `53,2 / 43,3°C` | **`0`** *(42,6M ev)* |
| **`GenX320 s13_01`** *(1 rdzeń!)* | `320×320` | **`1T + Hailo-8`** | **`8,07 ms`** (`1,71 / 0,08`) | **`10,1 / 11,8 ms`** | **`1,87×` (`100,0%`)** | **`16,2%`** | **`13,0 MB`** | **`2,59 W`** | `52,1 / 42,8°C` | **`0`** *(28,4M ev)* |
| `VGA s13_01` *(`5,73 Mev/s`, `67 Hz`)* | `640×480` | `4T` `0 NN` | `13,79 ms` (`0,00 / 1,14`) | `23,4 / 72,5 ms` | `1,09×` (`79,9%`) | `80,2%` | `36,0 MB` | `4,51 W` | `57,1 / 42,7°C` | `1 036` *(0,001%)* |
| `VGA s13_01` *(`5,73 Mev/s`, `50 Hz`)* | `640×480` | **`4T + Hailo-8`** | **`18,58 ms`** (`2,98 / 0,28`) | `29,5 / 87,5 ms` | **`1,08×`** (`79,5%`) | `80,8%` | `40,4 MB` | `4,75 W` | `59,3 / 43,0°C` | `313k` *(0,41% z 76,2M)* |
| `VGA s13_01` *(`5,73 Mev/s`, `67 Hz`)* | `640×480` | `4T + Hailo-8` | `15,97 ms` (`2,77 / 0,21`) | `88,7 / 92,0 ms` | `0,95×` (`23,4%`) | `83,7%` | `38,7 MB` | `5,11 W` | `57,6 / 42,8°C` | `7,41M` *(limit `6,2 Mev/s`)* |
| `VGA s14_03` *(`2,87 Mev/s`, `67 Hz`)* | `640×480` | `4T + Hailo-8` | `13,93 ms` (`2,67 / 0,18`) | `64,8 / 91,8 ms` | `1,66×` (`53,2%`) | `50,1%` | `37,1 MB` | `3,39 W` | `58,7 / 43,0°C` | `2,39M` *(szczyty `>6 Mev/s`)* |

- **Kluczowe wnioski sprzętowe:** (1) Dla docelowej matrycy **Prophesee GenX320 `320×320`**, pełny jednoprzepływowy tor hybrydowy (`CPU + Hailo-8`) ma narzut netto zaledwie **`+0,79..+0,95 ms`** (ponieważ czystsze maski skracają tracker M3 `5×`, redukując fałszywe ścieżki z `8 008 → 200`!), osiąga **`100,0%` okien `≤ wlen`**, **`0` dropów** na `42,6 mln` zdarzeń, **`2,38–2,84 W`**, **`26,6 MB` RAM** i działa w czasie rzeczywistym nawet na **jednym rdzeniu ARM (`1T`: `8,07 ms`, `1,87× RT`, `13,0 MB`, `0` dropów)**; (2) dla pełnego **VGA `640×480`** fizycznym sufitem 4 rdzeni Cortex-A76 jest **`~6,2 Mev/s`** (zarówno dla `0 NN`: `6,27 Mev/s` @ `67 Hz`, jak i `CPU + Hailo-8`: `6,18 Mev/s` @ `50 Hz`, różnica `-1,4%`), więc szczyty `> 6,5–7,5 Mev/s` aktywują kontrolowany backpressure bufora FIFO (`K1`), natomiast sam układ Hailo-8 pozostaje chłodny (`42,8–43,3 °C`, `throttled=0x0`).

![Fizyczny benchmark Raspberry Pi 5 CPU vs AI HAT+ Hailo-8 (26 TOPS) dla PI-RefineNet](../results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_hw_benchmark.png)

### 7.4. Analiza *Domain Shift* i strategia walidacji / krótkiego dotrenowania przed wdrożeniem terenowym

Choć `PI-RefineNet` nie przeucza się do nagrań treningowych EVIMO2 (`ΔF1` = `+17,9 pp` Train vs `+17,4 pp` Blind Hold-Out vs `+14,2 pp` Zero-Shot `right_camera`), cały trening pochodził z **jednej domeny laboratoryjnej**: kamera Prophesee Gen3 (`640×480`), pomieszczenie Vicon, obiekty w zasięgu `1–3 m` oraz typowe oświetlenie halowe. Przed wdrożeniem terenowym na docelowym **Prophesee GenX320 (`320×320`)** — szczególnie dla obiektów w odległości `3–30 m` (piesi, pojazdy, drony), zmiennego oświetlenia (migotanie LED `50/100 Hz`, ostre słońce, zmierzch) i innej gęstości zdarzeń — należy uwzględnić potencjalny ***domain shift*** i przeciwdziałać mu pięciostopniową procedurą inżynierską:

1. **Wbudowana odporność fizyczna i brak zależności od wyglądu (warstwa wejściowa):**
   - Sieć nie widzi kolorów ani tekstur RGB; kanał `log_S_norm` dzieli lokalną gęstość zdarzeń przez bieżącą średnią okna $\bar{S}$ (niezmienniczość względem ogólnego natężenia strumienia), a kanały `cheir_viol_frac` i `epi_dot_mean` operują na bezwymiarowych iloczynach skalarnych $\mathbf{u}_{\text{epi}}\cdot\mathbf{n} \in [-1, 1]$. Dzięki temu pierwsze przybliżenie transferu na nową kamerę działa „z marszu” (co potwierdził test Zero-Shot na `right_camera`).
2. **Bezetykietowa rekalibracja progu $\tau_{\text{nn}}$ na pustych przejazdach `P=0` (0 godzin etykietowania):**
   - Zanim w ogóle dotkniemy wag modelu, nagrywamy `2–3 min` normalnego ruchu kamery GenX320 w docelowym otoczeniu **bez żadnych poruszających się obiektów** (`P=0`: korytarz, parking, droga, wibracje robota, migotanie lamp LED). Dla takich nagrań etykieta `Y = 0` jest znana w 100% za darmo. Na ich podstawie stroimy próg `--hailo-thr` (np. `0,35 → 0,45`), wymuszając `EmpFPR < 1%` w nowym środowisku.
3. **Krótkie dotrenowanie domenowe (*Domain Adaptation Fine-Tuning*, `5–10` epok, `lr = 5e-5` z *replay* z EVIMO2) bez systemu Vicon:**
   - **Twarde negatywy z docelowej kamery (`GenX320 P=0 Hard Negatives`):** dołączenie `300–500` pustych okien tła nagranych fizycznym GenX320 (w różnych warunkach oświetlenia i przy wibracjach podwozia) natychmiast uczy dekoder wycinać nowy wzorzec szumu matrycy i migotania `50/100 Hz` — bez żadnego ręcznego etykietowania!
   - **Publiczne zbiory dalekiego zasięgu i zewnętrzne (`> 3–50 m`, dzień/noc, różne sensory):**
     - **DSEC** (*Driving Stereo Event Camera*, `640×480` Prophesee Gen3 + zsynchronizowane RGB + LiDAR — auta, piesi i rowerzyści na ulicy `5–50 m`, sceny dzienne i nocne): pseudo-maski obiektów ruchomych można wygenerować off-line z toru RGB (np. **SAM2 / Mask2Former** + filtracja prędkości z LiDAR/odometrii) i zrzutować na kamerę zdarzeniową;
     - **MOD** (*Moving Object Detection*, Sanket et al.) oraz **EV-IMO v1** (inne obiekty, szybkie ruchy drona, różne kamery DAVIS346/Gen3);
     - **MVSEC** (*Multi-Vehicle Stereo Event Camera* — przejazdy samochodowe outdoor dzień/noc + loty dronem, `DAVIS346` `346×260` bliska rozdzielczością do GenX320 `320×320`).
   - **Własna krótka sesja stereo `GenX320 + Kamera RGB RPi V2` (gotowy sprzęt na stanowisku!):** ponieważ zestaw RPi 5 posiada już fizyczną kamerę RGB (`Kamera RPi V2`), wystarczy wykonać skalibrowaną geometrycznie `3–5 min` sesję w docelowym otoczeniu (osoby/rowery/obiekty w zasięgu `3–15 m`, różne oświetlenie), off-line wysegmentować ruchome sylwetki na RGB (`SAM2` / `YOLO-Seg` skorelowane z naszym deterministycznym torem `0 NN`) i po rzutowaniu na siatkę `80×80` GenX320 dotrenować końcowe warstwy dekodera `dec2/dec1/head` (lub całą sieć z `50%` *replay* z EVIMO2 przeciw zapominaniu katastroficznemu), a następnie ponownie skompilować `.hef` (`calibset_size=256` z nowej domeny) w DFC.
4. **Domain Randomization w treningu pod daleki zasięg (`> 3 m`) i GenX320:**
   - Rozszerzenie obecnych augmentacji o: (a) agresywniejsze zmniejszanie skali obiektów (`0,35×–0,7×`, symulujące obiekty z odległości `5–15 m` zajmujące tylko `3×3`–`6×6` komórek), (b) losowy `2×` downsampling + crop do `80×80` (wierna geometria GenX320), (c) syntetyczny szum tła o rozkładzie Poissona, martwe/gorące piksele oraz okresowe migotanie `50/100 Hz` w kanale `early_late_bal` i `D_pol`.
5. **Bezpieczny bezpiecznik operacyjny (*Runtime Fallback* do `0 NN`):**
   - W środowisku produkcyjnym tor hybrydowy jest w pełni opcjonalny (`--hailo-hef`). Monitor zdrowia porównuje wyjście `PI-RefineNet` z czysto fizycznym `M2` — jeżeli w nieznanej domenie sieć zacznie generować anomalie (np. maska `> 45%` kadru w stanie ZUPT bez potwierdzenia M1/M2), system może natychmiast przełączyć się w czasie rzeczywistym na deterministyczny tor `0 NN` o zerowym ryzyku przesunięcia domenowego.

---

## 8. Rzetelna analiza ograniczeń, słabych stron i otwartych wyzwań

Pełna wartość naukowa i inżynierska systemu wymaga jawnego wskazania granic jego stosowalności — zarówno fundamentalnych (wynikających z fizyki i geometrii), jak i empirycznych oraz wdrożeniowych:

1. **Fundamentalna ślepa plama epipolarna (*epipolar blind spot*, brak głębi $Z$):**  
   Jeśli niezależny obiekt porusza się dokładnie wzdłuż linii epipolarnej wychodzącej z FOE i zgodnie ze zwrotem paralaksy tła, to przy braku pomiaru głębi 3D jego przepływ optyczny jest **matematycznie nieodróżnialny** od bliższej przeszkody statycznej (klasyczna niejednoznaczność $v_{\text{obj}} \leftrightarrow 1/Z$). Pętla zwrotna `M3 → M2` pozwala utrzymać *już wcześniej śledzony* obiekt przez maksymalnie `2` kolejne okna przejścia przez taką konfigurację, ale system **nie może zainicjować od zera** detekcji obiektu poruszającego się od początku czysto radialnie. Pełne zniesienie tej granicy wymagałoby informacji o głębi (stereo DVS, RGB-D lub LiDAR).

2. **Rzeczywisty charakter działania Modułu II przy słabej translacji:**  
   Na sekwencjach o dominującej rotacji (`scene14_04`, `scene14_05`) autonomiczny estymator FOE ma błąd kierunkowy rzędu `10–15°` (2D), a mimo to osiąga F1 niemal równe 1:1 wyroczni Oracle GT FOE. Dzieje się tak dlatego, że test cheiralności operuje na półpłaszczyznach $180^\circ$, a przy słabej translacji solver na $S^2$ dopasowuje **dominujący globalny przepływ resztkowy tła** (wypadkową małej translacji i drobnych błędów de-rotacji), nie zaś zawsze precyzyjną geometryczną paralaksę 3D. Bramka obserwowalności W3 (`border_cov >= 0,35`, `med_grad_t >= 0,015`) odcina wprawdzie scentrowane IMO w czystej rotacji i płaskie migotanie, lecz nie mierzy bezpośrednio normy $\|\mathbf{v}_{\text{cam}}\|$ w metrach na sekundę.

3. **Parametryczna koperta pracy Visual-Inertial MV+ARE ZUPT w ruchu jednostajnym ($\mathbf{v}=\text{const}$ — główne ryzyko na robocie kołowym, audyt `N5`):**  
   Badanie parametryczne (`4` poziomy tekstury × `2` kierunki × `5` prędkości $v/Z \in [0{,}05;\, 0{,}60]\text{ s}^{-1}$) wykazało precyzyjne granice wizualnego nadpisania ZUPT:
   - **Ruch boczny (`lateral_X`):** przy bardzo wolnej translacji ($v/Z \le 0{,}125\text{ s}^{-1}$, przesunięcie `< 2,5 px` w `40 ms`) przepływ tła leży poniżej progu gradientu SAE; dla **`v/Z >= 0,25 s⁻¹`** (np. `v >= 0,5 m/s` przy `Z = 2 m`) nadpisanie załącza się deterministycznie w pełnym otoczeniu (`błąd FOE 0,63°–1,97°`). Natomiast przy **ubogich w teksturę brzegach kadru** (`half_border_60pct`: `bCov = 0,42`; `center_only`: `bCov = 0,00`) bramka świadomie pozostaje w ZUPT — jest to bezpośredni kompromis gwarantujący `0,0%` fałszywych nadpisań na `7/7` scen statycznych.
   - **Ruch czysto na wprost (`forward_Z` — otwarte ryzyko wdrożeniowe `N5`!):** przy idealnie jednostajnej jeździe na wprost ($a \approx g$, $\omega \approx 0$) ekspansja wokół centralnego FOE jest mała w środkowych kafelkach (`tile_cov < 0,72`), przez co obecna reguła wizyjna odblokowuje nadpisanie dopiero od **`v/Z >= 0,60 s⁻¹`** (np. `v >= 1,2 m/s` przy ścianie `Z = 2 m`; wtedy błąd FOE `0,11°–4,30°`). Przy wolniejszej idealnie gładkiej jeździe na wprost (np. `0,8 m/s` w odległości `2 m`) potok może uznać kamerę za nieruchomą i przepuścić paralaksę tła jako IMO. Na fizycznym robocie kołowym kluczowe będzie zweryfikowanie, czy naturalne mikrowibracje napędu przekraczają próg MV+ARE ($\gamma=2{,}5$), a jeśli nie — wprowadzenie po walidacji na żywym nagraniu z GenX320 osobnej reguły radialnej (np. gdy `border_cov == 1,0` przy niskim pokryciu centralnym).

4. **Wolne obiekty IMO, kompromis klastrów ubogich w wektory (`M2`) oraz rozłączność Hold-Out (`N2`):**  
   Po wdrożeniu 4 ulepszeń SOTA na `scene13_01` (`~6 Mev/s`) tryb `adaptive 15 ms` przewyższa już stałe `40 ms` (`26,5%` vs `23,2%` F1; `23,7%` vs `20,1%` fIoU; `1,9%` vs `3,1%` FPR), jednak w ślepym Hold-Out czułość na wolne obiekty (`SlowRec`, $0{,}05 < v \le 0{,}30\text{ m/s}$) w ruchu kamery pozostaje na poziomie `23,7%`. Ponadto klastry o bardzo ubogiej teksturze (`n_vec < 4` lub `sum_w < 4` wektorów Normal Flow, uwaga `M2`) są zachowawczo przepuszczane jako kandydaci (`is_imo = True`, lecz **`strong_imo = False`** — wymagają więc potwierdzenia w kolejnych oknach przez tracker M3), co chroni małe obiekty kosztem pojedynczych resztkowych FA. Na kamerach o wąskim polu widzenia, gdy rzeczywisty FOE leży daleko poza kadrem pod skosem (`outFOV_diag`, np. `scene14_00/01`), euklidesowa regularyzacja $\frac{1}{2}\|\mathbf{w}\|^2$ w Primal L2-SVM ma znaną tendencję do tłumienia $w_z$ (`+8..+17°` błędu 3D na tych 2 scenach, przy globalnym zysku **`−10,48°`** na DEV-10). Należy też jawnie odnotować (`N2`), że wszystkie 9 sekwencji Blind Hold-Out pochodzi z tych samych pokoi EVIMO2 co DEV-10 (`scene13/14/15`), więc ostateczny test generalizacji środowiskowej wymaga nagrań terenowych z GenX320.

5. **Ekstremalna nierównowaga klas i puste klatki (`P = 0`):**  
   W `scene14_00` (Blind Hold-Out) stosunek zdarzeń pozytywnych do tła wynosi **`0,08%` (`1 : 1 300`)**, a `429/477` okien jest całkowicie pustych. Nawet przy 19-krotnej redukcji FPR (`59,6% → 3,1%`) pojedyncze rezydualne fałszywe alarmy dominują precyzję (`F1 = 0,9%`, podobnie jak 1:1 Oracle `1,7%`). W `MOVING 5` na pustych klatkach `P = 0` średni `EmpFPR` wynosi `4,2%` (`23,8%` klatek całkowicie wolnych od FA), a na `ALL 9` nasz autonomiczny potok osiąga **`fIoU = 56,56%`** (`px-mIoU = 32,62%`, **`100%` fIoU 1:1 Oracle**).

6. **Podwyższony procentowy `FPR` w spoczynku (`STATIC ZUPT`) i nieoznakowane zakłócenia EVIMO2:**  
   Dla `τ = 0,30` na statycznych sekwencjach `STATIC 3` (`scene6_03`, `scene13_00`, `scene15_05`) procentowy `FPR` sięga `31,6%` (wyżej niż `VCMax`: `14,8–16,6%` i `EMSGC oracle`: `15,5%`), a na pustych klatkach `STAT-4` `EmpFPR = 13,9%`. Wynika to z trzech czynników: (a) w spoczynku tło prawie nie emituje zdarzeń (`N_neg = 25–28%`, mały mianownik podbija procent przy wysokiej precyzji `> 80%` i `fIoU = 87,0%`), (b) w EVIMO2 ręce operatora nie są etykietowane w maskach GT Vicona, oraz (c) migotania oświetlenia sieciowego `100 Hz`. Na docelowym sensorze GenX320 problem migotania ogranicza sprzętowy filtr anty-flicker (**AFK**) w matrycy; alternatywą programową jest wyższy próg `τ = 0,50` (kosztem Recall).

7. **Świadoma luka jakościowa do nadzorowanych sieci neuronowych na GPU oraz minimalna skala obiektu:**  
   Na podzbiorze `HUA-5` (surowe `fIoU d=0`) nasz potok osiąga **`39,1%`** (w `6,0 ms` na PC x86; w paśmie wszystkich klasycznych metod CPU `25,9–39,7%`), ale wyraźnie ustępuje nadzorowanej sieci gęstego przepływu **`VecKM Flow` na GPU** z pracy Hua et al. (`77,4%`, brak czasu rzeczywistego). Jest to świadomy kompromis „0 NN + pełna interpretowalność + `12 ms` na RPi 5 CPU”. Ponadto dyskretyzacja `4×4 px` z `min_cells = 8` (`6` na GenX320) oznacza, że obiekty mniejsze niż `~128 px²` na VGA (lub silnie rozproszone bez spójnej krawędzi) są odrzucane jako szum.

8. **Interpretacja Auto-Sync MAP-CMax i brak kalibracji online ekstrinsyków:**  
   W EVIMO2 wyznaczone przez Auto-Sync $d_{\text{sync}}$ jest systematycznie o `4–10 ms` bardziej ujemne niż offset względem Vicona. Należy je rygorystycznie traktować jako **efektywne opóźnienie maksymalizujące ostrość kompensacji IWE** (obejmujące offset zegarów oraz opóźnienia toru żyroskopu i fotoreceptora), bez stawiania niezweryfikowanej tezy o izolowanym pomiarze latencji pikseli. Parametry wewnętrzne kamery (`intrinsics`) i rotacja montażowa `R_imu2cam` wymagają jednorazowej kalibracji mechanicznej przed wdrożeniem na nowym zestawie.

9. **Status integracji sprzętowej na żywo (MIPI CSI-2 + GenX320 + AI HAT+ + zewnętrzny IMU):**  
   Wydajność finalnego silnika C++17 została w pełni zmierzona na fizycznym **Raspberry Pi 5 + AI HAT+ (Hailo-8 `26 TOPS`)** zarówno w trybie batch VGA `640×480` (`0 NN` `4T`: **`1,24×–1,99× RT`**, `7,13 Mev/s`), jak i w **jednoprzepływowym 3-wątkowym strumieniu HIL `1.0× RT`** (`MIPI 2 ms + IMU 1 kHz`, telemetria `2 Hz`), gdzie docelowy profil **Prophesee GenX320 (`320×320`, `2T`)** osiągnął **`4,60–4,92 ms` (`0 NN`)** oraz **`5,39–5,87 ms` (`2T + Hailo-8`, `2,57–3,90× RT`, `100,0% ≤ wlen`, `0` dropów, `13,3–21,8%` CPU SoC, `26,3–26,6 MB` RAM, `2,38–2,84 W` PMIC, `T_H8 = 43,3 °C`)** — a nawet w **`1T + Hailo-8`: `8,07 ms` (`1,87× RT`, `0` dropów, `13,0 MB`)** z **`41/41`** testami na ARM64 (`hailort=ON`). Ostatnim etapem wdrożeniowym pozostaje spięcie z fizycznym sterownikiem MIPI CSI-2 (`CAM0/1`, Metavision SDK), podłączenie zewnętrznego IMU `1 kHz` (poprzez boczny rozdzielacz GPIO `1-na-2` dla `SPI0/I2C1` pod AI HAT+ albo moduł USB-A/USB-C, gdyż gniazdo `J1` na górze AI HAT+ ma zajęte piny przez dystans `16 mm`), weryfikacja filtra AFK oraz testy na fizycznym robocie mobilnym.

---

## 9. Bibliografia i mapa dokumentacji

### Kluczowe pozycje literaturowe

1. **Falanga, D., Kleber, K., & Scaramuzza, D.** (2020). *Dynamic Obstacle Avoidance for Quadrotors with Event Cameras*. **Science Robotics**, 5(40), eaaz9712.
2. **Fermüller, C., & Aloimonos, Y.** (1995). *Qualitative Egomotion*. **International Journal of Computer Vision (IJCV)**, 15(1–2), 7–29.
3. **Skog, I., Händel, P., Nilsson, J.-O., & Rantakokko, J.** (2010). *Zero-Velocity Detection—An Algorithm Evaluation*. **IEEE Transactions on Biomedical Engineering**, 57(11), 2657–2666.
4. **Benosman, R., Clercq, C., Lagorce, X., Ieng, S.-H., & Bartolozzi, C.** (2014). *Event-Based Visual Flow*. **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**, 25(2), 407–417.
5. **Liu, M., & Delbrück, T.** (2018). *Adaptive Time-Slice Block-Matching Optical Flow Algorithm for Dynamic Vision Sensors*. **BMVC 2018** (por. przegląd reprezentacji: **Gehrig, D., et al.**, **CVPR / IJCV 2020**).
6. **Gallego, G., Rebecq, H., & Scaramuzza, D.** (2018). *A Unifying Contrast Maximization Framework for Event Cameras, with Applications to Motion, Depth, and Optical Flow Estimation*. **IEEE/CVF CVPR 2018**.
7. **Gallego, G., Delbruck, T., Orchard, G., Bartolozzi, C., Taba, B., Censi, A., Leutenegger, S., Davison, A. J., Conradt, J., Daniilidis, K., & Scaramuzza, D.** (2022). *Event-Based Vision: A Survey*. **IEEE TPAMI**, 44(1), 154–180.
8. **Mitrokhin, A., Fermüller, C., Parameshwara, C., & Aloimonos, Y.** (2018). *Event-Based Moving Object Detection and Tracking (EV-IMO)*. **IEEE/RSJ IROS 2018**.
9. **Burner, L., Mitrokhin, A., Fermüller, C., & Aloimonos, Y.** (2022). *EVIMO2: An Event Camera Dataset for Motion Segmentation, Optical Flow, Structure from Motion, and Visual Inertial Odometry in Indoor Scenes with Monocular or Stereo Algorithms*. **arXiv:2205.03467**.
10. **Zhou, Y., Gallego, G., Lu, X., Liu, S., & Shen, S.** (2021/2023). *Event-Based Motion Segmentation with Spatio-Temporal Graph Cuts (EMSGC)*. **IEEE TNNLS**, 34(8), 4868–4880.
11. **Ren, Z., Liao, B., Kong, D., Li, J., Liu, P., Kneip, L., Gallego, G., & Zhou, Y.** (2024). *Motion and Structure from Event-based Normal Flow*. **ECCV 2024** (`arXiv:2407.12239`).
12. **Yamaki, K., Shiba, S., Gallego, G., & Aoki, Y.** (2025). *Event-based Motion Segmentation using Variational Contrast Maximization (VCMax)*. **IEEE/CVF CVPRW 2025** (`arXiv:2504.18447`).
13. **Yuan, D., Burner, L., Wu, J., Liu, M., Chen, J., Aloimonos, Y., & Fermüller, C.** (2025). *Learning Normal Flow Directly From Event Neighborhoods*. **IEEE/CVF ICCV 2025**.
14. **Hua, Z., Yuan, D., & Fermüller, C.** (2025). *Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow*. **Preprint `arXiv:2507.14500`**.
15. **Li, S., Li, X., Chen, S., & Zhou, Y.** (2025). *RTEI-Calib: Targetless Rotational and Temporal Calibration of Event Camera and IMU via Contrast Maximization*. **IEEE Transactions on Instrumentation and Measurement** (2025).
16. **Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B.** (2016). *Simple Online and Realtime Tracking (SORT)*. **IEEE ICIP 2016** (kontekst CMC: **Aharon et al.**, *BoT-SORT*, `arXiv:2206.14651`, 2022; kalibracja czasowa IMU–kamera: **Furgale et al.**, *Kalibr*, **IEEE/RSJ IROS 2013**; CNN na `scene13_00`: **Jiang et al.**, **VISAPP 2024**; forma Josepha: **Bucy & Joseph**, 1968).

### Mapa powiązanej dokumentacji w repozytorium

| Plik | Zawartość |
|---|---|
| [`docs/project_summary.md`](project_summary.md) ([PDF](project_summary.pdf)) | Niniejszy dokument — pełna synteza techniczna, pochodzenie mechanizmów i ograniczenia |
| [`docs/pipeline_deep_dive.md`](pipeline_deep_dive.md) ([PDF](pipeline_deep_dive.pdf)) | Pełne kompendium matematyczne (Bloki 0–16), tabela stałych i bank 34 pytań obronowych (Q&A, `P1–P34`) |
| [`docs/sota_baselines_comparison.md`](sota_baselines_comparison.md) | Szczegółowy raport benchmarku SOTA 1:1 (`EMSGC`, `VCMax`, `HUA-5`, fizyczne RPi 5, Blind Hold-Out) |
| [`docs/glossary_acronyms.md`](glossary_acronyms.md) ([PDF](glossary_acronyms.pdf)) | Słownik wszystkich akronimów, symboli matematycznych i metryk użytych w pracy |
| [`docs/presentation_status_prac.pptx`](presentation_status_prac.pptx) ([PDF](presentation_status_prac.pdf)) | 23-slajdowa prezentacja statusu prac magisterskich (SOTA, fizyczne RPi 5 HIL, audyt v2 oraz wariant hybrydowy Hailo-8) |
| [`results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval.json`](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval.json) | Pełne wyniki bezwyciekowej walidacji `PI-RefineNet` QAT-INT8 (Blind Hold-Out 9/9 + 3-Fold LOSO + ONNX Hailo-8) |
| [`results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md`](../results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md) | Pełny raport per sekwencja ze ślepego testu generalizacji (9/9 sekwencji) |
