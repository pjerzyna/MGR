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
7. [Rzetelna analiza ograniczeń, słabych stron i otwartych wyzwań](#7-rzetelna-analiza-ograniczeń-słabych-stron-i-otwartych-wyzwań)
8. [Bibliografia i mapa dokumentacji](#8-bibliografia-i-mapa-dokumentacji)

---

## 1. Karta projektu i cztery zasady inżynierskie

Celem projektu jest zaprojektowanie, formalna weryfikacja oraz implementacja w czasie rzeczywistym **w pełni deterministycznego, bezsieciowego systemu detekcji i śledzenia obiektów poruszających się niezależnie (IMO — *Independently Moving Objects*)** z poruszającej się kamery zdarzeniowej (DVS) sprzężonej z 6-osiowym modułem inercyjnym (IMU), przystosowanego do pracy na wbudowanej platformie jednopłytkowej klasy **Raspberry Pi 5** bez akceleratora GPU.

| Atrybut | Specyfikacja zweryfikowana w repozytorium |
|---|---|
| **Zbiór walidacyjny** | **EVIMO2v2** (`left_camera`: Prophesee Gen3 VGA `640×480` + wbudowany 6-osiowy IMU `~1000 Hz`): **10 sekwencji rozwojowych (DEV-10)** + **9 nietkniętych sekwencji testowych (Blind Hold-Out, `2 669` okien, `~169,5 mln` zdarzeń)** |
| **Platforma docelowa** | **Raspberry Pi 5** (`4× ARM Cortex-A76 2,4 GHz`, `2 MB` L3, Active Cooler) — zweryfikowana fizycznie na pełnym VGA `640×480` (**`11,57–12,79 ms/okno`**, **`1,20×–1,92× RT`**, do **`6,88 Mev/s`**, `56,0°C`, `throttled=0x0`); gotowy profil pod **Prophesee GenX320** (`320×320` MIPI CSI-2) |
| **Architektura kodu** | Dwa równoważne silniki: prototyp badawczy w **Pythonie / NumPy** ([`python/evimo2/`](../python/evimo2/)) + produkcyjny silnik w **czystym C++17 STL** ([`cpp/include/`](../cpp/include/)) bez OpenCV, Eigen i SciPy |
| **Weryfikacja numeryczna** | **100,000000% parytetu bitowego** Python $\leftrightarrow$ C++17 (`0` różnic na `19 342 381` zdarzeń w 200 oknach) oraz **`1T == 2T == 4T`** (`0` różnic na `69 205 047` zdarzeń na fizycznym RPi 5); `39/39` sekcji testowych C++17 (`34` funkcje, `ctest`, `ASan+UBSan`) i `37/37` testów Python (`pytest`) |

Całość projektu podlega **czterem nienaruszalnym zasadom inżynierskim**:

1. **100% ZERO Ground Truth w torze runtime:** system przechwytywania ruchu Vicon (`dataset_mask.npz`, `dataset_cam_velocity.npy`) jest ściśle odizolowany w skryptach ewaluacji offline. W runtime potok korzysta wyłącznie z surowego strumienia zdarzeń DVS, surowego żyroskopu i akcelerometru IMU oraz parametrów kalibracji kamery.
2. **Zero sieci neuronowych (0 NN):** brak kosztu GPU, pełna interpretowalność każdego progu i decyzji geometrycznej, brak ryzyka przeuczenia pod specyficzne tekstury wnętrz EVIMO2.
3. **Zero zależności zewnętrznych w silniku C++17:** wszystkie operacje — od odwracania dystorsji RadTan i całkowania $SO(3)$, przez estymację FOE na $S^2$, po 6-stanowy filtr Kalmana w formie Josepha, algorytm węgierski $O(M^3)$ i pulę wątków `PersistentThreadPool` — napisano w czystym standardzie C++17 STL.
4. **Rygor rozdziału danych i uczciwego benchmarkingu:** kalibracja (`GYRO_BIAS`, `LAG_PRIOR`) i strojenie progów odbywały się wyłącznie na DEV-10; 9 pozostałych sekwencji zamrożono do jednorazowego ślepego testu Hold-Out, a wszystkie porównania z wyrocznią (`Oracle GT FOE`) i metodami SOTA (`EMSGC`, `VCMax`) wykonano w reżimie 1:1 na identycznych oknach.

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
- **Wdrożenie na fizycznym robocie (`ImoPipeline`):** klasa strumieniowa obsługuje opcjonalny automatyczny pomiar $\mathbf{b}_g$ z początkowego okna spoczynku (`0,5–1,0 s`, funkcja `estimate_static_gyro_bias` z dwustopniową bramką bezruchu: $\max \sigma(\boldsymbol{\omega}) \le 0{,}03\text{ rad/s}$, $\sigma(\|\mathbf{a}\|) \le 0{,}15\text{ m/s}^2$, $\|\mathbf{b}_g\| \le 0{,}50\text{ rad/s}$, wstecznym przeliczeniem zbuforowanych próbek IMU oraz timeoutem `2,5 s`), bezpiecznie zsynchronizowany z `auto_lag_online` (bez kolizji startowej; kroczący bufor `sync_ev_buf_` z decymacją `2×` odporny na strumienie `> 1 Mev/s`; wyzwalacz oparty na przyspieszeniu kątowym $\|\dot{\boldsymbol{\omega}}\|\ge 2{,}5\text{ rad/s}^2$; asynchroniczny wątek tła `auto_lag_async` nieblokujący pętli RT; atomowe `lag_s_` i obsługa obu znaków `max(t_end, t_end + lag_s)`). Każde wyjście `PipelineOutput` udostępnia telemetrię **`PipelineHealth`** (dropy, sortowanie niemonotonicznych paczek, detekcja skoku zegara `> 0,5 s`, luki IMU). Dla mniejszego sensora **Prophesee GenX320 (`320×320`)** profil [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json) spina konfigurację live z JSON i geometrycznie przeskalowuje progi oraz wariancje Kalmana (`n_target=20000`, `blur=2`, `min_cells=6`, `joint_min_imo_cells=40`, `merge_gap=1`, `track_instant_events=1200`, `track_max_dist=24 px`, `gate_max_dist=18 px`, `gate_cover_dist_px=24 px`, `track_noise_scale=0,5`, `threads=4`).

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
- **Uzasadnienie eksperymentalne (optimum Pareto `dt_min = 15 ms`):** krótsze `dt_min = 10 ms` w gęstym tle (`scene13_01`, `~6 Mev/s`) zamykało okno zbyt wcześnie — wolny IMO przesuwał się o `< 1,5 px` i ginął (`F1 = 17,1%`). Z kolei stałe `40 ms` gromadziło w szybkim ruchu ponad `220 000` zdarzeń (długie smugi paralaksy i nieliniowość ruchu). Próg `15 ms` podniósł `scene13_01` do `24,1% F1`, jednocześnie dając globalne maksimum na `MOVING 7`: **`F1 = 60,28%`** vs **`50,66%`** dla stałych `40 ms` (`+9,6 pp` F1 i `−41%` FPR).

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

#### Blok 9 — Hybrydowa bramka stacjonarności Visual-Inertial ZUPT
Rozwiązuje naraz dwa przeciwstawne zagrożenia fizyczne: (a) ***object hijacking*** w spoczynku (gdy tło nie emituje zdarzeń i estymator FOE uznałby duży IMO za ruch kamery, wycinając go), oraz (b) **ślepotę czystego IMU na ruch jednostajny prostoliniowy** ($\mathbf{v} = \text{const} \implies \boldsymbol{\omega} \approx 0,\; \dot{\mathbf{v}} = 0$ z I zasady Newtona).

1. **Warunek inercyjny IMU** w oknie $\pm 100\text{ ms}$ wokół $t_c$:
   $$\text{imu\_stat} \iff \Big(\overline{\|\boldsymbol{\omega}_{\text{cam}}\|} < 0{,}04\text{ rad/s}\Big) \;\land\; \Big(\sigma(\|\mathbf{a}_{\text{raw}}\|) < 0{,}07\text{ m/s}^2\Big)$$
2. **Wizualne nadpisanie dla ruchu jednostajnego (`visual_motion_overrides_zupt`):** jeśli `imu_stat == true`, weryfikujemy wynik Przebiegu 1 estymacji FOE (w trybie wielowątkowym wyliczany bez narzutu). Bramka ZUPT zostaje nadpisana, gdy cała scena i jej brzegi wykazują silny, globalnie spójny przepływ:
   $$\text{override} \iff \text{foe.valid} \;\land\; (\text{tile\_cov} \ge 0{,}72) \;\land\; (\text{border\_cov} \ge 0{,}625) \;\land\; (\text{inlier} \ge 0{,}80) \;\land\; (\text{med\_grad\_t} \ge 0{,}022)$$
3. Gdy `stationary = imu_stat && !override == true`: następuje **bypass Modułu II** (przepuszczenie wszystkich kandydatów M1) oraz **reset stanu wygładzania FOE na $S^2$**. Na wszystkich **7/7 statycznych sekwencjach EVIMO2** (3 DEV + 4 Hold-Out) mechanizm uzyskał **`0,0%` fałszywych nadpisań**.

#### Bloki 10–11 — Znormalizowane SAE ON/OFF (`320×240`) i filtr płaskości Sobel `3×3` + Hesjan
1. **Znormalizowana powierzchnia czasu zdarzeń (SAE)** w pół-rozdzielczości (`320×240` dla VGA), osobno dla kanałów `ON` i `OFF`, z znormalizowaną konwolucją `2× BoxBlur(r=2)`:
   $$T_{\text{norm}}^\pm(x, y) = \frac{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} \frac{t_i - t_c}{\text{wlen}}\right)}{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} 1\right)} \in [-0{,}5;\; +0{,}5], \qquad \text{valid} \iff \text{cnt}_s \ge \max(\overline{\text{cnt}_s},\; 0{,}5)$$
   Dzielenie przez `wlen` czyni gradient $\nabla T_{\text{norm}}$ **bezwymiarowym i niezmienniczym względem długości okna adaptacyjnego (`15–40 ms`)**.
2. **Ekstrakcja przepływu normalnego** (siatka `stride = 4` dla FOE, pełna gęstość na maskach klastrów):
   - Pełne wsparcie `3×3` (wszystkie 9 sąsiadów musi być `valid`, co odcina artefakty na brzegach okluzji).
   - Izotropowy operator Sobela `3×3` (unormowany przez $1/8$) dający kierunek normalny $\mathbf{n} = \nabla T / \|\nabla T\| \parallel \mathbf{v}_\perp$ przy warunku $\|\nabla T\| > 0{,}0125$.
   - **Kryterium planarności (norma Frobeniusa Hesjanu):** odrzuca narożniki, skrzyżowania krawędzi i punkty siodłowe:
     $$\|H_T\|_F = \sqrt{T_{xx}^2 + 2T_{xy}^2 + T_{yy}^2} \;\le\; \kappa \cdot \|\nabla T\|$$
     gdzie **$\kappa = 0{,}5$** w estymacji FOE (tylko płaskie zbocza krawędzi) oraz **$\kappa = 1{,}0$** przy ocenie klastrów (większa gęstość na małych IMO).

#### Blok 12 — Autonomiczny estymator FOE $\hat{\mathbf{v}} \in S^2$, wygładzanie SLERP i `BackgroundFlowStats`
Dla punktu statycznego tła o znormalizowanych współrzędnych $x = (u-c_x)/f_x$, $y = (v-c_y)/f_y$ i translacji $\mathbf{v}_{\text{cam}} = (v_x, v_y, v_z)$ jednostkowy kierunek epipolarny ucieczki od FOE $\mathbf{u}_{\text{epi}}(u, v; \hat{\mathbf{v}}) \propto (f_x(-v_x + x v_z),\; f_y(-v_y + y v_z))$ nie zależy od $Z > 0$. Z **prawa cheiralności** dla krawędzi tła $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} = \cos\alpha_i \ge 0$ (dla izotropowych krawędzi $\mathbb{E}[\cos\alpha] = 2/\pi \approx 0{,}6366$, $\sigma \approx 0{,}3077$).

1. **Równoważenie przestrzenne (`8×6 = 48` makrokafelków):** $w_{\text{base},i} = 1 / N_{\text{tile}(i)}$ — nawet bardzo gęsty bliski IMO obejmujący kilka kafelków ma ograniczony udział w funkcji celu i nie porywa FOE.
2. **Globalny skan na sferze Fibonacciego (`320` kierunków na $S^2$ + 321. prior czasowy $\mathbf{v}_{\text{pred}}$):** eliminacja minimów lokalnych przez maksymalizację asymetrycznego potencjału cheiralnego:
   $$\Phi(d_i) = \begin{cases} d_i, & d_i \ge 0 \\ 2 \cdot \max(d_i,\; -0{,}5), & d_i < 0 \end{cases}, \qquad J(\hat{\mathbf{v}}) = \sum_i w_i\,\Phi\big(\mathbf{n}_i \cdot \mathbf{u}_{\text{epi},i}(\hat{\mathbf{v}})\big)$$
3. **Dostrojenie styczne na $S^2$:** 3-krokowy *pattern search* $3\times 3$ w lokalnej bazie ortonormalnej $(\mathbf{t}_1, \mathbf{t}_2)$ (krok początkowy `0,12 rad`, kurczenie `×0,45` $\to$ precyzja `< 1,4°`).
4. **Cauchy-IRLS ze strefą martwą (`2` iteracje):** tłumi outliery pochodzące od dużych IMO, nie karząc krawędzi tła leżących tuż przy brzegu stożka cheiralności ($d_i \in [-0{,}25;\; 0]$):
   $$r_i = \frac{1}{1 + \left(\frac{\max(0,\; -d_i - 0{,}25)}{0{,}35}\right)^2}, \qquad w_{\text{IRLS},i} = w_{\text{base},i} \cdot r_i$$
   Zbieżność przedwczesna przy zmianie kąta $< 0{,}1^\circ$.
5. **Bezstronna wiarygodność i bramka obserwowalności translacji (W3):** odsetek inlierów `inlier_frac` liczony jest **wyłącznie na pierwotnych wagach `w_base`** (nigdy na `w_irls`, które tłumi outliery). Estymacja jest uznawana za wiarygodną wtedy i tylko wtedy, gdy:
   $$\text{tile\_cov} \ge 0{,}50 \;\land\; \text{border\_cov} \ge 0{,}35 \;\land\; \text{med\_grad\_t} \ge 0{,}015 \;\land\; \text{inlier\_frac} \ge 0{,}72$$
   Bramka `border_cov` (24 zewnętrzne kafelki) + `med_grad_t` odcina scentrowane IMO podczas czystej rotacji oraz globalne płaskie migotanie.
6. **Czasowe wygładzanie FOE na $S^2$ z kompensacją rotacji IMU (`FoeTemporalSmoother`):** poprzedni wektor $\mathbf{v}_{\text{smooth,prev}}$ jest najpierw obracany do bieżącego układu kamery ($\mathbf{v}_{\text{pred}} = \text{norm}(\Delta R \cdot \mathbf{v}_{\text{smooth,prev}})$), a następnie łączony geodezyjną interpolacją $\text{SLERP}_{S^2}$ z adaptacyjnym $\alpha = 1 - (1 - \alpha_{\text{base}})^{\Delta t / 0{,}040}$ ($\alpha_{\text{base}} \in [0{,}35;\; 0{,}75]$ rosnące z `inlier_frac`). Przy nagłym zwrocie $> 55^\circ$ lub ZUPT następuje natychmiastowy reset; **`max_coast_windows = 0`** (brak „dryfowania” FOE na nieważnych oknach).
7. **Estymacja rozkładu tła bieżącego okna (`BackgroundFlowStats`):** pomiar niepewności kątowej FOE $\delta_{\text{FOE}} = 5^\circ + 10^\circ(1-\text{conf}) \in [5^\circ, 15^\circ]$, średniej $\mu_{\text{bg}} \in [0{,}45;\; 0{,}78]$, rozrzutu $\sigma_{\text{bg}} \in [0{,}18;\; 0{,}42]$ oraz szumowego odsetka naruszeń $p_{\text{bg}} \in [0{,}02;\; 0{,}22]$.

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

#### Blok 14 — Post-M2 Konsolidacja fragmentów + Centroid ważony zdarzeniami + IMU-CMC
1. **Konsolidacja bez dodawania pikseli tła (`consolidate_imo_clusters`, `merge_gap_cells = 2`):** tymczasowa maska `dilate(imo_mask, 2)` służy wyłącznie do uruchomienia CCL, po czym scalone identyfikatory rzutowane są z powrotem **wyłącznie na pierwotne komórki `imo_mask`**. Jednolity obiekt z krawędzią natarcia i spływu odzyskuje pojedyncze ID (`fragmentacja 1,52 → 1,04`, liczba unikalnych ID trackera spada o **`−57%`**, `248 → 106`). Flagi propagują się bezpiecznie: `strong` przez `OR`, `rescued` przez `AND`.
2. **Centroid ważony zdarzeniami (`min_events = 10`):** zamiast niestabilnego geometrycznego środka bboxa wyliczany jest środek masy zdarzeń $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz ciasny prostokąt obrysowy (min. `4×4 px`).
3. **IMU-CMC między oknami:** całkowany jest względny obrót $\Delta R = R_{wc}(t_{\text{curr}})^T R_{wc}(t_{\text{prev}})$ (krok `2 ms`), którym przed asocjacją obracane są promienie predykowanych centroidów aktywnych ścieżek ($\mathbf{r}' = \Delta R \cdot \mathbf{r}$).

#### Blok 15 — Blokowo-rozsprzęgnięty 6-stanowy Filtr Kalmana + Algorytm Węgierski $O(M^3)$
1. **Wektor stanu 6D w czasie ciągłym $\Delta t$:**
   $$\mathbf{x} = \begin{bmatrix} c_x & v_x & c_y & v_y & w & h \end{bmatrix}^T, \qquad \mathbf{z} = \begin{bmatrix} \bar{x}_{\text{ev}} & \bar{y}_{\text{ev}} & w_{\text{det}} & h_{\text{det}} \end{bmatrix}^T$$
   W przeciwieństwie do klasycznego RGB SORT rozmiary $w, h$ **nie mają pochodnych $\dot{w}, \dot{h}$** (model *random walk* zapobiega „oddychaniu” i eksplozji ramek przy skokowej zmianie krawędzi DVS). Ponieważ macierze $F, H, Q, R, P_0$ są ściśle blokowo-diagonalne (`2×2`, `2×2`, `1×1`, `1×1`), filtr rozsprzęga się na 4 niezależne bloki — **matematycznie w 100% równoważne pełnemu 6×6 KF**, lecz bez odwracania macierzy $4\times 4$ (innowacje są skalarami). Szum procesu skalowany jest rzeczywistym krokiem adaptacyjnym $\Delta t_n = \max(\Delta t / 0{,}033,\; 0{,}25)$ (`q_pos = 4·dt_n`, `q_vel = 4000·dt_n`, `q_sz = 6·dt_n`, `r_pos = 9,0`, `r_sz = 16,0`, $\sigma_{v0} = 200\text{ px/s}$, reset po luce `> 0,25 s`).
2. **Globalnie optymalna asocjacja (Kuhn–Munkres $O(M^3)$):** napisana od zera w C++17 i NumPy (bez SciPy), z bramką dopuszczalności `IoU >= 0,15 ∨ dist <= 48 px` i kosztem hybrydowym:
   $$C_{t,d} = 0{,}7\,(1 - \text{IoU}_{t,d}) + 0{,}3\,\min\!\left(\frac{\text{dist}_{t,d}}{48{,}0},\; 1{,}0\right)$$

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
| **2** | **Online ZERO-GT Auto-Sync IMU–DVS metodą MAP-CMax + bezpieczny rozruch `auto_gyro_bias_online`** | Zastosowanie dwukanałowej wariancji IWE do estymacji opóźnienia czasowego IMU–DVS: selekcja 12 okien wg informacji Fishera ($\lVert\dot{\boldsymbol{\omega}}\rVert\ge 2{,}5\text{ rad/s}^2$), normalizacja i agregacja medianowa (odporność na IMO), prior MAP wokół $d_0$, coarse→fine→parabola, dwie bramki fallback + autokalibracja `gyro_bias` z początkowego spoczynku bez kolizji z `auto_lag_online`. | [`rotcomp.py`](../python/evimo2/rotcomp.py), [`rotcomp.hpp`](../cpp/include/rotcomp.hpp), [`calibration.hpp`](../cpp/include/calibration.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp) | Jednorazowo `180–240 ms` na starcie, `0 ms` w runtime; zero zależności od Vicona (`+0,1..+0,3 pp` w Blind Hold-Out 100% ZERO-GT cal). |
| **3** | **Hybrydowa bramka Visual-Inertial ZUPT** | Połączenie bramki inercyjnej IMU z wizualnym nadpisaniem pełnokadrowo-brzegowej spójności przepływu (`tile_cov >= 0,72`, `border_cov >= 0,625`, `inlier >= 0,80`, `med_grad_t >= 0,022`). Eliminuje fizyczną ślepotę czystego akcelerometru na jazdę ze stałą prędkością ($\mathbf{v}=\text{const}$) przy zachowaniu ochrony przed *object hijacking*. | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | `0,0%` fałszywych nadpisań na `7/7` statycznych EVIMO2; deterministyczne wykrycie ruchu bocznego `v/Z >= 0,25 s⁻¹` (`błąd FOE 0,3°–3,0°`). |
| **4** | **Znormalizowane ON/OFF SAE (`320×240`) + filtr płaskości Sobel `3×3` + norma Frobeniusa Hesjanu** | Normalizacja czasu $T_{\text{norm}}^\pm = (t - t_c)/\text{wlen}$ (niezmienniczość względem zmiennego `wlen` okien adaptacyjnych) oraz lekkie, bezwymiarowe kryterium planarności $\lVert H_T\rVert_F \le \kappa\lVert\nabla T\rVert$ ($\kappa=0{,}5 / 1{,}0$) z pełnym wsparciem `3×3` pod CPU/ARM. *(Ważne: to autorska aproksymacja dopasowania płaszczyzny Benosmana 2014 — NIE pochodzi z Ren ECCV 2024.)* | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | W pełni deterministyczna ekstrakcja Normal Flow w `~2–3 ms` na RPi 5 bez sieci neuronowej i bez dopasowania najmniejszych kwadratów 3D. |
| **5** | **Kompozycja autonomicznego solvera FOE na $S^2$ z 2-przebiegowym JointSeg** | Złożenie w jeden deterministyczny solver: równoważenia `48` makrokafelków, 320-pkt skanu Fibonacciego z asymetryczną $\Phi(d)$, dostrojenia stycznego, 2-iteracyjnego **Cauchy-IRLS ze strefą martwą `0,25`**, bezstronnej wiarygodności na `w_base` + bramki obserwowalności W3 (`border_cov`, `med_grad_t`), rotacyjnie kompensowanego **SLERP na $S^2$** z resetem `55°` oraz 2. przebiegu po wycięciu silnych nie-ratowanych IMO. | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | Błąd FOE spada z `62,5° → 0,1°` przy IMO zajmującym `38%` kadru; osiąga `97,1%` (DEV-10) i `99,5%` (Hold-Out) F1 prawdziwej 1:1 wyroczni Vicona! |
| **6** | **Cheiralność po dokładnej masce klastra + sferyczna strefa niepewności FOE + adaptacyjne progi Z-testu** | Zbieranie wektorów wyłącznie na dokładnej masce komórek `lab == cid` (nie z bboxa), sferyczna strefa niepewności ($\sin\Delta\phi_i$, waga $\cos\Delta\phi_i$, lokalny margines) oraz adaptacyjne progi $\tau_{\text{dot}}, \tau_{\text{viol}}$ skalibrowane do zmierzonego `BackgroundFlowStats` z korektą korelacji przestrzennej (`corr_cell_size = 8,0`). | [`epipolar.py`](../python/evimo2/epipolar.py), [`epipolar.hpp`](../cpp/include/epipolar.hpp) | Redukcja FPR z `27,4% → 5,99%` na `MOVING 7` (i `21,2% → 3,5%` na `Hold-Out MOV-5`) przy zachowaniu wysokiego Recall. |
| **7** | **Ekskluzywna pętla zwrotna 1-do-1 `M3 → M2` (Track-Assisted Epipolar Gating)** | Niemutująca predykcja potwierdzonych ścieżek z IMU-CMC zasilająca Moduł II z **5 twardymi bezpiecznikami przeciw *lock-in* na tle** (`epipolar_hits >= 2/3`, `consec_rescues < 2`, `area_ratio <= 2,5`, `<= 25%` FOV, brak zwrotnego zaliczania trafień i brak wejścia do JointSeg). | [`epipolar.hpp`](../cpp/include/epipolar.hpp), [`tracker.hpp`](../cpp/include/tracker.hpp), [`pipeline.hpp`](../cpp/include/pipeline.hpp) | Podtrzymuje ciągłość śledzenia podczas przejścia przez ślepą plamę epipolarną (np. `112` podtrzymań w pełnej `scene13_01` bez wzrostu FPR na tle). |
| **8** | **Adaptacja DVS-SORT z sekwencją `M2 → Merge → M3 → Refine`** | Kolejność architektoniczna: bezpikselowa konsolidacja `consolidate_imo_clusters` po M2 (`−57%` ID, `1,52 → 1,04` fragm.), 6-stanowy KF w czasie ciągłym $\Delta t$ (random walk dla $w, h$, bez inwersji $4\times 4$), centroid ważony zdarzeniami, **IMU-CMC z żyroskopu** oraz ROI-bounded `refine_confirmed_mask` dopiero po potwierdzeniu M3. | [`tracker.py`](../python/evimo2/tracker.py), [`tracker.hpp`](../cpp/include/tracker.hpp), [`detector.hpp`](../cpp/include/detector.hpp) | `+6,1..+9,2 pp` fIoU i `+5,5 pp` F1 z `refine` bez sklejania tła; spójne ID ścieżek przy gwałtownych obrotach kamery. |
| **9** | **Dwusilnikowa architektura bitowo identyczna (Python $\leftrightarrow$ C++17 STL) + optymalizacja pod hierarchię pamięci ARM64 / RPi 5** | Zero zewnętrznych bibliotek w C++, klasa strumieniowa `ImoPipeline`, autorska pula wątków [`PersistentThreadPool`](../cpp/include/thread_pool.hpp) z adaptacyjnym spinem na `steady_clock` i protokołem Dekkera, fuzja L1D *in-place* `double_box_blur` (`3,5×` mniej ruchu LPDDR4X), fuzja `combine + 38 KB uint16_t cell_mask` bez pełnoklatkowego `D`, 16 B `UndistortLUT::Bearing2D` i współdzielony `NormalFlowCache`. | [`cpp/include/`](../cpp/include/), [`cpp/tests/test_numerics.cpp`](../cpp/tests/test_numerics.cpp) | `0` różnic bitowych (`Python == C++ 1T == 2T == 4T`); realny czas rzeczywisty na fizycznym **RPi 5** w pełnym VGA (`1,20×–1,92× RT`, `6,88 Mev/s`). |

---

### 4.2. Mechanizmy zainspirowane artykułami State-of-the-Art (SOTA)

| Praca naukowa (SOTA) | Rola w literaturze / co nas zainspirowało | Czym nasza implementacja istotnie się różni (adaptacja / przeprojektowanie) |
|---|---|---|
| **Falanga, Kleber & Scaramuzza**, *Dynamic obstacle avoidance for fast and agile autonomous quadrotors*, **Science Robotics 2020** | **Najbliższy pierwowzór architektoniczny dla Modułów I i III:** fuzja DVS + IMU (de-rotacja żyroskopem), progowanie residuum czasowego po de-rotacji, klastrowanie oraz śledzenie filtrem Kalmana do unikania przeszkód w locie. | Rozszerzamy tę bazę o dwukanałową niespójność połówek ON/OFF $D_{\text{pol}}$ (zamiast obrazu średniego znacznika czasu), online Auto-Sync MAP-CMax, kompletny **Moduł II (autonomiczna filtracja paralaksy 6-DoF bez głębi)** oraz pętlę `M3 → M2`. |
| **Fermüller & Aloimonos**, *Qualitative Egomotion*, **IJCV 1995** | **Właściwy fundament matematyczny Modułu II:** twierdzenie, że kierunek translacji kamery (FOE) można wyznaczyć bezpośrednio ze **wzorców znaków przepływu normalnego** (biliniowość / półpłaszczyzny cheiralne przy dodatniej głębi $Z > 0$), bez odtwarzania pełnego przepływu optycznego. | Przekładamy teorię jakościowego egomotion na szybki, odporny solver na $S^2$ dla zdarzeniowych SAE ON/OFF z 48 kafelkami, deadzone Cauchy-IRLS, SLERP z IMU, bramką obserwowalności W3 i adaptacyjnymi testami hipotezy dla segmentacji IMO. |
| **Benosman et al.**, *Event-Based Visual Flow*, **IEEE TNNLS 2014** | Koncepcja powierzchni aktywnych zdarzeń (**SAE**) oraz wyznaczania przepływu normalnego jako gradientu lokalnej płaszczyzny dopasowanej do powierzchni czasu zdarzeń. | Zamiast kosztownego dopasowania płaszczyzny metodą najmniejszych kwadratów per zdarzenie stosujemy znormalizowane SAE w pół-rozdzielczości (`320×240`) z `2× BoxBlur` i autorskim filtrem płaskości Sobel `3×3` + norma Frobeniusa Hesjanu (w pełni wektoryzowalne na CPU/ARM). |
| **Gallego et al.**, *A Unifying Contrast Maximization Framework for Event Cameras* (**CVPR 2018**) & *Event-Based Vision: A Survey* (**IEEE TPAMI 2022**) | Paradygmat **Contrast Maximization (CMax)** — wariancja obrazu zde-rotowanych zdarzeń (IWE) jako miara ostrości dopasowania ruchu; rola rozdzielania polaryzacji ON/OFF i kontekst okienkowania strumienia zdarzeń. | Nie optymalizujemy iteracyjnie wieloparametrowego pola ruchu tła w każdym oknie (co w CMax/EMSGC/VCMax jest wolne lub psuje się przy paralaksie); używamy **CMax jednorazowo w Auto-Sync** do kalibracji opóźnienia IMU–DVS (w wersji 1D ON/OFF MAP z selekcją Fishera). |
| **Gehrig et al.**, *Video to Events / Event Representation*, **IJCV 2020** (oraz literatura adaptacyjnego cięcia strumienia) | Motywacja przejścia ze stałych okien czasowych na **okna o stałej liczbie zdarzeń** dla stabilizacji ilości informacji przy zmiennej dynamice sceny. | Wprowadzamy twarde ograniczenie z obu stron (**Bounded Adaptive Dual-Trigger** `15–40 ms`, `N_target=60k`, `N_min=5k`) oraz wyznaczamy na krzywej Pareto `dt_min = 15 ms` z adaptacją promienia rozmycia `r=2` poniżej `25 ms`. |
| **Mitrokhin et al.**, *Event-Based Moving Object Detection and Tracking (EV-IMO)*, **IROS 2018** | Idea segmentacji IMO jako residuum czasowego po kompensacji ruchu kamery oraz sformułowanie problemu i zbioru EV-IMO. | Rezygnujemy z estymacji ego-motion z samego obrazu na rzecz dokładnej de-rotacji $SO(3)$ z IMU + autonomicznej cheiralności FOE na EVIMO2v2 VGA. |
| **Ren et al.**, *Motion and Structure from Event-based Normal Flow*, **ECCV 2024** | Współczesne potwierdzenie i motywacja naukowa wykorzystania **zdarzeniowego Normal Flow** do geometrii ruchu bez wyznaczania gęstego przepływu optycznego. | *Precyzyjne sprostowanie:* nasz filtr Sobel `3×3` + Hesjan **nie** pochodzi z tej pracy (Ren et al. rozwiązują inne równania geometrii ciągłej); praca stanowi dla nas współczesny kontekst użycia Normal Flow. |
| **Hua, Yuan & Fermüller**, *Event-based Motion Segmentation using Normal Flow and IMU*, **`arXiv:2507.14500` (2025, preprint)** | **Kluczowa inspiracja dla Joint Segmentation (Pass 2)** i punkt odniesienia na podzbiorze `HUA-5`: połączenie kamery DVS + IMU, cheiralności Normal Flow oraz naprzemiennej segmentacji IMO i estymacji ruchu bez mapy głębi. *(Uwaga: w dokumentacji ściśle cytowane jako preprint arXiv, bez niepotwierdzonej afiliacji CVPR.)* | Hua et al. opierają się na **nadzorowanej sieci neuronowej `VecKM Flow` na GPU** i wieloetapowej segmentacji offline (brak czasu rzeczywistego). My zastępujemy sieć neuronową deterministycznym Sobel+Hesjan i 2-przebiegowym solverem CPU w C++17 (`12 ms` na RPi 5), jawnie kwantyfikując koszt jakościowy na `HUA-5` (`38,4%` vs `77,4%`). |
| **Bewley et al.**, *Simple Online and Realtime Tracking (SORT)* (**ICIP 2016**) & **Aharon et al.**, *BoT-SORT* (**2022**) | Lekki szkielet śledzenia *tracking-by-detection* (filtr Kalmana + algorytm węgierski + histereza narodzin/wygaszania) oraz ogólna koncepcja **CMC** (*Camera Motion Compensation*) przed asocjacją. | Zamiast wizyjnego dopasowania cech obrazu z BoT-SORT wdrażamy bezpośrednie **IMU-CMC z żyroskopu** ($\Delta R$), usuwamy pochodne $\dot{w}, \dot{h}$ (6D zamiast 7D/8D), wprowadzamy czas ciągły $\Delta t$, formę Josepha, centroid zdarzeniowy i pętlę zwrotną `M3 → M2`. |
| **Furgale et al.**, *Unified Temporal and Spatial Calibration for Multi-Sensor Systems (Kalibr)*, **IROS 2013** | Kontekst znaczenia kalibracji przesunięcia czasowego między kamerą a IMU w systemach wizyjno-inercyjnych. | Zastępujemy offline'ową optymalizację B-splajnów na wzorcu kalibracyjnym lekkim, bezwzorcowym **Auto-Sync MAP-CMax** uruchamianym na dowolnej scenie z ruchem obrotowym. |
| **Zhou et al.**, *EMSGC* (**IEEE TNNLS 2021/2023**) & **Yamaki et al.**, *VCMax* (**CVPRW 2025**, `arXiv:2504.18447`) | Bezpośredni konkurenci klasyczni (0 NN) z nurtu maksymalizacji kontrastu, zaimplementowani i uruchomieni w kontrolowanym benchmarku 1:1 na EVIMO2v2. | Pokazujemy empirycznie ograniczenia obu nurtów w czasie rzeczywistym bez głębi GT (`EMSGC`: `25,9–221,6 s/okno` i nadsegmentacja 4-DoF; `VCMax`: `34,9–38,6%` FPR bez głębi GT), uzasadniając przewagę naszego podejścia fizyczno-cheiralnego. |

---

### 4.3. Klasyczne bloki matematyczne i algorytmiczne

Następujące elementy stanowią ugruntowane, podręcznikowe narzędzia matematyczne i algorytmiczne, zaimplementowane w projekcie od zera w czystym C++17 STL (bez bibliotek zewnętrznych):

- Model dystorsji soczewki **Browna–Conrady'ego (RadTan)** i jego iteracyjne odwracanie metodą punktu stałego.
- Algebra grupy Liego **$SO(3)$** i macierzowy/wektorowy **wzór Rodriguesa** (z rozwinięciem Taylora 4. rzędu).
- Rozwiązanie problemu Wahby / **algorytm Kabscha (SVD)** do wyznaczania macierzy ekstrinsyków $R_{\text{imu}\to\text{cam}}$.
- **Akumulacja biliniowa**, dwukrotny **Box Blur 2D**, **operator Sobela `3×3`**, **8-spójne CCL** oraz klasyczne operacje morfologiczne (`dilate`, `close`, 4-spójne `fill_holes`).
- Jednorodna siatka punktów na sferze metodą **spirali Fibonacciego** oraz **interpolacja sferyczna SLERP** na $S^2$.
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
4. **Deterministyczna 4-rdzeniowa pula wątków [`PersistentThreadPool`](../cpp/include/thread_pool.hpp) + współdzielony `NormalFlowCache`:** czysty C++17 STL bez OpenMP/TBB, zero alokacji per wywołanie, ograniczone zegarem `steady_clock` aktywne oczekiwanie (`~250 µs` z wykrywaniem wywłaszczenia OS i `0%` CPU w spoczynku), protokół Dekkera `seq_cst` oraz `InWorkerGuard`. Równolegle wykonywane są: `undistort`, `warp`, 4-kanałowy `residual_map`, przypisanie etykiet zdarzeniom, 4-strefowy rozrzut `SAE ON/OFF`, 320-pkt skan Fibonacciego, strojenie styczne, Cauchy-IRLS/`bg_stats` (z uporządkowaną redukcją `0 ULP`), współdzielona między Pass 1 i Pass 2 prekalkulacja `NormalFlowCache` na unii komórek klastrów oraz dynamiczny *work-stealing* klastrów.

---

## 6. Fizyczna walidacja sprzętowa na Raspberry Pi 5 (ARM64 Cortex-A76)

Pomiar wykonany bezpośrednio na fizycznym **Raspberry Pi 5** (`4× ARM Cortex-A76 2,4 GHz`, Active Cooler, `-DCMAKE_BUILD_TYPE=Release -DEVIMO2_NATIVE_ARCH=ON`) na **4 pełnych sekwencjach EVIMO2v2 (`--max-windows 0`, pełne VGA `640×480`, łącznie `882` okna po warmupie, `69 205 047` zdarzeń, `15,61 s` ciągłego materiału)**:

| Pełna sekwencja (`640×480` VGA) | Okien / Zdarzeń | `1T` [ms] (RT) | `2T` [ms] (RT) | **`4T` średnia** | **`4T` p50 / p95 / max** | **`4T` RT factor** | **`4T` Przepustowość** | Okna `≤ wlen` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scene13_00` (`1,56 s`) | `78` / `5,02 M` | 19,53 (1,03×) | 13,56 (1,48×) | **11,79 ms** | 11,62 / 13,87 / 14,50 ms | **1,70× RT** | 5,46 Mev/s | `78/78` (`100,0%`) |
| `scene14_03` (`5,42 s`) | `244` / `16,41 M` | 20,29 (1,10×) | 13,69 (1,62×) | **11,57 ms** | 11,89 / 15,28 / 16,76 ms | **1,92× RT** | 5,81 Mev/s | `223/244` (`91,4%`) |
| `scene13_05` (`2,18 s`) | `133` / `10,85 M` | 22,12 (0,74×) | 15,18 (1,08×) | **12,79 ms** | 12,05 / 16,03 / 17,03 ms | **1,28× RT** | 6,38 Mev/s | `109/133` (`82,0%`) |
| `scene13_01` (`6,45 s`, najcięższa) | `427` / `36,92 M` | 22,36 (0,67×) | 15,06 (1,00×) | **12,57 ms** | 12,33 / 15,09 / 20,69 ms | **1,20× RT** | **6,88 Mev/s** | `400/427` (`93,7%`) |
| **Łącznie (`15,61 s`)** | **`882` / `69,21 M`** | **21,48 ms** | **14,57 ms** | **12,26 ms** | — | **`1,44×` RT** (`10,81 s`) | **6,40 Mev/s** | **`810/882` (`91,8%`)** |

- **Rozbicie etapów w `4T` na najcięższej `scene13_01` (`12,57 ms`):** `undistort 2,09 ms` + `warp 0,75 ms` + `detect 5,47 ms` + `epipolar 3,17 ms` + `track 1,09 ms`.
- **Stabilność i determinizm:** temperatura po ciągłym obciążeniu `45,0°C → 56,0°C`, **`throttled=0x0`** na każdym punkcie kontrolnym, **`1T == 2T == 4T`** z `0` różnic bitowych na wszystkich `882` oknach.
- **Odniesienie PC x86 (`i5-13500H`, `4T`):** na tych samych 4 sekwencjach **`4,67–7,01 ms/okno`** (**`2,14×–7,20× RT`**, do **`15,24 Mev/s`**).
- **Zapas pod GenX320 (`320×320`):** matryca ma `3×` mniej pikseli niż VGA, więc zapas czasu na RPi 5 (`threads=4`) na warstwę sterownika MIPI CSI-2, IMU i logikę sterowania robotem jest wielokrotny.

![Benchmark sprzętowy na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png)

---

## 7. Rzetelna analiza ograniczeń, słabych stron i otwartych wyzwań

Pełna wartość naukowa i inżynierska systemu wymaga jawnego wskazania granic jego stosowalności — zarówno fundamentalnych (wynikających z fizyki i geometrii), jak i empirycznych oraz wdrożeniowych:

1. **Fundamentalna ślepa plama epipolarna (*epipolar blind spot*, brak głębi $Z$):**  
   Jeśli niezależny obiekt porusza się dokładnie wzdłuż linii epipolarnej wychodzącej z FOE i zgodnie ze zwrotem paralaksy tła, to przy braku pomiaru głębi 3D jego przepływ optyczny jest **matematycznie nieodróżnialny** od bliższej przeszkody statycznej (klasyczna niejednoznaczność $v_{\text{obj}} \leftrightarrow 1/Z$). Pętla zwrotna `M3 → M2` pozwala utrzymać *już wcześniej śledzony* obiekt przez maksymalnie `2` kolejne okna przejścia przez taką konfigurację, ale system **nie może zainicjować od zera** detekcji obiektu poruszającego się od początku czysto radialnie. Pełne zniesienie tej granicy wymagałoby informacji o głębi (stereo DVS, RGB-D lub LiDAR).

2. **Rzeczywisty charakter działania Modułu II przy słabej translacji:**  
   Na sekwencjach o dominującej rotacji (`scene14_04`, `scene14_05`) autonomiczny estymator FOE ma błąd kierunkowy rzędu `10–15°` (2D), a mimo to osiąga F1 niemal równe 1:1 wyroczni Oracle GT FOE. Dzieje się tak dlatego, że test cheiralności operuje na półpłaszczyznach $180^\circ$, a przy słabej translacji solver na $S^2$ dopasowuje **dominujący globalny przepływ resztkowy tła** (wypadkową małej translacji i drobnych błędów de-rotacji), nie zaś zawsze precyzyjną geometryczną paralaksę 3D. Bramka obserwowalności W3 (`border_cov >= 0,35`, `med_grad_t >= 0,015`) odcina wprawdzie scentrowane IMO w czystej rotacji i płaskie migotanie, lecz nie mierzy bezpośrednio normy $\|\mathbf{v}_{\text{cam}}\|$ w metrach na sekundę.

3. **Parametryczna koperta pracy Visual-Inertial ZUPT w ruchu jednostajnym ($\mathbf{v}=\text{const}$):**  
   Badanie parametryczne ([`physical_validation_gaps.json`](../results/v2_epipolar_foe/sota_eval/physical_validation_gaps.json): 4 poziomy tekstury × 2 kierunki × 5 prędkości $v/Z \in [0{,}05;\, 0{,}60]\text{ s}^{-1}$) wykazało precyzyjne granice wizualnego nadpisania ZUPT:
   - **Ruch boczny (`lateral_X`):** przy bardzo wolnej translacji ($v/Z \le 0{,}125\text{ s}^{-1}$, przesunięcie `< 2,5 px` w `40 ms`) przepływ tła leży poniżej progu gradientu SAE; dla **`v/Z >= 0,25 s⁻¹`** (np. `v >= 0,5 m/s` przy `Z = 2 m`) nadpisanie załącza się deterministycznie w pełnym otoczeniu i przy gładkiej podłodze (`błąd FOE 0,29°–3,0°`). Natomiast przy **ubogich w teksturę brzegach kadru** (`half_border_60pct`: `bCov = 0,42`; `center_only`: `bCov = 0,00`) bramka świadomie pozostaje w ZUPT — jest to bezpośredni kompromis gwarantujący `0,0%` fałszywych nadpisań na `7/7` scen statycznych.
   - **Ruch czysto na wprost (`forward_Z`):** ekspansja radialna ma zerowy przepływ w centrum wokół FOE; przy $v/Z = 0{,}60\text{ s}^{-1}$ solver dokładnie wyznacza FOE (`bCov = 1,00`, błąd `1,86°`), lecz `tile_cov = 0,69` jest minimalnie poniżej konserwatywnego progu `0,72`. Na idealnie gładkim podłożu bez drgań IMU próg nadpisania w ruchu czysto na wprost jest więc ostrzejszy niż w ruchu bocznym (na fizycznym robocie kołowym dodatkowym sygnałem pozostają wibracje akcelerometru — do weryfikacji sprzętowej).

4. **Wolne obiekty IMO w skrajnie gęstym teksturowanym tle:**  
   W sekwencji `scene13_01` (`~6 Mev/s` z gęstej ściany) tryb `adaptive 15 ms` zamyka okna na limicie `15 ms`, przez co wolniejszy obiekt przemieszcza się tylko o `~2 px` i daje niższe F1 (`24,1%`) niż stałe `40 ms` (`35,8%`). Analogicznie w ślepym Hold-Out czułość na wolne obiekty (`SlowRec`, $0{,}05 < v \le 0{,}30\text{ m/s}$) w ruchu kamery spada do `22,7%` (fundamentalnie trudne bez głębi i w krótkim oknie czasowym).

5. **Ekstremalna nierównowaga klas i puste klatki (`P = 0`):**  
   W `scene14_00` (Blind Hold-Out) stosunek zdarzeń pozytywnych do tła wynosi **`0,08%` (`1 : 1 300`)**, a `429/477` okien jest całkowicie pustych. Nawet przy 25-krotnej redukcji FPR (`59,6% → 2,4%`, błąd 2D FOE `7,7°`) pojedyncze rezydualne fałszywe alarmy dominują precyzję (`F1 = 1,0%`, identycznie jak 1:1 Oracle `1,7%`). W `MOVING 5` na pustych klatkach `P = 0` średni `EmpFPR` wynosi `4,2%` (`24,8%` klatek całkowicie wolnych od FA).

6. **Podwyższony procentowy `FPR` w spoczynku (`STATIC ZUPT`) i nieoznakowane zakłócenia EVIMO2:**  
   Dla `τ = 0,30` na statycznych sekwencjach `STATIC 3` (`scene6_03`, `scene13_00`, `scene15_05`) procentowy `FPR` sięga `31,6%` (wyżej niż `VCMax`: `14,8–16,6%` i `EMSGC oracle`: `15,5%`), a na pustych klatkach `STAT-4` `EmpFPR = 13,9%`. Wynika to z trzech czynników: (a) w spoczynku tło prawie nie emituje zdarzeń (`N_neg = 25–28%`, mały mianownik podbija procent przy wysokiej precyzji `> 80%` i `fIoU = 87,0%`), (b) w EVIMO2 ręce operatora nie są etykietowane w maskach GT Vicona, oraz (c) migotania oświetlenia sieciowego `100 Hz`. Na docelowym sensorze GenX320 problem migotania ogranicza sprzętowy filtr anty-flicker (**AFK**) w matrycy; alternatywą programową jest wyższy próg `τ = 0,50` (kosztem Recall).

7. **Świadoma luka jakościowa do nadzorowanych sieci neuronowych na GPU oraz minimalna skala obiektu:**  
   Na podzbiorze `HUA-5` (surowe `fIoU d=0`) nasz potok osiąga **`38,4%`** (najlepiej spośród szybkich metod klasycznych CPU, w paśmie `25,9–39,7%`), ale wyraźnie ustępuje nadzorowanej sieci gęstego przepływu **`VecKM Flow` na GPU** z pracy Hua et al. (`77,4%`, brak czasu rzeczywistego). Jest to świadomy kompromis „0 NN + pełna interpretowalność + `12 ms` na RPi 5 CPU”. Ponadto dyskretyzacja `4×4 px` z `min_cells = 8` (`6` na GenX320) oznacza, że obiekty mniejsze niż `~128 px²` na VGA (lub silnie rozproszone bez spójnej krawędzi) są odrzucane jako szum.

8. **Interpretacja Auto-Sync MAP-CMax i brak kalibracji online ekstrinsyków:**  
   W EVIMO2 wyznaczone przez Auto-Sync $d_{\text{sync}}$ jest systematycznie o `4–10 ms` bardziej ujemne niż offset względem Vicona. Należy je rygorystycznie traktować jako **efektywne opóźnienie maksymalizujące ostrość kompensacji IWE** (obejmujące offset zegarów oraz opóźnienia toru żyroskopu i fotoreceptora), bez stawiania niezweryfikowanej tezy o izolowanym pomiarze latencji pikseli. Parametry wewnętrzne kamery (`intrinsics`) i rotacja montażowa `R_imu2cam` wymagają jednorazowej kalibracji mechanicznej przed wdrożeniem na nowym zestawie.

9. **Status integracji sprzętowej na żywo (MIPI CSI-2 + GenX320 + fizyczny robot):**  
   Wydajność silnika C++17 została w pełni zmierzona na fizycznym **Raspberry Pi 5** na pełnych, ciężkich sekwencjach VGA `640×480` z EVIMO2 (`1,20×–1,92× RT`), a profil konfiguracyjny i bezpieczny rozruch dla **Prophesee GenX320 (`320×320`)** są zaimplementowane i przetestowane jednostkowo. Docelowe spięcie ze sterownikiem na żywo (MIPI CSI-2 / Metavision SDK + zewnętrzny IMU po I2C/SPI), weryfikacja sprzętowego filtra AFK oraz testy terenowe na fizycznym robocie mobilnym (w tym jazda z $\mathbf{v}=\text{const}$) stanowią kolejny etap wdrożeniowy.

---

## 8. Bibliografia i mapa dokumentacji

### Kluczowe pozycje literaturowe

1. **Falanga, D., Kleber, K., & Scaramuzza, D.** (2020). *Dynamic obstacle avoidance for fast and agile autonomous quadrotors*. **Science Robotics**, 5(40), eaaz9712.
2. **Fermüller, C., & Aloimonos, Y.** (1995). *Qualitative Egomotion*. **International Journal of Computer Vision (IJCV)**, 15(1–2), 7–29.
3. **Benosman, R., Clercq, C., Lagorce, X., Ieng, S.-H., & Bartolozzi, C.** (2014). *Event-Based Visual Flow*. **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**, 25(2), 407–417.
4. **Gallego, G., Rebecq, H., & Scaramuzza, D.** (2018). *A Unifying Contrast Maximization Framework for Event Cameras, with Applications to Motion, Depth, and Optical Flow Estimation*. **IEEE/CVF CVPR 2018**.
5. **Gallego, G., Delbruck, T., Orchard, G., Bartolozzi, C., Taba, B., Censi, A., Leutenegger, S., Davison, A. J., Conradt, J., Daniilidis, K., & Scaramuzza, D.** (2022). *Event-Based Vision: A Survey*. **IEEE TPAMI**, 44(1), 154–180.
6. **Gehrig, D., Gehrig, M., Hidalgo-Carrió, J., & Scaramuzza, D.** (2020). *Video to Events: Recycling Video Datasets for Event Cameras* (oraz reprezentacje adaptacyjne strumienia zdarzeń). **CVPR / IJCV 2020**.
7. **Mitrokhin, A., Fermüller, C., Parameshwara, C., & Aloimonos, Y.** (2018). *Event-Based Moving Object Detection and Tracking (EV-IMO)*. **IEEE/RSJ IROS 2018**.
8. **Burner, L., Mitrokhin, A., Fermüller, C., & Aloimonos, Y.** (2022). *EVIMO2: An Event Camera Dataset for Motion Segmentation, Optical Flow, Structure from Motion, and Visual Inertial Odometry in Indoor Scenes with Monocular or Stereo Algorithms*. **arXiv:2205.03467**.
9. **Zhou, Y., Gallego, G., Lu, X., Liu, S., & Shen, S.** (2021/2023). *Event-Based Motion Segmentation with Spatio-Temporal Graph Cuts (EMSGC)*. **IEEE TNNLS**, 34(8), 4868–4880.
10. **Ren, Z., Liao, B., Kong, D., Li, J., Liu, P., Kneip, L., Gallego, G., & Zhou, Y.** (2024). *Motion and Structure from Event-based Normal Flow*. **ECCV 2024**.
11. **Yamaki, K., Shiba, S., Gallego, G., & Aoki, Y.** (2025). *Event-based Motion Segmentation using Variational Contrast Maximization (VCMax)*. **IEEE/CVF CVPRW 2025** (`arXiv:2504.18447`).
12. **Hua, Y., Yuan, D., & Fermüller, C.** (2025). *Event-based Motion Segmentation using Normal Flow and IMU*. **Preprint `arXiv:2507.14500`**.
13. **Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B.** (2016). *Simple Online and Realtime Tracking (SORT)*. **IEEE ICIP 2016** (kontekst CMC: **Aharon et al.**, *BoT-SORT*, `arXiv:2206.14651`, 2022; kontekst kalibracji czasowej IMU–kamera: **Furgale et al.**, *Kalibr*, **IEEE/RSJ IROS 2013**; kontekst CNN na `scene13_00`: **Jiang et al.**, **VISAPP 2024**).

### Mapa powiązanej dokumentacji w repozytorium

| Plik | Zawartość |
|---|---|
| [`docs/project_summary.md`](project_summary.md) ([PDF](project_summary.pdf)) | Niniejszy dokument — pełna synteza techniczna, pochodzenie mechanizmów i ograniczenia |
| [`docs/pipeline_deep_dive.md`](pipeline_deep_dive.md) ([PDF](pipeline_deep_dive.pdf)) | Pełne kompendium matematyczne (Bloki 0–16), tabela stałych i bank 34 pytań obronowych (Q&A, `P1–P34`) |
| [`docs/sota_baselines_comparison.md`](sota_baselines_comparison.md) | Szczegółowy raport benchmarku SOTA 1:1 (`EMSGC`, `VCMax`, `HUA-5`, fizyczne RPi 5, Blind Hold-Out) |
| [`docs/glossary_acronyms.md`](glossary_acronyms.md) ([PDF](glossary_acronyms.pdf)) | Słownik wszystkich akronimów, symboli matematycznych i metryk użytych w pracy |
| [`docs/presentation_status_prac.pptx`](presentation_status_prac.pptx) ([PDF](presentation_status_prac.pdf)) | 19-slajdowa prezentacja statusu prac magisterskich |
| [`results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md`](../results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md) | Pełny raport per sekwencja ze ślepego testu generalizacji (9/9 sekwencji) |
