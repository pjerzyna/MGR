# Kompendium Architektury i Matematyki Potoku Detekcji oraz Śledzenia IMO (DVS + IMU, ZERO GT)

> **Praca magisterska:** *Event camera and IMU data fusion for the detection of independently moving objects* (AGH, Paweł Jerzyna)  
> **Zbiór danych:** EVIMO2v2 (kamera zdarzeniowa Prophesee Gen3 VGA `640×480` + wbudowany 6-osiowy IMU)  
> **Platforma docelowa (zweryfikowana sprzętowo):** Raspberry Pi 5 (4× ARM Cortex-A76 `2,4 GHz`, czysty C++17 STL — **zero zależności zewnętrznych**, pełny czas rzeczywisty na VGA `640×480`: **`4T`: `1,24×–1,99× RT`, `99,5%` okien `≤ wlen`, do `7,13 Mev/s`, `54,3°C`**; **`2T`/`3T` (+1–2 rdzenie I/O): `1,06×–1,74× RT`**)  
> **Status weryfikacji:** **100,000000% parytetu** Python ↔ C++17 (`0` różnic na `233 144` zdarzeniach w `test_numerics` oraz na `19,34 mln` zdarzeń w pełnym przebiegu; 10-ch tensor `PI-RefineNet`: `MAE ≤ 2,34e-7`, `1T == 4T` `0/192 000` różnic; `1T == 2T == 4T` z `0` różnic na EVIMO2 PC i `69,21 mln` zdarzeń na RPi 5), **`41/41`** sekcji testowych C++17 (`36` funkcji, `hailort=ON` na RPi 5), **`44/44`** testów Python (`pytest`), `ASan + UBSan` bez błędów.

---

## Spis treści

1. [Koncept twórczy, fizyka problemu i architektura całości](#1-koncept-twórczy-fizyka-problemu-i-architektura-całości)
2. [Tor wspólny: Wejścia, Kalibracja, Auto-Sync, Okienkowanie i Kompensacja $SO(3)$ (Bloki 0–4)](#2-tor-wspólny-wejścia-kalibracja-auto-sync-okienkowanie-i-kompensacja-so3-bloki-04)
3. [Moduł I: Detekcja kandydatów IMO metodą Dual-Channel ON/OFF (Bloki 5–8)](#3-moduł-i-detekcja-kandydatów-imo-metodą-dual-channel-onoff-bloki-58)
4. [Moduł II: Autonomiczny filtr paralaksy — Normal Flow FOE $S^2$ i Cheiralność (Bloki 9–13)](#4-moduł-ii-autonomiczny-filtr-paralaksy--normal-flow-foe-s2-i-cheiralność-bloki-913)
5. [Moduł III: Lekki tracker DVS-SORT, konsolidacja i rekonstrukcja masek (Bloki 14–16)](#5-moduł-iii-lekki-tracker-dvs-sort-konsolidacja-i-rekonstrukcja-masek-bloki-1416)
6. [Inżynieria wydajności C++17 (ARM / RPi 5) i wielowątkowość](#6-inżynieria-wydajności-c17-arm--rpi-5-i-wielowątkowość)
7. [Wyniki eksperymentalne (10 sekwencji EVIMO2), ablacje i ograniczenia](#7-wyniki-eksperymentalne-10-sekwencji-evimo2-ablacje-i-ograniczenia)
8. [Ściągawka wszystkich kluczowych stałych i progów](#8-ściągawka-wszystkich-kluczowych-stałych-i-progów)
9. [Bank fiszek kontrolnych i trudnych pytań na obronę (Q&A)](#9-bank-fiszek-kontrolnych-i-trudnych-pytań-na-obronę-qa)

---

## 1. Koncept twórczy, fizyka problemu i architektura całości

### 1.1. Dlaczego kamera zdarzeniowa (DVS) i na czym polega trudność detekcji IMO?

Klasyczna kamera klatkowa (RGB) rejestruje intensywność światła w całej matrycy ze stałym interwałem (np. 30 Hz), przez co cierpi na rozmycie ruchu (*motion blur*), niski zakres dynamiki (HDR) i wysoką latencję. **Kamera zdarzeniowa (DVS — Dynamic Vision Sensor)** działa asynchronicznie na poziomie każdego piksela niezależnie: emituje zdarzenie $e_i = (x_i, y_i, t_i, p_i)$ wyłącznie wtedy, gdy zmiana logarytmicznej jasności przekroczy próg kontrastu $C$:

$$\Delta \ln I(x_i, y_i, t_i) = \ln I(x_i, y_i, t_i) - \ln I(x_i, y_i, t_i - \Delta t_i) = p_i \cdot C, \qquad p_i \in \{-1\text{ (OFF)},\; +1\text{ (ON)}\}$$

- **Zaleta fizyczna:** rozdzielczość czasowa rzędu mikrosekund (`~1 µs`), brak rozmycia ruchu, ogromny zakres dynamiki (`>120 dB`) i minimalna redundancja danych dla nieruchomej kamery.
- **Zasadniczy problem naukowy (ego-motion vs IMO):** gdy sama kamera porusza się w przestrzeni 3D (6 stopni swobody: rotacja $\boldsymbol{\omega}$ + translacja $\mathbf{v}$), **całe statyczne tło generuje lawinę zdarzeń** (w EVIMO2 nawet `3–6 mln zdarzeń/s`!). Zdarzenia należące do **niezależnie poruszających się obiektów (IMO — Independently Moving Objects)** stanowią często zaledwie **5–15% wszystkich zdarzeń** w oknie i toną w pozornym ruchu tła.

### 1.2. Koncept twórczy: 3-warstwowa dekompozycja fizyczna (bez sieci neuronowych i bez mapy głębi)

Główny pomysł badawczy tej pracy polega na **rozbiciu ruchu pozornego na matrycy (przepływu optycznego)** na składowe o fundamentalnie różnej fizyce i potraktowaniu każdej z nich najprostszym matematycznie, deterministycznym narzędziem:

$$\dot{\mathbf{u}}_{\text{tło}}(u, v) = \underbrace{\mathbf{J}_{\text{rot}}(u, v)\,\boldsymbol{\omega}}_{\substack{\text{Rotacja } SO(3) \\ \textbf{NIE zależy od głębi } Z}} \;+\; \underbrace{\frac{1}{Z(u, v)}\,\mathbf{J}_{\text{trans}}(u, v)\,\mathbf{v}_{\text{cam}}}_{\substack{\text{Paralaksa translacyjna} \\ \textbf{ZALEŻY od nieznanej głębi } Z(u,v)}}$$

Z tego jednego równania wynikają wprost **trzy moduły naszego potoku**:

1. **Moduł I — Kompensacja rotacji $SO(3)$ z IMU + Detekcja niespójności czasowej $D_{\text{pol}}$:**
   - Ponieważ rotacja kamery nie zależy od głębi sceny $Z$, możemy **dokładnie i analitycznie** wycofać cały ruch obrotowy kamery za pomocą żyroskopu IMU — bez żadnej estymacji głębi.
   - Po de-rotacji statyczne krawędzie tła (przy braku dużej translacji) nakładają się na siebie ostro w czasie, a obiekty poruszające się niezależnie „rozjeżdżają się" między pierwszą i drugą połówką okna. Wykrywa to dwukanałowa (ON/OFF) mapa niespójności czasowej $D_{\text{pol}}$.
   - **Dowód ograniczenia samego Modułu I (eksperyment Oracle 3D):** nawet przy idealnym żyroskopie samo $SO(3)$ zatrzymuje się na precyzji `19–37%` (FPR `27,4%` średnio na 7 sekwencjach ruchomych), ponieważ **nieskompensowana translacja kamery** powoduje paralaksę bliskich obiektów statycznych (np. krawędzi stołu, teksturowanych ścian). Wykazano to formalnie w eksperymencie Oracle 3D (`results/archive/todo_oracle/oracle_experiment_proof.md`), gdzie dodanie samej translacji 3D skokowo podnosiło precyzję z `37% → 81%`.

2. **Moduł II — Autonomiczny filtr paralaksy translacyjnej (FOE $S^2$ + Prawo cheiralności Normal Flow):**
   - W warunkach rzeczywistych (bez LiDAR-u i bez Vicona) **nie znamy głębi $Z(u, v) > 0$**, więc nie możemy odjąć wektora translacji piksel po pikselu.
   - **Kluczowe spostrzeżenie geometryczne:** mimo że *długość* wektora paralaksy tła jest nieznana (bo skaluje ją nieznane $1/Z$), jego **kierunek i zwrot są w 100% zdeterminowane przez pojedynczy kierunek translacji kamery na sferze jednostkowej** $\hat{\mathbf{v}} = \mathbf{v}_{\text{cam}} / \|\mathbf{v}_{\text{cam}}\| \in S^2$ (czyli punkt zbiegu **FOE — Focus of Expansion**).
   - Ponadto z powodu **Problemu Apertury** lokalny gradient powierzchni czasu daje jedynie **przepływ normalny** (składową prostopadłą do krawędzi), a nie pełny przepływ optyczny. Ale dla statycznego tła o dodatniej głębi $Z > 0$ przepływ normalny zawsze musi leżeć w **dodatniej półpłaszczyźnie** względem kierunku ucieczki od FOE (**prawo cheiralności**: $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} \ge 0$).
   - Pozwala to **jednocześnie**: (a) wyestymować $\hat{\mathbf{v}} \in S^2$ wyłącznie ze zdarzeń tła (bez Vicona, z równoważeniem 48 kafelków, Cauchy-IRLS, Joint Segmentation i wygładzaniem na sferze $S^2$), oraz (b) odrzucić klastry paralaksy tła, zostawiając klastry łamiące cheiralność (IMO) — przy statystycznie adaptacyjnych progach i strefie niepewności wokół FOE.

3. **Moduł III — Lekki tracker międzyklatkowy DVS-SORT + Pętla zwrotna `M3 → M2` + Rekonstrukcja masek:**
   - Pojedyncze okno nadal miewa 1-klatkowe fałszywe migotania, fragmentację jednego obiektu na 2–3 krawędzie oraz chwilowe wejście obiektu w **geometryczną ślepą plamę epipolarną** (gdy IMO chwilowo porusza się dokładnie wzdłuż linii od FOE).
   - Moduł III scala fragmenty po M2 (bez dodawania fałszywych pikseli), śledzi obiekty 6-stanowym filtrem Kalmana z kompensacją rotacji IMU-CMC i algorytmem węgierskim, wycina 1-klatkowe migotania, **domyka i wypełnia maski wyłącznie na potwierdzonych obiektach**, oraz zasila Moduł II **pętlą zwrotną `M3 → M2`** (bezpieczne, ograniczone ratowanie silnych ścieżek przechodzących przez ślepą plamę epipolarną).

### 1.3. Finalny schemat blokowy potoku (Bloki 0–16)

![Architektura finalnego potoku detekcji i śledzenia IMO (Moduł I + II + III, ZERO GT)](../results/v2_epipolar_foe/sota_eval/pipeline_block_diagram_sota.png)

### 1.4. Cztery twarde zasady inżynierskie projektu
1. **100% ZERO Ground Truth w torze runtime:** system Vicon (`dataset_mask.npz`, `dataset_cam_velocity.npy`) jest ściśle odizolowany wyłącznie w torze ewaluacji offline. W runtime potok używa **wyłącznie** strumienia zdarzeń DVS, surowego żyroskopu, akcelerometru i kalibracji wewnętrznej kamery.
2. **Brak sieci neuronowych:** pełna interpretowalność fizyczna, deterministyczne działanie, brak kosztu GPU i brak ryzyka przeuczenia pod konkretne tekstury tła.
3. **Czysty C++17 STL (zero zależności zewnętrznych):** brak OpenCV, brak Eigen, brak SciPy — gotowość do natywnej kompilacji pod wbudowane platformy ARM64 (Raspberry Pi 5).
4. **100,000000% parytetu numerycznego Python ↔ C++17:** referencyjny prototyp w `python/evimo2/` i produkcyjny silnik w `cpp/include/` realizują identyczne równania z zerową rozbieżnością klasyfikacji zdarzeń.

---

## 2. Tor wspólny: Wejścia, Kalibracja, Auto-Sync, Okienkowanie i Kompensacja $SO(3)$ (Bloki 0–4)

### Blok 0: Strumień wejściowy DVS + IMU i kalibracja żyroskopu
- **Pliki źródłowe:** `python/evimo2/calibration.py`, `cpp/include/calibration.hpp`, `cpp/include/events.hpp`.
- **Wejścia:**
  - Zdarzenia DVS: `(x_i, y_i, t_i, p_i)`, matryca VGA `640×480`, znacznik czasu `t_i` [s] (w C++ `int64_t t_us` / `double t`), polaryzacja `p_i ∈ {0, 1}`.
  - Surowe próbki 6-osiowego IMU (~1000 Hz): prędkość kątowa $\boldsymbol{\omega}_{\text{raw}} \in \mathbb{R}^3$ [rad/s] oraz przyspieszenie liniowe $\mathbf{a}_{\text{raw}} \in \mathbb{R}^3$ [m/s²].
- **Model kalibracji żyroskopu (transformacja z układu IMU do układu kamery):**
  $$\boldsymbol{\omega}_{\text{cam}}(t) = \mathbf{R}_{\text{imu}\to\text{cam}}\,\big(\boldsymbol{\omega}_{\text{raw}}(t + d_{\text{sync}}) - \mathbf{b}_g\big)$$
  gdzie dla zestawu Prophesee w EVIMO2 wyznaczono metodą Kabscha (SVD) i zweryfikowano bootstrapem blokowym (`axis_std < 0,21°`, residuum względne `5,4%` vs `16,0%` dla błędnej konwencji B, potwierdzone testem stałości wektora grawitacji w świecie):
  - $\mathbf{R}_{\text{imu}\to\text{cam}} = \text{diag}(-1,\; -1,\; +1)$ (obrót o $180^\circ$ wokół osi optycznej $Z$),
  - $\mathbf{b}_g = [-0{,}0300;\; +0{,}0153;\; +0{,}0185]^T\text{ rad/s}$ (bias żyroskopu w układzie IMU — wyznaczony wyłącznie ze zbioru DEV-10, zero wycieku ze zbioru Hold-Out),
  - nominalne (prior) opóźnienie czasowe: $d_0 = -19{,}3\text{ ms}$ (mediana wyłącznie z DEV-10).
  - **Autokalibracja biasu, odporny rozruch live i telemetria (`ImoPipeline`, ZERO GT):** w klasie strumieniowej [`ImoPipeline`](../cpp/include/pipeline.hpp) zaimplementowano opcjonalny automatyczny pomiar $\mathbf{b}_g$ z początkowego okna spoczynku robota (`0,5–1,0 s`, funkcja `estimate_static_gyro_bias` w `calibration.hpp`) z dwustopniową bramką bezruchu ($\max\sigma(\omega) \le 0{,}03\text{ rad/s}$, $\sigma(\|\mathbf{a}\|) \le 0{,}15\text{ m/s}^2$, $\|\mathbf{b}_g\| \le 0{,}5\text{ rad/s}$), wstecznym przeliczeniem zbuforowanych próbek IMU oraz timeoutem `auto_gyro_bias_timeout_s = 2,5 s` (fallback do biasu nominalnego z flagą `gyro_bias_valid = false`). Rozruch jest zsynchronizowany z `auto_lag_online` (brak kolizji startowej; horyzont `sync_ev_buf_` utrzymuje równomierny zasięg czasowy przez *in-place* decymację `2×` zamiast ucinania ogona; wyzwalacz wymaga jednoczesnego pobudzenia prędkości $\|\boldsymbol{\omega}\| \ge 0{,}4\text{ rad/s}$ i przyspieszenia kątowego $\|\dot{\boldsymbol{\omega}}\| \ge 2{,}5\text{ rad/s}^2$; tryb `auto_lag_async = true` liczy CMax w tle na wątku roboczym bez pauzowania głównej pętli RT, a `lag_s_` jest atomowe; warunek oczekiwania na IMU obsługuje oba znaki: `max(t_end, t_end + lag_s)`). Każde wyjście `PipelineOutput` niesie strukturę diagnostyczną **`PipelineHealth`** (liczniki dropów zdarzeń/IMU, sortowanie niemonotonicznych paczek, wykrywanie skoku zegara `> 0,5 s`, luka IMU `imu_gap_ms` i flagi `rot_comp_valid` / `cmc_valid`). Dla docelowego sensora **Prophesee GenX320 (`320×320`)** profil [`configs/rpi5_genx320_mipi.json`](../configs/rpi5_genx320_mipi.json) konfiguruje parametry live (`auto_lag_online`, `auto_lag_warmup_s`, `auto_lag_async`, `threads = 2`) oraz geometrycznie przeskalowuje progi pikselowe i szumy Kalmana (`blur=2`, `merge_gap=1`, `track_instant_events=1200`, `track_max_dist=24 px`, `gate_max_dist=18 px`, `gate_cover_dist_px=24 px`, `track_noise_scale=0,5`).

> **💡 Dlaczego kalibracja konwencji (A vs B) była krytyczna?**  
> W kwaternionach poz kamery można reprezentować obrót jako $R_{wc}$ (kamera → świat, Konwencja A) albo $R_{cw} = R_{wc}^T$ (świat → kamera, Konwencja B). Odwrócenie konwencji zmienia znak prędkości kątowej. Weryfikacja przez **test grawitacji** ($\mathbf{a}_{\text{świat}} = R_{wc} R_{\text{imu}\to\text{cam}} \mathbf{a}_{\text{imu}}$ musi mieć stały kierunek w świecie) i **residuum Kabscha** (`5,4%` vs `16,0%`) jednoznacznie potwierdziła Konwencję A.

---

### Blok 0b: Jednorazowa inicjalizacja — `UndistortLUT` $O(1)$ + Auto-Sync MAP-CMax (ZERO GT)
- **Pliki źródłowe:** `python/evimo2/rotcomp.py` (`estimate_imu_lag`), `cpp/include/rotcomp.hpp`.
- **Dlaczego istnieje Auto-Sync?** W rzeczywistych zestawach DVS+IMU zegary obu czujników mają różny offset i opóźnienia torów przetwarzania (w EVIMO2 od ok. `−6 ms` do `−35 ms` w zależności od sekwencji). Sztywne opóźnienie daje niedoskonałe ostrzenie krawędzi przy szybkim obrocie.
- **Koncept twórczy (lekka adaptacja online Contrast Maximization — por. Gallego CVPR 2018 / TPAMI 2022; obserwowalność $\dot{\boldsymbol{\omega}}$: Kalibr, Furgale IROS 2013; bezwzorcowa kalibracja CMax DVS–IMU offline na B-splajnach: `RTEI-Calib`, Li et al., *IEEE TIM* 2025):** gdy efektywne opóźnienie $d$ jest optymalnie dobrane, zdarzenia tła po de-rotacji $SO(3)$ trafiają w te same piksele, więc obraz **IWE (Image of Warped Events)** osiąga **maksymalną ostrość (wariancję)**. *(Uwaga metodologiczna: w EVIMO2 wyznaczone przez Auto-Sync $d$ jest systematycznie o `4–10 ms` bardziej ujemne niż offset względem Vicona; ponieważ kryterium ostrości IWE jest jednocześnie celem optymalizacji, należy interpretować je ściśle jako **efektywne opóźnienie maksymalizujące ostrość kompensacji IWE**, obejmujące offset zegarowy oraz ewentualne opóźnienia filtracji żyroskopu i toru analogowego pikseli — bez nieudowodnionej tezy o izolowanym pomiarze latencji fotoreceptora).*
- **Dokładny algorytm krok po kroku:**
  1. **Dobór okien o najwyższej informacji Fishera:** przesunięcie czasowe $d$ jest obserwowalne **tylko** wtedy, gdy prędkość kątowa się zmienia ($\mathbf{I}_{\text{Fisher}}(d) \propto \|\dot{\boldsymbol{\omega}}\|^2$, czyli wysokie przyspieszenie kątowe i zwroty rotacji; przy stałym $\boldsymbol{\omega}=\text{const}$ przesunięcie w czasie niczego nie zmienia!).
     - Próbkowanie IMU na jednorodnej siatce $\Delta t_{\text{grid}} = 10\text{ ms}$, wygładzenie 3-punktowe boxcar (`30 ms`), różnica centralna przyspieszenia kątowego (`20 ms`), uśrednienie w oknie `50 ms`.
     - Wybór do **`max_windows = 12`** okien (`wlen = 60 ms`, separacja `min_sep = 100 ms`, $\ge 4000$ zdarzeń, równomierne podpróbkowanie do maks. `12 000` zdarzeń/okno dla szybkości) spełniających próg pobudzenia $\|\dot{\boldsymbol{\omega}}\| \ge 2{,}5\text{ rad/s}^2$.
     - **Bramka pobudzenia #1:** wymagane min. `3` okna oraz $\max \|\boldsymbol{\omega}\| \ge 0{,}30\text{ rad/s}$. W przeciwnym razie (sekwencje statyczne lub o słabym pobudzeniu obrotowym) następuje bezpieczny fallback do nominalnego $d_0 = -19{,}3\text{ ms}$.
  2. **Dwukanałowa funkcja celu (ON/OFF CMax):** dla każdego okna $m$ i kandydata $d \in [-50\text{ ms},\; +30\text{ ms}]$:
     $$J_m(d) = \text{Var}\!\big(\text{IWE}_m^+(d)\big) + \text{Var}\!\big(\text{IWE}_m^-(d)\big)$$
     Rozdzielenie polaryzacji ON/OFF zapobiega mieszaniu i rozmyciu ostrych krawędzi przeciwnych polaryzacji podczas maksymalizacji kontrastu.
  3. **Odporna agregacja medianowa (odporność na IMO):** każda krzywa $J_m(d)$ jest dzielona przez swoją medianę $\tilde{J}_m$, a następnie wyznaczana jest mediana po oknach $\bar{J}(d) = \text{median}_m(J_m(d)/\tilde{J}_m)$. Dzięki temu pojedyncze okna zdominowane przez duży IMO lub paralaksę nie psują globalnego optimum.
  4. **Bramka pobudzenia #2:** jeśli względna rozpiętość kontrastu $\max \bar{J} - \min \bar{J} < 0{,}03$ (`low_contrast`), również następuje bezpieczny fallback do $d_0$.
  5. **Optymalizacja Coarse-to-Fine z regularyzacją MAP (bayesowski prior):**
     $$S_{\text{MAP}}(d) = \bar{J}(d) - w_{\text{prior}}\left(\frac{d - d_0}{\sigma_0}\right)^2, \qquad d_0 = -19{,}3\text{ ms},\; \sigma_0 = 25\text{ ms},\; w_{\text{prior}} = 0{,}04$$
     - Etap 1 (*Coarse*): siatka co `4 ms` na $[-50, +30]\text{ ms}$ (21 punktów).
     - Etap 2 (*Fine*): siatka co `1 ms` w przedziale $[d_{\text{coarse}} - 4\text{ ms},\; d_{\text{coarse}} + 4\text{ ms}]$.
     - Etap 3 (*Sub-ms*): dokładna interpolacja paraboliczna wokół maksimum (`delta ∈ [-0.5, +0.5] ms`).
- **Koszt jednorazowy na starcie sekwencji:** ok. `180–240 ms` w C++17 (wykonywane raz przy inicjalizacji, `0 ms` narzutu w pętli runtime).

---

### Blok 1: Okienkowanie hybrydowe (Fixed 40 ms vs Bounded Adaptive Dual-Trigger 15–40 ms)
- **Pliki źródłowe:** `python/evimo2/rotcomp.py` (`AdaptiveWindowConfig`, `generate_adaptive_windows`), `cpp/include/rotcomp.hpp`.
- **Koncept twórczy (Liu & Delbrück BMVC 2018, ABMOF; Gallego TPAMI 2022; Gehrig IJCV 2020):** strumień DVS ma zmienną w czasie gęstość (od `50 kev/s` w spoczynku do `6 Mev/s` w szybkim obrocie nad bogatą teksturą).
  - Okno o **stałym czasie** (`40 ms`) jest świetne przy niskiej aktywności, ale przy szybkim ruchu zawiera `250 000+` zdarzeń (długa latencja, nieliniowy ruch obiektów w środku okna, grube smugi paralaksy).
  - Okno o **stałej liczbie zdarzeń** (`N = const`) ma problem w ciszy (czeka bez końca → timeout) i przy ekstremalnej teksturze (zamyka się w `3–5 ms`, przez co wolny IMO przesuwa się o ułamek piksela i znika!).
- **Rozwiązanie — Dual-Trigger z twardymi granicami czasowymi (`Bounded Adaptive Windowing`):**
  Okno otwiera się w chwili $t_0$ i zamyka natychmiast, gdy spełniony jest pierwszy z warunków:
  $$\Big(N \ge N_{\text{target}} \;\land\; \Delta t \ge \Delta t_{\min}\Big) \;\;\lor\;\; \Big(\Delta t \ge \Delta t_{\max} \;\land\; N \ge N_{\min}\Big)$$
  z finalnymi, zoptymalizowanymi parametrami domyślnymi:
  - **`dt_min = 15 ms`** (maks. ~67 FPS — wyznaczone eksperymentalnie jako globalne optimum Pareto!),
  - **`dt_max = 40 ms`** (gwarantowane min. 25 FPS przy niskiej aktywności),
  - **`N_target = 60 000` zdarzeń**, **`N_min = 5 000` zdarzeń**.

> **💡 Dlaczego zmieniono `dt_min` z `10 ms` na `15 ms` (wynik eksperymentu Pareto)?**  
> Na sekwencji `scene13_01` (bardzo gęste teksturowane tło `~6 Mev/s` + wolniejszy IMO), okno `10 ms` zawsze zamykało się na samym progu `10 ms`, przez co wolny obiekt przesuwał się o `<1,5 px` (poniżej rozdzielczości mapy $D_{\text{pol}}$) — F1 spadało do `17,1%`. Podniesienie `dt_min = 15 ms` w finalnym potoku DEV-10:
> - podniosło F1 na `scene13_01` do **`24,1%`** (`FPR = 1,5%`, współczynnik RT `1,65×`),
> - jednocześnie osiągnęło globalne maksimum na **`MOVING 7`**: **`F1 = 60,28%`** (vs **`50,66%`** dla stałych `40 ms`, tj. `+9,6 pp` F1 i `−41%` FPR; w ablacji projektowej przed Pakietem C `dt_min = 15 ms` wygrywało również z `10 ms` i `20 ms`).

---

### Blok 2: Korekcja dystorsji soczewki (RadTan Brown–Conrady) przez `UndistortLUT` $O(1)$
- **Pliki źródłowe:** `python/evimo2/geometry.py` (`undistort`, `UndistortLUT`), `cpp/include/camera.hpp`.
- **Dlaczego przed kompensacją $SO(3)$?** Wzór na obrót promienia $\mathbf{b}' = \mathbf{M}\,\mathbf{b}$ jest poprawny wyłącznie w **idealnej geometrii rzutowej (pinhole)** na płaszczyźnie $z = 1$. Dystorsja radialna ($k_1, k_2, k_3$) i tangencjalna ($p_1, p_2$) zakrzywia promienie na brzegach kadru i bez korekcji wywołuje błędy warpingu rzędu kilku pikseli.
- **Model odwrotny (8 iteracji metody punktu stałego):** dla piksela $(p_x, p_y)$ liczymy $x_d = (p_x - c_x)/f_x$, $y_d = (p_y - c_y)/f_y$ i iterujemy 8 razy:
  $$r^2 = x^2 + y^2, \qquad \text{rad} = 1 + k_1 r^2 + k_2 r^4 + k_3 r^6$$
  $$x \leftarrow \frac{x_d - \big(2p_1 xy + p_2(r^2 + 2x^2)\big)}{\text{rad}}, \qquad y \leftarrow \frac{y_d - \big(p_1(r^2 + 2y^2) + 2p_2 xy\big)}{\text{rad}}$$
- **Optymalizacja `UndistortLUT`:** ponieważ surowe współrzędne DVS są całkowitoliczbowe (`640×480 = 307 200` możliwych pikseli), raz przy starcie prekomputujemy tablicę `(lut_bx, lut_by)` (`4,9 MB` w pamięci). Każde zdarzenie wykonuje **pojedynczy odczyt $O(1)$** (błąd numeryczny względem pełnej inwersji: $1{,}1 \times 10^{-16}$, zero strat dokładności!). Wynikiem jest promień kierunkowy $\mathbf{b}_i = (x_i, y_i, 1)^T$.

---

### Blok 3 i Blok 4: Całkowanie $SO(3)$ z żyroskopu i Warping rotacyjny do $t_c$
- **Pliki źródłowe:** `python/evimo2/rotcomp.py` (`rot_matrices`, `warp`), `cpp/include/rotcomp.hpp`.
- **Cel fizyczny:** przenieść każde zdarzenie z chwili $t_i \in [t_{\text{start}}, t_{\text{end}}]$ do wspólnej chwili odniesienia — środka okna $t_{\text{ref}} \approx t_c$ — zakładając czysty obrót kamery.
- **Krok 1 — Dyskretna siatka całkowania (`dt = 1 ms`):** dzielimy okno na $N_{\text{st}} = \max(2, \text{round}(\text{wlen}/0{,}001))$ przedziałów (`15..40` kroków). W punkcie środkowym każdego przedziału interpolujemy liniowo skalibrowaną prędkość kątową $\boldsymbol{\omega}_k = \boldsymbol{\omega}_{\text{cam}}(t_{\text{mid},k} + d_{\text{sync}})$.
- **Krok 2 — Rekurencyjne całkowanie na grupie Liego $SO(3)$ (wzór Rodriguesa):**
  $$\mathbf{R}_g[0] = \mathbf{I}_3, \qquad \mathbf{R}_g[k+1] = \mathbf{R}_g[k] \cdot \exp\!\big([\boldsymbol{\omega}_k \Delta t_k]_\times\big)$$
  gdzie macierz eksponencjalna to wzór Rodriguesa dla wektora obrotu $\mathbf{r} = \boldsymbol{\omega}\Delta t$, $\theta = \|\mathbf{r}\|$:
  $$\exp([\mathbf{r}]_\times) = \mathbf{I}_3 + \frac{\sin\theta}{\theta}[\mathbf{r}]_\times + \frac{1 - \cos\theta}{\theta^2}[\mathbf{r}]_\times^2$$
- **Krok 3 — Względna macierz obrotu dla każdego zdarzenia $e_i$:** zdarzenie w przedziale $k_i$ ma sub-milisekundowy krok $\delta t_i = t_i - g_{k_i} \in [0, 1\text{ ms}]$. Prekomputujemy macierze węzłowe $\mathbf{M}_{\text{grid}}[k] = \mathbf{R}_g[k_{\text{ref}}]^T \mathbf{R}_g[k]$, po czym promień zdarzenia po de-rotacji wynosi:
  $$\mathbf{b}_i' = \mathbf{M}_{\text{grid}}[k_i] \cdot \Big(\underbrace{\exp([\boldsymbol{\omega}_{k_i}\delta t_i]_\times)\,\mathbf{b}_i}_{\mathbf{b}_{\text{rot},i}}\Big)$$
- **Krok 4 — Rzutowanie perspektywiczne (Pinhole) z powrotem na matrycę:**
  $$x_{w,i} = f_x \frac{b'_{x,i}}{b'_{z,i}} + c_x, \qquad y_{w,i} = f_y \frac{b'_{y,i}}{b'_{z,i}} + c_y$$
- **Kluczowa optymalizacja C++17 (fuzja `warp`, przyspieszenie `4,8–5,5×`):** zamiast alokować tablicę `std::vector<Mat3> M(n_ev)` i wywoływać `sin/cos` setki tysięcy razy:
  1. Używamy **kursora monotonicznego `ki`** (zdarzenia są posortowane w czasie → koszt znalezienia przedziału $O(1)$ zamortyzowany zamiast $O(\log N_{\text{st}})$ `upper_bound`).
  2. Ponieważ dla kroku `< 1 ms` kąt spełnia $\theta^2 < 10^{-3}$, stosujemy **wektorowy wzór Rodriguesa z rozwinięciem Taylora 4. rzędu** (błąd $< 10^{-13}$, zero wywołań `sin`/`cos`!):
     $$\alpha = 1 - \frac{\theta^2}{6} + \frac{\theta^4}{120}, \qquad \beta = \frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720}$$
     $$\mathbf{b}_{\text{rot}} = \mathbf{b} + \alpha(\mathbf{r} \times \mathbf{b}) + \beta\big(\mathbf{r} \times (\mathbf{r} \times \mathbf{b})\big)$$

---

## 3. Moduł I: Detekcja kandydatów IMO metodą Dual-Channel ON/OFF (Bloki 5–8)

- **Pliki źródłowe:** `python/evimo2/detector.py`, `cpp/include/detector.hpp`.
- **Kontekst literaturowy:** ogólna idea detekcji obiektów ruchomych jako residuum po kompensacji rotacji z IMU wywodzi się z prac **Falanga, Kleber & Scaramuzza (*Science Robotics*, 2020)** (obraz średniego znacznika czasu + progowanie + klastrowanie + Kalman na kwadrokopterze z DVS+IMU) oraz **Mitrokhin et al. (IROS 2018, EV-IMO)**; kontekst przeglądowy polaryzacji: **Gallego et al. (IEEE TPAMI 2022)**. Sama miara dwukanałowej niespójności dwóch połówek okna $D_{\text{pol}}$ stanowi **autorski wariant** tej idei.

### Blok 5: Dwukanałowa akumulacja biliniowa połówek okna (ON/OFF Dual-Channel)
Po de-rotacji $SO(3)$ dzielimy zdarzenia okna względem chwili środkowej $t_c$ na dwie połówki: **wczesną** ($t_i < t_c$, oznaczaną $E$) oraz **późną** ($t_i \ge t_c$, oznaczaną $L$), **osobno dla każdej polaryzacji** (`ON: +`, `OFF: −`). Tworzymy 4 ciągłe mapy gęstości $E^+, E^-, L^+, L^- \in \mathbb{R}^{480 \times 640}$ metodą **akumulacji biliniowej (splattingu)**: zdarzenie w punkcie subpikselowym $(x_w, y_w)$ rozdziela wagę `1.0` na 4 sąsiednie piksele proporcjonalnie do $(1-a_x)(1-a_y)$, $a_x(1-a_y)$, $(1-a_x)a_y$, $a_x a_y$.

> **💡 Dlaczego separacja ON/OFF jest absolutnie kluczowa (SOTA #1)?**  
> Wyobraź sobie jasny obiekt przesuwający się na ciemnym tle: w pierwszej połówce okna jego **krawędź natarcia** generuje w pikselu $(x, y)$ zdarzenia **ON (+)**, a w drugiej połówce jego **krawędź spływu** mija dokładnie ten sam piksel, generując zdarzenia **OFF (−)**.  
> - W klasycznym modelu bez polaryzacji: $E = E^+ + E^- \approx L = L^+ + L^- \implies D_{\text{old}} = \frac{|E - L|}{E + L} \approx \mathbf{0}$ (krawędzie znoszą się wzajemnie i obiekt znika!).  
> - W modelu dwukanałowym ON/OFF: $E^+ > 0, L^+ = 0$ oraz $E^- = 0, L^- > 0 \implies D_{\text{pol}} = \mathbf{1{,}0}$! Jednocześnie na statycznym tle krawędź ma tę samą polaryzację w obu połówkach ($E^+ \approx L^+$ i $E^- \approx L^-$), więc $D_{\text{pol}} \approx 0$.

### Blok 6: Wspólna normalizacja i adaptacyjne podwójne rozmycie pudełkowe (`2× Box Blur`)
1. **Wspólna normalizacja połówek:** jeśli $n_E = \sum(E^+ + E^-) < 1$ lub $n_L = \sum(L^+ + L^-) < 1$, okno jest odrzucane. Wszystkie mapy wczesne dzielimy przez $n_E$, a późne przez $n_L$ — uniezależnia to detekcję od nagłej zmiany prędkości ruchu (i liczby zdarzeń) między pierwszą a drugą połówką okna.
2. **Podwójny filtr pudełkowy 2D (`2× Box Blur`):** dwukrotna konwolucja oknem $(2r+1)\times(2r+1)$ jest szybką, $O(1)$ per piksel aproksymacją rozmycia Gaussa (twierdzenie o splocie dwóch funkcji prostokątnych → jądro trójkątne), z replikacją brzegów (`mode="edge"`). Wygładza szum pojedynczych zdarzeń i tworzy lokalny kontekst porównania $E$ vs $L$.
3. **Adaptacyjny promień rozmycia (`adaptive_blur_radius`):**
   $$r_{\text{eff}} = \begin{cases} r_{\text{base}} - 1 = 2 \;\;(\text{okno } 5\times 5), & \text{gdy } \text{wlen} < 25\text{ ms} \text{ i } r_{\text{base}} \ge 3 \\ r_{\text{base}} = 3 \;\;(\text{okno } 7\times 7), & \text{w przeciwnym razie} \end{cases}$$
   > **💡 Dlaczego `r=2` dla krótkich okien Dual-Trigger (`<25 ms`) dał aż `+12,05 pp F1`?**  
   > Dwukrotny Box Blur o promieniu `r=3` ma efektywny zasięg mieszania $\pm 6\text{ px}$ (`13×13 px`). Gdy okno adaptacyjne skraca się do `15 ms`, wolny obiekt IMO przesuwa się tylko o `2–4 px` — duże rozmycie `r=3` **rozlewa jego wczesną i późną krawędź na siebie**, zabijając różnicę $|E - L|$! Zmniejszenie promienia do `r=2` (zasięg $\pm 4\text{ px}$) przy krótkich oknach natychmiast odzyskało **`+43%` czułości na wolne IMO** i poprawiło F1 na **10 z 10 sekwencji** bez spadku precyzji!

### Blok 7: Dwukanałowa mapa niespójności $D_{\text{pol}}$ i mapa wsparcia $S$
$$S(x, y) = E^+ + E^- + L^+ + L^-, \qquad D_{\text{pol}}(x, y) = \frac{|E^+ - L^+| + |E^- - L^-|}{S(x, y) + \varepsilon}, \qquad \varepsilon = 10^{-12}$$
- Z nierówności trójkąta wynika dokładnie $D_{\text{pol}} \in [0, 1]$.
- $D_{\text{pol}} \approx 0$: statyczna, poprawnie skompensowana krawędź (ta sama lokalizacja i polaryzacja w $E$ i $L$).
- $D_{\text{pol}} \to 1$: obiekt porusza się względem zrekompensowanego tła (krawędź jest w $E$, a znikła w $L$ lub pojawiła się w nowym miejscu / zmieniła polaryzację).

### Blok 8: Progowanie, dyskretyzacja siatki komórek `4×4 px` i klasteryzacja CCL
1. **Maska pikselowa:** $m(x, y) = \big(D_{\text{pol}}(x, y) \ge \tau\big) \land \big(S(x, y) \ge \text{support} \cdot \overline{S}\big)$, gdzie domyślny punkt pracy SOTA to **`τ = 0,30`** (alternatywnie konserwatywne `0,50`) i `support = 1,0` (eliminuje puste/zaszumione rejony bez zdarzeń, gdzie $0/0$ dawałoby artefakty).
2. **Siatka komórek `CELL = 4` (`160×120` komórek):** komórka jest aktywna, jeśli $\ge 30\%$ jej 16 pikseli (czyli $\ge 5$ pikseli) ma $m = 1$. Redukuje koszt operacji morfologicznych i CCL aż **16-krotnie**!
3. **Składowe spójne (CCL — Connected Component Labeling) w 8-sąsiedztwie:** odrzucamy mikro-klastry szumu o polu `< min_cells = 8` komórek (`< 128 px²`). Wynikiem Modułu I jest siatka etykiet `lab` (`160×120`) oraz lista klastrów-kandydatów (nadal zawierających fałszywe alarmy z paralaksy translacyjnej tła!).

> **⚠️ Ważna lekcja inżynierska (dlaczego NIE robimy `close=1` w Bloku 8?):**  
> Zbadano eksperymentalnie dodanie morfologicznego domknięcia `close=1` w Module I (PRZED Modułem II). Rezultat: **katastrofa** — F1 na `MOVING 7` spadło z `49,2% → 41,5%`, a na `scene13_01` załamało się z `29,7% → 2,5%`! Powód: dylatacja przed cheiralnością **skleja krawędź prawdziwego obiektu IMO z pobliską krawędzią paralaksy tła** w jeden wielki klaster, w którym wektory tła przeważają liczebnie i Moduł II odrzuca całość! Dlatego wszelkie łączenie i domknięcia wykonujemy **dopiero PO filtracji epipolarnej Modułu II**.

---

## 4. Moduł II: Autonomiczny filtr paralaksy — Normal Flow FOE $S^2$ i Cheiralność (Bloki 9–13)

- **Pliki źródłowe:** `python/evimo2/epipolar.py`, `cpp/include/epipolar.hpp`.
- **Fundament teoretyczny i inspiracje literaturowe:**
  - **Fermüller & Aloimonos (*IJCV*, 1995 — *Qualitative Egomotion*):** właściwy fundament matematyczny wyznaczania kierunku ruchu kamery (FOE) ze wzorców znaków przepływu normalnego i warunku dodatniej głębokości ($Z > 0$).
  - **Skog, Händel, Nilsson & Rantakokko (*IEEE TBME*, 2010 — *Zero-Velocity Detection—An Algorithm Evaluation*):** fundament statystycznej detekcji spoczynku IMU (detektory MV, ARE i SHOE/GLRT).
  - **Benosman et al. (*IEEE TNNLS*, 2014 — *Event-Based Visual Flow*):** powierzchnia aktywnych zdarzeń (SAE) i estymacja Normal Flow przez lokalne dopasowanie płaszczyzny metodą najmniejszych kwadratów.
  - **Ren et al. (*ECCV*, 2024):** współczesne uzasadnienie użycia event-based Normal Flow do estymacji ruchu i struktury bez pełnego przepływu optycznego.
  - **Yuan, Burner, Wu, Liu, Chen, Aloimonos & Fermüller (*ICCV*, 2025 — *Learning Normal Flow Directly From Event Neighborhoods*):** formalizacja *Positive Depth Constraint* (cheiralności) i maksymalizacji marginesu (liniowy SVC bez wyrazu wolnego) dla zdarzeniowego Normal Flow + IMU.
  - **Z. Hua, D. Yuan & C. Fermüller (`arXiv:2507.14500`, 2025 — *Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow*):** inspiracja ideą naprzemiennej segmentacji IMO i estymacji ruchu z Normal Flow + IMU.

### Blok 9: Hybrydowa bramka stacjonarności Visual-Inertial MV+ARE ZUPT (Skog et al., *IEEE TBME* 2010 + W1)
- **Problem podwójny:**
  1. Gdy kamera stoi w miejscu ($\mathbf{v}_{\text{cam}} = 0$), statyczne tło nie generuje zdarzeń — **100% zdarzeń pochodzi z ruchomego obiektu IMO**! Gdybyśmy mimo to uruchomili estymator FOE na zdarzeniach, estymator „uwierzyłby", że ruch obiektu jest ruchem całej kamery (*object hijacking*) i **wyciąłby prawdziwy IMO jako tło**!
  2. Z I zasady dynamiki Newtona **czysto inercyjna** bramka ZUPT nie odróżnia fizycznego spoczynku od płynnej **translacji ze stałą prędkością** ($\mathbf{v} = \text{const} \implies \boldsymbol{\omega} \approx 0,\; \dot{\mathbf{v}} = 0$) na robocie kołowym lub dronie w równym przelocie!
- **Rozwiązanie — Hybrydowe Visual-Inertial MV+ARE ZUPT (ZERO GT):**
  1. Najpierw sprawdzamy **3D sumę detektorów MV + ARE (Skog et al., *IEEE TBME* 2010)** w oknie $\pm 100\text{ ms}$ wokół $t_c$:
     $$T_{\text{MV+ARE}} = \frac{1}{N}\sum_{k=1}^N \left(\frac{\|\mathbf{a}_k - \bar{\mathbf{a}}\|^2}{\sigma_a^2} + \frac{\|\boldsymbol{\omega}_k\|^2}{\sigma_\omega^2}\right) < \gamma, \qquad \sigma_a = 0{,}07\text{ m/s}^2,\; \sigma_\omega = 0{,}04\text{ rad/s},\; \gamma = 2{,}5\text{ (z DEV-10)}$$
     *(W odróżnieniu od pełnego SHOE/GLRT porównującego $\mathbf{a}_k$ z $g\cdot\bar{\mathbf{a}}/\|\bar{\mathbf{a}}\|$, wariant MV z lokalną średnią wektorową $\bar{\mathbf{a}}$ jest **niezmienniczy na stały bias i błąd skali grawitacji** akcelerometru — w EVIMO2 `~+0,07 m/s²` — a jednocześnie wykrywa czysty **przechył 3D**, przy którym skalarna norma $\|\mathbf{a}_k\| \equiv g$ pozostaje stała).*
  2. Gdy `imu_stat == true`, weryfikujemy go wizualnie na wyniku Przebiegu 1 FOE (`visual_motion_overrides_zupt` — w trybie wielowątkowym liczone bez narzutu czasu!): **nadpisujemy ZUPT** (`zupt_visual_override = true`), jeśli obraz wykazuje silny, pełnokadrowy, brzegowo spójny globalny przepływ tła:
     $$\text{override} \iff \text{foe.valid} \;\land\; (\text{tile\_cov} \ge 0{,}72) \;\land\; (\text{border\_cov} \ge 0{,}625) \;\land\; (\text{inlier} \ge 0{,}80) \;\land\; (\text{med\_grad\_t} \ge 0{,}022)$$
     *(W prawdziwym spoczynku nawet gigantyczny IMO w środku kadru nie pokrywa $\ge 15/24$ zewnętrznych kafelków brzegowych z globalną spójnością $\ge 80\%$, natomiast stała translacja robota — zarówno boczna `lateral_X`, jak i na wprost `forward_Z` od $v/Z=0{,}60\text{ s}^{-1}$ — aktywuje cały brzeg kadru i natychmiast uruchamia Moduł II).*
  3. Gdy `stationary = imu_stat && !override == true`: **bypass Modułu II** oraz **reset stanu filtru FOE $S^2$**.

### Blok 10: Znormalizowane dwukanałowe powierzchnie czasu SAE ON/OFF (`320×240`)
- Budujemy osobno dla zdarzeń `ON` i `OFF` **znormalizowaną powierzchnię średniego czasu zdarzeń (SAE — Surface of Active Events)** w pół-rozdzielczości (`Ws = 320, Hs = 240`):
  $$T_{\text{norm}}^\pm(x, y) = \frac{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} \frac{t_i - t_c}{\text{wlen}}\right)}{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} 1\right)} \in [-0{,}5;\; +0{,}5]$$
  z maską ważności $\text{valid} \iff \text{cnt}_s \ge \max(\overline{\text{cnt}_s},\; 0{,}5)$ (wykonuje się dwukrotny `BoxBlur(r=2)` na liczniku i mianowniku, tj. znormalizowana konwolucja odporna na dziury).
- **Dlaczego dzielenie przez `wlen` jest kluczowe?** W trybie adaptacyjnym Dual-Trigger długość okna zmienia się dynamicznie od `15 ms` do `40 ms`. Normalizacja $\Delta t / \text{wlen}$ czyni gradient $\nabla T_{\text{norm}}$ **bezwymiarowym i niezmienniczym względem długości okna**, dzięki czemu stały próg `min_grad_t = 0,0125` działa identycznie dla `15 ms` i `40 ms`!

### Blok 11: Ekstrakcja przepływu normalnego — dokładne dopasowanie płaszczyzny OLS `3×3` + bezpierwiastkowy test $R^2$ (Benosman et al., *IEEE TNNLS* 2014)
- **Fizyka Normal Flow:** gdy krawędź przesuwa się przez matrycę z prędkością $\mathbf{v}_{\text{opt}}$, powierzchnia czasu $T(x, y)$ lokalnie jest nachyloną płaszczyzną, której **gradient wskazuje dokładnie kierunek przepływu normalnego** (prostopadły do krawędzi, w stronę ruchu):
  $$\mathbf{n}(x, y) = \frac{\nabla T(x, y)}{\|\nabla T(x, y)\|} \parallel \mathbf{v}_\perp(x, y)$$
  *(W przeciwieństwie do pełnego przepływu optycznego, kierunek $\mathbf{n}$ nie zależy od składowej stycznej wzdłuż krawędzi — to właśnie **Problem Apertury**!)*
- **Dokładne dopasowanie lokalnej płaszczyzny OLS `3×3` z testem $R^2$ (Benosman et al., *IEEE TNNLS* 2014):** na rzadkiej siatce (`stride = 4` w estymacji FOE, pełna gęstość wewnątrz klastrów) w pół-rozdzielczości `320×240`:
  1. **Pełne wsparcie `3×3`:** wszystkie 9 sąsiadów musi mieć `valid == true` — eliminuje fałszywe gradienty na granicach okluzji przy pustych pikselach.
  2. **Zamknięty wzór OLS dla płaszczyzny $T(\Delta x, \Delta y) = p_x \Delta x + p_y \Delta y + t_0$:** na symetrycznej łacie $\Delta x, \Delta y \in \{-1, 0, +1\}$ baza $[1, \Delta x, \Delta y]$ jest ściśle ortogonalna ($\sum \Delta x^2 = \sum \Delta y^2 = 6$), stąd dokładny estymator najmniejszych kwadratów ma postać:
     $$p_x = \frac{(t_{02}+t_{12}+t_{22}) - (t_{00}+t_{10}+t_{20})}{6}, \qquad p_y = \frac{(t_{20}+t_{21}+t_{22}) - (t_{00}+t_{01}+t_{02})}{6}$$
  3. **Minimalna siła gradientu:** $\|\mathbf{p}\|^2 = p_x^2 + p_y^2 > 0{,}0125^2$.
  4. **Algebraiczny, bezpierwiastkowy test planarności $R^2$:** odrzuca narożniki, skrzyżowania krawędzi, siodła i szum **bez ani jednego wywołania `sqrt` i bez dzielenia**:
     $$SS_{\text{reg}} = 6\,(p_x^2 + p_y^2), \qquad SS_T = \sum_{k=1}^9 t_k^2 - \frac{1}{9}\left(\sum_{k=1}^9 t_k\right)^2, \qquad R^2 = \frac{SS_{\text{reg}}}{SS_T} \ge R_{\min}^2 \;\iff\; 6(p_x^2 + p_y^2) \ge R_{\min}^2 \cdot SS_T$$
     gdzie **$R_{\min}^2 = 0{,}80$** podczas estymacji FOE (czyste płaskie zbocza krawędzi) oraz **$R_{\min}^2 = 0{,}65$** podczas oceny klastrów (wyższa gęstość wektorów na małych obiektach IMO). *(W kodzie zachowano opcję ablacyjną `use_benosman_plane = false` dla wcześniejszego filtru Sobel `3×3` + Hesjan $\|H_T\|_F \le \kappa\|\nabla T\|$).*

### Blok 12: Autonomiczna estymacja FOE — Primal L2-SVM `3×3` Newton (Yuan et al., *ICCV* 2025) + Cauchy-IRLS + SLERP $S^2$

#### 12.1. Geometria epipolarna i prawo cheiralności (dlaczego nie potrzebujemy głębi $Z$?)
Dla punktu statycznego tła o nieznanej dodatniej głębi $Z > 0$ i znormalizowanych współrzędnych $x = (u-c_x)/f_x$, $y = (v-c_y)/f_y$, translacja kamery $\mathbf{v}_{\text{cam}} = (v_x, v_y, v_z)$ wywołuje ruch pozorny:
$$\dot{u} = \frac{f_x(-v_x + x v_z)}{Z}, \qquad \dot{v} = \frac{f_y(-v_y + y v_z)}{Z}$$
Ponieważ $Z > 0$ jest wspólnym dodatnim skalarem, **jednostkowy kierunek epipolarny ucieczki tła** $\mathbf{u}_{\text{epi}}(u, v; \hat{\mathbf{v}}) = (\dot{u}, \dot{v}) / \sqrt{\dot{u}^2 + \dot{v}^2}$ **w ogóle nie zależy od głębi $Z$ ani od modułu prędkości $\|\mathbf{v}_{\text{cam}}\|$** — zależy wyłącznie od kierunku jednostkowego $\hat{\mathbf{v}} \in S^2$!

Równoważnie, definiując wektor cheiralny $\mathbf{a}_i = [-n_{x,i} f_x,\; -n_{y,i} f_y,\; n_{x,i} f_x x_i + n_{y,i} f_y y_i]^T$, warunek dodatniej głębokości ($Z > 0$) przyjmuje postać jednorodnej nierówności liniowej $\mathbf{a}_i^T \mathbf{v}_{\text{cam}} > 0$ (Yuan et al., *ICCV* 2025), a po rzutowaniu na normalną do krawędzi:
$$\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}}(u_i, v_i; \hat{\mathbf{v}}) = \cos\alpha_i \ge 0$$
Dla równomiernie zorientowanych krawędzi tła w kadrze teoretyczny rozkład ma:
$$\mathbb{E}[\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}}] = \frac{1}{\pi}\int_{-\pi/2}^{\pi/2} \cos\alpha\,d\alpha = \frac{2}{\pi} \approx \mathbf{0{,}6366}, \qquad \sigma = \sqrt{\frac{1}{2} - \frac{4}{\pi^2}} \approx \mathbf{0{,}3077}$$
Obiekt poruszający się niezależnie (IMO) może poruszać się w dowolną stronę — jego wektory łamią nierówność cheiralną ($\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} < 0$) lub mają wyraźnie zaniżoną średnią.

#### 12.2. Równoważenie kafelkowe (48 makrokafelków) + Primal L2-SVM `3×3` Newton (Yuan et al., *ICCV* 2025) + Cauchy-IRLS
1. **Równoważenie przestrzenne (`8×6 = 48` makrokafelków po `80×80 px`):** każdy wektor dostaje wagę bazową $w_{\text{base},i} = 1 / N_{\text{tile}(i)}$. Dzięki temu gęsty, bliski IMO zajmujący 4 kafelki ma wagę najwyżej `4/48` i nie potrafi „porwać" estymacji FOE! Liczymy też pokrycie sceny: `tile_coverage = (# kafelków z >=3 wektorami) / 48`.
2. **Wypukły solver maksymalnego marginesu — Primal L2-SVM `3×3` Newton (Yuan et al., *ICCV* 2025):** znormalizowane wektory cheiralne $\tilde{\mathbf{a}}_i = \mathbf{a}_i / \|\mathbf{a}_i\|$ wyznaczają ściśle wypukłą, kawałkami kwadratową funkcję celu klasyfikatora SVC bez wyrazu wolnego:
   $$\min_{\mathbf{w} \in \mathbb{R}^3} \; F(\mathbf{w}) = \frac{1}{2}\|\mathbf{w}\|^2 + \frac{C}{2}\sum_{i} w_{\text{eff},i}\,\max\!\big(0,\; 1 - \tilde{\mathbf{a}}_i^T \mathbf{w}\big)^2, \qquad C = 20{,}0$$
   - Gradient i dokładny Hesjan $3\times 3$ na zbiorze aktywnych wektorów wspierających $\mathcal{A} = \{i : \tilde{\mathbf{a}}_i^T \mathbf{w} < 1\}$:
     $$\mathbf{g}(\mathbf{w}) = \mathbf{w} - C\sum_{i\in\mathcal{A}} w_{\text{eff},i}(1 - \tilde{\mathbf{a}}_i^T \mathbf{w})\,\tilde{\mathbf{a}}_i, \qquad \mathbf{H}(\mathbf{w}) = \mathbf{I}_3 + C\sum_{i\in\mathcal{A}} w_{\text{eff},i}\,\tilde{\mathbf{a}}_i \tilde{\mathbf{a}}_i^T$$
   - Ponieważ $\mathbf{H}$ jest ściśle symetryczną, dodatnio określoną macierzą `3×3` ($\lambda_{\min}(\mathbf{H}) \ge 1$), krok Newtona $\Delta\mathbf{w} = -\mathbf{H}^{-1}\mathbf{g}$ liczymy **analitycznie przez kofaktory `3×3`** z *backtrackingiem* Armijo (maks. `12` iteracji, w praktyce `4–6` iteracji do zbieżności $\to$ $\hat{\mathbf{v}} = \mathbf{w}/\|\mathbf{w}\| \in S^2$). Eliminuje to 320-punktowy skan sfery Fibonacciego (`~60×` mniej FLOP w Bloku 12; zachowany w kodzie pod flagą `use_max_margin_svm = false`), a na `DEV-10 MOVING 7` **obniża błąd 3D FOE o `−10,48°` (`33,63° → 23,15°`) i jitter o `−54,5%` (`21,27° → 9,67°`)**!
3. **Iteracyjne tłumienie outlierów (Cauchy-IRLS, 2 iteracje):** silne naruszenia cheiralności (pochodzące z dużych IMO!) są tłumione wagą Cauchy'ego ze **strefą martwą `deadzone = 0,25`** (chroniącą legalne krawędzie leżące tuż przy brzegu stożka cheiralności $d_i \in [-0,25;\; 0]$) i skalą `0,35`:
   $$r_i = \frac{1}{1 + \left(\frac{\max(0,\; -d_i - 0{,}25)}{0{,}35}\right)^2}, \qquad w_{\text{IRLS},i} = w_{\text{base},i} \cdot r_i$$
   Zbieżność następuje przedwcześnie, jeśli zmiana kierunku jest mniejsza niż $0{,}1^\circ$ ($\cos\Delta\theta > 0{,}9999985$).
4. **Bezstronna bramka wiarygodności i obserwowalności translacji:** odsetek inlierów `inlier_frac` jest **ZAWSZE liczony na pierwotnych wagach `w_base`** (nigdy na `w_irls`, żeby IRLS nie mógł sztucznie zawyżyć swojej pewności!). Dodatkowo sprawdzamy **bramkę obserwowalności translacji**: pokrycie 24 zewnętrznych kafelków brzegowych `border_tile_coverage` (odrzuca scentrowane IMO w czystej rotacji, gdzie zderotowane tło na brzegach ma $T \approx 0$) oraz medianę siły gradientu `median_grad_t` (odrzuca płaskie globalne migotanie bez rzeczywistego przesunięcia krawędzi). Estymacja FOE jest uznana za ważną (`valid == true`), gdy:
   $$\text{tile\_coverage} \ge 0{,}50 \;\land\; \text{border\_tile\_coverage} \ge 0{,}35 \;\land\; \text{median\_grad\_t} \ge 0{,}015 \;\land\; \text{inlier\_frac} \ge 0{,}72$$

#### 12.3. Czasowe wygładzanie FOE na sferze $S^2$ z kompensacją rotacji IMU (`FoeTemporalSmoother`)
- **Koncept twórczy:** między dwoma sąsiednimi oknami ($15–40\text{ ms}$) kierunek translacji w układzie świata zmienia się płynnie, ale **w układzie kamery obraca się dokładnie o obrót kamery** $\Delta R = R_{wc}(t_{\text{curr}})^T R_{wc}(t_{\text{prev}})$!
- **Krok 1 — Predykcja rotacyjna:** $\mathbf{v}_{\text{pred}} = \text{normalize}(\Delta R \cdot \mathbf{v}_{\text{smooth,prev}})$ (przekazywana też jako 321. kandydat w skanie globalnym!).
- **Krok 2 — Detekcja nagłego zwrotu:** jeśli kąt $\angle(\mathbf{v}_{\text{pred}}, \mathbf{v}_{\text{obs}}) > 55^\circ$ (np. gwałtowne odbicie/nawrót ręki), filtr **natychmiast resetuje** wygładzanie i przyjmuje świeży pomiar (zero opóźnienia fazowego!).
- **Krok 3 — Adaptacyjne SLERP na rozmaitości $S^2$:** waga zaufania do nowego pomiaru rośnie liniowo z pewnością `inlier_frac` ($\alpha_{\text{base}} \in [0{,}35;\; 0{,}75]$ dla `inlier_frac ∈ [0,72; 0,95]`) i skaluje się do zmiennego $\Delta t$ okien adaptacyjnych:
  $$\alpha = 1 - (1 - \alpha_{\text{base}})^{\Delta t / 0{,}040}, \qquad \mathbf{v}_{\text{smooth}} = \text{SLERP}_{S^2}(\mathbf{v}_{\text{pred}},\; \mathbf{v}_{\text{obs}};\; \alpha) = \frac{\sin((1-\alpha)\Omega)}{\sin\Omega}\mathbf{v}_{\text{pred}} + \frac{\sin(\alpha\Omega)}{\sin\Omega}\mathbf{v}_{\text{obs}}$$
  *(Uwaga: `max_coast_windows = 0` w finalnej konfiguracji — empirycznie okazało się, że „coasting" FOE na nieważnych oknach wprowadza fałszywe odrzucenia przy zatrzymaniu kamery).*

#### 12.4. Pomiar rozkładu tła w bieżącym oknie (`BackgroundFlowStats`)
Po wyznaczeniu ważnego FOE mierzymy bezpośrednio w bieżącym oknie **rzeczywiste parametry szumu tła** (ważone przez $w_{\text{eff}} = w_{\text{base}} \cdot r_{\text{Cauchy}} \cdot w_{\text{FOE}}$):
- niepewność kątową samego estymatora FOE: $\delta_{\text{FOE}} = 5^\circ + 10^\circ \cdot (1 - \text{conf}) \in [5^\circ,\; 15^\circ]$,
- rzeczywistą średnią tła $\mu_{\text{bg}} \in [0{,}45;\; 0{,}78]$ i odchylenie $\sigma_{\text{bg}} \in [0{,}18;\; 0{,}42]$ (na wektorach z $d_i \ge -0{,}25$),
- rzeczywisty bazowy odsetek szumowych naruszeń tła $p_{\text{bg}} \in [0{,}02;\; 0{,}22]$.

---

### Blok 13: Adaptacyjna filtracja cheiralności + Strefa FOE + Joint Segmentation + Pętla `M3 → M2`

#### 13.1. Ocena wyłącznie na dokładnej masce komórek klastra
Zamiast zbierać wektory Normal Flow z prostokątnego bounding boxa (który w rogach zawiera mnóstwo statycznego tła!), rzutujemy dokładną maskę komórek `lab == cid` (z dylatacją `1` komórki = `4 px`) na pół-rozdzielczość SAE `320×240` i zbieramy wektory z obu kanałów `ON` i `OFF`.

#### 13.2. Geometryczna strefa niepewności kątowej wokół FOE
Gdy punkt obrazu leży pod małym kątem $\psi_i$ od kierunku FOE $\hat{\mathbf{v}}$ ($\sin\psi_i = \|\mathbf{r}_i \times \hat{\mathbf{v}}\|$), nawet mały błąd położenia FOE ($\delta_{\text{FOE}} \approx 8^\circ$) powoduje **ogromny błąd kątowy kierunku epipolarnego $\mathbf{u}_{\text{epi}}$** (na samym punkcie FOE kierunek jest nieokreślony — osobliwość!). Wynika to z trygonometrii sferycznej:
$$\sin\Delta\phi_i = \min\!\left(1,\; \frac{\sin\delta_{\text{FOE}}}{\max(\sin\psi_i,\; 10^{-6})}\right)$$
Dla każdego wektora $i$ stosujemy dwa spójne mechanizmy:
1. **Waga wiarygodności:** $w_i = \cos\Delta\phi_i = \sqrt{1 - \sin^2\Delta\phi_i} \in [0, 1]$ (w samej strefie FOE waga spada płynnie do `0`).
2. **Lokalny margines naruszenia:** wektor uznajemy za naruszający cheiralność tylko gdy $d_i < -\max(0{,}05;\; 0{,}6\sin\Delta\phi_i)$.

#### 13.3. Statystycznie adaptacyjne progi testu hipotezy (z korektą korelacji przestrzennej)
Zamiast sztywnych, arbitralnych progów (`0,12` i `0,37`), każdy klaster o sumarycznej efektywnej wadze wektorów $W_{\text{eff}} = \sum w_i$ testujemy przeciwko **zmierzonemu rozkładowi tła w bieżącym oknie**. Ponieważ sąsiednie piksele po dwukrotnym `BoxBlur(r=2)` są przestrzennie skorelowane, wyznaczamy efektywną liczbę niezależnych obserwacji:
$$n_{\text{ind}} = \max\!\left(1{,}0,\; \frac{W_{\text{eff}}}{8{,}0}\right)$$
a następnie adaptacyjne progi testu jedno- i dwustronnego (im mniejszy/bardziej zaszumiony klaster, tym ostrożniejszy próg!):
$$\tau_{\text{dot}} = \text{clip}_{[0{,}15;\,0{,}48]}\!\left(\mu_{\text{bg}} - 0{,}26 - 1{,}5\,\frac{\sigma_{\text{bg}}}{\sqrt{n_{\text{ind}}}}\right)$$
$$\tau_{\text{viol}} = \text{clip}_{[0{,}08;\,0{,}45]}\!\left(p_{\text{bg}} + 0{,}08 + 2{,}0\,\sqrt{\frac{p_{\text{bg}}(1 - p_{\text{bg}})}{n_{\text{ind}}}}\right)$$
Klaster przechodzi filtr jako **IMO**, gdy:
$$\text{vfrac} \ge \tau_{\text{viol}} \quad\lor\quad \text{mdot} < \tau_{\text{dot}}$$
(lub awaryjnie gdy ma `< 4` efektywnych wektorów — zbyt mało danych do bezpiecznego odrzucenia). Dodatkowo oznaczamy silne, pewne detekcje flagą **`strong_imo`**: `sum_w >= 8` oraz (`vfrac >= max(0,25; tau_viol + 0,08)` lub `mdot < min(0,20; tau_dot - 0,10)`).

#### 13.4. Joint Segmentation (autorski 2. przebieg inspirowany Hua, Yuan & Fermüller, `arXiv:2507.14500`, 2025)
Jeśli w Przebiegu 1 silne, **nie-ratowane** klastry IMO zajmują co najmniej **`joint_min_imo_cells = 120` komórek** (`~1920 px²`), budujemy maskę wykluczenia `imo_grid`, **wycinamy z niej wektory Normal Flow**, powtarzamy estymację FOE wyłącznie na czystym statycznym tle i wykonujemy finalną filtrację klastrów względem odszumionego FOE. W testach syntetycznych przy gigantycznym IMO zajmującym `38%` kadru zmniejsza to błąd FOE z **`62,5° → 0,1°`**!

#### 13.5. Pętla zwrotna `M3 → M2`: Track-Assisted Epipolar Gating
- **Problem:** gdy już śledzony obiekt IMO chwilowo skręci i porusza się niemal dokładnie wzdłuż linii epipolarnej od FOE (tzw. **ślepa plama epipolarna**), jego wektory Normal Flow chwilowo spełniają warunek cheiralności tła i Moduł II by go odrzucił, zrywając ciągłość śledzenia.
- **Rozwiązanie:** przed uruchomieniem Modułu II tracker DVS-SORT wykonuje **niemutującą predykcję** potwierdzonych ścieżek (`predict_confirmed_priors` z kompensacją rotacji IMU-CMC). Moduł II przeprowadza ściśle **ekskluzywne przypisanie 1-do-1** niepokrytych silnych ścieżek do odrzuconych klastrów z **pięcioma twardymi bezpiecznikami przeciw „lock-in" na tle**:
  1. Ścieżka musiała wcześniej mieć min. **`epipolar_hits >= 2`** (silne, samoistne naruszenia cheiralności — lub `>= 3` dla pełnego ruchu radialnego przy `IoU >= 0,35`).
  2. Limit kolejnych ratunków: **`consec_rescues < 2`** (po 2 oknach bez samoistnego dowodu cheiralności ratunek wygasa — obiekt nigdy nie „przyklei się" na stałe do ściany!).
  3. Kontrola skali: stosunek pól $\max(A_{\text{cl}}/A_{\text{tr}}, A_{\text{tr}}/A_{\text{cl}}) \le 2{,}5$ oraz klaster nie przekracza **`25%` powierzchni kadru** (eliminacja wielkich klastrów tła).
  4. Zgodność geometryczna i częściowo-epipolarna: dla klastrów blisko-epipolarnych (`mdot < 0,55` lub `mdot < 0,68 ∧ vfrac >= 0,08`) wystarczy `IoU >= 0,20` lub dystans centroidu `<= 36 px`; dla czysto radialnych wymagane ścisłe `IoU >= 0,35`.
  5. **Brak sprzężenia dodatniego:** klaster uratowany (`track_rescued = true`) **nie zwiększa** `epipolar_hits` ani `intrinsic_hits` w trackerze i **nie wchodzi** do maski wykluczenia w Joint Segmentation Pass 2!

---

## 5. Moduł III: Lekki tracker DVS-SORT, konsolidacja i rekonstrukcja masek (Bloki 14–16)

- **Pliki źródłowe:** `python/evimo2/detector.py` (`consolidate_imo_clusters`, `refine_confirmed_mask`), `python/evimo2/tracker.py`, `cpp/include/tracker.hpp`.
- **Kontekst literaturowy:** adaptacja **SORT** (**Bewley et al., ICIP 2016**) i śledzenia obiektów dynamicznych z DVS+IMU (**Falanga, Kleber & Scaramuzza, *Science Robotics*, 2020**), rozszerzona o autorskie **IMU-CMC z żyroskopu** (zamiast dopasowania cech obrazu jak w BoT-SORT/StrongSORT), centroid ważony zdarzeniami i czas ciągły $\Delta t$.

### Blok 14: Konsolidacja fragmentów po M2 + Ekstrakcja centroidu + $SO(3)$ IMU-CMC z Jacobianem prędkości
1. **Post-M2 Konsolidacja fragmentów (`consolidate_imo_clusters`, `merge_gap_cells = 2`):**
   - W kamerze DVS jednolity obiekt bez tekstury w środku generuje zdarzenia głównie na krawędzi natarcia i spływu, przez co po Module II bywa rozbity na 2–3 osobne klastry odległe o `4–8 px`.
   - Rozwiązanie: tworzymy tymczasowo rozszerzoną maskę `bridged = dilate(imo_mask, 2)`, uruchamiamy na niej CCL i **rzutujemy scalone etykiety z powrotem wyłącznie na pierwotne komórki `imo_mask`** (`raw_lab = imo_mask ? glab : 0`).
   - **Zero dodanych komórek tła**, za to fragmenty jednego obiektu dostają wspólne ID jeszcze przed trackerem! Flagi propagują się bezpiecznie: `strong` przez **OR** (wystarczy jeden silny fragment), `rescued` przez **AND** (klaster jest „ratowany" tylko jeśli *wszystkie* jego fragmenty były ratowane).
   - **Efekt empiryczny:** fragmentacja spada z **`1,52 → 1,04` klastra/obiekt**, a liczba unikalnych ID trackera spada o **`−57%`** (`248 → 106`).
2. **Ekstrakcja detekcji (`extract_cluster_detections`, `min_events = 10`) i rzutowanie na płaszczyznę promieni ($z=1$):** wyznaczamy nie środek prostokąta bboxa (który skacze przy pojawieniu się 1 odstającego piksela), lecz **centroid ważony zdarzeniami** $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz ciasny bounding box $(x_0, y_0, w, h)$ (min. `4×4 px`), po czym rzutujemy pomiar do bezwymiarowych kątów $x_n = (\bar{x}_{\text{ev}}-c_x)/f_x$, $y_n = (\bar{y}_{\text{ev}}-c_y)/f_y$, $w_n = w/f_x$, $h_n = h/f_y$ `[rad]`.
3. **Natywne $SO(3)$ IMU-CMC z dokładnym Jacobianem rzutowym prędkości:** przed asocjacją całkujemy obrót kamery między poprzednim i bieżącym oknem $\Delta R = R_{wc}(t_{\text{curr}})^T R_{wc}(t_{\text{prev}})$ (krok `2 ms`) i obracamy zarówno promień pozycji $\mathbf{r}' = \Delta R \cdot [x_n, y_n, 1]^T$ ($x_n' = r'_x/r'_z,\; y_n' = r'_y/r'_z$), jak i **wektor prędkości kątowej** dokładną pochodną projekcji perspektywicznej:
   $$\dot{\mathbf{r}}' = \Delta R \cdot \begin{bmatrix} v_{x,n} \\ v_{y,n} \\ 0 \end{bmatrix}, \qquad v'_{x,n} = \frac{\dot{r}'_x - x_n' \dot{r}'_z}{r'_z}, \qquad v'_{y,n} = \frac{\dot{r}'_y - y_n' \dot{r}'_z}{r'_z}$$
   Zapobiega to gubieniu tracków i błędnemu kierunkowi predykcji nawet przy gwałtownych obrotach *roll* wokół osi optycznej $Z$!

### Blok 15: Blokowo-rozsprzęgnięty 6-stanowy Filtr Kalmana w przestrzeni promieni (Ray-Space) + Algorytm Węgierski $O(M^3)$
1. **Wektor stanu 6D w znormalizowanej przestrzeni promieni (`[rad, rad/s]`):**
   $$\mathbf{x} = \begin{bmatrix} x_n & v_{x,n} & y_n & v_{y,n} & w_n & h_n \end{bmatrix}^T, \qquad \mathbf{z} = \begin{bmatrix} x_{n,\text{det}} & y_{n,\text{det}} & w_{n,\text{det}} & h_{n,\text{det}} \end{bmatrix}^T$$
   - **Dlaczego znormalizowana przestrzeń promieni (`z = 1`) zamiast pikseli?** Wszystkie kowariancje szumu procesu i pomiaru wyrażone w `[rad², (rad/s)²]` (odniesione fizycznie do $f_{\text{ref}} = 555\text{ px}$) są **w 100% niezmiennicze względem zmiany rozdzielczości matrycy i ogniskowej obiektywu** (np. Prophesee Gen3 `640×480` vs GenX320 `320×320` — w teście skalowania `0,5×` stan promieniowy zgadza się z dokładnością `< 10⁻¹²`!).
   - **Dlaczego brak pochodnych $\dot{w}_n, \dot{h}_n$ (w przeciwieństwie do klasycznego SORT dla RGB)?** Klastry DVS są krawędziowe i ich rozmiar potrafi nagle skoczyć przy obrocie obiektu; pochodna $\dot{w}_n$ wywołuje niestabilne „oddychanie" i eksplozję ramki. Zamiast tego $w_n, h_n$ są modelowane jako **wolnozmienny błąd losowy (*random walk*)**.
   - **Dlaczego rozsprzęgnięcie blokowe?** Ponieważ macierze $F, H, Q, R, P_0$ są blokowo-diagonalne (`2×2` dla $[x_n, v_{x,n}]$, `2×2` dla $[y_n, v_{y,n}]$, `1×1` dla $w_n$ i `1×1` dla $h_n$), implementacja jest **matematycznie w 100% równoważna pełnemu 6×6 KF**, ale **nie wymaga żadnego odwracania macierzy $4\times 4$** — każda innowacja $S = P_{00} + R$ jest skalarem!
   - **Kluczowe parametry:** $\sigma_{v0} = 200/555 \approx 0{,}36\text{ rad/s}$, skalowanie szumu procesu rzeczywistym czasem $\Delta t_n = \max(\Delta t / 0{,}033,\; 0{,}25)$ dla okien adaptacyjnych (`q_pos_rad2 = 4/555²·dt_n`, `q_vel_rad2 = 4000/555²·dt_n`, `q_sz_rad2 = 6/555²·dt_n`), szum pomiaru `r_pos_rad2 = 9/555²`, `r_sz_rad2 = 16/555²`, reset po luce `> 0,25 s`.
2. **Globalnie optymalna asocjacja (Kuhn–Munkres / Algorytm Węgierski $O(M^3)$):** zaimplementowany od zera w czystym C++17 i NumPy (bez SciPy) z kątową bramką dopuszczalności `IoU >= 0,15` lub `dist_rad <= max_dist_rad` (`48/555 ≈ 0,0865 rad ≈ 5,0°`) i hybrydowym kosztem:
   $$C_{t,d} = 0{,}7\,(1 - \text{IoU}_{t,d}) + 0{,}3\,\min\!\left(\frac{\text{dist}_{\text{rad},t,d}}{\text{max\_dist\_rad}},\; 1{,}0\right)$$

### Blok 16: Stabilna aktualizacja Josepha, Histereza narodzin i Post-M3 Domknięcie masek
1. **Aktualizacja kowariancji w formie Josepha:**
   $$\mathbf{P}_{\text{new}} = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}\,(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$$
   Gwarantuje symetrię i dodatnią określoność macierzy kowariancji nawet przy długiej pracy w arytmetyce zmiennoprzecinkowej.
2. **Histereza narodzin i wygaszania:**
   - Ścieżka jest **potwierdzona** (`confirmed`), gdy ma przynajmniej 1 samoistne trafienie (`intrinsic_hits > 0`) oraz: `hits >= min_hits (2)` **LUB** nagły bardzo duży obiekt `last_events >= 3500` (nie tracimy pierwszej klatki dużego bliskiego IMO!).
   - Wycina pojedyncze 1-klatkowe migotania szumu/paralaksy (`n_suppressed_clusters`).
   - Ścieżka przeżywa chwilową okluzję do `max_age = 3` okien bez pomiaru.
3. **Post-M3 Morfologiczne domknięcie i wypełnienie dziur (`refine_confirmed_mask`, `close_r = 1`, `fill = true`):**
   - Wykonywane **WYŁĄCZNIE na potwierdzonych przez tracker M3 klastrach IMO** (dla każdego `cid` osobno, w ciasnym prostokącie ROI z marginesem w C++17 → narzut `< 0,7 ms`!).
   - **Dlaczego to działa tu, a szkodziło w Module I?** Ponieważ tło paralaksy zostało już całkowicie wycięte przez Moduł II i migotania przez Moduł III! Domknięcie `close_r = 1` + `fill_holes` (4-sąsiedztwo od brzegu ROI) zamyka puste wnętrze obiektu między krawędzią natarcia a spływu, podnosząc **`fIoU` o `+6,1 do +9,2 pp`** i **`F1` o `+5,5 pp`** przy zachowaniu czystego tła!

---

## 6. Inżynieria wydajności C++17 (ARM / RPi 5) i wielowątkowość

- **Flagi kompilacji (`cpp/CMakeLists.txt`):** `cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DEVIMO2_NATIVE_ARCH=ON` (`-O3 -fno-math-errno -march=native -std=c++17 -pthread -Wall -Wextra -Wno-psabi`, czysty C++17 STL, zero zależności).
- **Cztery fale optymalizacji wydajnościowych (do `~3–4×` przyspieszenia end-to-end przy `0` różnicach bitowych `1T == 2T == 4T == Python`):**
  1. **Fuzja `warp()` bez alokacji `vector<Mat3>` (`rotcomp.hpp`):** prekomputowane `M_grid`, kursor monotoniczny `ki`, wektorowy Rodrigues z aproksymacją Taylora 4. rzędu (`th2 < 1e-3`, błąd `< 1e-13`) → etap `warp` przyspieszył **4,8–5,5×** (`11,6 ms → 2,1 ms`).
  2. **Bezpośrednia wektoryzacja SIMD i cache locality (`detector.hpp`, `epipolar.hpp`, `camera.hpp`):**
     - **Sfuzjonowany `double_box_blur` w pamięci L1D (`30–41 KB` na rdzeń, *in-place*):** łączy normalizację `buf *= scale` oraz dwa przebiegi `box_blur(r=2/3)` za pomocą dwóch buforów pierścieniowych i wskaźników `__restrict__` (czysty ARM64 NEON / AVX2), całkowicie usuwając pełnoklatkowy bufor pośredni `local_tmp` (`4,92 MB`) i redukując ruch LPDDR4X rozmycia **`3,5×`** (`34,4 MB → 9,84 MB`) przy `0 ULP` różnicy; ta sama fuzja w M2 sprawia, że całe SAE mieści się w `2 MB` L3 RPi 5.
     - **Fuzja `combine + row_sum + cell_mask` w `detect_imo`:** dla kadrów podzielnych przez 4 (`640×480`, `320×320`) pomija alokację i zapis pełnoklatkowej mapy `float D` (`1,23 MB`), wyznacza `s_mean` z `480` sum wierszy bez osobnego odczytu `S` oraz pakuje `D >= tau` w maskę `uint16_t` (`38 KB` w L1), przez co downsampling `4×4` pomija ~85–95% klatki bez dotykania `S` w RAM (**~50% mniejszy ruch LPDDR4X w Module I**).
     - **Kompaktowy `UndistortLUT::Bearing2D` (`camera.hpp`):** redukcja rozmiaru tablicy LUT z `24 B/px` (`7,37 MB`) do `16 B/px` (`4,91 MB`, `−33%` bez utraty precyzji `double`), plus SoA `float` w 320-punktowym skanie Fibonacciego, `std::nth_element` zamiast `std::sort`, zamiana `std::hypot` na `std::sqrt` i ciasne ROI w `refine_confirmed_mask` (`< 0,7 ms`).
  3. **Współdzielony `NormalFlowCache` i dynamiczny *work-stealing* (`epipolar.hpp`):** jednorazowa, 4-rdzeniowa prekalkulacja bezpierwiastkowego **Benosman OLS `3×3` + $R^2$** na unii aktywnych komórek klastrów (współdzielona między Pass 1 i Pass 2 JointSeg, skalująca się na 4 rdzenie nawet dla 1 dużego klastra) oraz przydział klastrów od największego pola przez atomowy licznik. Zastąpienie 320-pkt skanu Fibonacciego przez dokładny `3×3` Newton **Primal L2-SVM** (Yuan et al., *ICCV* 2025) zredukowało liczbę operacji FLOP w Bloku 12 o **`~60×`**.
  4. **Deterministyczna 4-rdzeniowa pula wątków [`PersistentThreadPool`](../cpp/include/thread_pool.hpp) (czysty C++17 STL, zero OpenMP/TBB):**
     - Zastąpiła wcześniejszy 2-wątkowy `PersistentWorker`: obsługuje dowolne `--threads N` (domyślnie `2` w `configs/rpi5_genx320_mipi.json` — zostawiając 2 wolne rdzenie dla MIPI CSI-2, IMU `1 kHz` i OS), bez alokacji na stercie per wywołanie, z architektonicznie niezależnym, ograniczonym zegarem `steady_clock` aktywnym oczekiwaniem (`~250 µs` z wykrywaniem wywłaszczenia OS i `0%` CPU w bezczynności) oraz ochroną przed zakleszczeniem zagnieżdżonym (`InWorkerGuard`).
     - Równolegle wykonuje: `undistort`, `warp`, 4-kanałowy `residual_map` (scatter + `double_box_blur` + `combine`), przypisanie etykiet zdarzeniom, 4-drożny rozrzut `SAE` (`ON/OFF × górna/dolna połówka Y`), Cauchy-IRLS / `bg_stats` (oraz opcjonalny *legacy* skan 320 pkt z uporządkowaną redukcją `0 ULP`), `NormalFlowCache` i filtrację klastrów.

### 6.1. Zmierzona wydajność na PC x86 oraz fizycznym Raspberry Pi 5 (ARM64 Cortex-A76)

- **PC x86 (`Intel Core i5-13500H`, `640×480` VGA, `adaptive 15–40 ms`):**
  - Po 4 ulepszeniach SOTA (`Benosman OLS + Yuan L2-SVM`): na pełnych 10 sekwencjach DEV-10 (`2T` Adaptive) **`4,52–7,62 ms/okno`** (**`1,97×–8,85× RT`**, o **`~19%` szybciej** na najcięższych `scene13_05`/`scene13_01` vs wcześniejsze `9,11–9,37 ms`); na 9 sekwencjach Blind Hold-Out (`2T`) **`5,04–6,41 ms/okno`** (**`2,53×–6,13× RT`**, `−15..−26%` szybciej); na `4T` `scene13_05` przyspieszyło do **`6,24 ms` (`13,67 Mev/s`, `2,40× RT`)**.
- **Fizyczne Raspberry Pi 5 (4× ARM Cortex-A76 `2,4 GHz`, Active Cooler, `-DEVIMO2_NATIVE_ARCH=ON`, pełne sekwencje `--max-windows 0`, pełne VGA `640×480`):**
  - Pomiar sprzętowy finalnego silnika ze wszystkimi **4 ulepszeniami SOTA** (`Skog MV+ARE + Benosman OLS/R² + Yuan L2-SVM + Ray-Space KF`) na **4 pełnych sekwencjach EVIMO2v2** (`882` okna po warmupie, **`69 205 047` zdarzeń**, `15,61 s` ciągłego materiału — w tym 427-oknową `scene13_01` przy `100%` okien `15 ms` i `~5,7 Mev/s`):

| Pełna sekwencja (`640×480` VGA) | Okien / Zdarzeń | `1T` [ms] (RT) | `2T` [ms] (RT) | `3T` [ms] (RT) | **`4T` średnia** | **`4T` p50 / p95 / max** | **`4T` RT factor** | **`4T` Przepustowość** | Okna `≤ wlen` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scene13_00` (`1,56 s`) | `78` / `5,02 M` | 19,34 (1,04×) | 13,12 (1,53×) | 13,38 (1,50×) | **11,51 ms** | 11,30 / 13,50 / 13,82 ms | **1,74× RT** | 5,59 Mev/s | `78/78` (`100,0%`) |
| `scene14_03` (`5,42 s`) | `244` / `16,41 M` | 19,54 (1,14×) | 12,94 (1,72×) | 12,81 (1,74×) | **11,17 ms** | 11,60 / 13,98 / 15,27 ms | **1,99× RT** | 6,02 Mev/s | `243/244` (`99,6%`) |
| `scene13_05` (`2,18 s`) | `133` / `10,85 M` | 21,18 (0,77×) | 14,27 (1,15×) | 14,10 (1,16×) | **12,24 ms** | 11,77 / 14,61 / 15,68 ms | **1,34× RT** | 6,67 Mev/s | `130/133` (`97,7%`) |
| `scene13_01` (`6,45 s`) | `427` / `36,92 M` | 21,73 (0,69×) | 14,22 (1,06×) | 14,05 (1,07×) | **12,13 ms** | 11,97 / 14,08 / **14,78 ms** | **1,24× RT** | **7,13 Mev/s** | **`427/427` (`100,0%`!)** |
| **Łącznie (`15,61 s`)** | **`882` / `69,21 M`** | **20,84 ms** | **13,78 ms (`1,28×`)** | **13,64 ms (`1,30×`)** | **11,84 ms** | — | **`1,50×` RT** (`10,44 s`) | **6,63 Mev/s** | **`878/882` (`99,5%`!)** |

![Benchmark sprzętowy na fizycznym Raspberry Pi 5 (ARM64 Cortex-A76, pełne sekwencje VGA)](../results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png)

- **Wnioski z pomiaru na fizycznym Raspberry Pi 5:**
  - **100% okien `≤ 15 ms` na najcięższej `scene13_01` (`427/427`, max `14,78 ms` vs poprzednie `20,69 ms`!)** i **`99,5%` (`878/882`)** łącznie we wszystkich 4 sekwencjach (`17×` mniej przekroczeń budżetu niż przed ulepszeniami SOTA, dzięki spadkowi kosztu `epipolar` o `~27%`).
  - **Pełny czas rzeczywisty już na `2T` (`1,06×–1,72× RT`, łącznie `1,28×`) i `3T` (`1,07×–1,74× RT`, łącznie `1,30×`):** pozostawia **1–2 dedykowane rdzenie** na obsługę prawdziwego strumienia MIPI CSI-2, IMU `1 kHz` i systemu Linux bez *oversubscription* bariery! Zbliżony wynik `2T` i `3T` wynika z kwantyzacji 4-kanałowego `residual_map` i 4-buforowego `SAE` ($\lceil 4/2 \rceil = \lceil 4/3 \rceil = 2$ fale vs `1` fala w `4T`).
  - **Stabilność termiczna i determinizm:** w trakcie ponad minutowego obciążenia wielowątkowego temperatura ustabilizowała się na **`54,3°C`** (`−1,7°C` chłodniej niż przed SOTA, start `45,0°C`) przy **`throttled=0x0`**; **`1T == 2T == 4T` z `0` różnic bitowych** na wszystkich `882` oknach (`69,21 mln` zdarzeń) oraz `41/41` testów `test_numerics` na ARM64 (`hailort=ON`).
  - **Zapas pod docelowy zestaw Prophesee GenX320 (`320×320`):** matryca GenX320 ma **`3×` mniej pikseli** niż VGA `640×480`, więc domyślny profil `configs/rpi5_genx320_mipi.json` (**`"threads": 2`** — 2 rdzenie compute o niemal identycznym czasie co `3T` + 2 wolne rdzenie na MIPI CSI-2, IMU `1 kHz`, logikę robota i OS) zapewnia wielokrotny zapas mocy obliczeniowej — zweryfikowany bezpośrednio poniżej w teście HIL.

### 6.2. Weryfikacja strumieniowa HIL (`1.0× RT`, CPU/RAM/PMIC i profil Prophesee GenX320 `320×320`)

W celu weryfikacji pracy w czasie rzeczywistym bez fizycznej kamery MIPI (emulacja *Processor-in-the-Loop / Real-Time Dataset Replay*) uruchomiono 3-wątkowy benchmark [`cpp/apps/hil_replay/main.cpp`](../cpp/apps/hil_replay/main.cpp) wraz ze skryptem telemetrycznym [`scripts/tools/run_rpi5_hil_benchmark.sh`](../scripts/tools/run_rpi5_hil_benchmark.sh) na fizycznym **Raspberry Pi 5 Model B Rev 1.1** (`Governor: ondemand`, spoczynek PMIC **`1,63 W`**, `throttled = 0x0` we wszystkich 8 testach). Dwa wątki I/O podają zdarzenia (`MIPI 2 ms`, `500 Hz`) i próbki IMU (`1 kHz`) zgodnie z zegarem ściennym `1.0× RT` do `ImoPipeline::push_events()` / `push_imu()`, z logowaniem `2 Hz` obciążenia CPU, czystej sterty RAM (`RssAnon`, wolnej od `mmap` `.npy`), mocy PMIC i temperatury:

| Przypadek HIL (`1.0× RT`) | Rozdz. / T | Strumień | Comp śr. (p95) [ms] | E2E p50 / p95 [ms] | `≤ wlen` | CPU SoC | `RssAnon` | PMIC [W] ($\Delta$W) | `T_max` | Dropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`genx320_crop_s13_01_2t`** *(docelowy + ASYNC Sync)* | `320×320` `2T` | `2,14 Mev/s` | **5,12** (6,39) | **7,2 / 8,9** | **`100,0%`** | **19,7%** | 24,8 MB | **2,40 W (+0,77 W)** | `54,3°C` | **0** |
| **`genx320_crop_s14_03_2t`** *(docelowy + ASYNC Sync)* | `320×320` `2T` | `1,17 Mev/s` | **4,41** (6,25) | **6,4 / 8,5** | **`100,0%`** | **11,4%** | 25,3 MB | **2,11 W (+0,48 W)** | `53,8°C` | **0** |
| **`genx320_crop_s13_01_1t`** *(1 rdzeń!)* | `320×320` `1T` | `2,14 Mev/s` | **6,60** (7,86) | **8,6 / 10,3** | **`100,0%`** | **13,9%** | **11,4 MB** | **2,48 W (+0,85 W)** | `53,8°C` | **0** |
| **`genx320_scale_s13_01_2t`** *(stres 100% VGA w 320²)* | `320×320` `2T` | `5,73 Mev/s` | **6,91** (7,83) | **9,6 / 11,0** | **`100,0%`** | **27,4%** | 19,1 MB | **3,02 W (+1,39 W)** | `54,3°C` | **0** |
| `vga_s14_03_4t` | `640×480` `4T` | `2,87 Mev/s` | 12,31 (15,89) | 21,7 / 65,6 | `75,0%` | 46,4% | 34,0 MB | 3,28 W (+1,65 W) | `56,5°C` | **0** |
| `vga_s13_01_4t` | `640×480` `4T` | `5,73 Mev/s` | 13,94 (16,20) | 29,7 / 86,0 | `77,7%` | 80,5% | 35,5 MB | 4,55 W (+2,92 W) | `58,2°C` | `0,32%` |
| `vga_s14_03_2t` | `640×480` `2T` | `2,87 Mev/s` | 13,21 (17,15) | 42,2 / 90,2 | `63,0%` | 28,9% | 37,7 MB | 3,18 W (+1,55 W) | `56,5°C` | `3,37%` |
| `vga_s13_01_2t` | `640×480` `2T` | `5,73 Mev/s` | 14,73 (17,38) | 73,5 / 90,4 | `57,4%` | 49,5% | 35,1 MB | 3,92 W (+2,29 W) | `56,5°C` | `3,17%` |

- **Wykrycie i naprawa defektu sprzętowego LPDDR4X (`std::vector` → `std::deque`):** w pierwszym przebiegu HIL na RPi 5 kolejka `std::vector<RawEvent>` z `compact_events_locked(true)` w `push_events()` po dotknięciu limitu `500 000` zdarzeń na `VGA 2T` generowała `memmove` `7,8 MB × 500 Hz = ~3,9 GB/s` (dodatkowy rdzeń CPU `267,9%`, `21×` wyższa moc DDR `0,42 W`, załamanie czasu obliczeń `31,06 ms`, `53,6%` dropów). Przejście na **`std::deque<RawEvent>`** (`O(k)` usuwanie bloków z czoła bez `memmove`) oraz reużywalny `slice_ev_` przyspieszyło `VGA 2T` **`2,11×` (`31,06 → 14,73 ms`)**, ścięło `E2E p50` **`4,34×` (`318,8 → 73,5 ms`)** i zmniejszyło dropy **`16,9×`**.
- **Profil GenX320 (`320×320`):** wszystkie 4 konfiguracje osiągają **`100,0%` okien `≤ wlen` i `0` dropów** (w tym `1T` z płaską stertą **`11,4 MB`** oraz stres `5,73 Mev/s` z mocą obliczeniową `12,44 Mev/s`), a docelowy `2T` zużywa **`11,4–19,7%` SoC** i **`+0,48..+0,77 W` PMIC** przy włączonym `Online Auto-Sync ASYNC`.

![Porównanie profili HIL na fizycznym Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png)

![Szeregi czasowe telemetrii HIL 2 Hz (CPU, RAM, PMIC, Temp) na Raspberry Pi 5](../results/v2_epipolar_foe/sota_eval/rpi5_hil_timeseries.png)

### 6.3. Opcjonalny tor hybrydowy CPU + akcelerator AI Hailo-8 (`PI-RefineNet` QAT-INT8)

Na gałęzi głównej `hailo_new_main` obok bazowego, **w 100% beztreningowego (*unsupervised*)** toru `0 NN` (czyste CPU RPi 5) wpięto bezpośrednio w [`ImoPipeline`](../cpp/include/pipeline.hpp) (flaga `--hailo-hef <plik.hef>`, opcjonalne `libhailort` auto-wykrywane w `CMakeLists.txt`, `0` narzutu bez flagi) **opcjonalny nadzorowany moduł rafinacji** (*supervised offline* wyłącznie na maskach GT ze zbioru treningowego `DEV-10`, **100% ZERO-GT w runtime**) pomiędzy Modułem II a Modułem III (`CPU [M1+M2] → Hailo-8 [PI-RefineNet INT8] → CPU [M3 DVS-SORT]`), przeznaczony pod **Raspberry Pi AI HAT+ (Hailo-8, `26 TOPS`)**.

**Cel fizyczny i zasada działania sieci:**
`PI-RefineNet` nie uczy się tekstur ani wyglądu obiektów — całą ścisłą fizykę (`Undistort LUT`, `Warp SO(3)` z IMU, niespójność $D_{\text{pol}}$, Benosman `3×3` OLS i solver Yuan L2-SVM FOE) liczy CPU. Sieć operuje na **10-kanałowym tensorze map fizycznych** w siatce komórek `4×4 px` i uczy się: **(1) odróżniać zwartą, spójną przestrzennie plamę naruszeń geometrii epipolarnej (IMO) od rozproszonego szumu krawędzi tła** (resztkowa paralaksa, drobne błędy de-rotacji, migotanie statycznych krawędzi przy ZUPT) oraz **(2) wypełniać wnętrze obiektu między krawędzią wiodącą a spływową**, znosząc fragmentację konturową kamery DVS (co skraca tracker M3 `5×`).

**10 kanałów wejściowych (`[gh, gw, 10]`, 100% ZERO GT, fuzjowana pętla `4T` w [`hailo_refiner.hpp`](../cpp/include/hailo_refiner.hpp) ↔ [`refine_features.py`](../python/evimo2/refine_features.py), parytet `MAE ≤ 2,34e-7`, `1T == 4T` `0/192k` różnic, bezpośredni zapis `UINT8` do 16 KB-wyrównanego bufora DMA `AlignedDmaBuffer`):**

| Kanał | Nazwa i definicja (`4×4 px`) | Zakres | Uzasadnienie fizyczne (dlaczego właśnie ten kanał?) |
| :---: | :--- | :---: | :--- |
| **0–1** | `D_pol_mean`, `D_pol_max` | `[0, 1]` | Ciągła niespójność M1 *przed* twardym progiem $\tau$ (średnia + ostry pik dla małych obiektów). |
| **2** | `log_S_norm` = `ln(1 + S_cell / S_mean) / 3,5` | `[0, 1]` | Względna gęstość zdarzeń (uniezależnia sieć od bezwzględnego tempa strumienia zdarzeń). |
| **3** | `early_late_bal` = `(L − E) / (L + E + 2)` | `[-1, 1]` | Krawędź wiodąca (`+1`) vs spływowa (`-1`) — pozwala zamknąć wnętrze poruszającej się bryły. |
| **4** | `sae_grad_mag` = `clip(mean(||∇T||) / 0,15)` | `[0, 1]` | Amplituda gradientu Benosman `3×3` OLS ($R^2 \ge 0,65$) — oddziela gładki ruch od szumu. |
| **5** | `cheir_viol_frac` ($\mathbf{u}_{\text{epi}}\cdot\mathbf{n} < -0,05$) | `[0, 1]` | Bezprogowa mapa lokalnych naruszeń cheiralności względem FOE — główny wyróżnik IMO. |
| **6** | `epi_dot_mean` ($\overline{\mathbf{u}_{\text{epi}}\cdot\mathbf{n}}$) | `[-1, 1]` | Ciągła zgodność Normal Flow z geometrią epipolarną (`+1` tło, `-1` IMO, `~0` ślepa plama/ZUPT). |
| **7–8** | `m1_cand_mask`, `m2_imo_mask` | `{0, 1}` | Maska kandydatów M1 (umożliwia ratowanie) + priorytet M2 (podczas treningu z **dropoutem**). |
| **9** | `is_moving_cam` (Skog MV+ARE ZUPT + ważny FOE) | `{0, 1}` | Przełącza kontekst sieci: w ruchu (1) dominuje cheiralność Ch 5–6; w ZUPT (0) tłumienie migotania. |

- **Architektura wzorowana na Mini-UNet ([`refine_net.py`](../python/evimo2/refine_net.py), [`compile_hef.py`](../scripts/hailo/compile_hef.py)):** `PIRefineNet` (`base_ch = 16`, **`341 233` param. treningowych / `340 689` po złożeniu `Conv+BN` ≈ `333 KB` INT8**, **`0,667 GMAC`** dla VGA `120×160` i **`0,222 GMAC`** dla GenX320 `80×80`): Enkoder `enc1(10→16, 3,8k)` → `enc2(32, 14,0k)` → `enc3(64, 55,6k)` → `bottleneck(96, dilation=2, 138,6k — pole recepcyjne ~45% kadru!)` → Dekoder `dec3(92,3k)` → `dec2(27,7k)` → `dec1(9,3k)` ze `Skip Connections` (`Upsample nearest` + `Concat`) → `head 1×1 + Sigmoid (17)`. Wybrano Mini-UNet z 4 powodów: (a) szerokie pole recepcyjne zamykające dziury wewnątrz obiektów, (b) `Skip Connections` zachowujące ostrą lokalizację krawędzi `4×4 px`, (c) brak warstw gęstych `FC` → działa na dowolnej rozdzielczości (`120×160` i `80×80`), (d) wyłącznie **7 natywnych operatorów Hailo-8** (`Conv, Clip/ReLU6, MaxPool, Resize/nearest, Concat, Constant, Sigmoid`) → kompilacja w **Hailo DFC 3.34.0 (`opt_level=1`, `calibset_size=256` z DEV-10)** jako **Single-Context INT8** (`0,0 Mbps` DDR, `11–12%` SRAM): [`pi_refinenet_dev10_hailo8.hef`](../models/pi_refinenet_dev10_hailo8.hef) (`1 504,3 KB`) oraz [`pi_refinenet_genx320_hailo8.hef`](../models/pi_refinenet_genx320_hailo8.hef) (`1 444,8 KB`).
- **Fizyczny benchmark na Raspberry Pi 5 + AI HAT+ (`HailoRT 4.23.0`, PCIe Gen 3 `8,0 GT/s`, [`rpi5_hailo8_benchmark.json`](../results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_benchmark.json) + [`rpi5_hil_hybrid_summary.json`](../results/v2_epipolar_foe/hailo_refine/rpi5_hil_hybrid_summary.json)):**
  - **Izolowany NPU vs CPU:** VGA `120×160`: CPU `1T/2T/4T` = `57,29 / 30,16 / 18,85 ms` (`99,6%` CPU, `7,25 W`) → **Hailo-8:** **`0,742 ms` HW** (`2 550 FPS`), **`1,115 ms` `UINT8` b=1** (`897 FPS`, **`16,9×` vs `4T` / `51,4×` vs `1T`**, `2,23 W` PMIC), parytet krzemu (64 Hold-Out): `MAE = 0,00196`, `r = 0,99979`, zgoda maski **`99,954%`**, `cell-F1 = 48,96%` vs ONNX `48,85%` (`Δ = +0,105 pp`). GenX320 `80×80`: CPU `1T/2T/4T` = `19,70 / 10,42 / 6,27 ms` → **Hailo-8:** **`0,316 ms` HW** (`7 612 FPS`), **`0,539 ms` `UINT8` b=1** (`1 856 FPS`, **`11,6×` vs `4T` / `36,6×` vs `1T`**, `1,98 W` PMIC), parytet krzemu: `MAE = 0,00220`, `r = 0,99978`, zgoda **`99,913%`**, `cell-F1 = 51,27%` vs ONNX `51,16%` (`Δ = +0,113 pp`).
  - **Łączny 1-procesowy HIL `1.0× RT` (C++17 `ImoPipeline` + `libhailort` 16 KB DMA, `throttled=0x0`):**
    - **Docelowy GenX320 `320×320` (`2T + Hailo-8`):** **`5,39 ms`** (`scene14_03`, `3,90× RT`, `13,3%` CPU, `2,38 W`) oraz **`5,87 ms`** (`scene13_01`, `2,57× RT`, `21,8%` CPU, `2,84 W`, narzut netto zaledwie **`+0,79..+0,95 ms`**, `hailo = 1,29–1,33 ms`, `track` skrócony `5×` do `0,08–0,09 ms`!), **`100,0%` okien `≤ wlen`**, **`0 / 42,6M` dropów**, `26,3–26,6 MB` RAM, `T_H8 = 43,3 °C`. Działa w RT nawet na **1 rdzeniu ARM (`1T + Hailo-8`: `8,07 ms`, `1,87× RT`, `100,0% ≤ wlen`, `13,0 MB` RAM, `0` dropów)**!
    - **Pełne EVIMO2 VGA `640×480` (`4T + Hailo-8`):** `scene14_03` (`67 Hz`): `13,93 ms` (`hailo = 2,67 ms`, `1,66× RT`); `scene13_01` (`5,73 Mev/s`, `50 Hz / dt_min=20 ms`): **`18,58 ms` (`1,08× RT`, `6,18 Mev/s` vs `6,27 Mev/s` `0 NN` = `-1,4%`, `99,59%` z `76,2M` zdarzeń bez dropu)** — fizyczny sufit 4 rdzeni Cortex-A76 na VGA wynosi `~6,2 Mev/s`.
- **Bezwyciekowa walidacja jakości, luka generalizacji i test Zero-Shot Cross-Camera (`4 954` okien z `19` sekwencji `left_camera`, pełny E2E M3 + `480×640 px-mIoU`):**
  - **Protokół A — Blind Hold-Out 9/9 (`Train: 8 DEV-10`, `Val: 2 DEV-10` → `Test: 9 nietkniętych sekwencji, 2 629 okien`, `tau_nn = 0,35`):**
    - **`ALL-9` (`PI-RefineNet QAT + M3` vs `0 NN`):** `Std F1`: **`49,0% → 66,8%` (`+17,8 pp`)**, `FPR`: **`8,02% → 2,77%` (`2,9× ↓`)**, `ev-fIoU`: **`56,6% → 59,9%` (`+3,4 pp`)**, `AllMov F1`: **`46,0% → 61,6%` (`+15,5 pp`)**, `SlowRec`: **`28,4% → 39,6%` (`+11,1 pp`)**, gęste `480×640 px-mIoU (All)`: **`21,6% → 30,8%` (`+9,2 pp`)**, puste klatki `P=0`: `EmpFPR` **`8,52% → 1,28%` (`6,7× ↓`)**, `ZFA` **`14,5% → 81,0%` (`5,6× ↑`)**!
    - **`MOV-5` (ruch 6-DoF):** `Std F1` **`42,6% → 58,1%` (`+15,5 pp`)**, `FPR` **`3,58% → 1,18%` (`3,0× ↓`)**, `ev-fIoU` **`45,7% → 50,1%` (`+4,4 pp`)**, `px-mIoU (All / Fast)` **`20,9% → 26,1%` / `29,3% → 33,1%`**, `P=0 EmpFPR` **`4,22% → 0,91%` (`< 1%`!)**, `ZFA` **`23,8% → 82,7%`**.
    - **`STAT-4` (spoczynek ZUPT):** `Std F1` **`57,0% → 77,7%` (`+20,7 pp`)**, `FPR` **`13,57% → 4,76%`**, `px-mIoU (All)` **`22,4% → 36,7%` (`+14,3 pp`)**, `P=0 ZFA` **`2,9% → 78,9%` (`27× ↑`)**!
  - **Protokół B — 3-Fold Cross-Scene LOSO (`18` sekwencji, ZERO wspólnych konfiguracji sceny/nagrań; uwaga: `scene13/14/15` w EVIMO2 współdzielą pulę rekwizytów Vicon ID `6, 9, 11, 14, 22, 23, 24`):** wygrywa na **każdej z 3 niewidzianych konfiguracji sceny osobno** (`scene15`: `69,4% → 83,1%`, `scene14`: `39,6% → 54,1%`, `scene13`: `49,0% → 62,1%`), łącznie **`Std F1: 53,8% → 67,6% (+13,8 pp)`**, **`FPR: 7,11% → 2,77%`**, **`ev-fIoU: 51,0% → 54,5% (+3,5 pp)`**, **`cell-mIoU: 24,2% → 30,9% (+6,7 pp)`**, **`EmpFPR: 7,09% → 1,43%` (`5,0× ↓`)**.
  - **Brak overfittingu i test Zero-Shot `right_camera`:** zysk nad `0 NN` na `dev10_train` (`+17,9 pp`: `60,4% → 78,3%`) jest niemal identyczny jak na ślepym Hold-Out (`+17,4 pp`: `49,3% → 66,8%`), a na nigdy nietkniętej drugiej fizycznej kamerze **`right_camera/scene15_01`** (`cx/cy` przesunięte o `23 px`, `153` ok.) model zero-shot poprawia `F1: 45,8% → 60,0% (+14,2 pp)`, `ev-fIoU: 58,2% → 68,0%`, `px-mIoU: 22,6% → 34,2%`, `ZFA: 0% → 81%`.
- **Walka z *Domain Shift* przed wdrożeniem terenowym (obiekty `> 3 m`, GenX320, nowe oświetlenie):** (1) bezetykietowa rekalibracja progu `--hailo-thr` na `2–3 min` pustych nagrań tła `P=0` z docelowego GenX320 (`EmpFPR < 1%`), (2) krótkie dotrenowanie domenowe (`5–10` epok, `lr=5e-5` + `50%` *replay* z EVIMO2) na: pustych twardych negatywach `P=0` (migotanie LED `50/100 Hz`, wibracje), publicznych zbiorach dalekiego zasięgu (**DSEC** `5–50 m` dzień/noc z pseudo-maskami RGB `SAM2`+LiDAR, **MVSEC**, **MOD**, **EV-IMO v1**) oraz własnych `3–5 min` nagraniach stereo **`GenX320 + Kamera RGB RPi V2`** z pseudo-maskami `SAM2`/`YOLO-Seg` skorelowanymi z torem `0 NN`, (3) augmentacje dalekiego zasięgu (`0,35×–0,7×` skalowanie, downsampling `80×80`, syntetyczny szum Poissona/migotanie), (4) bezpieczny *runtime fallback* do deterministycznego `0 NN` przy wykryciu anomalii maski (szczegóły w `docs/project_summary.md` §7.4).

![Wyniki ilościowe PI-RefineNet (Blind Hold-Out 9/9 + 3-Fold Cross-Scene LOSO)](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_eval_summary.png)

![Wizualizacja jakościowa PI-RefineNet QAT-INT8 na zbiorze Blind Hold-Out](../results/v2_epipolar_foe/hailo_refine/pi_refinenet_qualitative.png)

![Fizyczny benchmark Raspberry Pi 5 CPU vs AI HAT+ Hailo-8 (26 TOPS)](../results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_hw_benchmark.png)

---

## 7. Wyniki eksperymentalne (10 sekwencji EVIMO2), ablacje i ograniczenia

### 7.1. Zbiorcza progresja jakości (`τ = 0,30`, ciągły odcinek `2,4 s` / sekwencja, ZERO GT)

| Podzbiór | Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---|---:|---:|---:|---:|---:|
| **`MOVING 7`** (ruch kamery) | Ref A (brak kompensacji, $R=I$, 40 ms) | 25,08 | 72,40 | 16,83 | 45,18 | 24,20 |
| **`MOVING 7`** | Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 13,34 | 56,44 | 7,75 | 70,83 | 13,09 |
| **`MOVING 7`** | Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 31,75 | 68,80 | 23,07 | 27,42 | 27,70 |
| **`MOVING 7`** | Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms, bez M3) | 44,63 | 57,36 | 40,18 | 8,63 | 32,48 |
| **`MOVING 7`** | *Moduł I + II Oracle (GT Vicon FOE, 40 ms, bez M3)* | *43,26* | *66,51* | *35,12* | *13,00* | *33,29* |
| **`MOVING 7`** | **Pełny M1+M2+M3 (`fixed 40 ms`, ZERO GT)** | 49,52 | 71,55 | 41,17 | 10,24 | 38,98 |
| **`MOVING 7`** | **Pełny M1+M2+M3 (`adaptive 15–40 ms`, ZERO GT)** | **61,01** | **73,26** | **56,33** | **5,99** | **43,29** |
| **`MOVING 7`** | *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | *61,84* | *75,09* | *56,29* | *6,01* | *45,58* |
| **`ALL 10`** (7 ruch. + 3 ZUPT) | Ref A (brak kompensacji, $R=I$, 40 ms) | 39,89 | 73,25 | 34,25 | 40,54 | 35,49 |
| **`ALL 10`** | Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 21,81 | 53,63 | 17,51 | 70,96 | 18,83 |
| **`ALL 10`** | **Pełny M1+M2+M3 (`fixed 40 ms`, ZERO GT)** | 60,21 | 78,51 | 52,18 | 16,94 | 50,77 |
| **`ALL 10`** | **Pełny M1+M2+M3 (`adaptive 15–40 ms`, ZERO GT)** | **67,79** | **78,06** | **63,26** | **13,24** | **53,74** |
| **`ALL 10`** | *1:1 Górna granica: Pełny M1+M2+M3 Adapt + Oracle GT FOE* | *68,38* | *79,34* | *63,24* | *13,25* | *55,34* |

> **Dlaczego referencja `Ref B` (progowanie piku kontrastu IWE) wypada tak słabo?**  
> Pomysł klasyfikacji przez wysokość piku gęstości w zalignowanym obrazie IWE (`I >= 1,5 · mean_nz → tło`, reszta → IMO) zakłada równomierny kontrast wszystkich krawędzi tła. W rzeczywistej scenie ciemniejsze i dalsze krawędzie tła oraz obrzeża grubych krawędzi mają znacznie mniejszą gęstość zdarzeń niż dominujące jasne krawędzie — przez co `~71%` zdarzeń tła spada poniżej progu piku (`FPR = 70,83%`, `F1 = 13,34%`), a wolny, bogato teksturowany IMO sam potrafi stworzyć ostry pik i zostać wycięty (`Recall = 56,44%`). Nasza dwukanałowa spójność czasowa $D_{\text{pol}}$ (Moduł I) jest niezmiennicza względem siły kontrastu krawędzi (`FPR = 27,42%`), a pełny potok `M1+M2+M3 (adaptive 15–40 ms)` redukuje `FPR` względem `Ref B` **11,8-krotnie** (`70,83% → 5,99%`) i podnosi `F1` **4,6-krotnie** (`13,34% → 61,01%`).

> **Wniosek kluczowy z ablacji wewnętrznych i uczciwego porównania 1:1 z Oracle GT FOE:** pełny potok `M1+M2+M3 (adaptive 15–40 ms)` ze wszystkimi 4 ulepszeniami SOTA **bez GT i w czasie rzeczywistym na x86 (`4,52–7,62 ms`)** osiąga **`98,6%` F1 (`61,01%` vs `61,84%`)** i **`95,0%` fIoU (`43,29%` vs `45,58%`)** prawdziwej **1:1 górnej granicy Oracle GT FOE** przy identycznym `FPR` (`5,99%` vs `6,01%`), redukując przy tym błąd 3D FOE o **`−10,48°`** (`33,63° → 23,15°`) i jitter FOE o **`−54,5%`** (`21,27° → 9,67°`) względem poprzedniej wersji ze skanem Fibonacciego i Sobel+Hesjan!

![Finalny wykres porównawczy jakości fIoU oraz wydajności C++17 na 10 sekwencjach EVIMO2](../results/v2_epipolar_foe/sota_eval/summary_final_m123_10seqs.png)

### 7.1a. Bezpośredni benchmark SOTA na EVIMO2v2 (Opcja A: EMSGC i VCMax) oraz zestawienie 1:1 `HUA-5` (Opcja B: Hua '25)

Aby uniknąć porównywania liczb pochodzących z różnych zbiorów (`EV-IMO v1` vs `EVIMO2v2`) i różnych definicji masek, przeprowadzono **bezpośredni, kontrolowany benchmark** (szczegóły i surowe dane: [`docs/sota_baselines_comparison.md`](sota_baselines_comparison.md), [`scripts/benchmark_sota_baselines.py`](../scripts/benchmark_sota_baselines.py)) na **dokładnie tych samych 10 sekwencjach EVIMO2v2 `left_camera` (`640×480`)**, na **100 identycznych oknach `40 ms`** i na **tym samym CPU (`Intel Core i5-13500H`)**:
1. **EMSGC (Zhou et al., IEEE TNNLS 2021/2023)** — 100% niezmodyfikowane oficjalne jądro C++ (`baselines/emsgc/`, bez IMU, limit `30 000` zdarzeń/okno jak w `table/seq01.yaml`), ocenione zarówno bez GT (`unsupervised`: największy klaster = tło), jak i z wyrocznią doboru klastrów (`oracle-match`).
2. **VCMax (Yamaki et al., CVPRW 2025, `arXiv:2504.18447`)** — wierna reprodukcja analityczna C++17 (`baselines/vcmax/vcmax_repro.cpp`, bo oficjalne repo zawiera tylko `README.md`), oceniona **bez mapy głębi GT** (w publikacji wynik `0,84 IoU` korzystał z głębi GT + Vicona) w wariantach `VCMax-CMax` (4-DoF, 0 IMU) i `VCMax-IMU` (ten sam żyroskop $SO(3)$ co u nas).

| Metoda (te same 70 okien `MOVING 7` / 100 okien `ALL 10`) | Sensory / GT | `MOV-7` F1 | `MOV-7` FPR | `MOV-7` fIoU (`d=6`) | `MOV-7` IoU raw (`d=0`, pool/frame) | `ALL-10` fIoU | Czas CPU [ms/okno] |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,30)** | DVS + IMU (0 GT) | **56,8%** | 8,33% | 44,3% | **32,2%** / 26,9% | 57,1% | **10,2 ms** *(ALL-10: 9,6)* |
| **Ours `M1+M2+M3` (`fixed 40 ms`, τ=0,50)** | DVS + IMU (0 GT) | **56,9%** | **1,89%** | 35,0% | 32,1% / 21,2% | 44,3% | **10,2 ms** |
| **EMSGC — unsupervised** *(oficjalny C++)* | DVS (0 GT) | 40,4% | 18,78% | 39,9% | 19,3% / 23,8% | 46,8% | `28 208 ms` *(~2 770× wolniej)* |
| **EMSGC — oracle-match** *(oficjalny C++)* | DVS + *oracle ID* | 47,9% | 20,09% | **48,1%** | 21,8% / **28,4%** | **59,6%** | `28 208 ms` *(offline)* |
| **VCMax-CMax** *(4-DoF repro CVPRW '25)* | DVS (0 GT) | 26,0% | 38,64% | 32,0% | 15,6% / 22,3% | 39,1% | `380,7 ms` *(~37× wolniej)* |
| **VCMax-IMU** *($SO(3)$ repro CVPRW '25)* | DVS + IMU (0 GT) | 26,6% | 34,92% | 31,1% | 14,3% / 21,3% | 38,2% | `21,7 ms` *(RT, wysoki FPR)* |
| *Kontrola: Ours `adaptive 15–40 ms` (pełne 2,4 s)* | DVS + IMU (0 GT) | ***61,0%*** | *5,99%* | *43,2%* | ***34,7% / 30,4%*** | *53,7%* | ***5,8 ms*** *(~4 850× vs EMSGC)* |

#### Zestawienie 1:1 na 5 sekwencjach `HUA-5` (Opcja B: Klasyczne CPU vs Sieć GPU Hua '25, `arXiv:2507.14500`)

Poniższa tabela zestawia **dokładnie te same 5 sekwencji EVIMO2v2** (`13-00, 14-05, 14-04, 14-03, 13-05`) w surowym protokole bez dylatacji (`fIoU d=0, v>0,05`) — łącząc wszystkie metody klasyczne CPU z naszego benchmarku z publikacją **Hua, Yuan & Fermüller (`arXiv:2507.14500`, 2025)** (nadzorowana sieć `VecKM Flow` na GPU, brak budżetu RT):

| Sekwencja `HUA-5` | VCMax-IMU *(CPU, 21,2 ms)* | EMSGC unsup *(CPU, 27,7 s)* | **Ours adapt** *(CPU, **6,0 ms**, 0 NN)* | EMSGC oracle *(CPU, 27,7 s)* | **Hua '25** *(GPU `VecKM`, brak RT)* |
|---|---:|---:|---:|---:|---:|
| `scene13_00` *(ZUPT)* | 48,2% | **74,5%** | 67,1% *(d=6: 83,9%)* | **74,5%** | **82,2%** |
| `scene14_05` *(Rot.)* | 19,2% | 21,9% | **30,1%** *(d=6: 37,4%)* | 23,2% | **75,7%** |
| `scene14_04` *(Rot.)* | 19,6% | 21,8% | 26,2% *(d=6: 40,1%)* | **26,3%** | **73,4%** |
| `scene14_03` *(6-DoF)* | 21,4% | 28,5% | 31,6% *(d=6: 46,4%)* | **38,7%** | **79,6%** |
| `scene13_05` *(6-DoF)* | 21,2% | 23,3% | **40,6%** *(d=6: 48,5%)* | 35,5% | **76,2%** |
| **Średnia `HUA-5`** | **25,9%** | **34,0%** | **39,1%** *(pooled: 47,6%, d=6: **51,2%**)* | **39,7%** | **77,4%** |

![Zestawienie HUA-5: Klasyczne CPU vs Sieć GPU Hua '25](../results/v2_epipolar_foe/sota_eval/hua5_comparison.png)

> **Uczciwa interpretacja naukowa (bez hurraoptymizmu i bez ukrywania słabości):**
> 1. **Bezpośrednie starcie z EMSGC i VCMax (Opcja A) oraz kontrola limitu `30k` zdarzeń EMSGC:** na tych samych 100 oknach EVIMO2v2 finalny potok (po 4 ulepszeniach SOTA) jest **`~2 770×` szybszy** niż oficjalny EMSGC w trybie `fixed` (`10,2 ms` vs `28 208 ms` na `MOVING 7`, przetwarzając 100% zdarzeń zamiast max `30 tys.`) i **`~4 850×` szybszy** w trybie `adaptive` (`5,8 ms`), oraz **`~37×` szybszy** niż `VCMax-CMax`, przy wyraźnie niższym `FPR` w ruchu (`8,33%` / `1,89%` fixed, `5,99%` adapt vs `18,8–38,6%`) i wyższym `F1` (`56,8–56,9%` fixed, `61,0%` adapt vs `40,4%` EMSGC unsup / `26,0%` VCMax). Dodatkowo przeprowadzono ablację limitu zdarzeń EMSGC (`30k` vs `60k` vs `full ~235k` na 4 najgęstszych oknach, [`physical_validation_gaps.json`](../results/v2_epipolar_foe/sota_eval/physical_validation_gaps.json)): pełny strumień wydłuża EMSGC do **`221,6 s/okno` (`5 540×` RT)** i powoduje nadsegmentację 4-DoF na **`9–17` klastrów**, pogarszając `FPR` autonomicznego `EMSGC unsup` o **`+9,8 pp`** (`44,0% → 53,8%`, przy ledwie `+2,2 pp` fIoU; zyskuje tylko `EMSGC oracle`: `42,4% → 53,1%`). Uczciwie odnotowujemy, że przy wyroczni ID klastrów (`oracle-match`) EMSGC **wyprzedza nasz wariant `fixed 40 ms` na 70 oknach `MOV-7` w `fIoU (d=6)` (`48,1%` vs `44,3%`)** i ma wyższy `Recall` (`84,3%` vs `74,1%`, bez użycia IMU), natomiast w `F1`, `FPR` i `IoU raw` nadal wyraźnie ustępuje naszemu potokowi, a na `HUA-5` nasz `Ours adapt` wyprzedza nawet `EMSGC oracle` w `fIoU (d=6)` (`51,2%` vs `50,2%`). W scenach statycznych ZUPT nasz próg `τ=0,30` generuje wyższy `FPR` (`31,6%`) niż VCMax (`14,8–16,6%`) i EMSGC oracle (`15,5%`).
> 2. **Skąd luka względem Hua et al. (`39,1%` vs `77,4%` na `HUA-5`, Opcja B)?** Połączenie Opcji A i B daje rozstrzygającą odpowiedź: **wszystkie** metody bez sieci neuronowych i bez głębi GT na `HUA-5` zamykają się w paśmie **`25,9%–39,7%`** surowego `fIoU (d=0)` (w tym EMSGC w `27,7 s`: `34,0%` unsup / `39,7%` oracle, a nasz `Ours adapt` osiąga **`39,1%` w `6,0 ms`**). Luka do `77,4%` jest zatem kosztem rezygnacji z nadzorowanej sieci gęstego przepływu **`VecKM Flow` na GPU** na rzecz deterministycznego estymatora Normal Flow (Benosman `3×3` OLS/$R^2$ + Yuan L2-SVM) w czystym C++17 STL (**`11,2–12,2 ms/okno`, `1,24×–1,99× RT`, `99,5%` okien `≤ wlen` na fizycznym Raspberry Pi 5 w `4T`; `1,06×–1,74× RT` w `2T`/`3T`**). Na statycznej `scene13_00` lekka nadzorowana sieć CNN **Jiang et al. (VISAPP 2024)** raportuje `77,9%` IoU (wobec naszych `67,1%` raw / `83,9%` `fIoU d=6`). *(Uwaga: w publikacji Hua nie doprecyzowano strumienia `left_camera` vs `samsung_mono`.)*

### 7.2. Ablacja A/B: Bilinear Voting vs Nearest-Neighbor (wpływ na Auto-Sync, jakość i czas C++17)

W odpowiedzi na pytanie inżynierskie, *czy w naszym potoku warto zastąpić akumulację biliniową (4 zapisy/zdarzenie) zwykłym zaokrągleniem do najbliższego piksela (Nearest-Neighbor, 1 zapis/zdarzenie)*, przeprowadzono rygorystyczny test A/B na wszystkich **7 sekwencjach ruchomych (`MOVING 7`, pełny `M1+M2+M3 adaptive 15–40 ms`, wykonany na kalibracji bazowej `d0 = −15,7 ms` przed Pakietem C)** oraz mikrobenchmark C++17 (`g++ -O3 -fno-math-errno`):

| Metoda splattingu | `MOV-7` F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] | Śr. `contrast_swing` (Auto-Sync) | Fallbacki Auto-Sync | Splat C++17 (`200k` / `60k` ev) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bilinear Voting (obecny)** | **59,67** | 70,95 | **56,40** | **5,89** | 41,75 | **0,067** | **0 / 5** aktywnych | `2,30 ms` / `~0,69 ms` |
| Nearest-Neighbor (`rint`) | 58,71 (`−0,96`) | 71,35 | 54,13 (`−2,27`) | 6,40 (`+0,51`) | 42,09 | 0,035 (**−48%!**) | **2 / 5** (`14_04`, `13_05`) | `1,61 ms` / `~0,48 ms` |

- **Szczegółowy wpływ na Auto-Sync MAP-CMax (Blok `0b`):** chociaż nie liczymy gradientu analitycznego $\partial J/\partial d$, zaokrąglenie NN niszczy podpikselową ostrość krawędzi, spłaszczając rozpiętość kontrastu `Var(IWE(d))` niemal **dwukrotnie (`0,067 → 0,035`)**! Skutkuje to wypadnięciem poniżej bramki obserwowalności `0,03` na **`scene14_04`** (`−24,03 ms → fallback −15,70 ms`, błąd `8,33 ms`) i **`scene13_05`** (`−18,94 ms → −15,70 ms`, błąd `3,24 ms`) oraz przesunięciem **`scene13_01`** o `8,56 ms` (`−35,29 → −26,73 ms`).
- **Wpływ na detekcję w Module I i koszt C++17:** w samym Module I kolejne `2× Box Blur` częściowo łagodzi „schodki" NN, ale mimo to `FPR` pogarsza się na **7 z 7 sekwencji ruchomych** (`5,89% → 6,40%`, `Precision −2,27 pp`). Jednocześnie w zoptymalizowanym C++17 różnica czasu samego splattingu wynosi tylko **`0,68 ms`** dla skrajnego okna `200 000` zdarzeń (i **`~0,20 ms`** dla typowego adaptacyjnego okna `60 000` zdarzeń). **Werdykt:** zachowanie **Bilinear Voting** jest jednoznacznie uzasadnione — kosztuje zaledwie `~0,2 ms`, a chroni dokładność Auto-Sync i niższą stopę fałszywych alarmów.

### 7.3. Rzetelna analiza ograniczeń metody i koperta pracy fizycznej
1. **Geometryczna ślepa plama epipolarna (*epipolar blind spot*, fundamentalne ograniczenie bez głębi $Z$):** jeśli niezależnie poruszający się obiekt porusza się dokładnie wzdłuż linii epipolarnej od FOE (w tym samym kierunku co pozorna paralaksa tła), to przy braku mapy głębi $Z$ jego przepływ optyczny jest **matematycznie nieodróżnialny** od bliskiego statycznego tła (klasyczna niejednoznaczność głębokość $\leftrightarrow$ prędkość). Pętla zwrotna `M3 → M2` łagodzi ten efekt dla obiektów już wcześniej śledzonych (do 2 okien), ale nie może wykryć „od zera” obiektu poruszającego się od początku czysto radialnie.
2. **Rzeczywisty charakter działania Modułu II przy słabej translacji:** na sekwencjach o dominującej rotacji (`scene14_04`, `scene14_05`) wariant autonomiczny osiąga wynik bliski prawdziwej 1:1 wyroczni Oracle GT FOE mimo błędu kierunku FOE rzędu `10–15°` (2D). Wynika to z faktu, że test cheiralności operuje na półpłaszczyznach $180^\circ$, a przy małej translacji solver na $S^2$ dopasowuje **dominujący kierunek globalnego przepływu resztkowego tła** (obejmujący translację oraz drobny resztkowy dryf po kompensacji rotacji). Bramka obserwowalności (`border_tile_coverage >= 0,35` i `median_grad_t >= 0,015`) odcina scentrowane IMO w czystej rotacji oraz płaskie migotanie tła.
3. **Ruch jednostajny prostoliniowy a Visual-Inertial MV+ARE ZUPT — parametryczna koperta pracy (`eval_physical_validation_gaps.py`, audyt `N5`):** czyste IMU nie odróżnia spoczynku od stałej prędkości ($\mathbf{v}=\text{const} \implies \dot{\mathbf{v}}=0$). Wprowadzona bramka wizualna (`visual_motion_overrides_zupt`: `tile_cov >= 0,72`, `border_cov >= 0,625`, `inlier >= 0,80`, `med_grad_t >= 0,022`) została zbadana parametrycznie dla ruchu $\mathbf{v}=\text{const}$ (4 poziomy tekstury × 2 kierunki × 5 prędkości $v/Z \in [0{,}05;\,0{,}60]\text{ s}^{-1}$, okno `40 ms`):
   - **Ruch boczny (`lateral_X`):** przy $v/Z \le 0{,}125\text{ s}^{-1}$ (przesunięcie `< 2,5 px`) paralaksa leży poniżej progu gradientu SAE; dla **`v/Z >= 0,25 s⁻¹`** (np. `v >= 0,5 m/s` przy `Z = 2 m`) nadpisanie ZUPT załącza się deterministycznie w pełnym pokoju (`full_room_100pct`: `tCov=1,00`, `bCov=1,00`, błąd FOE `0,63°–1,97°`). Przy ubogiej teksturze brzegowej (`half_border_60pct`: `bCov=0,42`; `smooth_walls_center_only`: `bCov=0,00`) bramka świadomie pozostaje w ZUPT — jest to bezpośredni kompromis gwarantujący **`0,0%` fałszywych nadpisań na wszystkich 7/7 statycznych sekwencjach EVIMO2** (3 DEV + 4 Hold-Out).
   - **Ruch w przód (`forward_Z` — główne otwarte ryzyko na robocie kołowym `N5`!):** przy idealnie płynnej jeździe na wprost ekspansja wokół centralnego FOE jest słaba w środku kadru (`tile_cov < 0,72`), więc obecna reguła odblokowuje nadpisanie dopiero od **`v/Z >= 0,60 s⁻¹`** (np. `1,2 m/s` przy ścianie `2 m`; błąd **`0,11°–4,30°`**). Przy wolniejszej idealnie gładkiej jeździe na wprost (`0,8 m/s` przy `2 m`) kamera może zostać uznana za nieruchomą i przepuścić paralaksę jako IMO — wymaga weryfikacji na prawdziwym nagraniu z robota (wibracje akcelerometru / ewentualna reguła radialna dla `border_cov == 1,0`).
4. **Wolny obiekt IMO w gęstym tle (`scene13_01`) oraz kompromis regularyzacji L2-SVM poza FOV:** po 4 ulepszeniach SOTA na `scene13_01` (`~6 Mev/s`) tryb adaptacyjny `15–40 ms` przewyższa już stałe `40 ms` (`26,5%` vs `23,2%` F1; `23,7%` vs `20,1%` fIoU; `1,9%` vs `3,1%` FPR). Natomiast dla kamer o wąskim polu widzenia, gdy FOE leży pod skosem daleko poza kadrem (`outFOV_diag`, np. `scene14_00/01` w Hold-Out), euklidesowa regularyzacja $\frac{1}{2}\|\mathbf{w}\|^2$ w Primal L2-SVM lekko tłumi składową $w_z$ (`+8..+17°` błędu 3D na tych 2 scenach, przy globalnym zysku **`−10,48°`** na DEV-10 i poprawie na `scene13_03`, `15_01`, `15_03`). W kodzie zachowano przełącznik `use_max_margin_svm`.
5. **Pozornie wysoki procentowy `FPR` w spoczynku (`scene6_03`: `33,5%`, `scene15_05`: `49,5%`) oraz puste klatki `P=0`:** w spoczynku tło niemal nie emituje zdarzeń (`N_neg` stanowi tylko `25–28%` zdarzeń), a część „FP” w EVIMO2 pochodzi z nieoznaczonych w GT rąk oraz migotania oświetlenia `100 Hz` (na docelowym sensorze **GenX320** ograniczanego sprzętowym filtrem anty-flicker **AFK** w matrycy). Mały mianownik `N_neg` podbija procent `FPR`, podczas gdy rzeczywista **precyzja przekracza `80–85%`**, **`F1 > 81%`**, a **`fIoU > 73%`**. Na pustych klatkach (`P=0`) w ruchu (`Hold-Out MOV-5`) `EmpFPR = 4,2%` (`24,8%` klatek bez żadnego FA).

### 7.4. Wkład własny a fundamenty i inspiracje literaturowe

| Element systemu | Status | Odniesienie literaturowe i precyzyjna atrybucja |
|---|---|---|
| **Auto-Sync IMU–DVS (1D MAP-CMax ON/OFF)** | **Lekka adaptacja SOTA** | CMax (Gallego et al., CVPR 2018 / TPAMI 2022), obserwowalność $\dot{\boldsymbol{\omega}}$ (Furgale et al., Kalibr IROS 2013) oraz bezwzorcowa kalibracja CMax DVS–IMU (`RTEI-Calib`, Li et al., *IEEE TIM* 2025); nasz wariant to szybki 1D skan online z medianą odporną na IMO i wątkiem `auto_lag_async`. |
| **Autokalibracja `gyro_bias` przy rozruchu (`ImoPipeline`)** | **Wkład inżynierski** | Estymacja ze wstępnego okna spoczynku `0,5–1,0 s` z bramką bezruchu (gyro + acc), wstecznym przeliczeniem bufora IMU i timeoutem `2,5 s`. |
| **Okienkowanie Dual-Trigger (`15–40 ms`, `N_target`)** | **Adaptacja SOTA** | Adaptacyjne cięcie strumienia zdarzeń (**Liu & Delbrück, BMVC 2018, ABMOF**; przegląd **Gallego TPAMI 2022**) z twardymi klamrami czasu pod wolne IMO. |
| **Derotacja $SO(3)$ z IMU + `UndistortLUT` $O(1)$** | Zgodne z SOTA | Falanga, Kleber & Scaramuzza (*Science Robotics*, 2020 — *Dynamic Obstacle Avoidance for Quadrotors with Event Cameras*), Gallego et al. (CVPR 2018), Mitrokhin et al. (IROS 2018). |
| **Dwukanałowa mapa niespójności połówek $D_{\text{pol}}$** | **Autorskie** | Wariant idei residuum po derotacji (Falanga 2020; Mitrokhin 2018; przegląd polaryzacji: Gallego TPAMI 2022) z adaptacyjnym promieniem rozmycia. |
| **Visual-Inertial MV+ARE ZUPT** | **SOTA + autorskie W1** | Wdrożenie 3D sumy detektorów MV+ARE (**Skog, Händel, Nilsson & Rantakokko, *IEEE TBME* 2010**, $\gamma=2{,}5$ z DEV-10) + autorskie nadpisanie wizyjne dla jazdy ze stałą prędkością $\mathbf{v}=\text{const}$. |
| **Estymator Normal Flow na SAE ON/OFF** | **SOTA + autorskie SAE** | Autorska normalizacja ON/OFF SAE (`320×240`) + bezpośrednie, bezpierwiastkowe dopasowanie lokalnej płaszczyzny OLS `3×3` / $R^2$ (**Benosman et al., *IEEE TNNLS* 2014**; kontekst: Ren et al., ECCV 2024). |
| **Kompozycja FOE $S^2$: L2-SVM + IRLS + JointSeg** | **SOTA + autorska otoczka** | Fundament znaków Normal Flow (**Fermüller & Aloimonos, *IJCV* 1995**), bezpośrednie wdrożenie **Primal L2-SVM `3×3` Newton** (**Yuan et al., *ICCV* 2025**) + autorskie 48 kafelków, deadzone Cauchy-IRLS, SLERP $S^2$, AdaptNF i JointSeg (**Z. Hua, D. Yuan & C. Fermüller, `arXiv:2507.14500`, 2025**). |
| **DVS-SORT (Ray-Space 6D KF + $SO(3)$ IMU-CMC)** | **SOTA + adaptacja autorska** | SORT (Bewley et al., ICIP 2016) oraz śledzenie IMO z DVS+IMU (**Falanga et al., *Science Robotics*, 2020**); stan w przestrzeni promieni `[rad, rad/s]` (niezmienniczy na ogniskową/rozdzielczość), natywne $SO(3)$ IMU-CMC z Jacobianem prędkości, centroid zdarzeniowy i kolejność `M2→Merge→M3→Close`. |
| **Dwa silniki (Python $\leftrightarrow$ C++17 STL, 0 zależności)** | **Autorski wkład inżynierski** | 100,000000% parytetu bitowego, 4-rdzeniowa równoległość na [`PersistentThreadPool`](../cpp/include/thread_pool.hpp), klasa strumieniowa `ImoPipeline` z telemetrią `PipelineHealth` pod MIPI/ARM. |

### 7.5. Ślepy test generalizacji (Blind Hold-Out — 9 nieużywanych sekwencji EVIMO2v2, wersje `v1` i `v2` + C++17 Streaming `N8`)

Po całkowitym **zamrożeniu** wszystkich progów oraz przeliczeniu stałych kalibracyjnych wyłącznie na zbiorze DEV-10 (`GYRO_BIAS = [-0,0300; 0,0153; 0,0185]` rad/s, `LAG_CONST_S = -19,3 ms`) przeprowadzono ślepy test na **wszystkich 9 dotychczas nietkniętych sekwencjach** EVIMO2v2 (`scene13_03`, `14_00`, `14_01`, `14_02`, `15_00`, `15_01`, `15_03`, `15_04`, `15_06`; uwaga `N2`: rozłączność dotyczy sekwencji — pochodzą z tych samych pokoi `scene13/14/15` co DEV-10) — w **pełnej długości sekwencji** (`2 669` okien adaptacyjnych, `~169,5 mln` zdarzeń). Zgodnie z uwagą audytu `N1` raportujemy jawnie oba uruchomienia: **`v1` (`dc4eef0`)** oraz **`v2` (`e483f2a`)** po formalnej wymianie 4 bloków SOTA (zmiana wynikała wyłącznie z literatury, nie z Hold-Out — na `MOV-5` F1 wyniosło `42,6%` vs `43,2%` w `v1`, `ALL-9` `49,0%` vs `49,1%`, przy poprawie `ALL-9 fIoU` `56,1% → 56,6%`):

![Blind Hold-Out — 9 nieużywanych sekwencji EVIMO2v2](../results/v2_epipolar_foe/blind_holdout/blind_holdout_9seqs.png)

| Grupa (pełna długość) | Wariant | Std `F1` | Std `FPR` | Std `fIoU` | `AllMov F1` (0 wykl.) | `SlowRec` | `px-mIoU` Fast (`d=0`) | `px-mIoU` All (`d=0`) | `P=0` (`0FA%` / `FPR`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MOVING 5** (`13_03`, `14_00`, `14_01`, `15_01`, `15_03`) | Ref A ($R=I$) | 14,0% | 42,3% | 26,4% | 15,7% | 56,6% | 11,2% | 9,9% | 0,4% / 42,7% |
| **MOVING 5** | Moduł I ($SO(3)$ IMU) | 20,9% | 21,2% | 33,0% | 20,6% | 32,5% | 14,1% | 12,6% | 7,6% / 21,8% |
| **MOVING 5** | M1+M2 Oracle FOE (40 ms, bez M3) | 28,9% | 6,8% | 34,8% | 26,9% | 28,4% | 18,6% | 14,7% | 10,8% / 7,1% |
| **MOVING 5** | **M1+M2+M3 Adapt (ZERO GT)** | **42,6%** | **3,6%** | **45,7%** | **40,3%** | 23,7% | **29,3%** | **20,9%** | **23,8%** / **4,2%** |
| **MOVING 5** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | *44,0%* | *3,3%* | *45,7%* | *40,8%* | *20,0%* | *29,7%* | *20,6%* | *26,3% / 3,9%* |
| **ALL 9** (5 MOV + 4 STAT) | M1+M2 Oracle FOE (40 ms, bez M3) | 38,9% | 9,5% | 43,5% | 41,4% | 36,8% | 21,7% | 18,2% | 7,7% / 9,5% |
| **ALL 9** | **M1+M2+M3 Adapt (ZERO GT)** | **49,0%** | **8,0%** | **56,6%** | **46,0%** | 28,4% | **32,6%** | **21,6%** | **14,5%** / **8,5%** |
| **ALL 9** | M1+M2+M3 Adapt (**100% ZERO-GT cal**) | **49,0%** | **8,0%** | **56,3%** | **45,9%** | 28,3% | **32,5%** | **21,4%** | 14,4% / 8,4% |
| **ALL 9** | *1:1 Górna gr.: Full Adapt + Oracle GT FOE* | *49,6%* | *7,9%* | *56,0%* | *50,5%* | *31,9%* | *32,4%* | *22,3%* | *16,1% / 8,3%* |

- **Brak przeuczenia i parytet 1:1 z górną granicą Vicona:** na wszystkich 9 nietkniętych sekwencjach hold-out zamrożony potok autonomiczny (`v2`, `Adapt 15–40 ms`, ZERO GT) osiąga **`56,6%` fIoU** (`+0,6 pp` nad 1:1 Oracle `56,0%`!), **`32,6%` pixel-mIoU** (`+0,2 pp` nad 1:1 Oracle `32,4%`) i **`98,7%` F1 (`49,0%` vs `49,6%`)**; na `MOVING 5` wyrównuje dokładnie **`100,0%` fIoU 1:1 Oracle (`45,7%` vs `45,7%`)** przy 12-krotnej redukcji FPR względem Ref A (`42,3% → 3,6%`). Na `STATIC 4` detektor MV+ARE ZUPT podniósł `fIoU` do **`70,1%`** (`+1,1 pp`) i `px-mIoU` do **`36,8%`** (`+0,8 pp`) przy **`0,0%` fałszywych nadpisań**. Wariant ze stałymi kalibracyjnymi wyznaczonymi w 100% bez Vicona daje wynik praktycznie identyczny (`49,0%` vs `49,0%` F1).
- **Weryfikacja strumieniowego silnika C++17 `ImoPipeline` na Hold-Out-9 (`N8`, [`audit_n8_cpp_streaming.json`](../results/v2_epipolar_foe/blind_holdout/audit_n8_cpp_streaming.json)):** uruchomienie rzeczywistego strumieniowego C++17 (`--stream-eval`, paczki `2 ms` MIPI + `1 kHz` IMU + **online Auto-Sync**) dało `ALL-9 F1 = 47,9%`, `AllMov F1 = 46,0%` (identycznie jak offline Python `46,0%`!), `fIoU = 54,9%`, `px-mIoU = 20,8%` (`MOV-5`: `41,5% F1`, `3,58% FPR` — dokładnie tyle samo co Python!), a wariant 100% online (`+ auto_gyro_bias_online`) osiągnął `ALL-9 F1 = 50,2%` (`MOV-5`: `43,2%`, `FPR = 3,15%`).
- **Porównanie z rywalami SOTA na niewidzianym Blind Hold-Out 9/9 (`N3`, [`audit_n3_holdout_sota.json`](../results/v2_epipolar_foe/blind_holdout/audit_n3_holdout_sota.json)):** na pełnych `2 629` oknach `Ours 0 NN` (`49,0% F1 / 8,02% FPR / 56,6% fIoU`) dystansuje `VCMax-IMU` (`17,1% / 41,10% / 38,7%`; `MOV-5`: `42,6%` vs `10,4%`). Na zbalansowanej podpróbce 1:1 (`36` okien) w ruchu 6-DoF (`MOV-5`) beztreningowy `Ours 0 NN` wyprzedza nawet oficjalny `EMSGC` (`37,3% vs 36,6% F1`, `6,24% vs 6,37% FPR`, `29,8% vs 26,6% AllMov F1`) w czasie `~4 900×` krótszym (`~5,8 ms` vs `28,4 s`); w spoczynku `STAT-4` `EMSGC` osiąga znakomite `83,0% F1 / 0,82% FPR` (vs `52,7%` `0 NN`), lecz nasz `Ours Hybryda (PI-RefineNet+M3)` wygrywa z `EMSGC` we wszystkich metrykach na `ALL-9` (`60,4% vs 57,2% F1`, `2,58% vs 3,90% FPR`, `41,7% vs 41,1% fIoU`, `55,9% vs 43,4% AllMov F1`).
- **Uczciwa analiza przypadków brzegowych:** na `scene14_00` (`F1 = 0,9%`, 1:1 Oracle `1,1%`) występuje ekstremalna nierównowaga klas (`P/Tot = 0,08%`, tj. `1 : 1 300`, `429/477` pustych okien), mimo 19-krotnej redukcji FPR (`59,6% → 3,1%`). Na scenach statycznych (`STAT-4`) puste klatki `P = 0` mają `EmpFPR = 13,9%` (nieoznakowane dłonie + migotanie 100 Hz — docelowo redukowane sprzętowym AFK w GenX320 lub siecią `PI-RefineNet` na Hailo-8).
- **Wydajność i determinizm C++17 2T (pełne sekwencje):** **`5,04–6,41 ms/okno` (`2,53×–6,13×` czasu rzeczywistego — o `15–26%` szybciej niż przed 4 ulepszeniami SOTA!)** oraz **`0` różnic bitowych `1T == 2T`** na wszystkich 9 sekwencjach hold-out. Pełny raport: `results/v2_epipolar_foe/blind_holdout/blind_holdout_report.md`.

### 7.6. Ablacja `FoeTemporalSmoother` (`N4`) i analiza wrażliwości 5 progów (`N7`) na DEV-10

- **Ablacja wygładzania FOE na $S^2$ (`FoeTemporalSmoother`: SLERP + reset `55°`, `N4`, [`audit_n4_n7_results.json`](../results/v2_epipolar_foe/sota_eval/audit_n4_n7_results.json)):**
  - Zbiorczo na **`MOV-7`**: `OFF` (`F1 = 61,01%`, `FPR = 5,95%`, `fIoU = 43,55%`, błąd FOE med/`P95` = `23,9° / 42,3°`) → **`ON`** (**`F1 = 61,01%`**, `FPR = 5,99%`, `fIoU = 43,29%`, błąd FOE med/`P95` = **`22,9° / 39,4°`**, czyli **`−2,9°` na P95** przy zerowej stracie F1!).
  - Kluczowe sekwencje: na **`scene13_02`** (szybkie nawroty) reset `55°` całkowicie eliminuje dawną degradację (`F1 = 35,2% == 35,2%`, `fIoU = 40,4% == 40,4%`) i obniża medianę błędu FOE o **`−5,2°`** (`19,6° → 14,4°`); największe redukcje ogona `P95` występują na `scene14_04` (`51,0° → 43,1°`, **`−7,9°`**), `scene13_01` (`35,8° → 30,4°`, **`−5,4°`**, `F1 +1,14 pp`) i `scene15_02` (`−3,4°`).
- **Analiza wrażliwości 5 kluczowych progów (`N7`, zmiana 1 parametru naraz na DEV-10):**
  - **`MV+ARE γ ∈ [1,0..6,0]` (6-krotny rozrzut!):** rozpiętość `MOV-7 F1` zaledwie **`0,06 pp`** (`61,01%..60,95%`, `ALL-10`: `0,04 pp`).
  - **`gate_min_epipolar_hits ∈ {1, 2, 3, 4}`:** rozpiętość `MOV-7 F1` **`0,32 pp`** (`61,15%..60,83%`).
  - **`adapt_delta_dot ∈ [0,18..0,34]` (`±31%`):** rozpiętość `MOV-7 F1` **`0,33 pp`** (`60,68%..61,01%`).
  - **`FOE min_inlier_frac ∈ [0,60..0,84]`:** szerokie plateau `60,94–61,34%` w `[0,60..0,72]` (nominał `0,72` = maks. `ALL-10 67,79%`); dopiero `≥ 0,78` zaczyna odcinać słabsze okna FOE.
  - **`tau ∈ [0,20..0,40]`:** gładki kompromis Recall/Precision z płaskowyżem `tau ∈ [0,30..0,40]` (`MOV-7 F1 = 61,0–63,8%`, `fIoU = 43,3–43,7%` przy `0,30–0,35`).

![Analiza wrażliwości 5 kluczowych progów na DEV-10 (Audyt N7)](../results/v2_epipolar_foe/sota_eval/audit_n7_sensitivity.png)

---

## 8. Ściągawka wszystkich kluczowych stałych i progów

| Etap / Blok | Parametr | Wartość domyślna | Rola fizyczna / algorytmiczna |
|---|---|---:|---|
| Kalibracja (0) | $R_{\text{imu}\to\text{cam}}$ | $\text{diag}(-1, -1, 1)$ | Obrót układu IMU do układu kamery Prophesee |
| Kalibracja (0) | $\mathbf{b}_g$, $d_0$ | $[-0{,}0300;\,0{,}0153;\,0{,}0185]$, $-19{,}3\text{ ms}$ | Bias żyroskopu i prior opóźnienia (wyłącznie DEV-10) |
| Auto-Sync (0b) | `wlen`, `max_windows`, `min_alpha` | `60 ms`, `12`, `2,5 rad/s²` | Okna wysokiej obserwowalności Fishera ($\|\dot{\boldsymbol{\omega}}\|^2$) |
| Auto-Sync (0b) | `coarse / fine`, `prior_weight` | `4 ms → 1 ms + parabola`, `0,04` | Siatka 1D MAP-CMax ($\sigma_0 = 25\text{ ms}$) |
| Okienkowanie (1) | `dt_min`, `dt_max`, `N_target`, `N_min` | **`15 ms`**, `40 ms`, `60 000`, `5 000` | Hybrydowy Dual-Trigger (globalne optimum Pareto) |
| Dystorsja (2) | `UndistortLUT`, `iters` | `640×480` ($O(1)$), `8` iteracji | Odwrócenie dystorsji RadTan (błąd $10^{-16}$) |
| Całkowanie (3–4) | krok siatki, próg Taylora | `1 ms`, $\theta^2 < 10^{-3}$ | Całkowanie $SO(3)$ + fuzja `warp` bez `sin/cos` |
| Moduł I (6–8) | `blur`, `short_wlen`, `tau`, `support` | `3` (`2` dla `<25 ms`), `0,30`, `1,0` | Adaptacyjne rozmycie + próg $D_{\text{pol}}$ i wsparcia $S$ |
| Moduł I (8) | `CELL`, gęstość, `min_cells` | `4×4 px`, `>=30%`, `8` komórek | Siatka `160×120` + CCL 8-sąsiedztwa |
| ZUPT (9) | $\sigma_\omega$, $\sigma_a$, $\gamma_{\text{MV+ARE}}$, `half_win` | `0,04 rad/s`, `0,07 m/s²`, `2,5`, `±100 ms` | 3D MV+ARE (Skog '10, $\gamma$ z DEV-10) + Visual override (`cov>=0,72`, `bCov>=0,625`, `inl>=0,80`, `gn>=0,022`) |
| SAE / NF (10–11) | rozdzielczość, `blur_r`, `min_grad_t`, $R_{\min}^2$ | `320×240`, `2`, `0,0125`, `0,80` / `0,65` | Znormalizowane SAE ON/OFF + Benosman `3×3` OLS + bezpierwiastkowe $R^2$ |
| FOE (12) | kafelki, Primal L2-SVM (`C`, `newton`), `IRLS` | `8×6=48`, `C=20`, `12` it., `2` IRLS | Równoważenie kafelkowe + Yuan L2-SVM `3×3` Newton + Cauchy (`dz=0,25`, `s=0,35`) |
| FOE (12) | `tile_cov`, `border_cov`, `med_gn`, `inlier`, `reset` | `>=0,50`, `>=0,35`, `>=0,015`, `>=0,72`, `55°` | Bramki wiarygodności i obserwowalności FOE + reset SLERP $S^2$ |
| FOE (12) | $\alpha_{\min}/\alpha_{\max}$, $\delta_{\text{FOE}}$ | `0,35 / 0,75`, `5°..15°` | Adaptacyjne SLERP na $S^2$ + strefa niepewności FOE |
| AdaptNF (13) | `corr_cell_size`, $\Delta_{\text{dot}}/z$, $\Delta_{\text{viol}}/z$ | `8,0`, `0,26 / 1,5`, `0,08 / 2,0` | Korekta korelacji + progi testu względem tła |
| JointSeg (13) | `joint_min_imo_cells` | `120` komórek (`~1920 px²`) | Próg uruchomienia 2. przebiegu estymacji FOE |
| M3→M2 (13) | `epipolar_hits`, `consec_rescues`, `max_fov` | `>=2` (`>=3` rad.), `<2`, `<=25%` | Bezpieczniki ratowania 1-do-1 przeciw lock-in na tle |
| Moduł III (14–16) | `merge_gap`, `min_hits`, `instant`, `max_age` | `2` kom., `2`, `3500` ev, `3` | Konsolidacja M2 + histereza DVS-SORT |
| Moduł III (16) | `refine_close`, `refine_fill` | `1` kom., `true` (ROI-bounded) | Domknięcie i wypełnienie dziur wyłącznie po M3 |

---

## 9. Bank fiszek kontrolnych i trudnych pytań na obronę (Q&A)

> *Poniższa sekcja jest sformatowana jako atomowe pary **Pytanie / Odpowiedź** — idealna do bezpośredniego wklejenia do generatorów fiszek (Anki, Quizlet, RemNote, NotebookLM, Gizmo).*

### Kategoria A: Koncept twórczy i fizyka DVS + IMU

**P1: Dlaczego w detekcji IMO z kamery zdarzeniowej rozdzielamy rotację kamery (Moduł I) od jej translacji (Moduł II)?**  
**O:** Ponieważ składowa przepływu optycznego od rotacji ($SO(3)$) **nie zależy od głębi sceny $Z$** i można ją dokładnie odjąć samym żyroskopem IMU, natomiast składowa translacyjna jest skalowana przez nieznane $1/Z(u,v)$ — nie można jej odjąć bez mapy głębi, lecz jej *kierunek i zwrot* są w 100% określone przez punkt FOE i prawo cheiralności.

**P2: Co formalnie udowodnił eksperyment Oracle 3D?**  
**O:** Że sufit precyzji samego Modułu I (`19–37%`) wynika niemal wyłącznie z nieskompensowanej **paralaksy translacyjnej tła**, a nie z błędów kalibracji żyroskopu (dodanie translacji 3D z głębią podnosiło precyzję z `37% → 81%`).

**P3: Co oznacza zasada „ZERO GT w runtime" w tym projekcie?**  
**O:** Podczas detekcji i śledzenia system korzysta wyłącznie ze strumienia zdarzeń DVS, surowego żyroskopu i akcelerometru IMU oraz intrynsyków kamery. System Vicon (maski i prędkości GT) jest odizolowany wyłącznie w skrypcie ewaluacji offline.

---

### Kategoria B: Kalibracja, Auto-Sync, Okienkowanie i Kompensacja $SO(3)$

**P4: Jaką macierzą i wzorem kalibrowany jest żyroskop IMU w EVIMO2?**  
**O:** $\boldsymbol{\omega}_{\text{cam}}(t) = \mathbf{R}_{\text{imu}\to\text{cam}}(\boldsymbol{\omega}_{\text{raw}}(t + d_{\text{sync}}) - \mathbf{b}_g)$, gdzie $\mathbf{R}_{\text{imu}\to\text{cam}} = \text{diag}(-1, -1, 1)$ i $\mathbf{b}_g = [-0{,}0300;\; 0{,}0153;\; 0{,}0185]^T\text{ rad/s}$ (wyłącznie z DEV-10; na docelowym robocie mierzony automatycznie przy rozruchu).

**P5: Dlaczego Auto-Sync MAP-CMax wybiera okna o najwyższym przyspieszeniu kątowym $\|\dot{\boldsymbol{\omega}}\|$ zamiast największej prędkości $\|\boldsymbol{\omega}\|$?**  
**O:** Ponieważ przy stałej prędkości kątowej ($\dot{\boldsymbol{\omega}} = 0$) przesunięcie czasowe $d$ nie zmienia wartości $\boldsymbol{\omega}(t+d)$ — opóźnienie jest wtedy nieobserwowalne. Informacja Fishera względem $d$ jest proporcjonalna do $\|\dot{\boldsymbol{\omega}}\|^2$ (największa przy przyspieszeniach i zwrotach rotacji).

**P6: Jak działa funkcja celu i agregacja w Auto-Sync MAP-CMax?**  
**O:** Maksymalizuje dwukanałową wariancję IWE $J_m(d) = \text{Var}(I_m^+(d)) + \text{Var}(I_m^-(d))$ w maks. 12 oknach `60 ms`, normalizuje każdą krzywą jej medianą, agreguje medianą po oknach (odporność na IMO), dodaje bayesowską karę MAP wokół $d_0 = -19{,}3\text{ ms}$ (mediana DEV-10) i szuka maksimum metodą Coarse (`4 ms`) → Fine (`1 ms`) + interpolacja paraboliczna sub-ms.

**P7: Jak brzmi reguła okienkowania Bounded Adaptive Dual-Trigger i jakie są jej domyślne parametry?**  
**O:** Okno zamyka się, gdy $(N \ge 60\,000 \land \Delta t \ge 15\text{ ms}) \lor (\Delta t \ge 40\text{ ms} \land N \ge 5\,000)$. Łączy stałą ilość informacji w ruchu z limitem latencji w spoczynku (25–67 FPS).

**P8: Dlaczego `dt_min = 15 ms` okazało się lepsze niż `10 ms` i stałe `40 ms`?**  
**O:** W gęstym tle (`scene13_01`, `~6 Mev/s`) okno `10 ms` zamyka się zbyt szybko — wolny obiekt IMO przesuwa się o `< 1,5 px` i ginie (F1 `17,1%`). Podniesienie `dt_min` do `15 ms` podnosi `scene13_01` do `24,1%`, jednocześnie osiągając maksimum na `MOVING 7` (`F1 = 60,28%` vs `50,66%` dla stałych `40 ms`, `+9,6 pp` F1 i `−41%` FPR).

**P9: Jak przyspieszono korekcję dystorsji RadTan i warping $SO(3)$ w C++17 bez utraty dokładności?**  
**O:** Korekcję RadTan (8 iteracji punktu stałego) prekomputowano do tablicy `UndistortLUT` (`640×480`, $O(1)$, błąd $10^{-16}$). W `warp()` usunięto alokację `vector<Mat3>`, dodano kursor monotoniczny `ki` i wektorowy wzór Rodriguesa z Taylorem 4. rzędu dla $\theta^2 < 10^{-3}$ (błąd $<10^{-13}$, przyspieszenie `4,8–5,5×`).

---

### Kategoria C: Moduł I (Detekcja ON/OFF)

**P10: Dlaczego dwukanałowa mapa niespójności $D_{\text{pol}}$ jest znacznie lepsza od wersji agnostycznej $D = |E - L|/(E + L)$?**  
**O:** Ponieważ w wersji agnostycznej krawędź natarcia (ON) w pierwszej połówce i krawędź spływu (OFF) w drugiej połówce przesuwającego się obiektu mogą trafić w ten sam piksel i wzajemnie się znieść ($D \approx 0$). Separacja kanałów $D_{\text{pol}} = (|E^+-L^+|+|E^--L^-|)/(S+\varepsilon)$ daje wtedy $D_{\text{pol}} = 1$, zachowując $D_{\text{pol}} \approx 0$ na statycznym tle.

**P11: Dlaczego wprowadzono adaptacyjny promień rozmycia (`r = 2` dla `wlen < 25 ms`, inaczej `r = 3`)?**  
**O:** Podwójny Box Blur `r=3` miesza piksele na zasięgu $\pm 6\text{ px}$. W krótkim oknie adaptacyjnym (`15 ms`) wolny obiekt przesuwa się tylko o `2–4 px`, więc `r=3` zlewa jego wczesną i późną połówkę. Zmniejszenie do `r=2` poprawiło F1 średnio o `+12,05 pp` i czułość na wolne IMO o `+43%` na `10/10` sekwencji.

**P12: Dlaczego morfologicznego domknięcia `close=1` NIE wolno wykonywać w Module I przed Modułem II?**  
**O:** Dylatacja przed cheiralnością skleja krawędź prawdziwego obiektu IMO z sąsiednią krawędzią paralaksy tła w jeden klaster, po czym wektory tła dominują i Moduł II odrzuca cały obiekt (spadek F1 na `scene13_01` z `29,7% → 2,5%`).

---

### Kategoria D: Moduł II (FOE $S^2$, Normal Flow Cheirality, AdaptNF, M3→M2)

**P13: Przed jakim zjawiskiem chroni hybrydowa bramka Visual-Inertial ZUPT (`MV+ARE`) i jak radzi sobie z ruchem jednostajnym?**  
**O:** Chroni przed *object hijacking* w spoczynku za pomocą statystycznej sumy detektorów 3D **MV + ARE (Skog et al., *IEEE TBME* 2010)**: $T_{\text{ZUPT}} = \frac{1}{N}\sum(\|\mathbf{a}_k-\bar{\mathbf{a}}\|^2/0{,}07^2 + \|\boldsymbol{\omega}_k\|^2/0{,}04^2) < 2{,}5$ ($\gamma = 2{,}5$ dobrane na `DEV-10`; w odróżnieniu od pełnego SHOE/GLRT nie zakłada znanej skali $|g|$, więc jest niezmienniczy na stały bias grawitacji i czuły na czysty przechył 3D). Ponieważ z I zasady Newtona akcelerometr nie widzi stałej prędkości $\mathbf{v}=\text{const}$, wprowadzono wizualne nadpisanie (`visual_motion_overrides_zupt`: `tile_cov >= 0,72`, `border_cov >= 0,625`, `inlier >= 0,80`, `med_grad_t >= 0,022`), które odblokowuje Moduł II dla ruchu bocznego (`v/Z >= 0,25 s⁻¹`) i na wprost (`v/Z >= 0,60 s⁻¹`, błąd `0,11°` — wolny ruch na wprost poniżej `0,60 s⁻¹` pozostaje znanym ograniczeniem wdrożeniowym na robotach kołowych).

**P14: Dlaczego powierzchnie czasu SAE normalizuje się wzorem $T_{\text{norm}} = (t - t_c)/\text{wlen}$ i rozdziela na kanały ON/OFF?**  
**O:** Dzielenie przez `wlen` czyni gradient $\nabla T_{\text{norm}}$ bezwymiarowym i niezależnym od zmiennej długości okna adaptacyjnego (`15–40 ms`). Rozdzielenie ON/OFF eliminuje zaburzenia gradientu na sąsiadujących zboczach przeciwnych polaryzacji.

**P15: Jak działa dopasowanie lokalnej płaszczyzny OLS `3×3` z bezpierwiastkowym testem $R^2$ (Benosman et al., *IEEE TNNLS* 2014)?**  
**O:** Na pełnym sąsiedztwie `3×3` baza $[1, \Delta x, \Delta y]$ jest ortogonalna ($\sum\Delta x^2=\sum\Delta y^2=6$), więc dokładne nachylenie OLS $p_x, p_y$ liczymy zamkniętym wzorem bez macierzy, a test planarności $R^2 \ge R_{\min}^2$ sprowadza się do nierówności algebraicznej bez `sqrt` i bez dzielenia: $6(p_x^2+p_y^2) \ge R_{\min}^2 SS_T$ ($R_{\min}^2 = 0{,}80$ dla FOE, `0,65` dla klastrów). Odrzuca narożniki, skrzyżowania i siodła szybciej i dokładniej niż *legacy* Sobel+Hesjan (`+1,12 pp` fIoU na `MOVING 7`).

**P16: Jak prawo cheiralności przepływu normalnego rozwiązuje Problem Apertury bez znajomości głębi $Z$?**  
**O:** Choć z pojedynczej krawędzi znamy tylko kierunek prostopadły $\mathbf{n}$ (bez składowej stycznej) i nie znamy dodatniej głębi $Z > 0$, to dla każdego punktu statycznego tła rzut na kierunek epipolarny ucieczki od FOE musi być nieujemny: $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} = \cos\alpha_i \ge 0$ (równoważnie $\mathbf{a}_i^T \mathbf{v} > 0$, wartość oczekiwana $2/\pi \approx 0{,}6366$).

**P17: Jak działa wypukły solver FOE Primal L2-SVM (`3×3` Newton) i co chroni go przed „porwaniem" przez duży IMO?**  
**O:** Zamiast 320-punktowego skanu sfery Fibonacciego minimalizujemy ściśle wypukłą funkcję maksymalnego marginesu dodatniej głębokości (**Yuan et al., *ICCV* 2025**): $\frac{1}{2}\|\mathbf{w}\|^2 + \frac{C}{2}\sum w_i\max(0, 1-\tilde{\mathbf{a}}_i^T\mathbf{w})^2$ ($C=20$) dokładnym krokiem Newtona `3×3` (inwersja kofaktorów + Armijo, `~60×` mniej FLOP, `−10,48°` błędu 3D FOE i `−54,5%` jittera na DEV-10). Przed „porwaniem" chronią 3 warstwy: (1) równoważenie w `48` makrokafelkach, (2) 2 iteracje Cauchy-IRLS ze strefą martwą `0,25`, (3) 2. przebieg **Joint Segmentation** po wycięciu silnych IMO ($\ge 120$ komórek; `62,5° → 0,07°` przy IMO `38%` kadru).

**P18: Dlaczego wiarygodność estymacji FOE (`inlier_frac >= 0,72`) oblicza się na wagach `w_base`, a nie na `w_irls`?**  
**O:** Ponieważ wagi `w_irls` wyzerowują outliery — liczenie `inlier_frac` po IRLS sztucznie zawyżałoby pewność nawet dla zupełnie błędnego kierunku FOE.

**P19: Jak działa czasowe wygładzanie FOE na sferze $S^2$?**  
**O:** Poprzedni kierunek $\mathbf{v}_{\text{prev}}$ jest najpierw obracany macierzą obrotu kamery $\Delta R$ z IMU ($\mathbf{v}_{\text{pred}} = \text{norm}(\Delta R \mathbf{v}_{\text{prev}})$), a następnie łączony z nowym pomiarem interpolacją geodezyjną SLERP na $S^2$ z adaptacyjnym $\alpha \in [0{,}35;\,0{,}75]$ skalowanym przez $\Delta t/0{,}040$. Przy nagłym zwrocie $> 55^\circ$ lub ZUPT następuje natychmiastowy reset.

**P20: Jak działa strefa niepewności kątowej wokół FOE?**  
**O:** W punkcie odległym o kąt $\psi_i$ od FOE niepewność położenia FOE ($\delta_{\text{FOE}} \in [5^\circ, 15^\circ]$) przekłada się na błąd kierunku epipolarnego $\sin\Delta\phi_i = \min(1, \sin\delta_{\text{FOE}}/\sin\psi_i)$. Wektor otrzymuje wagę wiarygodności $w_i = \cos\Delta\phi_i$, a margines naruszenia rozszerza się do $-\max(0{,}05;\; 0{,}6\sin\Delta\phi_i)$ — wyciszając fałszywe alarmy blisko FOE.

**P21: Dlaczego w statystycznie adaptacyjnych progach dzielimy $W_{\text{eff}}$ przez `corr_cell_size = 8,0`?**  
**O:** Sąsiednie piksele powierzchni czasu po dwukrotnym `BoxBlur(r=2)` są silnie skorelowane przestrzennie. Bez korekty $n_{\text{ind}} = W_{\text{eff}}/8$ błąd standardowy $1/\sqrt{n}$ byłby zaniżony i progi $\tau_{\text{dot}}, \tau_{\text{viol}}$ byłyby zbyt ciasne dla małych klastrów.

**P22: Jak pętla zwrotna `M3 → M2` zapobiega „przyklejeniu się" (lock-in) tracka do statycznego tła?**  
**O:** Ekskluzywnym przypisaniem 1-do-1 oraz 5 bezpiecznikami: wymagane wcześniejsze `epipolar_hits >= 2` (`>=3` radialnie), limit maks. `2` kolejnych ratunków (`consec_rescues < 2`), kontrola skali (`area_ratio <= 2,5`, klaster `<= 25%` FOV) oraz brak zaliczania ratowanych klastrów do `epipolar_hits`, `intrinsic_hits` i maski JointSeg.

---

### Kategoria E: Moduł III (DVS-SORT), Wydajność C++17 i Ograniczenia

**P23: Jak działa `consolidate_imo_clusters` po M2 i dlaczego nie pogarsza konturu maski?**  
**O:** Tymczasowo dylatuje maskę IMO (`merge_gap_cells = 2`) wyłącznie do uruchomienia CCL, po czym rzutuje scalone etykiety z powrotem **tylko na oryginalne komórki IMO** (zero dodanych pikseli!). Zmniejsza fragmentację z `1,52 → 1,04` i liczbę unikalnych ID o `−57%`.

**P24: Dlaczego 6-stanowy filtr Kalmana w DVS-SORT pracuje w przestrzeni promieni (`[rad, rad/s]`), nie ma $\dot{w}_n, \dot{h}_n$ i używa formy Josepha?**  
**O:** Stan $[x_n, v_{x,n}, y_n, v_{y,n}, w_n, h_n]^T$ w znormalizowanej przestrzeni promieni ($z=1$) zapewnia **dokładną (`< 10⁻¹²`) niezmienniczość na zmianę rozdzielczości i ogniskowej** (VGA `640×480` $\leftrightarrow$ GenX320 `320×320`) bez ręcznego skalowania kowariancji. Brak pochodnych $\dot{w}_n, \dot{h}_n$ (*random walk*) eliminuje niestabilne „oddychanie" krawędziowych ramek DVS, a forma Josepha $(I-KH)P(I-KH)^T + KRK^T$ gwarantuje symetrię i dodatnią określoność $P$.

**P25: Co daje użycie centroidu ważonego zdarzeniami $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz natywnego $SO(3)$ IMU-CMC z Jacobianem prędkości?**  
**O:** Centroid ważony zdarzeniami nie skacze pod wpływem pojedynczego odstającego piksela na skraju bboxa. Natywne $SO(3)$ IMU-CMC obraca macierzą $\Delta R$ nie tylko promień pozycji $\mathbf{r}' = \Delta R\mathbf{r}$, lecz również **wektor prędkości kątowej obiektu** dokładnym Jacobianem rzutowym ($v'_{x,n} = (\dot{r}'_x - x_n'\dot{r}'_z)/r'_z$), co utrzymuje poprawne śledzenie nawet przy dużym obrocie *roll* wokół osi $Z$.

**P26: Jak zrównoleglono potok C++17 na 4 rdzeniach Raspberry Pi 5 i jakie osiągnięto realne czasy?**  
**O:** Autorska pula wątków `PersistentThreadPool` (czysty C++17 STL, zero alokacji, adaptacyjny spin `250 µs` na `steady_clock`) zrównolegla `undistort`, `warp`, 4-kanałowy `residual_map`, `SAE ON/OFF` (`4` strefy), `NormalFlowCache` (Benosman OLS `3×3` + $R^2$) i work-stealing klastrów, a zastąpienie 320-pkt skanu Fibonacciego przez `3×3` Newton Primal L2-SVM zredukowało liczbę FLOP Bloku 12 o `~60×`. Kluczowe dla przełamania ściany LPDDR4X na RPi 5 (4× Cortex-A76, L3 `2 MB`) okazało się sfuzjonowanie `normalize + 2× box_blur` w pamięci L1D (`double_box_blur`, `30–41 KB/rdzeń`, `3,5×` mniej ruchu RAM), usunięcie pełnoklatkowej mapy `D` (maska `uint16_t` `38 KB`) oraz 16-bajtowy `UndistortLUT`. Na **fizycznym Raspberry Pi 5** (4 pełne sekwencje VGA, `882` okna, `69,21 mln` zdarzeń, finalny silnik po 4 ulepszeniach SOTA) potok `4T` osiąga **`11,17–12,24 ms/okno` (`1,24×–1,99× RT`, łącznie `1,50× RT`, do `7,13 Mev/s`, `99,5%` okien `≤ wlen`, `100,0%` na `scene13_01` z max `14,78 ms`!)** przy **`54,3°C`**, `throttled=0x0` i `100%` parytecie bitowym (`1T == 2T == 4T == Python`). Ponadto już na **`2T` (`1,06–1,72× RT`, domyślny profil w `rpi5_genx320_mipi.json`)** oraz niemal identycznym czasowo `3T` (`1,07–1,74× RT`) pełne VGA działa w czasie rzeczywistym, zostawiając **1–2 dedykowane rdzenie** dla MIPI CSI-2, IMU `1 kHz` i OS. Na PC x86 (`i5-13500H`) najcięższe `scene13_05`/`13_01` zajmują `7,3–7,6 ms` (`2T`) i `6,24 ms` (`4T`).

**P27: Jakie jest fundamentalne ograniczenie geometryczne metody i jak o nim uczciwie mówić na obronie?**  
**O:** **Ślepa plama epipolarna** — obiekt poruszający się dokładnie wzdłuż linii od FOE (zgodnie ze zwrotem paralaksy tła) bez pomiaru głębi 3D generuje przepływ nierozróżnialny od bliskiej przeszkody statycznej. Pętla `M3 → M2` pozwala przeżyć krótkie przejście przez taką konfigurację dla obiektów już śledzonych, lecz pełne jej wyeliminowanie wymagałoby dodatkowej informacji o głębi (np. stereo DVS lub LiDAR).

**P28: Czym dokładnie różnią się warianty referencyjne `Ref A` oraz `Ref B` i dlaczego `Ref B` (`IWE Peak`) ma `FPR = 70,83%`?**  
**O:** `Ref A` to pełny Moduł I bez kompensacji rotacji ($M_i = I$, Bloki `3–4` wyłączone; `FPR = 45,18%`, `F1 = 25,08%`). `Ref B` to klasyfikator kontrastowy z pomysłu promotora (`detect_imo_iwe_peak`): po de-rotacji $SO(3)$ wysokie piki gęstości IWE ($\ge 1{,}5\cdot\text{mean}_{\text{nz}}$) uznaje za tło, a resztę za IMO. Ponieważ słabsze krawędzie tła i ich obrzeża leżą poniżej globalnego progu piku, aż `70,83%` tła staje się fałszywym alarmem (`F1 = 13,34%`). Czasowa spójność połówek $D_{\text{pol}}$ + FOE redukuje FPR `11,8×` (`5,99%`) i podnosi F1 `4,6×` (`61,01%`).

**P29: Czy Bilinear Voting jest konieczny, skoro nie liczymy analitycznych gradientów CMax?**  
**O:** Test A/B na `MOVING 7` (kalibracja bazowa `d_0 = -15,7 ms`) udowodnił, że choć `2× Box Blur` łagodzi wpływ Nearest-Neighbor w Module I (`F1`: `59,67% → 58,71%`, ale `FPR` rośnie na `7/7` sekwencji: `5,89% → 6,40%`), to **w Auto-Sync MAP-CMax bilinear jest kluczowy**: NN spłaszcza dynamikę krzywej kontrastu niemal `2×` (`0,067 → 0,035`), powodując fallback synchronizacji na `2/5` aktywnych sekwencji (błąd do `8,6 ms`). W C++17 narzut bilinear to zaledwie `~0,20 ms` dla okna `60k` zdarzeń (`0,68 ms` dla `200k`).

**P30: Dlaczego okna Dual-Trigger używają `N_target = 60 000` (`dt_min = 15 ms`), a nie paczek po np. `100` zdarzeń?**  
**O:** Na matrycy VGA `640×480` w EVIMO2 (do `6 Mev/s`) `100` zdarzeń to ok. `20 µs` (`0,02 ms`) — żaden obiekt fizyczny nie przesunie się w tym czasie nawet o `0,05 px`, więc niemożliwe jest wyznaczenie ani mapy niespójności $D_{\text{pol}}$, ani gradientu Normal Flow. Paczki ~100 zdarzeń dotyczą detektorów punktowych/narożników na rzadkich sensorach `128×128`, a nie gęstej segmentacji masek IMO na VGA.

**P31: Dlaczego w potoku zastosowano dyskretnego Kalmana i całkowanie `1 ms` zamiast ciągłych B-splajnów trajektorii 6-DoF?**  
**O:** Wewnątrz okna (`15–40 ms`) żyroskop IMU `1000 Hz` + sub-milisekundowy krok $\delta t_i$ dają już efektywnie ciągłą rotację (błąd `3e-5 px` w `0,5–2 ms`), bez kosztownej nieliniowej optymalizacji B-splajnów. Natomiast między asynchronicznymi oknami Dual-Trigger (`15..40 ms`) nasz **6-stanowy Kalman (DVS-SORT)** i **wygładzanie FOE $S^2$** pracują na **rzeczywistym czasie ciągłym $\Delta t$ [s]** ($F(\Delta t)$, $Q(\Delta t)$, $\alpha(\Delta t)$, IMU-CMC), a nie w skwantowanych krokach.

**P32: Jak wypadamy w bezpośrednim porównaniu 1:1 na EVIMO2v2 względem EMSGC, VCMax (CVPRW '25) i Hua et al. (`arXiv 2025`)?**  
**O:** Zamiast porównywać liczby z różnych zbiorów, uruchomiliśmy oficjalny C++ **EMSGC** (Zhou et al., TNNLS '21/'23) oraz reprodukcję **VCMax** (Yamaki et al., CVPRW '25, bez głębi GT) na **tych samych 10 sekwencjach EVIMO2v2 (`100` okien `40 ms`) i tym samym CPU (`i5-13500H`)**. Na `MOVING 7` nasz finalny potok (`fixed τ=0,30`, `10,2 ms`) osiąga **`56,8%` F1, `8,33%` FPR, `44,3%` fIoU (`32,2%` IoU raw)** — a w trybie adaptacyjnym `15–40 ms` (`5,8 ms`, pełne `2,4 s`): **`61,0%` F1, `5,99%` FPR, `43,2%` fIoU (`34,7%` raw)** — wobec **`40,4%` F1, `18,78%` FPR, `39,9%` fIoU (`19,3%` raw)** oficjalnego EMSGC (unsupervised) w **`28 208 ms`** (`~2 770×` wolniej niż `fixed`, `~4 850×` niż `adapt`; a bez limitu `30k` zdarzeń aż `221,6 s/okno` z `+9,8 pp` gorszym FPR!) oraz **`26,0–26,6%` F1, `34,9–38,6%` FPR, `31,1–32,0%` fIoU** VCMax (`381 ms` CMax / `21,7 ms` IMU). Uczciwe zastrzeżenie: przy wyroczni ID klastrów (`oracle-match`) EMSGC wyprzedza nasz wariant `fixed 40 ms` na 70 oknach `MOV-7` w `fIoU (d=6)` (`48,1%` vs `44,3%`) i ma wyższy `Recall`, a w trybie ZUPT nasz `τ=0,30` ma wyższy `FPR` (`31,6%` vs `14,8–16,6%` VCMax). Z kolei na 5 sekwencjach **`HUA-5`** w surowym protokole (`d=0, v>0,05`) **wszystkie** metody bez NN/GPU mieszczą się w `25,9–39,7%` (`Ours adapt`: **`39,1%`** w `6,0 ms`, w `d=6` **`51,2%`** — wyżej niż `EMSGC oracle 50,2%`!, `EMSGC unsup/oracle`: `34,0% / 39,7%` w `27,7 s`) wobec **`77,4%`** Hua (`arXiv:2507.14500`, sieć GPU `VecKM Flow`, brak RT).

**P33: Jakie dwie klasyczne prace stanowią właściwy fundament teoretyczny i referencyjny dla naszych Modułów I–III?**  
**O:** (1) **Falanga, Kleber & Scaramuzza (*Science Robotics*, 2020 — *Dynamic obstacle avoidance for quadrotors with event cameras*)**: najbliższa nam praca referencyjna dla Modułów I i III (derotacja z IMU, mapa czasu zdarzeń, progowanie, klastrowanie i filtr Kalmana do omijania przeszkód w czasie rzeczywistym); (2) **Fermüller & Aloimonos (*IJCV*, 1995 — *Qualitative Egomotion*)**: właściwy fundament matematyczny Modułu II — wyznaczanie kierunku ruchu kamery (FOE) wyłącznie ze wzorców znaków przepływu normalnego na podstawie warunku dodatniej głębokości ($Z > 0$).

**P34: Jak wdrożony system radzi sobie bez Vicona przy wyznaczaniu `gyro_bias` na realnym robocie?**  
**O:** W klasie strumieniowej `ImoPipeline` (`cpp/include/pipeline.hpp`) udostępniono opcję `auto_gyro_bias_online` (funkcja `estimate_static_gyro_bias` w `calibration.hpp`), która zbiera początkowe okno spoczynku `0,5–1,0 s`, weryfikuje bezruch bramką odchyleń standardowych żyroskopu i akcelerometru ($\max\sigma(\omega)\le 0{,}03\text{ rad/s}$, $\sigma(\|\mathbf{a}\|)\le 0{,}15\text{ m/s}^2$, $\|\mathbf{b}_g\|\le 0{,}5\text{ rad/s}$), a po zatwierdzeniu wstecznie przelicza zbuforowane próbki IMU. W przypadku wykrycia ruchu podczas rozruchu bezpiecznie pozostawia wartość bazową bez blokowania potoku.
