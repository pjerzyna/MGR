# Kompendium Architektury i Matematyki Potoku Detekcji oraz Śledzenia IMO (DVS + IMU, ZERO GT)

> **Praca magisterska:** *Event camera and IMU data fusion for the detection of independently moving objects* (AGH, Paweł Jerzyna)  
> **Zbiór danych:** EVIMO2v2 (kamera zdarzeniowa Prophesee Gen3 VGA `640×480` + wbudowany 6-osiowy IMU)  
> **Platforma docelowa:** Raspberry Pi 5 (ARM Cortex-A76, 4 rdzenie, czysty C++17 STL — **zero zależności zewnętrznych**)  
> **Status weryfikacji:** **100,000000% parytetu** Python ↔ C++17 (`0` różnic na `19 342 381` zdarzeń w 200 oknach, `1T == 2T`), `22/22` testy C++17, `32/32` testy Python, `ASan + UBSan` bez błędów.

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
  - $\mathbf{b}_g = [-0{,}0295;\; +0{,}0154;\; +0{,}0180]^T\text{ rad/s}$ (bias żyroskopu w układzie IMU),
  - nominalne (prior) opóźnienie czasowe: $d_0 = -15{,}7\text{ ms}$ (mediana po 19 sekwencjach).

> **💡 Dlaczego kalibracja konwencji (A vs B) była krytyczna?**  
> W kwaternionach poz kamery można reprezentować obrót jako $R_{wc}$ (kamera → świat, Konwencja A) albo $R_{cw} = R_{wc}^T$ (świat → kamera, Konwencja B). Odwrócenie konwencji zmienia znak prędkości kątowej. Weryfikacja przez **test grawitacji** ($\mathbf{a}_{\text{świat}} = R_{wc} R_{\text{imu}\to\text{cam}} \mathbf{a}_{\text{imu}}$ musi mieć stały kierunek w świecie) i **residuum Kabscha** (`5,4%` vs `16,0%`) jednoznacznie potwierdziła Konwencję A.

---

### Blok 0b: Jednorazowa inicjalizacja — `UndistortLUT` $O(1)$ + Auto-Sync MAP-CMax (ZERO GT)
- **Pliki źródłowe:** `python/evimo2/rotcomp.py` (`estimate_imu_lag`), `cpp/include/rotcomp.hpp`.
- **Dlaczego istnieje Auto-Sync?** W rzeczywistych zestawach DVS+IMU zegary obu czujników mają dryft i różne opóźnienia buforowania/fotoreceptora (w EVIMO2 od ok. `−15 ms` do `−35 ms` w zależności od sekwencji). Sztywne opóźnienie daje niedoskonałe ostrzenie krawędzi przy szybkim obrocie.
- **Koncept twórczy (Contrast Maximization — Gallego CVPR 2018 / Kalibr Furgale 2013):** gdy opóźnienie $d$ jest idealnie dobrane, zdarzenia tła po de-rotacji $SO(3)$ trafiają dokładnie w te same piksele, więc obraz **IWE (Image of Warped Events)** ma **maksymalną ostrość (wariancję)**.
- **Dokładny algorytm krok po kroku:**
  1. **Dobór okien o najwyższej informacji Fishera:** przesunięcie czasowe $d$ jest obserwowalne **tylko** wtedy, gdy prędkość kątowa się zmienia ($\mathbf{I}_{\text{Fisher}}(d) \propto \|\dot{\boldsymbol{\omega}}\|^2$, czyli wysokie przyspieszenie kątowe i zwroty rotacji; przy stałym $\boldsymbol{\omega}=\text{const}$ przesunięcie w czasie niczego nie zmienia!).
     - Próbkowanie IMU na jednorodnej siatce $\Delta t_{\text{grid}} = 10\text{ ms}$, wygładzenie 3-punktowe boxcar (`30 ms`), różnica centralna przyspieszenia kątowego (`20 ms`), uśrednienie w oknie `50 ms`.
     - Wybór do **`max_windows = 12`** okien (`wlen = 60 ms`, separacja `min_sep = 100 ms`, $\ge 4000$ zdarzeń, równomierne podpróbkowanie do maks. `12 000` zdarzeń/okno dla szybkości) spełniających próg pobudzenia $\|\dot{\boldsymbol{\omega}}\| \ge 2{,}5\text{ rad/s}^2$.
     - **Bramka pobudzenia #1:** wymagane min. `3` okna oraz $\max \|\boldsymbol{\omega}\| \ge 0{,}30\text{ rad/s}$. W przeciwnym razie (sekwencje statyczne!) bezpieczny fallback do nominalnego $d_0 = -15{,}7\text{ ms}$.
  2. **Dwukanałowa funkcja celu (ON/OFF CMax):** dla każdego okna $m$ i kandydata $d \in [-50\text{ ms},\; +30\text{ ms}]$:
     $$J_m(d) = \text{Var}\!\big(\text{IWE}_m^+(d)\big) + \text{Var}\!\big(\text{IWE}_m^-(d)\big)$$
     Rozdzielenie polaryzacji ON/OFF zapobiega rozmyciu maksimum kontrastu przez niesymetryczną latencję fotoreceptora DVS dla zboczy rosnących i opadających.
  3. **Odporna agregacja medianowa (odporność na IMO):** każda krzywa $J_m(d)$ jest dzielona przez swoją medianę $\tilde{J}_m$, a następnie wyznaczana jest mediana po oknach $\bar{J}(d) = \text{median}_m(J_m(d)/\tilde{J}_m)$. Dzięki temu pojedyncze okna zdominowane przez duży IMO lub paralaksę nie psują globalnego optimum.
  4. **Bramka pobudzenia #2:** jeśli względna rozpiętość kontrastu $\max \bar{J} - \min \bar{J} < 0{,}03$ (`low_contrast`), również następuje bezpieczny fallback do $d_0$.
  5. **Optymalizacja Coarse-to-Fine z regularyzacją MAP (bayesowski prior):**
     $$S_{\text{MAP}}(d) = \bar{J}(d) - w_{\text{prior}}\left(\frac{d - d_0}{\sigma_0}\right)^2, \qquad d_0 = -15{,}7\text{ ms},\; \sigma_0 = 25\text{ ms},\; w_{\text{prior}} = 0{,}04$$
     - Etap 1 (*Coarse*): siatka co `4 ms` na $[-50, +30]\text{ ms}$ (21 punktów).
     - Etap 2 (*Fine*): siatka co `1 ms` w przedziale $[d_{\text{coarse}} - 4\text{ ms},\; d_{\text{coarse}} + 4\text{ ms}]$.
     - Etap 3 (*Sub-ms*): dokładna interpolacja paraboliczna wokół maksimum (`delta ∈ [-0.5, +0.5] ms`).
- **Koszt jednorazowy na starcie sekwencji:** ok. `180–240 ms` w C++17 (wykonywane raz przy inicjalizacji, `0 ms` narzutu w pętli runtime).

---

### Blok 1: Okienkowanie hybrydowe (Fixed 40 ms vs Bounded Adaptive Dual-Trigger 15–40 ms)
- **Pliki źródłowe:** `python/evimo2/rotcomp.py` (`AdaptiveWindowConfig`, `generate_adaptive_windows`), `cpp/include/rotcomp.hpp`.
- **Koncept twórczy (Gallego TPAMI 2022; Gehrig IJCV 2020):** strumień DVS ma zmienną w czasie gęstość (od `50 kev/s` w spoczynku do `6 Mev/s` w szybkim obrocie nad bogatą teksturą).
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
> Na sekwencji `scene13_01` (bardzo gęste teksturowane tło `~6 Mev/s` + wolniejszy IMO), okno `10 ms` zawsze zamykało się na samym progu `10 ms`, przez co wolny obiekt przesuwał się o `<1,5 px` (poniżej rozdzielczości mapy $D_{\text{pol}}$) — F1 spadało do `17,1%`. Podniesienie `dt_min = 15 ms`:
> - podniosło F1 na `scene13_01` z **`17,1% → 24,5%`** (FPR spadło z `2,60% → 1,47%`, współczynnik RT wzrósł z `1,32× → 1,61×`),
> - jednocześnie **podniosło globalne F1 na `MOVING 7`** do **`59,67%`** (vs `58,53%` dla `10 ms`, `58,54%` dla `20 ms` i `49,25%` dla stałych `40 ms`)!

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
- **Inspiracja literaturowa:** Ren et al. (ECCV 2024), Hua et al. (`arXiv:2507.14500`, 2025), Benosman et al. (TNNLS 2014).

### Blok 9: Bramka stacjonarności ZUPT z surowego IMU (ochrona przed *object hijacking*)
- **Problem:** gdy kamera stoi w miejscu ($\mathbf{v}_{\text{cam}} = 0$), statyczne tło nie generuje zdarzeń — **100% zdarzeń pochodzi z ruchomego obiektu IMO**! Gdybyśmy mimo to uruchomili estymator FOE na zdarzeniach, estymator „uwierzyłby", że ruch obiektu jest ruchem całej kamery (złudzenie *pociągu ruszającego na stacji* / *object hijacking*) i **wyciąłby prawdziwy IMO jako tło**!
- **Rozwiązanie (ZUPT — Zero-Velocity Update z IMU, bez GT):** w oknie $\pm 100\text{ ms}$ wokół $t_c$ sprawdzamy surowe IMU:
  $$\text{stationary} \iff \Big(\overline{\|\boldsymbol{\omega}_{\text{cam}}\|} < 0{,}04\text{ rad/s}\Big) \;\land\; \Big(\sigma(\|\mathbf{a}_{\text{raw}}\|) < 0{,}07\text{ m/s}^2\Big)$$
- Gdy `stationary == true`: **bypass Modułu II** (wszyscy kandydaci z Modułu I przechodzą prosto do Modułu III, bo w spoczynku nie ma paralaksy tła!) oraz **reset stanu filtru FOE $S^2$** (by nie przenosić starego kierunku translacji po zatrzymaniu).

### Blok 10: Znormalizowane dwukanałowe powierzchnie czasu SAE ON/OFF (`320×240`)
- Budujemy osobno dla zdarzeń `ON` i `OFF` **znormalizowaną powierzchnię średniego czasu zdarzeń (SAE — Surface of Active Events)** w pół-rozdzielczości (`Ws = 320, Hs = 240`):
  $$T_{\text{norm}}^\pm(x, y) = \frac{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} \frac{t_i - t_c}{\text{wlen}}\right)}{\text{BoxBlur}_2\!\left(\sum_{e_i \in (x,y)} 1\right)} \in [-0{,}5;\; +0{,}5]$$
  z maską ważności $\text{valid} \iff \text{cnt}_s \ge \max(\overline{\text{cnt}_s},\; 0{,}5)$ (wykonuje się dwukrotny `BoxBlur(r=2)` na liczniku i mianowniku, tj. znormalizowana konwolucja odporna na dziury).
- **Dlaczego dzielenie przez `wlen` jest kluczowe?** W trybie adaptacyjnym Dual-Trigger długość okna zmienia się dynamicznie od `15 ms` do `40 ms`. Normalizacja $\Delta t / \text{wlen}$ czyni gradient $\nabla T_{\text{norm}}$ **bezwymiarowym i niezmienniczym względem długości okna**, dzięki czemu stały próg `min_grad_t = 0,0125` działa identycznie dla `15 ms` i `40 ms`!

### Blok 11: Ekstrakcja przepływu normalnego — Sobel 3×3 + Kryterium krzywizny Hesjanu
- **Fizyka Normal Flow:** gdy krawędź przesuwa się przez matrycę z prędkością $\mathbf{v}_{\text{opt}}$, powierzchnia czasu $T(x, y)$ lokalnie jest nachyloną płaszczyzną, której **gradient wskazuje dokładnie kierunek przepływu normalnego** (prostopadły do krawędzi, w stronę ruchu):
  $$\mathbf{n}(x, y) = \frac{\nabla T(x, y)}{\|\nabla T(x, y)\|} \parallel \mathbf{v}_\perp(x, y)$$
  *(W przeciwieństwie do pełnego przepływu optycznego, kierunek $\mathbf{n}$ nie zależy od składowej stycznej wzdłuż krawędzi — to właśnie **Problem Apertury**!)*
- **Filtr jakości powierzchni (SOTA #5):** na rzadkiej siatce (`stride = 4` w estymacji FOE, pełna gęstość wewnątrz klastrów) w pół-rozdzielczości `320×240`:
  1. **Pełne wsparcie `3×3`:** wszystkie 9 sąsiadów musi mieć `valid == true` — eliminuje fałszywe gradienty na granicach okluzji przy pustych pikselach.
  2. **Izotropowy operator Sobela `3×3`** (unormowany przez $1/8$): znacznie mniej zaszumiony i bardziej izotropowy kątowo niż różnica centralna 2-punktowa.
  3. **Minimalna siła gradientu:** $\|\nabla T\| > 0{,}0125$.
  4. **Bezwymiarowe kryterium planarności (norma Frobeniusa Hesjanu):**
     $$T_{xx} = T_{ml} - 2T_{mc} + T_{mr}, \quad T_{yy} = T_{tc} - 2T_{mc} + T_{bc}, \quad T_{xy} = \frac{1}{4}(T_{br} - T_{bl} - T_{tr} + T_{tl})$$
     $$\|H_T\|_F = \sqrt{T_{xx}^2 + 2T_{xy}^2 + T_{yy}^2} \;\le\; \kappa \cdot \|\nabla T\|$$
     gdzie **$\kappa = 0{,}5$** podczas estymacji FOE (ultra-czyste płaskie zbocza krawędzi) oraz **$\kappa = 1{,}0$** podczas oceny klastrów (wyższa gęstość wektorów na małych obiektach IMO). Odrzuca skrzyżowania krawędzi, narożniki i punkty siodłowe, gdzie kierunek gradientu jest losowy.

### Blok 12: Autonomiczna estymacja FOE $\hat{\mathbf{v}} \in S^2$, wygładzanie na $S^2$ i statystyka tła

#### 12.1. Geometria epipolarna i prawo cheiralności (dlaczego nie potrzebujemy głębi $Z$?)
Dla punktu statycznego tła o nieznanej dodatniej głębi $Z > 0$ i znormalizowanych współrzędnych $x = (u-c_x)/f_x$, $y = (v-c_y)/f_y$, translacja kamery $\mathbf{v}_{\text{cam}} = (v_x, v_y, v_z)$ wywołuje ruch pozorny:
$$\dot{u} = \frac{f_x(-v_x + x v_z)}{Z}, \qquad \dot{v} = \frac{f_y(-v_y + y v_z)}{Z}$$
Ponieważ $Z > 0$ jest wspólnym dodatnim skalarem, **jednostkowy kierunek epipolarny ucieczki tła** $\mathbf{u}_{\text{epi}}(u, v; \hat{\mathbf{v}}) = (\dot{u}, \dot{v}) / \sqrt{\dot{u}^2 + \dot{v}^2}$ **w ogóle nie zależy od głębi $Z$ ani od modułu prędkości $\|\mathbf{v}_{\text{cam}}\|$** — zależy wyłącznie od kierunku jednostkowego $\hat{\mathbf{v}} \in S^2$!

Niech pełny wektor ruchu tła ma kierunek $\mathbf{u}_{\text{epi}}$, a krawędź tworzy z nim kąt $\alpha \in (-\pi/2, +\pi/2)$. Rzut przepływu pełnego na normalną do krawędzi ma **zawsze dodatni iloczyn skalarny** z $\mathbf{u}_{\text{epi}}$:
$$\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}}(u_i, v_i; \hat{\mathbf{v}}) = \cos\alpha_i \ge 0$$
Dla równomiernie zorientowanych krawędzi tła w kadrze teoretyczny rozkład ma:
$$\mathbb{E}[\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}}] = \frac{1}{\pi}\int_{-\pi/2}^{\pi/2} \cos\alpha\,d\alpha = \frac{2}{\pi} \approx \mathbf{0{,}6366}, \qquad \sigma = \sqrt{\frac{1}{2} - \frac{4}{\pi^2}} \approx \mathbf{0{,}3077}$$
Obiekt poruszający się niezależnie (IMO) może poruszać się w dowolną stronę — jego wektory łamią nierówność cheiralną ($\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} < 0$) lub mają wyraźnie zaniżoną średnią.

#### 12.2. Równoważenie kafelkowe (48 makrokafelków) + Globalny skan na sferze Fibonacciego + Cauchy-IRLS
1. **Równoważenie przestrzenne (`8×6 = 48` makrokafelków po `80×80 px`):** każdy wektor dostaje wagę bazową $w_{\text{base},i} = 1 / N_{\text{tile}(i)}$. Dzięki temu gęsty, bliski IMO zajmujący 4 kafelki ma wagę najwyżej `4/48` i nie potrafi „porwać" estymacji FOE! Liczymy też pokrycie sceny: `tile_coverage = (# kafelków z >=3 wektorami) / 48`.
2. **Globalne przeszukiwanie na sferze $S^2$ (brak minimów lokalnych):** oceniamy **320 równomiernie rozłożonych kierunków na sferze Fibonacciego** (+ kandydat #321: prior czasowy $\mathbf{v}_{\text{pred}}$ z poprzedniego okna) za pomocą asymetrycznej funkcji cheiralnej (ostrzej karzącej naruszenia niż nagradzającej zgodność, ale z ograniczeniem saturacji dla outlierów):
   $$\Phi(d_i) = \begin{cases} d_i, & d_i \ge 0 \\ 2 \cdot \max(d_i, -0{,}5), & d_i < 0 \end{cases}, \qquad J(\hat{\mathbf{v}}) = \sum_i w_i\,\Phi\big(\mathbf{n}_i \cdot \mathbf{u}_{\text{epi},i}(\hat{\mathbf{v}})\big)$$
3. **Lokalne dostrojenie styczne (Pattern Search):** wokół najlepszego kandydata budujemy ortonormalną bazę styczną $(\mathbf{t}_1, \mathbf{t}_2)$ na $S^2$ i w 3 krokach przeszukujemy siatkę $3\times 3$ (krok początkowy `0,12 rad`, kurczenie `×0,45` → rozdzielczość `< 1,4°`).
4. **Iteracyjne tłumienie outlierów (Cauchy-IRLS, 2 iteracje):** silne naruszenia cheiralności (pochodzące z dużych IMO!) są tłumione wagą Cauchy'ego ze **strefą martwą `deadzone = 0,25`** (chroniącą legalne krawędzie leżące tuż przy brzegu stożka cheiralności $d_i \in [-0,25;\; 0]$) i skalą `0,35`:
   $$r_i = \frac{1}{1 + \left(\frac{\max(0,\; -d_i - 0{,}25)}{0{,}35}\right)^2}, \qquad w_{\text{IRLS},i} = w_{\text{base},i} \cdot r_i$$
   Zbieżność następuje przedwcześnie, jeśli zmiana kierunku jest mniejsza niż $0{,}1^\circ$ ($\cos\Delta\theta > 0{,}9999985$).
5. **Bezstronna bramka wiarygodności:** odsetek inlierów `inlier_frac` jest **ZAWSZE liczony na pierwotnych wagach `w_base`** (nigdy na `w_irls`, żeby IRLS nie mógł sztucznie zawyżyć swojej pewności!). Estymacja FOE jest uznana za ważną (`valid == true`), gdy:
   $$\text{tile\_coverage} \ge 0{,}50 \quad\land\quad \text{inlier\_frac} \ge 0{,}72$$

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

#### 13.4. Joint Segmentation (Przebieg 2 — Hua et al., `arXiv:2507.14500`, 2025)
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

### Blok 14: Konsolidacja fragmentów po M2 + Ekstrakcja centroidu + IMU-CMC
1. **Post-M2 Konsolidacja fragmentów (`consolidate_imo_clusters`, `merge_gap_cells = 2`):**
   - W kamerze DVS jednolity obiekt bez tekstury w środku generuje zdarzenia głównie na krawędzi natarcia i spływu, przez co po Module II bywa rozbity na 2–3 osobne klastry odległe o `4–8 px`.
   - Rozwiązanie: tworzymy tymczasowo rozszerzoną maskę `bridged = dilate(imo_mask, 2)`, uruchamiamy na niej CCL i **rzutujemy scalone etykiety z powrotem wyłącznie na pierwotne komórki `imo_mask`** (`raw_lab = imo_mask ? glab : 0`).
   - **Zero dodanych komórek tła**, za to fragmenty jednego obiektu dostają wspólne ID jeszcze przed trackerem! Flagi propagują się bezpiecznie: `strong` przez **OR** (wystarczy jeden silny fragment), `rescued` przez **AND** (klaster jest „ratowany" tylko jeśli *wszystkie* jego fragmenty były ratowane).
   - **Efekt empiryczny:** fragmentacja spada z **`1,52 → 1,04` klastra/obiekt**, a liczba unikalnych ID trackera spada o **`−57%`** (`248 → 106`).
2. **Ekstrakcja detekcji (`extract_cluster_detections`, `min_events = 10`):** wyznaczamy nie środek prostokąta bboxa (który skacze przy pojawieniu się 1 odstającego piksela), lecz **centroid ważony zdarzeniami** $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz ciasny bounding box $(x_0, y_0, w, h)$ (min. `4×4 px`).
3. **IMU-CMC (Camera Motion Compensation między oknami):** przed asocjacją całkujemy obrót kamery między poprzednim i bieżącym oknem $\Delta R = R_{wc}(t_{\text{curr}})^T R_{wc}(t_{\text{prev}})$ (krok `2 ms`) i obracamy promień każdego śledzonego centroidu: $\mathbf{r}' = \Delta R \cdot \mathbf{r}$, rzutując go na nowy piksel $(c_x', c_y')$. Zapobiega to gubieniu tracków przy nagłym obrocie kamery!

### Blok 15: Blokowo-rozsprzęgnięty 6-stanowy Filtr Kalmana + Algorytm Węgierski $O(M^3)$
1. **Wektor stanu 6D:**
   $$\mathbf{x} = \begin{bmatrix} c_x & v_x & c_y & v_y & w & h \end{bmatrix}^T, \qquad \mathbf{z} = \begin{bmatrix} \bar{x}_{\text{ev}} & \bar{y}_{\text{ev}} & w_{\text{det}} & h_{\text{det}} \end{bmatrix}^T$$
   - **Dlaczego brak pochodnych $\dot{w}, \dot{h}$ (w przeciwieństwie do klasycznego SORT dla RGB)?** Klastry DVS są krawędziowe i ich rozmiar potrafi nagle skoczyć przy obrocie obiektu; pochodna $\dot{w}$ wywołuje niestabilne „oddychanie" i eksplozję ramki. Zamiast tego $w, h$ są modelowane jako **wolnozmienny błąd losowy (*random walk*)**.
   - **Dlaczego rozsprzęgnięcie blokowe?** Ponieważ macierze $F, H, Q, R, P_0$ są blokowo-diagonalne (`2×2` dla $[c_x, v_x]$, `2×2` dla $[c_y, v_y]$, `1×1` dla $w$ i `1×1` dla $h$), implementacja jest **matematycznie w 100% równoważna pełnemu 6×6 KF**, ale **nie wymaga żadnego odwracania macierzy $4\times 4$** — każda innowacja $S = P_{00} + R$ jest skalarem!
   - **Kluczowe parametry:** $\sigma_{v0} = 200\text{ px/s}$ ($P_{v0} = 40\,000$), skalowanie szumu procesu rzeczywistym czasem $\Delta t_n = \max(\Delta t / 0{,}033,\; 0{,}25)$ dla okien adaptacyjnych (`q_pos = 4·dt_n`, `q_vel = 4000·dt_n`, `q_sz = 6·dt_n`), szum pomiaru `r_pos = 9,0`, `r_sz = 16,0`, reset po luce `> 0,25 s`.
2. **Globalnie optymalna asocjacja (Kuhn–Munkres / Algorytm Węgierski $O(M^3)$):** zaimplementowany od zera w czystym C++17 i NumPy (bez SciPy) z bramką dopuszczalności `IoU >= 0,15` lub `dist <= 48 px` i hybrydowym kosztem:
   $$C_{t,d} = 0{,}7\,(1 - \text{IoU}_{t,d}) + 0{,}3\,\min\!\left(\frac{\text{dist}_{t,d}}{48{,}0},\; 1{,}0\right)$$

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

- **Flagi kompilacji (`cpp/Makefile`):** `g++ -O3 -fno-math-errno -std=c++17 -pthread -Wall -Wextra`.
- **Trzy fale optymalizacji wydajnościowych (2,06–2,45× przyspieszenie end-to-end przy 0 różnicach bitowych):**
  1. **Fuzja `warp()` bez alokacji `vector<Mat3>` (`rotcomp.hpp`):** prekomputowane `M_grid`, kursor monotoniczny `ki`, wektorowy Rodrigues z aproksymacją Taylora 4. rzędu (`th2 < 1e-3`, błąd `< 1e-13`) → etap `warp` przyspieszył **4,8–5,5×** (`11,6 ms → 2,1 ms`).
  2. **Bezpośrednia wektoryzacja SIMD i cache locality (`detector.hpp`, `epipolar.hpp`):**
     - Separowalny `box_blur` 5/7-tap bez alokacji tablic SAT (`r=2/3` w pełni rozwijane pod AVX2/NEON),
     - Jednoprzebiegowa akumulacja w `residual_map` i `build_polarity_time_surfaces` (zero kopii wektorów pośrednich),
     - Struktura tablic (SoA) + `float` w 320-punktowym skanie Fibonacciego, zamiana `std::hypot` na `std::sqrt` + `-fno-math-errno`,
     - Ciasne ROI dla `refine_confirmed_mask` na płaskich buforach `uint8_t` + LUT `old_to_new` $O(N)$ (spadek kosztu z `+5,3 ms → < 0,7 ms`).
  3. **Równoległość `Moduł I ‖ Moduł II Pass 1` + leniwe logowanie (`main.cpp`):**
     - Wyłączenie nieużywanego w runtime `iwe_contrast_stats` (przeniesione za flagę `--log-contrast`),
     - Lekki, trwały wątek roboczy `PersistentWorker` (zero narzutu `spawn/join` per okno, `--threads 2` domyślnie): gdy wątek główny liczy Moduł I (`residual_map + CCL`), wątek roboczy **równolegle** buduje powierzchnie czasu `SAE ON/OFF` i wyznacza **FOE Pass 1**! (Oba tory zależą wyłącznie od zdarzeń po `warp()`).
- **Zmierzona wydajność C++17 (`2 wątki M1 ‖ M2`, `--auto-lag`):**
  - Tryb **`fixed 40 ms`**: `4,49–17,53 ms/okno` (**`2,28×–8,91×` czasu rzeczywistego**).
  - Tryb **`adaptive 15–40 ms`**: **`4,76–10,06 ms/okno`** (**`1,49×–8,41×` czasu rzeczywistego** — każda z 10 sekwencji poniżej `10,1 ms/okno`!).
  - **Projekcja na Raspberry Pi 5 (ARM Cortex-A76, 4 rdzenie):** przy konserwatywnym mnożniku ~`1,8×` względem 1 rdzenia laptopa x86 oznacza to ok. **`10–18 ms/okno`** (real-time w całym zbiorze z dodatkowym zapasem dzięki ARM64 NEON).

---

## 7. Wyniki eksperymentalne (10 sekwencji EVIMO2), ablacje i ograniczenia

### 7.1. Zbiorcza progresja jakości (`τ = 0,30`, ciągły odcinek `2,4 s` / sekwencja, ZERO GT)

| Podzbiór | Etap potoku | F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] |
|---|---|---:|---:|---:|---:|---:|
| **`MOVING 7`** (ruch kamery) | Ref A (brak kompensacji, $R=I$, 40 ms) | 25,08 | 72,40 | 16,83 | 45,18 | 24,20 |
| **`MOVING 7`** | Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 13,34 | 56,47 | 7,75 | 70,86 | 13,09 |
| **`MOVING 7`** | Moduł I ($SO(3)$ IMU + Auto-Sync, 40 ms) | 31,77 | 68,81 | 23,09 | 27,41 | 27,75 |
| **`MOVING 7`** | Moduł I + II (FOE $S^2$ + AdaptNF, 40 ms) | 44,88 | 56,52 | 41,68 | 8,49 | 31,49 |
| **`MOVING 7`** | **Pełny M1+M2+M3 (`fixed 40 ms`, ZERO GT)** | 49,25 | 69,74 | 42,38 | 10,16 | 37,08 |
| **`MOVING 7`** | **Pełny M1+M2+M3 (`adaptive 15–40 ms`, ZERO GT)** | **59,67** | **70,95** | **56,40** | **5,89** | **41,75** |
| **`MOVING 7`** | *Moduł II Oracle (GT Vicon FOE, 40 ms)* | *46,72* | *63,02* | *39,94* | *9,91* | *34,20* |
| **`ALL 10`** (7 ruch. + 3 ZUPT) | Ref A (brak kompensacji, $R=I$, 40 ms) | 39,89 | 73,25 | 34,25 | 40,54 | 35,49 |
| **`ALL 10`** | Ref B ($SO(3)$ + pik kontrastu IWE, `peak_ratio=1,5`, 40 ms) | 21,82 | 53,66 | 17,51 | 70,98 | 18,83 |
| **`ALL 10`** | **Pełny M1+M2+M3 (`fixed 40 ms`, ZERO GT)** | 60,02 | 77,25 | 53,02 | 16,90 | 49,43 |
| **`ALL 10`** | **Pełny M1+M2+M3 (`adaptive 15–40 ms`, ZERO GT)** | **66,36** | **75,55** | **63,16** | **13,18** | **52,06** |

> **Dlaczego referencja `Ref B` (progowanie piku kontrastu IWE) wypada tak słabo?**  
> Pomysł klasyfikacji przez wysokość piku gęstości w zalignowanym obrazie IWE (`I >= 1,5 · mean_nz → tło`, reszta → IMO) zakłada równomierny kontrast wszystkich krawędzi tła. W rzeczywistej scenie ciemniejsze i dalsze krawędzie tła oraz obrzeża grubych krawędzi mają znacznie mniejszą gęstość zdarzeń niż dominujące jasne krawędzie — przez co `~71%` zdarzeń tła spada poniżej progu piku (`FPR = 70,86%`, `F1 = 13,34%`), a wolny, bogato teksturowany IMO sam potrafi stworzyć ostry pik i zostać wycięty (`Recall = 56,47%`). Nasza dwukanałowa spójność czasowa $D_{\text{pol}}$ (Moduł I) jest niezmiennicza względem siły kontrastu krawędzi (`FPR = 27,41%`), a pełny potok `M1+M2+M3 (adaptive 15–40 ms)` redukuje `FPR` względem `Ref B` **12-krotnie** (`70,86% → 5,89%`) i podnosi `F1` **4,5-krotnie** (`13,34% → 59,67%`).

> **Wniosek kluczowy z ablacji wewnętrznych (ten sam zbiór EVIMO2v2, ten sam protokół):** pełny potok `M1+M2+M3 (adaptive 15–40 ms)` **bez GT i w czasie rzeczywistym (`4,8–10,1 ms`)** przekracza nie tylko oba warianty bazowe (`Ref A`: `+34,6 pp` F1; `Ref B`: `+46,3 pp` F1), lecz także własny wariant **Oracle GT FOE z prawdziwą prędkością kamery z Vicona** (`41,75%` vs `34,20%` fIoU; `59,67%` vs `46,72%` F1)!

![Finalny wykres porównawczy jakości fIoU oraz wydajności C++17 na 10 sekwencjach EVIMO2](../results/v2_epipolar_foe/sota_eval/summary_final_m123_10seqs.png)

### 7.1a. Rzetelne porównanie z literaturą SOTA (różnice zbiorów, protokołów IoU i sprzętu)

W literaturze segmentacji IMO z kamer zdarzeniowych różne prace stosują **różne zbiory danych** (EV-IMO v1 `346×260` vs EVIMO2v2 `640×480`), **różne definicje masek/IoU** oraz **zupełnie inne budżety obliczeniowe** (offline CPU, sieci GPU `VecKM Flow` vs czysty C++17 CPU). Aby uniknąć nieuprawnionego porównywania „jabłek z gruszkami", poniżej zestawiamy zarówno nasze **`fIoU` (`dilate_px = 6`, szybkie IMO `v > 0,3 m/s`, wolne obiekty wykluczone z FP)**, jak i **surowe event-level IoU (`dilate_px = 0`, bez strefy wykluczenia)** na podzbiorach `MOVING 7`, `ALL 10` oraz dokładnie na **5 sekwencjach `HUA-5`** (`13-00, 13-05, 14-03, 14-04, 14-05`) z pracy Hua et al. (`arXiv:2507.14500`, 2025):

| Metoda / Praca | Zbiór (rozdzielczość) | Architektura i sprzęt | Protokół IoU | Jakość IoU [%] | Czas / okno |
|---|---|---|---|---:|---:|
| **EMSGC** (Zhou et al., **IEEE TNNLS 2021/2023**) | EV-IMO v1 (`346×260`) | Klasyczna (CMax + Graph-Cut MRF, CPU, 0 NN) | Oryginalne gęste maski / re-ewal. Zhong ICRA '26 (`box`, `table`) | `76,81%` *(oryg.)* / `38,0%` *(Zhong '26)* | **`~16 500 ms`** *(offline!)* |
| **EvMotionSeg** (Zhong et al., **IEEE ICRA 2026**) | EV-IMO v1 (`346×260`) | Graph-Cut na Normal Flow z **sieci `VecKM Flow` (GPU)** | Protokół Zhong ICRA '26 (`box`, `table`) | `55,0%` | `47,5 ms` CPU **+ GPU `VecKM`** |
| **Hua, Yuan & Fermüller** (**`arXiv:2507.14500`, 2025**) | **EVIMO2v2** (`640×480`, `HUA-5`) | IMU + iteracyjna nadsegmentacja + **sieć `VecKM Flow` (GPU)** | Surowe event-level IoU (klatki z ruchomym IMO) | **`77,40%`** (`73,4–82,2%`) | *nie podano (brak RT)* |
| **Nasz potok `M1+M2+M3` (`adaptive 15–40 ms`)** | **EVIMO2v2** (`640×480`, `HUA-5` / `MOV-7` / `ALL-10`) | **100% klasyczny CPU C++17 STL** (Sobel `3×3` + Hesjan + IMU, **0 NN, 0 GPU**) | Surowe `v > 0,05, d = 0` *(≈ Hua)* / nasze `fIoU (d = 6, excl)` | **`38,11%`** *(HUA-5 raw)* · **`30,11%`** *(MOV-7 raw)* / **`49,22%`** *(HUA-5)* · **`41,75%`** *(MOV-7)* · **`52,06%`** *(ALL-10)* | **`4,8–10,1 ms`** *(2T CPU, 1,5–8,4× RT)* |

> **Uczciwa interpretacja naukowa:**
> 1. **Dlaczego nie porównujemy wprost `41,75% fIoU` z `38,0%` EMSGC?** Ponieważ EMSGC opublikowano przed powstaniem EVIMO2 (2022) i testowano na mniejszym **EV-IMO v1 (`346×260`)**; w oryginale (gęste maski) EMSGC osiągało `76,81%`, a wynik `38,0%` pochodzi z rzadszej generacji masek w re-ewaluacji Zhong et al. (ICRA 2026). Realną, bezsporną przewagą nad EMSGC jest **ponad `1500×` krótszy czas obliczeń** (`4,8–10,1 ms` na `3,4×` większej matrycy VGA vs `~16,5 s` offline).
> 2. **Skąd luka względem Hua et al. (2025) na EVIMO2v2 (`38,11%` raw vs `77,40%`)?** Zarówno Hua (2025), jak i Zhong (ICRA 2026) korzystają na wejściu z **nadzorowanej sieci neuronowej `VecKM Flow` na GPU** (gęsty, gładki przepływ normalny na granicach obiektów), a Hua wykonuje dodatkowo kosztowną iteracyjną nadsegmentację i hierarchiczne scalanie bez podanego budżetu czasu rzeczywistego. Nasz potok świadomie rezygnuje z sieci neuronowych i GPU na rzecz **deterministycznego, beztreningowego C++17 STL (`~5–10 ms` na CPU, gotowego na Raspberry Pi 5)**, osiągając w zamian niezawodną detekcję i śledzenie IMO w czasie rzeczywistym (`F1 = 59,67%`, `Recall = 70,95%`, `FPR = 5,89%` na `MOVING 7`).

### 7.2. Ablacja A/B: Bilinear Voting vs Nearest-Neighbor (wpływ na Auto-Sync, jakość i czas C++17)

W odpowiedzi na pytanie inżynierskie, *czy w naszym potoku warto zastąpić akumulację biliniową (4 zapisy/zdarzenie) zwykłym zaokrągleniem do najbliższego piksela (Nearest-Neighbor, 1 zapis/zdarzenie)*, przeprowadzono rygorystyczny test A/B na wszystkich **7 sekwencjach ruchomych (`MOVING 7`, pełny `M1+M2+M3 adaptive 15–40 ms`)** oraz mikrobenchmark C++17 (`g++ -O3 -fno-math-errno`):

| Metoda splattingu | `MOV-7` F1 [%] | Recall [%] | Precision [%] | FPR [%] | fIoU [%] | Śr. `contrast_swing` (Auto-Sync) | Fallbacki Auto-Sync | Splat C++17 (`200k` / `60k` ev) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bilinear Voting (obecny)** | **59,67** | 70,95 | **56,40** | **5,89** | 41,75 | **0,067** | **0 / 5** aktywnych | `2,30 ms` / `~0,69 ms` |
| Nearest-Neighbor (`rint`) | 58,71 (`−0,96`) | 71,35 | 54,13 (`−2,27`) | 6,40 (`+0,51`) | 42,09 | 0,035 (**−48%!**) | **2 / 5** (`14_04`, `13_05`) | `1,61 ms` / `~0,48 ms` |

- **Szczegółowy wpływ na Auto-Sync MAP-CMax (Blok `0b`):** chociaż nie liczymy gradientu analitycznego $\partial J/\partial d$, zaokrąglenie NN niszczy podpikselową ostrość krawędzi, spłaszczając rozpiętość kontrastu `Var(IWE(d))` niemal **dwukrotnie (`0,067 → 0,035`)**! Skutkuje to wypadnięciem poniżej bramki obserwowalności `0,03` na **`scene14_04`** (`−24,03 ms → fallback −15,70 ms`, błąd `8,33 ms`) i **`scene13_05`** (`−18,94 ms → −15,70 ms`, błąd `3,24 ms`) oraz przesunięciem **`scene13_01`** o `8,56 ms` (`−35,29 → −26,73 ms`).
- **Wpływ na detekcję w Module I i koszt C++17:** w samym Module I kolejne `2× Box Blur` częściowo łagodzi „schodki" NN, ale mimo to `FPR` pogarsza się na **7 z 7 sekwencji ruchomych** (`5,89% → 6,40%`, `Precision −2,27 pp`). Jednocześnie w zoptymalizowanym C++17 różnica czasu samego splattingu wynosi tylko **`0,68 ms`** dla skrajnego okna `200 000` zdarzeń (i **`~0,20 ms`** dla typowego adaptacyjnego okna `60 000` zdarzeń). **Werdykt:** zachowanie **Bilinear Voting** jest jednoznacznie uzasadnione — kosztuje zaledwie `~0,2 ms`, a chroni dokładność Auto-Sync i niższą stopę fałszywych alarmów.

### 7.3. Trzy uczciwe, dobrze zrozumiane ograniczenia metody
1. **Geometryczna ślepa plama epipolarna (*epipolar blind spot*):** jeśli niezależnie poruszający się obiekt porusza się dokładnie wzdłuż linii epipolarnej od FOE (w tym samym kierunku co pozorna paralaksa tła), to przy braku mapy głębi $Z$ jego przepływ optyczny jest **matematycznie nieodróżnialny** od bliskiego statycznego tła! Pętla zwrotna `M3 → M2` łagodzi ten efekt dla obiektów już wcześniej śledzonych (do 2 okien), ale nie może „wykryć od zera" obiektu, który od początku porusza się czysto radialnie.
2. **Wolny obiekt IMO w skrajnie gęstym tle (`scene13_01`):** na `scene13_01` (`~6 Mev/s` z gęstej teksturowanej ściany) adaptacyjne okno `15 ms` daje niższe F1 (`24,5%`) niż stałe `40 ms` (`35,9%`), bo wolniejszy obiekt przemieszcza się w `15 ms` tylko o ok. `2 px`. Na pozostałych 6 z 7 sekwencji ruchomych `adaptive 15–40 ms` wyraźnie wygrywa (`+10,4 pp` średnio na `MOVING 7`).
3. **Pozornie wysoki procentowy `FPR` na sekwencjach statycznych (`scene6_03`: `33,5%`, `scene15_05`: `49,7%`):** w spoczynku tło niemal nie emituje zdarzeń (`N_neg` stanowi tylko `25–28%` zdarzeń, głównie szum sensora i odbicia/cienie tuż przy obiekcie). Mały mianownik `N_neg` sztucznie podbija procent `FPR`, podczas gdy rzeczywista **precyzja przekracza `80–85%`**, **`F1 > 81%`**, a **`fIoU > 73%`**.

---

## 8. Ściągawka wszystkich kluczowych stałych i progów

| Etap / Blok | Parametr | Wartość domyślna | Rola fizyczna / algorytmiczna |
|---|---|---:|---|
| Kalibracja (0) | $R_{\text{imu}\to\text{cam}}$ | $\text{diag}(-1, -1, 1)$ | Obrót układu IMU do układu kamery Prophesee |
| Kalibracja (0) | $\mathbf{b}_g$, $d_0$ | $[-0{,}0295;\,0{,}0154;\,0{,}0180]$, $-15{,}7\text{ ms}$ | Bias żyroskopu i nominalny prior opóźnienia |
| Auto-Sync (0b) | `wlen`, `max_windows`, `min_alpha` | `60 ms`, `12`, `2,5 rad/s²` | Okna wysokiej obserwowalności Fishera ($\|\dot{\boldsymbol{\omega}}\|^2$) |
| Auto-Sync (0b) | `coarse / fine`, `prior_weight` | `4 ms → 1 ms + parabola`, `0,04` | Siatka 1D MAP-CMax ($\sigma_0 = 25\text{ ms}$) |
| Okienkowanie (1) | `dt_min`, `dt_max`, `N_target`, `N_min` | **`15 ms`**, `40 ms`, `60 000`, `5 000` | Hybrydowy Dual-Trigger (globalne optimum Pareto) |
| Dystorsja (2) | `UndistortLUT`, `iters` | `640×480` ($O(1)$), `8` iteracji | Odwrócenie dystorsji RadTan (błąd $10^{-16}$) |
| Całkowanie (3–4) | krok siatki, próg Taylora | `1 ms`, $\theta^2 < 10^{-3}$ | Całkowanie $SO(3)$ + fuzja `warp` bez `sin/cos` |
| Moduł I (6–8) | `blur`, `short_wlen`, `tau`, `support` | `3` (`2` dla `<25 ms`), `0,30`, `1,0` | Adaptacyjne rozmycie + próg $D_{\text{pol}}$ i wsparcia $S$ |
| Moduł I (8) | `CELL`, gęstość, `min_cells` | `4×4 px`, `>=30%`, `8` komórek | Siatka `160×120` + CCL 8-sąsiedztwa |
| ZUPT (9) | `w_thr`, `acc_std_thr`, `half_win` | `0,04 rad/s`, `0,07 m/s²`, `±100 ms` | Detekcja spoczynku kamery (ochrona przed hijackingiem) |
| SAE / NF (10–11) | rozdzielczość, `blur_r`, `min_grad_t`, $\kappa$ | `320×240`, `2`, `0,0125`, `0,5` / `1,0` | Znormalizowane SAE ON/OFF + Sobel 3×3 + Hesjan |
| FOE (12) | kafelki, sfera Fibonacciego, `IRLS` | `8×6=48`, `320 pkt`, `2 iter.` | Równoważenie kafelkowe + Cauchy (`dz=0,25`, `s=0,35`) |
| FOE (12) | `tile_cov`, `inlier_frac`, `reset_ang` | `>=0,50`, `>=0,72`, `55°` | Bramki wiarygodności FOE + reset SLERP $S^2$ |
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
**O:** $\boldsymbol{\omega}_{\text{cam}}(t) = \mathbf{R}_{\text{imu}\to\text{cam}}(\boldsymbol{\omega}_{\text{raw}}(t + d_{\text{sync}}) - \mathbf{b}_g)$, gdzie $\mathbf{R}_{\text{imu}\to\text{cam}} = \text{diag}(-1, -1, 1)$ i $\mathbf{b}_g = [-0{,}0295;\; 0{,}0154;\; 0{,}0180]^T\text{ rad/s}$.

**P5: Dlaczego Auto-Sync MAP-CMax wybiera okna o najwyższym przyspieszeniu kątowym $\|\dot{\boldsymbol{\omega}}\|$ zamiast największej prędkości $\|\boldsymbol{\omega}\|$?**  
**O:** Ponieważ przy stałej prędkości kątowej ($\dot{\boldsymbol{\omega}} = 0$) przesunięcie czasowe $d$ nie zmienia wartości $\boldsymbol{\omega}(t+d)$ — opóźnienie jest wtedy nieobserwowalne. Informacja Fishera względem $d$ jest proporcjonalna do $\|\dot{\boldsymbol{\omega}}\|^2$ (największa przy przyspieszeniach i zwrotach rotacji).

**P6: Jak działa funkcja celu i agregacja w Auto-Sync MAP-CMax?**  
**O:** Maksymalizuje dwukanałową wariancję IWE $J_m(d) = \text{Var}(I_m^+(d)) + \text{Var}(I_m^-(d))$ w maks. 12 oknach `60 ms`, normalizuje każdą krzywą jej medianą, agreguje medianą po oknach (odporność na IMO), dodaje bayesowską karę MAP wokół $d_0 = -15{,}7\text{ ms}$ i szuka maksimum metodą Coarse (`4 ms`) → Fine (`1 ms`) + interpolacja paraboliczna sub-ms.

**P7: Jak brzmi reguła okienkowania Bounded Adaptive Dual-Trigger i jakie są jej domyślne parametry?**  
**O:** Okno zamyka się, gdy $(N \ge 60\,000 \land \Delta t \ge 15\text{ ms}) \lor (\Delta t \ge 40\text{ ms} \land N \ge 5\,000)$. Łączy stałą ilość informacji w ruchu z limitem latencji w spoczynku (25–67 FPS).

**P8: Dlaczego `dt_min = 15 ms` okazało się lepsze niż `10 ms` i stałe `40 ms`?**  
**O:** W gęstym tle (`scene13_01`, `~6 Mev/s`) okno `10 ms` zamyka się zbyt szybko — wolny obiekt IMO przesuwa się o `< 1,5 px` i ginie (F1 `17,1%`). Podniesienie `dt_min` do `15 ms` podnosi `scene13_01` do `24,5%`, jednocześnie osiągając globalne maksimum Pareto na `MOVING 7` (`F1 = 59,67%` vs `58,53%` dla `10 ms` i `49,25%` dla stałych `40 ms`).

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

**P13: Przed jakim zjawiskiem chroni bramka ZUPT z IMU i jaki ma warunek?**  
**O:** Chroni przed *object hijacking* (efektem „pociągu na stacji"), gdy kamera spoczywa i wszystkie zdarzenia pochodzą z obiektu IMO. Warunek: $\overline{\|\boldsymbol{\omega}\|} < 0{,}04\text{ rad/s} \land \sigma(\|\mathbf{a}\|) < 0{,}07\text{ m/s}^2$ w oknie $\pm 100\text{ ms}$ → bypass Modułu II i reset FOE $S^2$.

**P14: Dlaczego powierzchnie czasu SAE normalizuje się wzorem $T_{\text{norm}} = (t - t_c)/\text{wlen}$ i rozdziela na kanały ON/OFF?**  
**O:** Dzielenie przez `wlen` czyni gradient $\nabla T_{\text{norm}}$ bezwymiarowym i niezależnym od zmiennej długości okna adaptacyjnego (`15–40 ms`). Rozdzielenie ON/OFF eliminuje zaburzenia gradientu na sąsiadujących zboczach przeciwnych polaryzacji.

**P15: Do czego służy kryterium normy Frobeniusa Hesjanu $\|H_T\|_F \le \kappa \|\nabla T\|$ przy ekstrakcji Normal Flow?**  
**O:** Odrzuca punkty nieplanarne na powierzchni czasu (narożniki, skrzyżowania krawędzi, grzbiety i punkty siodłowe), gdzie gradient Sobela ma losowy kierunek i psułby estymację FOE ($\kappa = 0{,}5$) oraz ocenę klastrów ($\kappa = 1{,}0$).

**P16: Jak prawo cheiralności przepływu normalnego rozwiązuje Problem Apertury bez znajomości głębi $Z$?**  
**O:** Choć z pojedynczej krawędzi znamy tylko kierunek prostopadły $\mathbf{n}$ (bez składowej stycznej) i nie znamy dodatniej głębi $Z > 0$, to dla każdego punktu statycznego tła rzut na kierunek epipolarny ucieczki od FOE musi być nieujemny: $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} = \cos\alpha_i \ge 0$ (wartość oczekiwana $2/\pi \approx 0{,}6366$).

**P17: Jakie trzy mechanizmy chronią estymację FOE przed „porwaniem" przez duży, bliski obiekt IMO?**  
**O:** (1) Równoważenie wag w `8×6 = 48` makrokafelkach ($w_{\text{base}} = 1/N_{\text{tile}}$), (2) 2 iteracje Cauchy-IRLS tłumiące silne naruszenia cheiralności ze strefą martwą `0,25`, (3) 2. przebieg **Joint Segmentation**, który maskuje pewne IMO ($\ge 120$ komórek) i estymuje FOE wyłącznie na czystym tle (redukcja błędu FOE z `62,5° → 0,1°` przy IMO zajmującym `38%` kadru).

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

**P24: Dlaczego 6-stanowy filtr Kalmana w DVS-SORT NIE ma prędkości zmiany rozmiaru $\dot{w}, \dot{h}$ i używa formy Josepha?**  
**O:** Krawędziowe klastry DVS gwałtownie zmieniają rozmiar między oknami — pochodne $\dot{w}, \dot{h}$ powodowałyby niestabilne „oddychanie" ramek (dlatego $w, h$ to *random walk*). Forma Josepha $(I-KH)P(I-KH)^T + KRK^T$ gwarantuje symetrię i dodatnią określoność macierzy kowariancji $P$.

**P25: Co daje użycie centroidu ważonego zdarzeniami $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ oraz IMU-CMC w trackerze?**  
**O:** Centroid ważony zdarzeniami nie skacze pod wpływem pojedynczego odstającego piksela na skraju bboxa. IMU-CMC obraca predykowany promień centroidu macierzą $\Delta R$ z żyroskopu przed asocjacją węgierską, utrzymując ciągłość śledzenia przy gwałtownych obrotach kamery.

**P26: Jak zrównoleglono potok C++17 na 2 rdzeniach i jakie osiągnięto czasy?**  
**O:** Trwały wątek `PersistentWorker` (bez `spawn/join` per okno) wykonuje **Moduł II Pass 1 (SAE ON/OFF + FOE)** równolegle z **Modułem I (`residual_map + CCL`)**, bo oba potrzebują wyłącznie zdarzeń po `warp()`. W trybie `adaptive 15–40 ms` czas wynosi **`4,76–10,06 ms/okno`** (`1,49×–8,41×` RT na wszystkich 10 sekwencjach) przy `100,000000%` parytetu (`1T == 2T == Python`).

**P27: Jakie jest fundamentalne ograniczenie geometryczne metody i jak o nim uczciwie mówić na obronie?**  
**O:** **Ślepa plama epipolarna** — obiekt poruszający się dokładnie wzdłuż linii od FOE (zgodnie ze zwrotem paralaksy tła) bez pomiaru głębi 3D generuje przepływ nierozróżnialny od bliskiej przeszkody statycznej. Pętla `M3 → M2` pozwala przeżyć krótkie przejście przez taką konfigurację dla obiektów już śledzonych, lecz pełne jej wyeliminowanie wymagałoby dodatkowej informacji o głębi (np. stereo DVS lub LiDAR).

**P28: Czym dokładnie różnią się warianty referencyjne `Ref A` oraz `Ref B` i dlaczego `Ref B` (`IWE Peak`) ma `FPR = 70,86%`?**  
**O:** `Ref A` to pełny Moduł I bez kompensacji rotacji ($M_i = I$, Bloki `3–4` wyłączone; `FPR = 45,18%`, `F1 = 25,08%`). `Ref B` to klasyfikator kontrastowy z pomysłu promotora (`detect_imo_iwe_peak`): po de-rotacji $SO(3)$ wysokie piki gęstości IWE ($\ge 1{,}5\cdot\text{mean}_{\text{nz}}$) uznaje za tło, a resztę za IMO. Ponieważ słabsze krawędzie tła i ich obrzeża leżą poniżej globalnego progu piku, aż `70,86%` tła staje się fałszywym alarmem (`F1 = 13,34%`). Czasowa spójność połówek $D_{\text{pol}}$ + FOE redukuje FPR `12×` (`5,89%`) i podnosi F1 `4,5×` (`59,67%`).

**P29: Czy Bilinear Voting jest konieczny, skoro nie liczymy analitycznych gradientów CMax?**  
**O:** Test A/B na `MOVING 7` udowodnił, że choć `2× Box Blur` łagodzi wpływ Nearest-Neighbor w Module I (`F1`: `59,67% → 58,71%`, ale `FPR` rośnie na `7/7` sekwencji: `5,89% → 6,40%`), to **w Auto-Sync MAP-CMax bilinear jest kluczowy**: NN spłaszcza dynamikę krzywej kontrastu niemal `2×` (`0,067 → 0,035`), powodując fallback synchronizacji na `2/5` aktywnych sekwencji (błąd do `8,6 ms`). W C++17 narzut bilinear to zaledwie `~0,20 ms` dla okna `60k` zdarzeń (`0,68 ms` dla `200k`).

**P30: Dlaczego okna Dual-Trigger używają `N_target = 60 000` (`dt_min = 15 ms`), a nie paczek po np. `100` zdarzeń?**  
**O:** Na matrycy VGA `640×480` w EVIMO2 (do `6 Mev/s`) `100` zdarzeń to ok. `20 µs` (`0,02 ms`) — żaden obiekt fizyczny nie przesunie się w tym czasie nawet o `0,05 px`, więc niemożliwe jest wyznaczenie ani mapy niespójności $D_{\text{pol}}$, ani gradientu Normal Flow. Paczki ~100 zdarzeń dotyczą detektorów punktowych/narożników na rzadkich sensorach `128×128`, a nie gęstej segmentacji masek IMO na VGA.

**P31: Dlaczego w potoku zastosowano dyskretnego Kalmana i całkowanie `1 ms` zamiast ciągłych B-splajnów trajektorii 6-DoF?**  
**O:** Wewnątrz okna (`15–40 ms`) żyroskop IMU `1000 Hz` + sub-milisekundowy krok $\delta t_i$ dają już efektywnie ciągłą rotację (błąd `3e-5 px` w `0,5–2 ms`), bez kosztownej nieliniowej optymalizacji B-splajnów. Natomiast między asynchronicznymi oknami Dual-Trigger (`15..40 ms`) nasz **6-stanowy Kalman (DVS-SORT)** i **wygładzanie FOE $S^2$** pracują na **rzeczywistym czasie ciągłym $\Delta t$ [s]** ($F(\Delta t)$, $Q(\Delta t)$, $\alpha(\Delta t)$, IMU-CMC), a nie w skwantowanych krokach.

**P32: Czy możemy wprost powiedzieć, że nasze `41,75% fIoU` bije EMSGC (`38,0%`), i jak wypadamy na tle Hua et al. (`arXiv 2025`)?**  
**O:** **Nie** — nie wolno porównywać 1:1 różnych zbiorów i protokołów! EMSGC (Zhou et al., **IEEE TNNLS 2021/2023**) powstało przed EVIMO2 (2022) i testowano je na **EV-IMO v1 (`346×260`)** (`76,81%` w oryginale; `38,0%` i `~16,5 s/okno` w re-ewaluacji Zhong et al., ICRA 2026). Nasza bezsporna przewaga nad EMSGC to **`>1500×` niższy czas obliczeń** (`4,8–10,1 ms` na `3,4×` większej matrycy VGA). Na tym samym zbiorze **EVIMO2v2 (`HUA-5`)** w surowym protokole bez dylatacji (`d=0, v>0,05`) mamy **`38,11%` IoU** (`49,22%` przy `d=6`) wobec **`77,40%`** Hua (`arXiv:2507.14500`, 2025) — ale Hua używa **nadzorowanej sieci GPU `VecKM Flow`** i nie raportuje czasu real-time, podczas gdy nasz potok to **0 NN, 0 GPU, czysty C++17 STL na CPU (`~10–18 ms` na RPi 5)**, bijący w uczciwej ablacji własny wariant `Oracle GT FOE` (`41,75%` vs `34,20%` fIoU).
