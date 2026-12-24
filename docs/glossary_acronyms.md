# Słownik Skrótów, Akronimów i Pojęć Technicznych (Potok DVS + IMU → IMO)

> **Cel dokumentu:** szybkie i kompletne rozszyfrowanie wszystkich skrótów, akronimów, nazw metod, metryk oraz symboli występujących w kodzie projektu `dvs-validate`, na schemacie blokowym `pipeline_block_diagram_sota.png`, w prezentacji i w kompendium `pipeline_deep_dive.md`.  
> **Zoptymalizowano pod naukę i generatory fiszek** (Anki, Quizlet, NotebookLM, RemNote, Gizmo).

---

## 1. Sensory, dane wejściowe i podstawy dziedziny

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **IMO** | *Independently Moving Object(s)* — obiekty poruszające się niezależnie | Obiekty w scenie mające własny ruch względem statycznego otoczenia (np. jadący samochodzik, poruszająca się ręka) — właściwy cel detekcji całego potoku. |
| **DVS** | *Dynamic Vision Sensor* — neuromorficzna kamera zdarzeniowa | Kamera reagująca asynchronicznie (`~1 µs`) tylko na zmianę logarytmicznej jasności piksela ($\Delta\ln I = \pm C$), zamiast robić pełne klatki RGB. Brak rozmycia ruchu (*motion blur*). |
| **IMU** | *Inertial Measurement Unit* — inercyjna jednostka pomiarowa | 6-osiowy czujnik sprzężony z kamerą: 3-osiowy **żyroskop** (prędkość kątowa $\boldsymbol{\omega}$) + 3-osiowy **akcelerometr** (przyspieszenie liniowe $\mathbf{a}$), próbkujący z częstością `~1000 Hz`. |
| **6-DoF** (*DoF*) | *6 Degrees of Freedom* — 6 stopni swobody | Pełny ruch sztywnej kamery w przestrzeni 3D: 3 osie **rotacji** ($\omega_x, \omega_y, \omega_z$) + 3 osie **translacji** ($v_x, v_y, v_z$). |
| **Ego-motion** | Ruch własny kamery (czujnika) | Pozorny ruch całego nieruchomego tła na matrycy wywołany wyłącznie tym, że sama kamera się obraca lub przesuwa. Główny „szum", który musimy odfiltrować, by wyłonić IMO. |
| **Paralaksa** (translacyjna) | *Motion Parallax* | Zjawisko polegające na tym, że przy przesunięciu kamery bliskie obiekty statyczne (np. krawędź stołu, tekstura ściany) przesuwają się na obrazie szybciej niż dalekie (proporcjonalnie do $1/Z$). |
| **ON / OFF** | Polaryzacja zdarzenia DVS (`+1` / `-1`) | **ON (`p=1`)**: piksel stał się jaśniejszy (krawędź natarcia jasnego obiektu). **OFF (`p=0`)**: piksel stał się ciemniejszy (krawędź spływu). |
| **EVIMO2 / EVIMO2v2** | *Event-based IMO Dataset v2* | Standardowy zbiór badawczy do detekcji IMO z kamerą Prophesee Gen3 VGA, wbudowanym IMU oraz precyzyjnymi maskami i pozami z systemu Vicon (wyłącznie do oceny). |
| **VGA** | *Video Graphics Array* (`640×480` px) | Rozdzielczość matrycy kamery zdarzeniowej Prophesee Gen3 użytej w EVIMO2 (`307 200` pikseli). |
| **FOV** | *Field of View* — pole widzenia kamery | Cały obszar kadru widoczny przez obiektyw (`640×480` px). Używane np. w bezpieczniku `≤ 25% FOV` (odrzuć gigantyczne klastry tła). |
| **HDR** | *High Dynamic Range* — wysoki zakres dynamiki | Zdolność kamery DVS (`>120 dB`) do jednoczesnego widzenia w głębokim cieniu i ostrym słońcu bez prześwietlenia. |
| **Mev/s** (*kev/s*) | *Mega-events per second* (miliony zdarzeń na sekundę) | Jednostka natężenia strumienia zdarzeń (lub przepustowości silnika C++). W gęstym ruchu EVIMO2 osiąga `3–6 Mev/s`. |
| **GT** (*ZERO GT*) | *Ground Truth* — dane wzorcowe (prawda odniesienia) | Maski obiektów i trajektorie z zewnętrznego systemu laboratoryjnego (Vicon). **ZERO GT** oznacza, że w czasie działania (*runtime*) nasz algorytm **nigdy** nie zagląda do GT — używa go wyłącznie skrypt oceny offline. |
| **Vicon** | Optyczny system *motion capture* (podczerwień) | Zewnętrzny system kamer laboratoryjnych śledzący markery na kamerze i obiektach w EVIMO2 — źródło danych wzorcowych GT. |
| **LiDAR** | *Light Detection and Ranging* | Laserowy skaner głębi 3D. W naszej pracy **nie** używamy LiDAR-u (wystarcza DVS + IMU); wspominany jedynie w kontekście eksperymentu Oracle 3D i ograniczeń ślepej plamy. |
| **RGB** | *Red-Green-Blue* (klasyczna kamera klatkowa) | Tradycyjna kamera rejestrująca pełne ramki obrazu ze stałym klatkażem (np. 30 FPS), podatna na rozmycie ruchu. |

---

## 2. Tor wspólny: kalibracja, synchronizacja, okienkowanie i geometria 3D (Bloki 0–4)

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **$SO(3)$** | *Special Orthogonal Group in 3D* — grupa obrotów 3D | Matematyczna grupa wszystkich macierzy rotacji $3\times 3$ spełniających $R^T R = I$ oraz $\det(R) = +1$. Opisuje czystą orientację / obrót kamery. |
| **Kabsch / SVD** | Algorytm Kabscha / *Singular Value Decomposition* (rozkład wg wartości osobliwych) | Metoda najmniejszych kwadratów wyznaczająca optymalną macierz obrotu $R_{\text{imu}\to\text{cam}} \in SO(3)$ łączącą układ żyroskopu z układem kamery (Blok `0`). |
| **Bias** ($\mathbf{b}_g$) | Stałe przesunięcie zera żyroskopu | Błąd systematyczny IMU (niezerowy odczyt w spoczynku), odejmowany przed całkowaniem: $\boldsymbol{\omega}_{\text{cam}} = R(\boldsymbol{\omega}_{\text{raw}} - \mathbf{b}_g)$. |
| **LUT** / **UndistortLUT** | *Look-Up Table* — tablica przeglądowa (Blok `0b` i `2`) | Prekomputowana raz przy starcie tablica `640×480`, która zamienia każdy surowy piksel na wyprostowany promień $b_i = (x, y, 1)^T$ w czasie stałym $O(1)$ zamiast kosztownej iteracji per zdarzenie. |
| **RadTan** | *Radial-Tangential* (model dystorsji Browna–Conrady'ego) | Standardowy model zniekształceń soczewki (współczynniki radialne $k_1, k_2, k_3$ i tangencjalne $p_1, p_2$), odwracany 8 iteracjami punktu stałego przy budowie LUT. |
| **Pinhole** | Model kamery otworkowej | Wyidealizowany model rzutowania perspektywicznego bez dystorsji: $x_w = f_x (b_x/b_z) + c_x$, $y_w = f_y (b_y/b_z) + c_y$. |
| **IWE** | *Image of Warped Events* — obraz zdarzeń po kompensacji | Dwuwymiarowy histogram gęstości zdarzeń zrzutowanych do wspólnej chwili referencyjnej $t_c$. Gdy model ruchu jest trafny, krawędzie tła na IWE są bardzo ostre (wysoka wariancja). |
| **CMax** | *Contrast Maximization* — maksymalizacja kontrastu | Paradygmat (Gallego 2018) szukania parametrów ruchu (lub opóźnienia czasu $d$) maksymalizujących ostrość/wariancję obrazu IWE. |
| **MAP** / **MAP-CMax** | *Maximum A Posteriori* — estymacja maksimum a posteriori | CMax z dodanym bayesowskim członem regularyzującym (karą za dalekie odejście od nominalnego opóźnienia $d_0 = -19{,}3\text{ ms}$ z DEV-10), chroniącym przed szumem przy słabym pobudzeniu. |
| **Auto-Sync** | Automatyczna synchronizacja czasowa IMU–DVS (Blok `0b`) | Jednorazowa estymacja opóźnienia zegara $d_{\text{sync}}$ między IMU a DVS bez GT metodą MAP-CMax na oknach o wysokim przyspieszeniu kątowym ($\|\dot{\boldsymbol{\omega}}\|^2$, informacja Fishera). |
| **Coarse-to-Fine** | Przeszukiwanie zgrubne → dokładne | Dwuetapowa optymalizacja 1D w Auto-Sync: najpierw siatka co `4 ms` na $[-50, +30]\text{ ms}$, potem gęsta siatka co `1 ms` + interpolacja paraboliczna poniżej `1 ms`. |
| **Dual-Trigger** (*Bounded Adaptive*) | Okienkowanie adaptacyjne z podwójnym wyzwalaczem (Blok `1`) | Zamyka okno zdarzeń, gdy spełniony jest warunek liczby zdarzeń (`N ≥ 60 000` i `dt ≥ 15 ms`) **LUB** limitu czasu (`dt ≥ 40 ms` i `N ≥ 5 000`). Samoczynnie dostosowuje klatkaż (25–67 FPS). |
| **Optimum Pareto** | Najlepszy kompromis wielokryterialny | Konfiguracja, której nie da się poprawić w jednym kryterium bez pogorszenia innego (u nas `dt_min = 15 ms` maksymalizuje jednocześnie F1, fIoU i zapas czasu rzeczywistego). |
| **Warping** | Transformacja / rzutowanie zdarzeń w czasie (Blok `4`) | Przesunięcie pozycji każdego zdarzenia $e_i$ z jego chwili $t_i$ do wspólnego środka okna $t_c$ za pomocą macierzy obrotu $M_i = R(t_{\text{ref}})^T R(t_i)$. |
| **Wzór Rodriguesa** | *Rodrigues' Rotation Formula* (Blok `3–4`) | Analityczny wzór zamieniający wektor obrotu (oś × kąt) na macierz rotacji $3\times 3$ (w C++17 dla kroków `< 1 ms` przyspieszony rozwinięciem Taylora 4. rzędu bez `sin/cos`). |
| **Bilinear Voting** (*Splatting*) | Akumulacja biliniowa (głosowanie na 4 sąsiednie piksele) | Rozdzielanie wagi `1.0` subpikselowego zdarzenia na 4 najbliższe piksele proporcjonalnie do odległości. Kluczowe dla gładkości krzywej kontrastu w Auto-Sync MAP-CMax. |
| **NN** (*Nearest-Neighbor*) | Najbliższy sąsiad (zwykłe zaokrąglenie `rint`) | Przypisanie zdarzenia w całości do 1 najbliższego piksela. Test A/B wykazał, że spłaszcza kontrast Auto-Sync o `−48%` i pogarsza FPR na `7/7` scen przy zysku zaledwie `~0,2 ms`. |
| **B-splajny** | Krzywe sklejane (*Basis Splines*) | Gładkie parametryczne funkcje czasu ciągłego (stosowane w wolnych metodach SLAM do estymacji trajektorii 6-DoF bez IMU). U nas zbędne dzięki IMU `1000 Hz`. |

---

## 3. Moduł I: detekcja kandydatów IMO (Bloki 5–8)

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **Dual-Channel ON/OFF** | Przetwarzanie dwukanałowe z separacją polaryzacji (Blok `5`) | Osobne akumulowanie zdarzeń ON ($E^+, L^+$) i OFF ($E^-, L^-$) — eliminuje znoszenie się krawędzi natarcia i spływu na ruchomych obiektach IMO. |
| **$D_{\text{pol}}$** (*Residual Map*) | Dwukanałowa mapa niespójności czasowej (Blok `7`) | $D_{\text{pol}} = (|E^+-L^+|+|E^--L^-|)/(S+\varepsilon) \in [0, 1]$. Bliska `0` na dobrze skompensowanym tle, bliska `1` na ruchomych obiektach IMO. |
| **$S$** (*Support Map*) | Mapa wsparcia gęstościowego (Blok `7–8`) | Suma wszystkich 4 rozmytych połówek $S = E^+ + E^- + L^+ + L^-$. Próg $S \ge \text{support}\cdot\bar{S}$ odrzuca puste/zaszumione piksele bez zdarzeń. |
| **Box Blur** (`2×`) | Dwukrotny filtr pudełkowy 2D (Blok `6`) | Szybka aproksymacja rozmycia Gaussa w czasie $O(1)$ per piksel. U nas promień adaptuje się do długości okna (`r=2` dla `<25 ms`, `r=3` dla `≥25 ms`). |
| **SAT** | *Summed-Area Table* — tablica sum skumulowanych (obraz całkowy) | Struktura danych używana w Pythonie do liczenia `Box Blur` w $O(1)$; w C++17 zastąpiona jeszcze szybszym bezpośrednim filtrem separowalnym SIMD 5/7-tap bez alokacji. |
| **CCL** | *Connected Component Labeling* — etykietowanie składowych spójnych (Blok `8`) | Grupowanie sąsiadujących aktywnych komórek `4×4 px` (8-sąsiedztwo) w dyskretne klastry kandydatów IMO i odrzucanie drobnicy szumu (`< 8` komórek). |
| **$\tau$** (`tau`) | Próg detekcji niespójności $D_{\text{pol}} \ge \tau$ | Główny parametr czułości Modułu I: domyślny punkt pracy **`0,30`** (wysoka czułość, bo tło doczyści Moduł II) lub konserwatywny **`0,50`**. |
| **Ref A** (`R = I`) | Referencja bazowa A — brak kompensacji rotacji | Identyczny potok jak Moduł I, ale z wyłączonym całkowaniem IMU ($M_i = I$, Bloki `3–4` pominięte). Pokazuje czysty zysk dodania de-rotacji $SO(3)$. |
| **Ref B** (`IWE Peak`) | Referencja bazowa B — klasyfikator pików kontrastu IWE | Pomysł promotora (`--detector iwe_peak`): po de-rotacji $SO(3)$ wysokie piki IWE ($\ge 1{,}5\cdot\text{mean}_{\text{nz}}$) traktuje jako tło, resztę jako IMO. Wypada słabo (`FPR 70,9%`, `F1 13,3%`), co uzasadnia użycie $D_{\text{pol}}$ i FOE. |

---

## 4. Moduł II: filtracja paralaksy, FOE i cheiralność (Bloki 9–13)

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **ZUPT** *(Visual-Inertial MV+ARE)* | *Zero-Velocity Update* — hybrydowa bramka stacjonarności (Blok `9`) | 3D detektor **MV + ARE (Skog et al., IEEE TBME 2010)**: $T = \frac{1}{N}\sum(\|\mathbf{a}_k-\bar{\mathbf{a}}\|^2/\sigma_a^2 + \|\boldsymbol{\omega}_k\|^2/\sigma_\omega^2) < 2{,}5$ ($\gamma=2{,}5$ z DEV-10; niezmienniczy na bias/skalę $g$ i czuły na 3D przechył), sprzężony z wizyjnym nadpisaniem przy stałej prędkości $\mathbf{v}=\text{const}$ (`cov≥0,72`, `bCov≥0,625`, `inl≥0,80`, `gn≥0,022`). |
| **Object Hijacking** | „Porwanie" estymatora ruchu przez obiekt (efekt *pociągu na stacji*) | Błąd, gdy duży ruchomy IMO (szczególnie w spoczynku kamery) oszukuje estymator FOE, który uznaje ruch obiektu za ruch tła i wycina IMO. Chronią przed tym: **ZUPT MV+ARE**, **48 kafelków**, **Cauchy-IRLS** i **JointSeg**. |
| **SAE** (*$T_{\text{norm}}$*) | *Surface of Active Events* — znormalizowana powierzchnia czasu (Blok `10`) | Mapa średniego czasu zdarzeń w pół-rozdzielczości `320×240`, przeskalowana przez długość okna $T_{\text{norm}} = (t - t_c)/\text{wlen} \in [-0{,}5;\; +0{,}5]$ osobno dla ON i OFF. |
| **NF** (*Normal Flow*) | Przepływ normalny (Blok `11`) | Składowa przepływu optycznego **prostopadła do lokalnej krawędzi**, wyznaczana z gradientu lokalnej płaszczyzny dopasowanej do powierzchni czasu $\mathbf{n} = \nabla T / \|\nabla T\|$. |
| **Problem Apertury** | *Aperture Problem* | Fundamentalna niejednoznaczność w widzeniu komputerowym: patrząc lokalnie na prostą krawędź, widać tylko ruch prostopadły do niej (Normal Flow), nie widać składowej stycznej wzdłuż krawędzi. |
| **Benosman OLS `3×3` + $R^2$** | Dokładne dopasowanie płaszczyzny OLS + bezpierwiastkowy test $R^2$ (**Benosman et al., IEEE TNNLS 2014**, Blok `11`) | Zamknięty estymator nachylenia płaszczyzny na pełnym sąsiedztwie `3×3` z algebraicznym testem planarności $6(p_x^2+p_y^2)\ge R_{\min}^2 SS_T$ ($R_{\min}^2 = 0{,}80$ FOE / $0{,}65$ klastry, zero `sqrt`/dzielenia). Zastąpił wcześniejszy *legacy* filtr **Sobel `3×3` + Hesjan** ($\|H_T\|_F \le \kappa\|\nabla T\|$, zachowany jako opcja ablacyjna). |
| **FOE** | *Focus of Expansion* — punkt zbiegu / rozbiegu translacji (Blok `12`) | Punkt (kierunek $\hat{\mathbf{v}} \in S^2$), z którego pozornie „uciekają" wszystkie krawędzie statycznego tła podczas translacji kamery naprzód (lub do którego zbiegają przy cofaniu). |
| **$S^2$** | Sfera jednostkowa w $\mathbb{R}^3$ ($\|\hat{\mathbf{v}}\| = 1$) | Przestrzeń wszystkich możliwych kierunków translacji kamery 3D (FOE). Bezpiecznie reprezentuje także ruch czysto boczny ($v_z = 0$), gdzie punkt FOE 2D ucieka do nieskończoności! |
| **Cheiralność** (*Cheirality*) | Warunek dodatniej głębi ($Z > 0$ przed kamerą) | Prawo geometryczne: dla każdego punktu statycznego tła przed kamerą wektor przepływu normalnego musi leżeć w dodatniej półpłaszczyźnie kierunku ucieczki od FOE: $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} \ge 0$ (równoważnie $\mathbf{a}_i^T \mathbf{v} > 0$). |
| **Primal L2-SVM (`3×3` Newton)** | Liniowy SVC maksymalnego marginesu bez wyrazu wolnego (**Yuan et al., ICCV 2025**, Blok `12`) | Wypukły solver $\min \frac{1}{2}\|\mathbf{w}\|^2 + \frac{C}{2}\sum w_i\max(0, 1-\tilde{\mathbf{a}}_i^T\mathbf{w})^2$ ($C=20$) rozwiązywany dokładnym krokiem Newtona `3×3` z inwersją kofaktorów i Armijo (`~60×` mniej FLOP niż *legacy* **Sfera Fibonacciego 320 pkt + Pattern Search**, `−10,48°` błędu 3D FOE i `−54,5%` jittera na DEV-10). |
| **Cauchy-IRLS** | *Iteratively Reweighted Least Squares* z funkcją wagi Cauchy'ego | Odporna metoda estymacji (2 iteracje w Bloku `12`), która automatycznie zmniejsza wagi silnych outlierów cheiralności (dużych IMO) ze strefą martwą `0,25` chroniącą krawędzie tła. |
| **Inlier / Outlier** | Obserwacja zgodna z modelem / obserwacja odstająca | **Inlier**: wektor Normal Flow spełniający $\mathbf{n}_i \cdot \mathbf{u}_{\text{epi}} > 0$ (tło). **Outlier**: wektor łamiący cheiralność (IMO lub szum). Próg wiarygodności FOE: `inlier_frac ≥ 0,72` (liczony na surowych wagach `w_base`). |
| **SLERP** | *Spherical Linear Interpolation* — interpolacja geodezyjna na $S^2$ | Najkrótsza droga łukiem koła wielkiego między przewidywanym kierunkiem FOE ($\Delta R \cdot \mathbf{v}_{\text{prev}}$) a nowym pomiarem — zapewnia płynne wygładzanie FOE bez zniekształcania długości wektora. |
| **Coasting** | Podtrzymanie predykcji bez nowego pomiaru | Tymczasowe użycie samego obróconego priora FOE, gdy pomiar zawiedzie (w finalnej konfiguracji świadomie wyłączone: `max_coast_windows = 0`, bo psuło zatrzymania kamery). |
| **AdaptNF** | Statystycznie adaptacyjne progi Normal Flow + Strefa FOE (Blok `13`) | Zastąpienie sztywnych progów (`0,12` i `0,37`) testem statystycznym względem zmierzonego rozkładu tła w bieżącym oknie (`BackgroundFlowStats`: $\mu_{\text{bg}}, \sigma_{\text{bg}}, p_{\text{bg}}$, korekta korelacji $n_{\text{ind}}=W_{\text{eff}}/8$) + waga $\cos\Delta\phi$ wyciszająca okolice FOE. |
| **JointSeg** (*Pass 2*) | *Joint Segmentation* — wspólna segmentacja i re-estymacja FOE | Jeśli w Przebiegu 1 pewne IMO zajmują `≥ 120` komórek, maskujemy je i powtarzamy estymację FOE wyłącznie na czystym tle (redukcja błędu FOE z `62,5° → 0,1°` przy IMO zajmującym `38%` kadru). |
| **M3 → M2** (*Track-Assisted Gating*) | Pętla zwrotna z trackera do filtru epipolarnego | Ekskluzywne ratowanie 1-do-1 silnie potwierdzonych ścieżek z M3 (`epipolar_hits ≥ 2`), gdy obiekt chwilowo wchodzi w ślepą plamę epipolarną. |
| **Ślepa plama epipolarna** | *Epipolar Blind Spot* | Konfiguracja geometryczna, w której obiekt IMO porusza się dokładnie wzdłuż linii epipolarnej od FOE (zgodnie ze zwrotem paralaksy) — bez mapy głębi $Z$ jego przepływ jest matematycznie nieodróżnialny od bliskiego tła. |
| **Lock-in** | Samopodtrzymujące się „przyklejenie" tracka do tła | Ryzyko pętli zwrotnych, gdy ratowany klaster tła sam siebie podtrzymuje w kolejnych klatkach. Wyeliminowane przez 5 bezpieczników (m.in. limit `consec_rescues < 2` i brak zaliczania ratunków do `epipolar_hits`). |

---

## 5. Moduł III: tracker DVS-SORT i rekonstrukcja masek (Bloki 14–16)

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **DVS-SORT** (*SORT*) | *Simple Online and Realtime Tracking* (wersja pod DVS) | Lekki, deterministyczny tracker wieloobiektowy łączący 6-stanowy filtr Kalmana, kompensację rotacji IMU-CMC i algorytm węgierski (Bloki `14–16`). |
| **KF** (*Ray-Space Kalman 6D*) | *Kalman Filter* — 6-stanowy filtr Kalmana w przestrzeni promieni ($z=1$) | Estymuje stan obiektu w jednostkach kątowych $\mathbf{x} = [x_n, v_{x,n}, y_n, v_{y,n}, w_n, h_n]^T$ `[rad, rad/s]` (z natury w 100% niezmienniczy na rozdzielczość i ogniskową, np. VGA $\leftrightarrow$ GenX320!). Rozsprzęgnięty na bloki `2×2` i skalarne (zero inwersji `4×4`). |
| **Random Walk** | Model błędu losowego (dla $w_n, h_n$) | Modelowanie rozmiaru obiektu bez prędkości zmiany $\dot{w}_n, \dot{h}_n$, co zapobiega niestabilnemu „oddychaniu" krawędziowych ramek DVS. |
| **Forma Josepha** | *Joseph Form Covariance Update* (Blok `16`) | Numerycznie stabilny wzór aktualizacji kowariancji $P = (I-KH)P(I-KH)^T + KRK^T$, gwarantujący symetrię i dodatnią określoność macierzy $P$. |
| **IMU-CMC** (*z Jacobianem $SO(3)$*) | *IMU Camera Motion Compensation* (Blok `14`) | Natywny obrót predykowanych promieni pozycji ($\mathbf{r}' = \Delta R\mathbf{r}$) ORAZ dokładna projekcja Jacobianu wektora prędkości ($v'_{x,n} = (\dot{r}'_x - x_n'\dot{r}'_z)/r'_z$) między oknami przed asocjacją węgierską. |
| **Algorytm Węgierski** | *Hungarian Algorithm* (Kuhn–Munkres, $O(M^3)$) | Globalnie optymalne parowanie 1-do-1 ścieżek z detekcjami minimalizujące koszt hybrydowy w przestrzeni kątowej $0{,}7(1-\text{IoU}) + 0{,}3\cdot d_{\text{rad}}/\text{max\_dist\_rad}$ (`max_dist_rad = 48/555 rad`). Zaimplementowany od zera bez SciPy. |
| **BBox** | *Bounding Box* — prostokąt otaczający | Ramka $(x_0, y_0, w, h)$ obejmująca wykryty klaster IMO. |
| **Centroid** | Środek masy klastra | U nas **centroid ważony zdarzeniami** $(\bar{x}_{\text{ev}}, \bar{y}_{\text{ev}})$ — znacznie stabilniejszy od geometrycznego środka BBoxa przy szumie na obrzeżach. |
| **Consolidate / Merge** | Konsolidacja fragmentów po M2 (`merge_gap_cells = 2`) | Scalanie rozbitych na 2–3 krawędzie fragmentów jednego IMO przed trackerem **bez dodawania nowych pikseli tła** (fragmentacja `1,52 → 1,04`, ID `−57%`). |
| **Close / Fill Holes** | Domknięcie morfologiczne + wypełnienie dziur (`refine_confirmed_mask`) | Wykonywane **wyłącznie po M3** na potwierdzonych ścieżkach: zamyka puste wnętrze obiektu między krawędzią natarcia a spływu (`+5,5 pp F1`, `+6..9 pp fIoU`). |
| **ROI** | *Region of Interest* — wycinek obszaru zainteresowania | Ciasny prostokąt wokół pojedynczego klastra, w którym C++17 liczy `close/fill` zamiast skanować całą siatkę `160×120` (spadek kosztu z `5,3 ms → <0,7 ms`). |
| **Histereza** (`min_hits`, `max_age`) | Opóźnienie narodzin i wygaszania ścieżki | Ścieżka zostaje potwierdzona po `2` trafieniach (lub od razu dla dużego obiektu `≥ 3500` zdarzeń) — wycina 1-klatkowe migotania FP, a przeżywa krótkie okluzje do `max_age = 3` okien. |

---

## 6. Metryki ewaluacji, eksperymenty i nazwy literaturowe

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **TP / FP / TN / FN** | *True/False Positive/Negative* | **TP**: zdarzenie IMO trafnie wykryte. **FP**: zdarzenie tła błędnie oznaczone jako IMO (fałszywy alarm). **TN**: tło trafnie odrzucone. **FN**: przeoczone zdarzenie IMO. |
| **Recall** (Czułość) | $\text{TP} / (\text{TP} + \text{FN})$ | Jaki procent prawdziwych zdarzeń IMO udało się wykryć (wyżej = lepiej). |
| **Precision** (Precyzja) | $\text{TP} / (\text{TP} + \text{FP})$ | Jaki procent naszych detekcji to faktycznie IMO, a nie fałszywe alarmy tła (wyżej = lepiej). |
| **F1** | Średnia harmoniczna Precision i Recall: $\frac{2\cdot P\cdot R}{P+R}$ | Główna syntetyczna miara jakości detekcji łącząca czułość i precyzję (wyżej = lepiej). |
| **FPR** | *False Positive Rate* = $\text{FP} / (\text{FP} + \text{TN}) = \text{FP} / N_{\text{neg}}$ | Odsetek zdarzeń tła błędnie oznaczonych jako IMO (niżej = lepiej). Uwaga: w statycznych ZUPT mianownik $N_{\text{neg}}$ jest bardzo mały! |
| **IoU** / **fIoU** | *Intersection over Union* / *frame-level IoU* | $\text{TP} / (\text{TP} + \text{FP} + \text{FN})$ — miara pokrycia masek. Nasze **`fIoU`** liczy średnią po klatkach z szybkimi IMO (`v > 0,3 m/s`) przy dylatacji maski GT `dilate_px = 6` i wykluczeniu wolnych obiektów z FP; dla uczciwego porównania z Hua (`arXiv 2025`) raportujemy też surowe event-level IoU (`d = 0`, `v > 0,05 m/s`, bez wykluczeń). |
| **pp** (*p.p.*) | Punkty procentowe | Bezwzględna różnica dwóch wartości procentowych (np. skok z `50,7%` na `60,3%` to `+9,6 pp`). |
| **MOVING 7 / ALL 10 / HUA-5** | Podzbiory ewaluacyjne EVIMO2v2 | **MOVING 7**: 7 sekwencji z ruchem kamery (główny benchmark ego-motion). **ALL 10**: wszystkie 10 sekwencji (7 ruchomych + 3 statyczne ZUPT). **HUA-5**: 5 sekwencji z pracy Hua et al. (`13-00, 13-05, 14-03, 14-04, 14-05`). |
| **EV-IMO (v1) vs EVIMO2v2** | Zbiory danych segmentacji IMO (UMD) | **EV-IMO v1** (Mitrokhin, IROS 2019): starszy zbiór z kamery DAVIS346 (`346×260`) — testowano na nim EMSGC i Zhong ICRA '26. **EVIMO2v2** (Burner et al., `arXiv 2022`): nasz nowszy, `3,4×` gęstszy zbiór VGA (`640×480`) z Prophesee Gen3 + IMU. |
| **Oracle** (3D / FOE) | Wariant „wyroczni" z idealnymi danymi GT | Eksperyment badawczy podający algorytmowi prawdziwą głębię 3D lub prędkość kamery z Vicona — wyznacza teoretyczną górną granicę wydajności na tym samym zbiorze i protokole. |
| **SOTA** | *State of the Art* — aktualny stan wiedzy / najlepsze metody | Najnowsze i najskuteczniejsze rozwiązania w literaturze naukowej (u nas porównanie z pracami 2018–2026). |
| **Ablacja** / **Test A/B** | *Ablation Study* — badanie wpływu pojedynczego składnika | Eksperymentalne włączanie/wyłączanie jednego mechanizmu (np. Bilinear vs NN, `dt_min=10 vs 15 ms`, `close` przed vs po M2) przy zamrożonej reszcie potoku. |
| **EMSGC** | *Event-based Motion Segmentation with Spatio-Temporal Graph Cuts* (Zhou et al., **IEEE TNNLS 2021/2023**) | Klasyczny algorytm offline (bez sieci NN) oparty na grafach **MRF** (*Markov Random Field*) i iteracyjnym **EM** (*Expectation-Maximization*), testowany na **EV-IMO v1 (`346×260`)**: oryginalnie `76,81%` IoU (gęste maski), w re-ewaluacji **Zhong et al. (ICRA 2026)** `38,0%` IoU w **`~16,5 s/okno`** (`>1500×` wolniejszy od naszego CPU). |
| **VecKM Flow** | *Vectorized Kernel Mixture* — nadzorowany estymator Normal Flow (**Yuan et al., ICCV 2025**) | Sieć neuronowa na GPU (*Learning Normal Flow Directly From Event Neighborhoods*, **Yuan et al., ICCV 2025**) generująca gęsty Normal Flow (z warunku dodatniej głębokości i liniowego SVC) — używana na wejściu w **Z. Hua, D. Yuan & C. Fermüller (`arXiv:2507.14500`, 2025 — *Motion Segmentation and Egomotion Estimation from Event-Based Normal Flow*)**. Nasz potok **nie używa** sieci neuronowych ani GPU. |
| **MV + ARE (Skog ZUPT)** | *Acceleration Moving Variance + Angular Rate Energy* (**Skog et al., IEEE TBME 2010**) | Statystyczna suma detektorów spoczynku IMU ważona wariancjami szumu akcelerometru ($\sigma_a^2$) i żyroskopu ($\sigma_\omega^2$) (w odróżnieniu od pełnego SHOE/GLRT nie wymaga znanej skali $|g|$), łączona u nas z wizyjnym nadpisaniem dla ruchu ze stałą prędkością $\mathbf{v}=\text{const}$. |
| **RTEI-Calib / Kalibr** | Bezwzorcowa kalibracja czasowo-rotacyjna DVS–IMU (**Li et al., IEEE TIM 2025**) / kalibracja na wzorcu (**Furgale et al., IROS 2013**) | Prace referencyjne SOTA dla kalibracji przesunięcia czasowego $d_{\text{sync}}$; `RTEI-Calib` wykorzystuje CMax offline na B-splajnach, natomiast nasz Auto-Sync jest lekkim, 1-wymiarowym skanem online (`~200 ms`). |
| **ABMOF** | *Adaptive Time-Slice Block-Matching Optical Flow* (**Liu & Delbrück, BMVC 2018**) | Praca referencyjna dla adaptacyjnego dzielenia strumienia zdarzeń wg gęstości zdarzeń (inspiracja naszego okienkowania Dual-Trigger `15–40 ms`). |
| **CNN / GNN / SNN / DL** | *Convolutional / Graph / Spiking Neural Network* / *Deep Learning* | Rodziny sieci neuronowych stosowane w konkurencyjnych metodach (EV-IMO, EVDodgeNet, SpikeMS, VecKM Flow) — wymagają GPU i mogą cierpieć na **Domain Gap** (spadek jakości poza zbiorem treningowym). |
| **Falanga et al. (`Science Robotics` 2020)** | *Dynamic Obstacle Avoidance for Quadrotors with Event Cameras* (Falanga, Kleber & Scaramuzza, 5(40), eaaz9712) | Najbliższa praca referencyjna dla naszych Modułów I i III: kompensacja ego-rotacji z IMU, obraz średniego znacznika czasu, progowanie, klastrowanie i śledzenie filtrem Kalmana na kwadrokopterze w czasie rzeczywistym (~3,5 ms). |
| **Fermüller & Aloimonos (`IJCV` 1995)** | *Qualitative Egomotion* (*International Journal of Computer Vision*, 1995) | Właściwy fundament matematyczny naszego Modułu II: wyznaczanie kierunku ruchu kamery (FOE) ze wzorców znaków przepływu normalnego i warunku dodatniej głębokości (cheiralności $Z > 0$). |
| **CVPR / ECCV / ICRA / IROS / IJCV / TPAMI / T-RO / TNNLS** | Czołowe konferencje i czasopisma IEEE/CVF/Springer | Najbardziej prestiżowe publikatory z widzenia komputerowego i robotyki, z których pochodzą cytowane prace bazowe (np. Fermüller & Aloimonos IJCV '95, Falanga Science Robotics '20, Ren ECCV '24, EMSGC TNNLS '21/'23, Gallego TPAMI '22). |

---

## 7. Inżynieria C++17, wydajność, pamięć i narzędzia

| Skrót / Pojęcie | Pełne rozwinięcie (EN / PL) | Co to znaczy w naszym projekcie? |
|---|---|---|
| **C++17 STL** | *Standard Template Library* (standard C++17) | Czysta biblioteka standardowa języka C++ — nasz silnik nie wymaga OpenCV, Eigen, Boost ani żadnych zewnętrznych paczek. |
| **ARM64 / Cortex-A76 / RPi 5** | Architektura procesora Raspberry Pi 5 | 4-rdzeniowy procesor wbudowany klasy edge (`2,4 GHz`, L3 `2 MB`), na którym zweryfikowano pełny czas rzeczywisty naszego finalnego potoku VGA (`4T`: `11,2–12,2 ms/okno`, **`1,24×–1,99× RT`**, **`99,5%` okien `≤ wlen`**, do **`7,13 Mev/s`**, `54,3°C`, `throttled=0x0`; niemal identyczne `2T`/`3T` z 1–2 rdzeniami I/O: **`1,06×–1,74× RT`**). |
| **SIMD** (*AVX2 / NEON*) | *Single Instruction, Multiple Data* | Sprzętowa wektoryzacja CPU (przetwarzanie 4–8 liczb `float` w jednej instrukcji zegara): **AVX2** na x86, **NEON** na ARM64 RPi 5 (wykorzystywana m.in. w sfuzjonowanym `double_box_blur` w pamięci L1D). |
| **SoA** vs **AoS** | *Structure of Arrays* vs *Array of Structures* | Układ danych w pamięci (osobne ciągłe tablice `x[]`, `y[]`, `nx[]`, `ny[]` zamiast tablicy struktur) pozwalający kompilatorowi na pełną wektoryzację SIMD. |
| **RT** (*Real-Time*) | Czas rzeczywisty (mnożnik czasu rzeczywistego) | Stosunek długości czasu trwania okna do czasu obliczeń (np. **`1,50× RT`** na fizycznym RPi 5 w `4T` oznacza przetwarzanie `15,61 s` pełnego strumienia VGA w `10,44 s`!). |
| **FPS** | *Frames Per Second* — liczba okien/klatek na sekundę | Dla okien `15–40 ms` odpowiada częstotliwości odświeżania **`25–67 FPS`**. |
| **1T / 2T / 3T / 4T** (`PersistentThreadPool`) | 1 / 2 / 3 / 4 wątki równoległe (czysty C++17 STL) | Deterministyczna pula trwałych wątków roboczych bez zewnętrznych zależności (OpenMP/TBB), zrównoleglająca `undistort`, `warp`, 4-kanałowe `residual_map` / `double_box_blur`, `SAE ON/OFF`, `NormalFlowCache` i filtrację klastrów (`threads=2` w profilu GenX320 rezerwuje 2 pełne rdzenie dla MIPI CSI-2, IMU `1 kHz`, logiki robota i OS). |
| **ASan / UBSan** | *AddressSanitizer* / *UndefinedBehaviorSanitizer* | Narzędzia diagnostyczne kompilatora wykrywające błędy pamięci (wycieki, wyjście poza bufor, *use-after-scope*) i niezdefiniowane zachowania C++ — nasz silnik (`41/41` sekcji testowych, `36` funkcji) przeszedł je w 100% czysto. |
| **Parytet bitowy** | Zgodność 1:1 implementacji Python ↔ C++17 (`1T == 2T == 4T`) | Potwierdzenie, że szybki wielowątkowy silnik C++17 podejmuje dokładnie tę samą decyzję dla każdego zdarzenia co referencyjny prototyp w Pythonie (`0` różnic na `19,34 mln` zdarzeń vs Python oraz `0` różnic `1T == 2T == 4T` na `69,21 mln` zdarzeń na RPi 5!). |
| **CLI / GUI / PyQt6** | *Command-Line Interface* / *Graphical User Interface* | **CLI**: narzędzia terminalowe (`imo_detect`, `visualize_imo.py`). **GUI**: nasz okienkowy odtwarzacz na żywo `play_imo_live.py` zbudowany w bibliotece **PyQt6**. |
| **HUD / KPI** | *Head-Up Display* / *Key Performance Indicator* | **HUD**: nakładka z metrykami na bieżącej klatce wideo. **KPI**: kluczowe wskaźniki sukcesu (np. F1, fIoU, FPR, czas ms/okno). |
| **PPM / PGM / WebP / NPZ / NPY** | Formaty plików obrazów i danych | **PPM/PGM**: proste surowe obrazy zapisywane prosto z C++17 (`viz.hpp`, bez libpng). **WebP**: lekki nowoczesny format animacji. **NPY/NPZ**: binarne tablice NumPy ze zdarzeniami i maskami EVIMO2. |
