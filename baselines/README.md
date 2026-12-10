# SOTA Baselines (`baselines/`)

Katalog zawiera zewnętrzne algorytmy referencyjne State-of-the-Art (SOTA) służące do bezpośredniego, kontrolowanego benchmarku na **tych samych 10 sekwencjach EVIMO2v2 `left_camera` (Prophesee Gen3 VGA `640×480`)**, z tym samym skryptem metryk (`F1`, `Recall`, `Precision`, `FPR`, `fIoU (d=6, excl)`, `IoU raw (d=0, v>0.05)`) oraz na tym samym procesorze CPU.

> **Ważna zasada izolacji:** Żaden z algorytmów w tym katalogu **nie modyfikuje** naszego potoku `cpp/include/*.hpp` ani `python/evimo2/*.py`. Ciężkie zależności EMSGC (`Eigen`, `OpenCV`, `GSL`, `yaml-cpp`, `glog`, `Boost`) zostały odizolowane w osobnym środowisku Conda `emsgc_bench`, pozostawiając główny potok w 100% wolny od zewnętrznych bibliotek (czysty C++17 STL).

---

## 1. Struktura katalogu

```text
baselines/
├── README.md
├── emsgc/                   # 100% niezmodyfikowany kod źródłowy HKUST-Aerial-Robotics/EMSGC
├── emsgc_runner/            # Cienki adapter (bez ROS) uruchamiający niezmodyfikowane jądro EMSGC na EVIMO2v2
│   ├── CMakeLists.txt
│   ├── ros_shim/            # Minimalne nagłówki ros::Time + dvs_msgs::Event (bez roscore/rosbag)
│   ├── cfg/evimo2_vga.yaml  # Parametry EVIMO2 (zgodne z oficjalnym cfg/evimo/box/seq00.yaml)
│   └── emsgc_evimo2_runner.cpp
└── vcmax/                   # Oficjalne repo aoki-media-lab/event_based_segmentation_vcmax + wierna reprodukcja C++17
    ├── README.md            # Oryginalny plik z repozytorium autorów (brak opublikowanego kodu źródłowego)
    └── vcmax_repro.cpp      # Wierna reprodukcja Algorytmu 1, równań (3)-(8) oraz Sekcji 8 z arXiv:2504.18447
```

---

## 2. Źródła i status kodu upstream

### A. EMSGC — Zhou et al., IEEE TNNLS 2021/2023
- **Publikacja:** Y. Zhou, G. Gallego, X. Lu, S. Liu, S. Shen, *"Event-based Motion Segmentation with Spatio-Temporal Graph Cuts"*, IEEE Trans. Neural Networks and Learning Systems (TNNLS), 2021/2023.
- **Repozytorium upstream:** `https://github.com/HKUST-Aerial-Robotics/EMSGC`
- **Commit:** `770d52731dff9459ea6b7aa4a111998baa41ba64` (licencja GPL-3.0).
- **Status wykonania:** Uruchamiamy **100% niezmodyfikowany oficjalny kod C++** (`src/core/*.cpp`, `src/container/PerspectiveCamera.cpp`, `third-party/gco/*.cpp`, `third-party/delaunator`). Adapter `emsgc_runner/` dostarcza wyłącznie minimalny nagłówek `ros::Time` / `dvs_msgs::Event`, wczytuje pliki `.npy` EVIMO2v2 i zapisuje etykiety klastrów.
- **Konfiguracja:** `baselines/emsgc_runner/cfg/evimo2_vga.yaml` opiera się bezpośrednio na oficjalnym pliku EVIMO autorów `baselines/emsgc/cfg/evimo/box/seq00.yaml` (`BracketRow/Col = 6`, `LAMBDA_data = 1`, `LAMBDA_smooth = 30`, `LAMBDA_label = 8000`, `NUM_ITER_SEGMENTATION = 5`, `NUM_ITER_LABELING = 2`, `HybridModelCombination = 2` [4-DoF], `division_exponent = 5`) z limitem `num_events_per_image = 30000` (z oficjalnego `cfg/evimo/table/seq01.yaml`), co empirycznie zapewniło EMSGC wyższą jakość segmentacji na matrycy VGA niż `15000`.
- **Mapowanie klastrów wieloruchowych na maskę binarną IMO:** Ponieważ EMSGC zwraca podział wieloklastrowy bez wskazania, który klaster to tło, raportujemy **oba** warianty:
  1. `emsgc_unsupervised` (ZERO GT): największy klaster = tło, pozostałe klastry = IMO;
  2. `emsgc_oracle_match` (górne ograniczenie): podzbiór klastrów najlepiej pokrywający się z GT (eliminuje problem niejednoznaczności ID klastra np. w scenach statycznych ZUPT).

### B. VCMax — Yamaki, Shiba, Gallego & Aoki, CVPRW 2025
- **Publikacja:** T. Yamaki, S. Shiba, G. Gallego, Y. Aoki, *"Event-based Motion Segmentation via Variational Contrast Maximization"*, IEEE/CVF CVPR Workshop on Event-based Vision (CVPRW), 2025 (`arXiv:2504.18447`).
- **Repozytorium upstream:** `https://github.com/aoki-media-lab/event_based_segmentation_vcmax`
- **Commit:** `511b8f2489dec38622fe0b24918db6b5ad8c4fda`.
- **Transparentna informacja o kodzie:** W momencie przeprowadzania benchmarku oficjalne repozytorium autorów (włącznie z otwartymi gałęziami/PR) zawiera **wyłącznie plik `README.md`** — brak opublikowanego kodu źródłowego. Wobec tego plik `baselines/vcmax/vcmax_repro.cpp` stanowi **wierną, analityczną reprodukcję w C++17** zgodną z publikacją `arXiv:2504.18447`:
  - Biliniowy histogram IWE wygładzony jądrem Gaussa ($\sigma = 1{,}0$) z funkcją kontrastu wariancyjnego $\mathcal{L} = \text{Var}(I_s)$ (równ. 3–4);
  - **Dokładna analityczna pierwsza wariacja** $\partial \mathcal{L}(\mathbf{x}_k; \theta^*) / \partial \mathbf{x}_k$ (równ. 6) — matematycznie równoważna automatycznemu różniczkowaniu PyTorch (`autograd`), bez narzutu Pythona;
  - Progowanie Otsu $T$ na histogramie $\|\partial \mathcal{L} / \partial \mathbf{x}_k\|_2$ (Algorytm 1, linie 6 i 8) dzielące zdarzenia na dopasowane tło oraz residua $E^{\text{res}}$;
  - Filtracja odszumiająca z **Sekcji 8 / Rys. 9** publikacji: rozmycie Gaussa ($\sigma = 5{,}0$) na IWE zdarzeń residualnych $E^{\text{res}}$ z progowaniem (skalowanym do maksimum $0{,}35 \cdot \max$, odpornym na zmienną gęstość zdarzeń od 10 tys. do 235 tys./okno).
- **Kluczowa różnica względem Tabeli 3 z publikacji Yamakiego:** Wynik `0,84 IoU` w Tabeli 3 (`arXiv:2504.18447`, 3 wybrane wycinki EVIMO2 o łącznej długości `0,76 s`) uzyskano z **wyrocznią (Oracle): mapą głębi GT $Z(\mathbf{x})$ oraz pozą Vicona** do kompensacji tła (Sekcja 4.4 i podpis Rys. 5). W naszym benchmarku (gdzie żaden algorytm nie dostaje głębi GT ani Vicona) testujemy VCMax w **dwóch uczciwych trybach bez GT**:
  1. `vcmax_cmax` — autonomiczny 4-DoF CMax (`vx, vy, scale, roll`, optymalizator `Adam lr=0.5` jak w Sekcji 4.2, 0 IMU, 0 GT);
  2. `vcmax_imu` — wariant z **tym samym skalibrowanym żyroskopem IMU $SO(3)$ i Auto-Sync** co nasz potok (Algorytm 1, linia 3: *"or external sensors (e.g., IMU)"*, 0 głębi GT).

---

## 3. Kompilacja i uruchomienie benchmarku

### Wymagania dla EMSGC (izolowane środowisko Conda)
```bash
conda create -y -n emsgc_bench -c conda-forge \
  eigen libopencv gsl yaml-cpp glog libboost-headers pkg-config
```

### Budowanie obu baz SOTA
```bash
# 1. Oficjalny EMSGC (bez ROS)
export PKG_CONFIG_PATH="$HOME/miniconda3/envs/emsgc_bench/lib/pkgconfig:$PKG_CONFIG_PATH"
cmake -S baselines/emsgc_runner -B baselines/emsgc_runner/build -DCMAKE_BUILD_TYPE=Release
cmake --build baselines/emsgc_runner/build -j$(nproc)

# 2. Reprodukcja C++17 VCMax (czysty C++17 STL, zero zewnętrznych zależności)
mkdir -p baselines/vcmax/build
g++ -std=c++17 -O3 -fno-math-errno -Wall -Wextra -Icpp/include \
  baselines/vcmax/vcmax_repro.cpp -o baselines/vcmax/build/vcmax_repro
```

### Uruchomienie pełnego benchmarku 10 sekwencji EVIMO2v2
```bash
python3 scripts/benchmark_sota_baselines.py --n-wins 10 --emsgc-max-events 30000
```
Pełny raport z tabelami wyników znajduje się w [`docs/sota_baselines_comparison.md`](../docs/sota_baselines_comparison.md), a surowe dane JSON w [`results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json`](../results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json).
