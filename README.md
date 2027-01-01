# 🧪 Deep-dives — Dashboard Général du Lab

> **Technical & scientific exploration lab** : benchmarks reproductibles, prototypes, études empiriques et *deep dives* techniques.  
> Ce dépôt est également un **vault Obsidian** prêt à l'emploi (ouvrez simplement la racine `Deep-dives/` dans Obsidian pour profiter des vues dynamiques `.base`, du graphe coloré par catégorie et du [Dashboard Obsidian](00%20-%20Dashboard%20Lab.md)).

> [!NOTE]
> Ce `README.md` reflète le [Dashboard Général du Lab](00%20-%20Dashboard%20Lab.md) dans un format 100 % compatible GitHub afin d'offrir une vue d'ensemble immédiate de l'état des projets et des résultats clés sans avoir à parcourir chaque dossier.

> [!TIP]
> **🌐 État Global du Lab (`LAB-01` → `LAB-06` — `14 / 14` campagnes machine terminées (`100 %`) · `6 400+` runs · `84` exercices uniques + `3` jalons `LAB-05` + `4` jalons `LAB-06` + `4` stress-tests `LAB-06+` · `Rattle/Rattle-CUDA` validé partout)** :
> - **Nouveau — `LAB-06` & `LAB-06+` Constellation sLLM Hybride Réelle (`2 / 2` stations) + Blueprint Scientifique v1** : [**🖥️ Synthèse `i5 + RTX 3070`**](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [**💻 Synthèse `i7 + UHD + RTX A1000`**](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i7-13700H%20+%20RTX%20A1000%20+%20Intel%20UHD%20+%2032%20Go%20DDR5.md) · [**🧬 Blueprint Constellation Scientifique v1**](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/03%20-%20Blueprint%20Constellation%20Scientifique%20v1%20%28Synthese%20LAB-04%20+%20LAB-05%20+%20LAB-06+%29.md) (`5` vrais modèles ouverts `~3,29 Go` ; **`P4+` Maître `Rattle proved-o3` + `Mamba 1T × 8` → FFI CUDA** domine universellement les 2 stations : **`23,61 req/s`** `+28,2 %` sur `i7+A1000` et **`16,04 req/s` (`2,00×` vs `P1`, zéro mur thermique)** sur `i5+RTX 3070` ; `Qwen-Coder-1.5B` **`117,9 tok/s`** sur `RTX 3070` (`2,20×` > `A1000`) ; **`Mamba Rattle 1T × 8`** bat le dGPU sur les 2 stations (`198,4` / `74,9 tok/s`, `0 MiB` VRAM) ; **`P4+` `2,02×`–`2,79×` > `PCIe Swap`** ; `3/3` rejets `AnTT` sur les 2 machines).
> - **Synthèse transversale (`LAB-01` → `LAB-05`)** : [**01 - Synthèse Globale — LAB-01 → LAB-05 (CPU · OS · GPU · Moteurs · Architectures NN & Rattle-CUDA)**](01%20-%20Synthese%20Globale%20-%20LAB-01%2C%20LAB-01%2B%20%26%20LAB-02.md) (`6 220+` runs sur `2` machines, `84` exercices + `3` jalons `LAB-05`, **graphe comparatif 9 axes**, lois transversales et matrice de décision unifiée).
> - **Portage GPU & Relance complète `Rattle-CUDA` (`LAB-05` → `LAB-02` & `LAB-03` sur les `2` GPU)** : [**LAB-05 `RTX 3070`**](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) & [**LAB-05 `RTX A1000`**](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`TTFK 105,6 ms`, taxe FFI **`+0,7 ns/call`** sur Linux natif, `-32` à `-34 Mo` RAM, `3/3` rejets `AnTT`) + relance intégrale **`16/16` `LAB-02`** (**#1 GM Kernel & E2E sur les 2 GPU** : `37,80×` / `5,78×` sur `RTX 3070`, **`7` K / `6` E2E · `8,37×` / `2,94×`** sur `RTX A1000`) et **`12/12` GPU / `25` modes `LAB-03`** (`Rattle 16/16` sur les 2 machines : `2/16` victoires `RTX 3070`, **`5/16` victoires `RTX A1000`**, `-45` à `-326 Mo` RAM).

---

## 🚀 Reproduction rapide (Quickstart)

Le dépôt dispose d'un **environnement Python épinglé** ([`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements/`](requirements/)) et d'un **point d'entrée unique** ([`repro.py`](repro.py), zéro dépendance externe) permettant de diagnostiquer votre machine, auditer les résultats publiés et rejouer un échantillon représentatif **sans jamais écraser les résultats de référence ni les notes Obsidian** (sorties isolées dans `repro_runs/`).

### 1. Diagnostic machine & audit des données publiées *(zéro installation)*

```bash
python repro.py doctor        # Détecte Python, Rust/Cargo, GPU NVIDIA, Rattle et les labs prêts
python repro.py verify-refs   # Audite l'intégrité des JSON bruts publiés (LAB-01 → LAB-05)
```

### 2. Environnement Python épinglé (`uv` recommandé ou `pip`)

Les dépendances sont découpées en **profils optionnels** aux versions exactes des campagnes de référence (Python `3.12`–`3.14`, recommandé `3.14`) :

| Profil | Labs couverts | Paquets épinglés clés | Commande `uv` | Alternative `pip` |
|---|---|---|---|---|
| *(aucun)* | `LAB-01` (Python pur + Rust), `doctor`, `verify-refs` | Bibliothèque standard uniquement | — | — |
| **`cpu`** | `LAB-01+` & `LAB-04` (`Python+`) | `numpy==2.5.5`, `scipy==1.18.1`, `numba==0.68.1`, `llvmlite==0.50.0` | `uv sync --extra cpu` | `pip install -r requirements/cpu.txt` |
| **`sys`** | `LAB-03` Piste B *(Linux/WSL2)* | `uvloop==0.24.0`, `orjson==3.13.0`, `msgspec==0.23.0`, `granian==2.8.10`, `crc32c==2.9.post0`, `protobuf==7.37.1` | `uv sync --extra sys` | `pip install -r requirements/sys.txt` |
| **`gpu`** | `LAB-02` & `LAB-03` Pistes A/C/D *(CUDA 13.0)* | `torch==2.14.1+cu130`, `triton==3.8.0`, `tokenizers==0.23.2`, `numpy==2.5.5` | `uv sync --extra gpu` | `pip install -r requirements/gpu-cu130.txt` |
| **`charts`** | Graphiques `LAB-04` | `matplotlib==3.11.1`, `numpy==2.5.5` | `uv sync --extra charts` | `pip install -r requirements/charts.txt` |

### 3. Rejouer les benchmarks via le point d'entrée unique (`repro.py`)

```bash
# Voie rapide CPU (~30–60 s) : LAB-01+ (EX01, EX02, EX11), 1 warmup + 5 runs + vérification checksums
python repro.py quick --profile cpu

# Voie rapide Réseaux de Neurones : LAB-04 (EX01 ResMLP + EX24 Constellation sLLM)
python repro.py quick --profile nn

# Voie rapide GPU (Linux/WSL2 + NVIDIA) : LAB-02 (EX01 Bande Passante + EX02 GEMM, Kernel vs E2E)
python repro.py quick --profile gpu

# Lancer n'importe quel lab / exercice à la carte (non destructif par défaut ; --dry-run pour prévisualiser)
python repro.py list
python repro.py run lab01+ --exercises EX01 EX02 EX11
python repro.py run lab04 --exercises EX01 EX14 EX24 --modes mt
python repro.py run lab03 --piste B --exercises EX06
```

*(Avec `uv`, vous pouvez également exécuter directement `uv run deep-dives doctor` ou `uv run deep-dives quick --profile cpu`. Les prérequis natifs optionnels — Rust via [rustup.rs](https://rustup.rs) et Rattle via [02 - Installation Rattle (WSL2)](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/02%20-%20Installation%20Rattle%20%28WSL2%29.md) — sont détectés automatiquement.)*

---

## 🖥️ Fiches de Synthèse par Machine (`7` Labs × `2` Machines — `14 / 14` 🟢)

| Lab | 🖥️ `i5-10600KF + RTX 3070 + 32 Go DDR4` *(WSL2 + Win Vulkan)* | 💻 `i7-13700H + RTX A1000 + 32 Go DDR5` *(Fedora 44 natif + Dual-GPU UHD)* |
|---|---|---|
| **LAB-01** (`28` exos CPU & Preuve) | 🟢 [Fiche i5 + RTX 3070](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`Rattle 16–12 Rust`, `2,45 Mo`) | 🟢 [Fiche i7 + RTX A1000](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`Rattle 14–14 Rust`, `2,43 Mo`, `28/28 proved-o3`) |
| **LAB-01+** (`28` exos 4 col.) | 🟢 [Fiche i5 + RTX 3070](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`4` col. : `Rattle 12 · Py+ 10 · Rust 6`) | 🟢 [Fiche i7 + RTX A1000](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`4` col. : `Py+ 16 · Rattle 7 · Rust 5`, `112/112` ✅) |
| **LAB-02** (`16` exos GPU) | 🟢 [Fiche i5 + RTX 3070](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`16/16` ✅ · `6` piles · **`Rattle-CUDA` #1 GM `37,80×`** · `wgpu 5 / CUDA 4 / Rt 3 / Tr 2 / PT 2`) | 🟢 [Fiche i7 + RTX A1000](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`16/16` ✅ · `6` piles + UHD · **`Rattle-CUDA` #1 `7` K / `6` E2E · `GM 8,37×`** · `Rt 7 / Tr 4 / CUDA 3 / wgpu 1 / PT 1`) |
| **LAB-03** (`16` exos Systèmes & Moteurs) | 🟢 [Fiche i5 + RTX 3070](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`16/16` ✅ · `129` configs · **`Rattle 16/16`** · `Rust 12 / Rattle 2 / Tr 1 / PT 1`) | 🟢 [Fiche i7 + RTX A1000](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`16/16` ✅ · `133` configs · **`Rattle 16/16`** · `Rust 8 / Rattle 5 / Tr 2 / PT 1` + `UHD 4/4`) |
| **LAB-04** (`24` Archis NN & Constellation sLLM) | 🟢 [Fiche i5-10600KF](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Synthese%20-%20LAB-04%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`24/24` ✅ & `proved-o3` · `Rust 10 · Py+ 8 · Rattle 6`) | 🟢 [Fiche i7-13700H](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Synthese%20-%20LAB-04%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`24/24` ✅ & `proved-o3` · `Rust 12 · Py+ 8 · Rattle 4` · `EX24 34,7 ms` / hybride `16,8 ms`) |
| **LAB-05** (`Rattle-CUDA` · FFI & Preuve Host-GPU) | 🟢 [Fiche i5 + RTX 3070](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`Phase 0 4/4` Voie A · `100 % proved-o3` · `EX10 2 087` & `EX11 736,4 tok/s` · `-32,2 Mo` RAM · `3/3` rejets `AnTT`) | 🟢 [Fiche i7 + RTX A1000](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`100 % proved-o3` · `TTFK 105,6 ms` `-15,4 %` · `EX02 +0,7 ns/call` · `-34,0 Mo` RAM · `3/3` rejets `AnTT`) |
| **LAB-06** (`Constellation sLLM Hybride Réelle` · `GGUF`/IPC/3-tiers) | 🟢 [Fiche i5 + RTX 3070](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`~3,29 Go` 5 modèles · **`P4+` `16,04 req/s` (`2,00×` vs `P1` à `N=64`, 0 mur thermique)** · **`Qwen-1.5B 117,9 tok/s` (`2,20×`)** · `Mamba Rattle 1T×8` `74,9 tok/s` (`7,75×` > Rayon) · **`P4+ 2,79×` > Gen3 Swap** · `3/3` `AnTT`) | 🟢 [Fiche i7 + UHD + RTX A1000](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i7-13700H%20+%20RTX%20A1000%20+%20Intel%20UHD%20+%2032%20Go%20DDR5.md) (`~3,29 Go` 5 modèles · **`P4+` `23,61 req/s` (`+28,2 %` vs `P1`, `-60,4 %` P99)** · **`Mamba Rattle 1T×8 198,4 tok/s`** (`1,54×` > RTX) · `Rattle-CUDA Qwen 137 tok/s` `-90 Mo` · **`P4+ 2,02×` > Gen4 Swap** · `3/3` `AnTT`) |

---

## 📊 Vue globale de tous les projets

| ID | Projet | Statut | Priorité | Avancement | Catégorie | Résumé & Accès rapides |
|---|---|---|---|---:|---|---|
| **LAB-01** | [**01 - Benchmark Python vs Rust vs Rattle**](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) | 🟢 Terminé | Haute | `100 %` | `benchmark` | **28 exercices** exécutés sur **2 machines** (`28/28` binaires `proved-o3` identiques bit-à-bit, `168/168` checksums) : `i5` **Rattle `16–12` Rust** · `i7` **Rattle `14–14` Rust** (`2,43–2,45 Mo` RAM). → [Synthèse Globale](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) · [Analyse ML](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/03%20-%20Analyse%20Rattle%20pour%20le%20Machine%20Learning.md) |
| **LAB-01+** | **Variante `Python+` (NumPy / SciPy / Numba)** *(extension LAB-01)* | 🟢 Terminé | Haute | `100 %` | `benchmark` | **Campagnes complètes 4 colonnes** (`1 344` runs, `224/224` checksums) : `i5` (**Rattle `12` · `Py+` `10` · Rust `6`**) & `i7` (**`Py+` `16` · Rattle `7` · Rust `5`**, mais `wall` `9,43 s` vs `0,63 s` Rust / `0,64 s` Rattle). → [Analyse Python+](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/06%20-%20Analyse%20Python%2B%20%28NumPy%20SciPy%20Numba%29%20-%20Campagne%20i7-13700H.md) · [Protocole](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/python_plus/PROTOCOLE.md) |
| **LAB-02** | [**02 - Benchmark GPU Python vs Rust vs Rattle-CUDA**](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/00%20-%20Dashboard%20Projet.md) *(PyTorch / Triton / CUDA / Rattle-CUDA / wgpu)* | 🟢 Terminé | Haute | `100 %` | `gpu` | **16 exercices (4 séries + 4 Angles Morts GPU)** exécutés sur **2 machines (`6` piles × `2` GPU, `1 232` runs, `192/192` + `16` UHD)** : **`Rattle-CUDA` #1 GM partout** (`RTX 3070` : `37,80×` K / `5,78×` E2E, `wgpu 5 / CUDA 4 / Rt 3 / Tr 2 / PT 2` ; `RTX A1000` : **`7` K / `6` E2E, `8,37×` / `2,94×`**, `Rt 7 / Tr 4 / CUDA 3 / wgpu 1 / PT 1`, `EX14 6,29 ms` / `21,33 GB/s`, `Intel UHD 16/16`). → [Synthèse Globale](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/03%20-%20Synthese%20Globale%20LAB-02.md) |
| **LAB-03** | [**03 - Benchmark Systèmes, Moteurs & Architectures Complètes**](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/00%20-%20Dashboard%20Projet.md) *(DL, OS/IO, LLM, 3D & Physique)* | 🟢 Terminé | Haute | `100 %` | `systemes-moteurs` | **16 exercices en 4 pistes** exécutés sur **2 machines (`262` configs validées `100 %`, `Rattle/Rattle-CUDA` `16/16` sur les 2 machines)** : `i5+3070` (**Rust `12/16` · Rattle `2/16` · Tr `1` · PT `1`**, `2 820 FPS`, `250 MPart/s`, `2 089 tok/s`) & `i7+A1000+UHD` (**Rust `8/16` · Rattle `5/16` · Tr `2` · PT `1`**, `io_uring 150,8k/297,2k IOPS`, **Rattle `11 850 Mo/s`**, `EX11 556,1 tok/s` / `17,06 tok/J`, `EX12 174,2 tok/s`, `EX13 150,5 MRays/s`, `UHD 4/4`). → [Synthèse Globale](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/03%20-%20Synthese%20Globale%20LAB-03.md) |
| **LAB-04** | [**04 - Benchmark Architectures Réseaux de Neurones & Constellation sLLM**](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/00%20-%20Dashboard%20Projet.md) *(Python+ / Rust / Rattle)* | 🟢 Terminé | Haute | `100 %` | `ia-architectures` | **24 architectures en 8 familles** sur **2 machines (`1 728` runs, `24/24 proved-o3` sur `i5` & `i7`)** : `i5` (**Rust `10` · `Py+` `8` · Rattle `6`**, cumul `8,41 s`, `EX24 62,2 ms` / hybride `33,2 ms`) & `i7` (**Rust `12` · `Py+` `8` · Rattle `4`**, cumul `3,09 s` Rust / `3,61 s` Rattle vs `4,17 s` `Py+`, `15,3 Mo` RAM Rattle, `EX24 34,7 ms` / hybride **`16,77 ms`** streaming `7,32×`). → [Synthèse Globale & Guide Constellation sLLM](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/03%20-%20Synthese%20Globale%20LAB-04%20&%20Guide%20Constellation%20sLLM.md) |
| **LAB-05** | [**05 - Exploration Rattle-CUDA**](Projets/05%20-%20Exploration%20Rattle-CUDA/00%20-%20Dashboard%20Projet.md) *(FFI Driver API & Preuve Formelle Host-GPU)* | 🟢 Terminé | Haute | `100 %` | `gpu-preuve-formelle` | **Phase 0 `4/4` → Voie A directe (`100 % proved-o3`) sur 2 machines** : `RTX 3070` WSL2 (`TTFK 200 ms`, `EX10 2 087` & `EX11 736,4 tok/s`, `-32,2 Mo` RAM) & **`RTX A1000` Fedora 44 natif** (`TTFK 105,6 ms` **`-15,4 %`** vs Rust, `EX02 direct` **`+0,7 ns/call`** FFI sans WDDM, `EX11 399,1 tok/s` / `13,28 tok/J`, `-34,0 Mo` RAM) + **`J3`** `DeviceBuf<T>` prouvé & **`3/3` rejets `AnTT`** sur les 2 machines. → [Fiche i5](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) |
| **LAB-06** | [**06 - Constellation sLLM Hybride Réelle**](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/00%20-%20Dashboard%20Projet.md) *(CPU + dGPU + iGPU + IPC + Vrais Poids `GGUF`/`SafeTensors`)* | 🟢 Terminé | Haute | `100 %` | `constellation-sllm-hybride` | **5 vrais modèles ouverts `~3,29 Go`** par `mmap` sur **2 stations (`i5 + RTX 3070` WSL2 & `i7 + UHD + RTX A1000` Fedora 44)** : **`P4+` Maître `Rattle proved-o3`** bat `P1` sur les 2 machines (**`16,04 req/s` `2,00×`** sur `i5` sans mur thermique · **`23,61 req/s` `+28,2 %`** sur `i7`), `Qwen-1.5B` **`117,9 tok/s`** sur `RTX 3070`, `Mamba Rattle 1T×8` bat le dGPU (`74,9` / `198,4 tok/s`), **`P4+ 2,02×`–`2,79×` > `PCIe Swap`**, `3/3` `AnTT`. → [Fiche i5](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i7-13700H%20+%20RTX%20A1000%20+%20Intel%20UHD%20+%2032%20Go%20DDR5.md) · [Blueprint v1](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/03%20-%20Blueprint%20Constellation%20Scientifique%20v1%20%28Synthese%20LAB-04%20+%20LAB-05%20+%20LAB-06+%29.md) |

*(Dans Obsidian, la base interactive [00 - Projets.base](00%20-%20Projets.base) génère automatiquement les onglets filtrés `Vue globale`, `En cours`, `À faire`, `Terminés`, `En pause & Archivés`.)*

---

## ⚡ Aperçu rapide — Résultats clés de LAB-05 (`Rattle-CUDA` · `RTX 3070` WSL2)

> [!IMPORTANT]
> **Phase 0 (`4/4` ✅ → Voie A directe)** : `Rattle proved-o3` (`axioms = ["rcuda_sys"]`) pilote nativement la `RTX 3070` via `cc_library` + `dlopen("/usr/lib/wsl/lib/libcuda.so.1")` sur **exactement les mêmes kernels `.ptx` `sm_86`** que `Rust / CUDA` (`1` warmup + `5` runs). Voir [Dashboard LAB-05](Projets/05%20-%20Exploration%20Rattle-CUDA/00%20-%20Dashboard%20Projet.md) et [Synthèse complète LAB-05](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md).

| Jalon / Banc | Métrique clé | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA` (`proved-o3`)** | Ratio / Verdict | `Max RSS` (`Rust` vs `Rattle`) | Validation |
|---|---|---:|---:|---|---|---|
| **`J1` `vector_add.ptx`** (`1 048 576` `f32`) | `TTFK` / `Kernel` | `207,75 ms` / `38,1 µs` | **`199,96 ms`** / `38,3 µs` | **`-3,7 %` `TTFK`** (`1,89 Mo` avant ctx) | `146,3` vs **`114,1 Mo`** (`-32,2 Mo`) | ✅ Bit-exact |
| **`J2` `EX02` Direct** (`10k` launches) | Latence / `ns/node` | **`127,11 ms`** (`12 711 ns`) | `134,08 ms` (`13 408 ns`) | Taxe FFI **`+697 ns/call`** (`+5,5 %`) | `134,5` vs **`102,4 Mo`** (`-32,1 Mo`) | ✅ Exact |
| **`J2` `EX02` `cuGraph`** (`10k` nœuds) | Replay / `P99` | `10,116 ms` / `P99 10,54 ms` | **`10,147 ms`** / **`P99 10,18 ms`** | **`1,003×`** (**`P99` meilleur** en Rattle) | `218,3` vs **`186,3 Mo`** (`-32,1 Mo`) | ✅ Exact |
| **`J2` `EX10` *PagedAttention*** (`24L`) | Débit (`tok/s`) / `sched` | `2 071,7 tok/s` / `1,10 µs` | **`2 087,1 tok/s`** / `1,60 µs` | **Rattle `+0,7 %`** (`99,24 %` VRAM) | `162,1` vs **`129,9 Mo`** (`-32,2 Mo`) | ✅ Exact |
| **`J2` `EX11` `Q4_0` Direct** (`12L`) | Débit / `TPOT` | **`457,7 tok/s`** (`2,185 ms`) | `448,8 tok/s` (`2,228 ms`) | `0,981×` (`tok_hash` identique) | `135,5` vs **`103,1 Mo`** (`-32,4 Mo`) | ✅ Bit-exact |
| **`J2` `EX11` `Q4_0 + cuGraph`** (`12L`) | Débit / `TPOT` | `733,5 tok/s` (`1,363 ms`) | **`736,4 tok/s`** (`1,358 ms`) | **Rattle `+0,4 %`** (`-84,6 %` vs `L3`) | `137,1` vs **`105,0 Mo`** (`-32,1 Mo`) | ✅ Bit-exact |
| **`J3` Contrats `AnTT`** (`DeviceBuf<T>`) | Preuve statique Host↔GPU | Runtime uniquement | **Prouvé `8,5 s` + `3/3` rejets compile** | Débordement grille, H2D, aliasing bloqués | `0` surcoût runtime (`mismatches = 0`) | ✅ `4 / 4` |

*(Miroir **Linux natif Fedora 44** sur `i7-13700H + RTX A1000` : suppression de la taxe WDDM `/dev/dxg` → `TTFK` **`105,60 ms`** vs `124,75 ms` Rust **`-15,4 %`**, taxe FFI `EX02 direct` ramenée à **`+0,7 ns/call`** `15,31 vs 15,30 ms`, `EX02 cuGraph` `P99 10,55 < 11,08 ms`, `EX10` `1 018,3 tok/s`, `EX11 Q4_0+cuGraph` `399,1 tok/s` / `13,28 tok/J`, **`-34,0 Mo` RAM**, `3/3` rejets `AnTT` → [Synthèse LAB-05 `i7 + RTX A1000`](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md).)*

---

## 🏆 Aperçu rapide — Résultats clés de LAB-01 (`EX01` → `EX28`)

> [!IMPORTANT]
> **Environnements mesurés** : WSL2 `Ubuntu-26.04` (`i5-10600KF`, `Rattle 16 – 12 Rust`) et Fedora 44 natif (`i7-13700H DDR5`, `Rattle 14 – 14 Rust`) · **Rattle `proved-o3`** (binaire identique bit-à-bit SHA256 `f33002fb...`, `28/28` binaires prouvés AnTT jusqu'aux octets x86-64).  
> Tableau détaillé ci-dessous : référence `i5-10600KF` WSL2 (`504` runs, `84/84` checksums — voir [Fiche i7 + RTX A1000](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) pour le détail Fedora 44).

| Série | Exercices | Victoires (Rattle / Rust / Py) | GM Rust vs Py | GM Rattle vs Py | Ratio Rattle vs Rust | Max RSS moy. (Py / Rs / Rt) |
|---|---:|---:|---:|---:|---:|---:|
| 🔵 **S1 — Fondamentaux** (`EX01`–`EX05`) | 5 | 2 / 3 / 0 | 52,0× | **52,9×** | **1,02×** | 17,57 / 4,33 / **2,42 Mo** |
| 🟠 **S2 — Complexes & Cas limites** (`EX06`–`EX10`) | 5 | **3** / 2 / 0 | 25,9× | 25,9× | **1,00×** | 13,40 / 2,86 / **1,08 Mo** |
| 🟢 **S3 — ML Classique & DL** (`EX11`–`EX15`) | 5 | **3** / 2 / 0 | 102,6× | **105,9×** | **1,03×** | 14,18 / 3,19 / **1,39 Mo** |
| 🟣 **S4 — ML Avancé & INT8** (`EX16`–`EX20`) | 5 | **3** / 2 / 0 | **66,6×** | 62,7× | 0,94× | 14,26 / 3,21 / **1,04 Mo** |
| 🔴 **S5 — 8 Angles Morts** (`EX21`–`EX28`) | 8 | **5** / 3 / 0 | 72,6× | **90,7×** | **1,25×** | 20,24 / 6,01 / **4,87 Mo** |
| *Sous-total ML (`EX11`–`EX20`, `EX28`)* | *11* | ***7** / 4 / 0* | *82,2×* | ***83,2×*** | ***1,01×*** | *14,46 / 3,31 / **1,25 Mo*** |
| **TOTAL GLOBAL (`EX01`–`EX28`)** | **28** | **16 / 12 / 0** | **59,6×** | **63,4×** | **1,06×** | **16,39 / 4,15 / 2,45 Mo** |

- **Temps cumulé de calcul pur (somme des 28 médianes)** : `i5` → Python `49,07 s` · Rust `823,0 ms` · Rattle `805,7 ms` | `i7` → Python `30,47 s` · Rust **`554,9 ms`** · Rattle `576,3 ms`.
- **Empreinte RAM pic (`Max RSS` isolée)** : Rattle descend à **`0,38–0,40 Mo`** sans `glibc` sur 7 exercices (`EX04`, `EX06`, `EX07`, `EX08`, `EX10`, `EX21`, `EX26`) contre **`45–46 Mo`** de pic Python sur les 20 000 coroutines `asyncio` d'`EX22`.

---

## 🚦 Suivi détaillé par statut

### 🔵 En cours
*(Aucun projet ni campagne machine en attente — **`LAB-01` → `LAB-06` (`14 / 14` campagnes machine)** sont terminés à `100 %`.)*

### 🟡 À faire
- *(Pour ajouter un nouveau projet, utiliser [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) dans `Projets/`.)*

### 🟢 Terminés / Traités
- **LAB-06** — [06 - Constellation sLLM Hybride Réelle](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 stations** — `i5-10600KF + RTX 3070 8GB` WSL2 & `i7-13700H + Intel UHD + RTX A1000 6GB` Fedora 44 · **5 vrais modèles ouverts `~3,29 Go`** par `mmap`, 6 frontières IPC, placements CPU+iGPU+dGPU, `N=1..64`, `LAB-06+` Points 1–4, `3/3` rejets `AnTT` sur les 2 machines) :
  - **Rapports** : [Synthèse LAB-06 (i5 + RTX 3070)](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Synthèse LAB-06 (i7 + Intel UHD + RTX A1000)](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i7-13700H%20+%20RTX%20A1000%20+%20Intel%20UHD%20+%2032%20Go%20DDR5.md) · [Blueprint Constellation Scientifique v1](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/03%20-%20Blueprint%20Constellation%20Scientifique%20v1%20%28Synthese%20LAB-04%20+%20LAB-05%20+%20LAB-06+%29.md) · [Protocole & Phase 0](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/02%20-%20Protocole%20&%20Verification%20Phase%200%20-%20LAB-06.md)
  - **Données & Scripts** : [results_lab06_i5_10600kf_rtx_3070.json](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Resultats/results_lab06_i5_10600kf_rtx_3070.json) · [results_lab06_i7_13700h_rtx_a1000.json](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Resultats/results_lab06_i7_13700h_rtx_a1000.json) · [run_lab06_benchmarks.py](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Scripts/run_lab06_benchmarks.py) · [generate_charts.py](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Scripts/generate_charts.py)
- **LAB-05** — [05 - Exploration Rattle-CUDA](Projets/05%20-%20Exploration%20Rattle-CUDA/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — `i5 + RTX 3070` WSL2 & `i7 + RTX A1000` Fedora 44 natif · Phase 0 `4/4` Voie A, `J1` + `J2` mêmes `.ptx` + `J3` contrats formels `AnTT proved-o3`) :
  - **Rapports** : [Synthèse LAB-05 (i5 + RTX 3070)](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Synthèse LAB-05 (i7 + RTX A1000)](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) · [Protocole & Phase 0](Projets/05%20-%20Exploration%20Rattle-CUDA/02%20-%20Protocole%20&%20Verification%20Phase%200%20-%20LAB-05.md)
  - **Données & Runner** : [results_lab05_i5_10600kf_rtx_3070.json](Projets/05%20-%20Exploration%20Rattle-CUDA/Resultats/results_lab05_i5_10600kf_rtx_3070.json) · [results_lab05_i7_13700h_rtx_a1000.json](Projets/05%20-%20Exploration%20Rattle-CUDA/Resultats/results_lab05_i7_13700h_rtx_a1000.json) · [run_lab05_benchmarks.py](Projets/05%20-%20Exploration%20Rattle-CUDA/Scripts/run_lab05_benchmarks.py)
- **LAB-04** — [04 - Benchmark Architectures Réseaux de Neurones & Constellation sLLM](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — `i5-10600KF` WSL2 & `i7-13700H` Fedora 44 natif · **24 architectures en 8 familles**, **`72` implémentations *from scratch***, **`24/24` prouvées `proved-o3` & validées** en `MT 8T` + `1T`) :
  - **Rapports** : [03 - Synthèse Globale & Guide Constellation sLLM](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/03%20-%20Synthese%20Globale%20LAB-04%20&%20Guide%20Constellation%20sLLM.md) · [Fiche i5-10600KF](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Synthese%20-%20LAB-04%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7-13700H](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Synthese%20-%20LAB-04%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) · [Protocole LAB-04](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/02%20-%20Cartographie%20&%20Protocole%20LAB-04.md)
  - **Données & Runner** : [results_i5_10600kf_rtx_3070.json](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Resultats/results_i5_10600kf_rtx_3070.json) · [results_i7_13700h_rtx_a1000.json](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Resultats/results_i7_13700h_rtx_a1000.json) · [run_benchmarks.py](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/Scripts/run_benchmarks.py)
- **LAB-03** — [03 - Benchmark Systèmes, Moteurs & Architectures Complètes](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — 16 exercices en 4 pistes, `262` configs validées `100 %`, `Rattle/Rattle-CUDA` `16/16` sur les 2 machines) :
  - **Rapports** : [03 - Synthèse Globale LAB-03](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/03%20-%20Synthese%20Globale%20LAB-03.md) · [Fiche i5 + RTX 3070](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7 + RTX A1000](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)
  - **Données & Runner** : [results_i5_10600kf_rtx_3070.json](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Resultats/results_i5_10600kf_rtx_3070.json) · [results_i7_13700h_rtx_a1000.json](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Resultats/results_i7_13700h_rtx_a1000.json) · [run_lab03_benchmarks.py](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Scripts/run_lab03_benchmarks.py) · [run_lab03_rattle_cuda.py](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Scripts/run_lab03_rattle_cuda.py)
- **LAB-02** — [02 - Benchmark GPU Python vs Rust vs Rattle-CUDA](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — 16 exercices, `6` piles × `2` GPU, `1 232` runs, `192/192` validés + `16` Dual-GPU `Intel UHD`) :
  - **Rapports** : [03 - Synthèse Globale LAB-02](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/03%20-%20Synthese%20Globale%20LAB-02.md) · [Fiche i5 + RTX 3070](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7 + RTX A1000](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)
  - **Données & Runner** : [results_i5_10600kf_rtx_3070.json](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Resultats/results_i5_10600kf_rtx_3070.json) · [results_i7_13700h_rtx_a1000.json](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Resultats/results_i7_13700h_rtx_a1000.json) · [run_gpu_benchmarks.py](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Scripts/run_gpu_benchmarks.py) · [run_lab02_rattle_cuda.py](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Scripts/run_lab02_rattle_cuda.py)
- **LAB-01 & LAB-01+** — [01 - Benchmark Python vs Rust vs Rattle](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — 28 exercices, 4 colonnes complètes avec `Rattle proved-o3`) :
  - **Rapports** : [05 - Synthèse Globale LAB-01](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) · [06 - Analyse Python+](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/06%20-%20Analyse%20Python%2B%20%28NumPy%20SciPy%20Numba%29%20-%20Campagne%20i7-13700H.md) · [Fiche i5 (4 col.)](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7 (4 col.)](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)
  - **Données & Runner** : [results_lab01plus_i5_10600kf_rtx_3070.json](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Resultats/results_lab01plus_i5_10600kf_rtx_3070.json) · [results_lab01plus_i7_13700h_rtx_a1000.json](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Resultats/results_lab01plus_i7_13700h_rtx_a1000.json) · [run_benchmarks.py](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/run_benchmarks.py)

#### ✅ Les 8 angles morts couverts par la Série 5 (`EX21` → `EX28`)
- [x] **Angle mort #1 — Multi-Thread, Atomiques & `Mutex`** ([EX21](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX21%20-%20AM%20Multi-Thread%20Atomiques%20&%20Mutex.md)) : Rattle `10,94–13,18 ms` (`1,98–2,06×` vs Rust, `~400×` vs GIL Python)
- [x] **Angle mort #2 — Async, Coroutines & `&pin mut`** ([EX22](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX22%20-%20AM%20Async%20Coroutines%20&%20Pinning.md)) : `20 000` coroutines, `1,95–2,58 ms`, `3,3 Mo` RAM Rattle vs `45–46 Mo` Python `asyncio`
- [x] **Angle mort #3 — Rattle Pur (`requires` AnTT + `Simd<f64, 4>`)** ([EX23](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX23%20-%20AM%20Contrats%20AnTT%20&%20SIMD%20Explicite.md)) : Rattle `3,50–4,24 ms` (`1,60–2,40×` plus rapide que Rust stable, zéro `unsafe`)
- [x] **Angle mort #4 — OS I/O Disque sans `glibc` & LZ77** ([EX24](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX24%20-%20AM%20OS%20IO%20Disque%20&%20Compression%20LZ77.md)) : Rattle `13,38–20,19 ms` (`1,01–1,13×` vs Rust, `2,9 Mo` vs `4,5–4,8 Mo` RAM)
- [x] **Angle mort #5 — Empreinte `Max RSS`, Fragmentation & Latence `P99`** ([EX25](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX25%20-%20AM%20Memoire%20Max%20RSS%20&%20Latence%20P99.md)) : Mimalloc `1,31–1,41×` plus rapide (`7,48 ms` sur `i7 DDR5`), `P99 = 24,7 µs`
- [x] **Angle mort #6 — `Box<dyn Trait>`, Génériques *Swift-Style* & Rebuild** ([EX26](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX26%20-%20AM%20Polymorphisme%20dyn%20&%20Generiques.md)) : surcoût runtime `-25 %` mesuré face à la monomorphisation Rust, mais rebuild `unproved-o3` en `0,41 s`
- [x] **Angle mort #7 — Erreurs `Result`/`?` & Parseur Adversarial** ([EX27](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX27%20-%20AM%20Gestion%20Erreurs%20&%20Parseur%20Adversarial.md)) : Rattle `3,40–6,04 ms` (`1,15–1,22×` vs Rust, `> 100×` vs `try`/`except` Python)
- [x] **Angle mort #8 — Niches ML (GNN Creux CSR, MCMC & `INT4 Q4_0`)** ([EX28](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX28%20-%20AM%20ML%20GNN%20Creux%20MCMC%20&%20INT4.md)) : Rattle `4,51–5,24 ms` (`1,16–1,33×` vs Rust)

---

## 🗂️ Arborescence & Ressources du dépôt

```text
Deep-dives/
├── README.md                                            # Vue d'ensemble GitHub & Quickstart (ce fichier)
├── repro.py                                             # Point d'entrée unique (doctor, verify-refs, quick, run)
├── pyproject.toml                                       # Environnement Python épinglé (extras cpu, sys, gpu, charts)
├── uv.lock                                              # Lockfile multi-plateforme (uv)
├── .python-version                                      # Version Python de référence (3.14)
├── requirements/                                        # Fichiers pip épinglés par profil (cpu, sys, gpu-cu130, charts)
├── 00 - Dashboard Lab.md                                # Dashboard principal dans Obsidian
├── 00 - Projets.base                                    # Base Obsidian dynamique de tous les projets
├── 01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02.md  # Synthèse transversale LAB-01 → LAB-05 (6 220+ runs, 84 exos)
├── Assets/                                              # Visuels & graphes comparatifs (profil_forces_faiblesses_langages.png)
├── 90 - Templates/                                      # Modèles de projets et d'exercices
├── 99 - Docs/                                           # Guide d'organisation et conventions YAML
└── Projets/
    ├── 01 - Benchmark Python Rust Rattle/
    │   ├── 00 - Dashboard Projet.md                     # Tableau des 28 scores + graphique Mermaid
    │   ├── 01 - Exercices.base                          # Base Obsidian interactive (scores + Max RSS)
    │   ├── 02 - Installation Rattle (WSL2).md           # Guide complet de bootstrap Rattle
    │   ├── 03 - Analyse Rattle pour le Machine Learning.md
    │   ├── 04 - Cartographie des Secteurs & Angles Morts (20 Exercices).md
    │   ├── 05 - Synthese Globale LAB-01.md              # Rapport de synthèse complet
    │   ├── 06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H.md
    │   ├── Synthese - LAB-01 / LAB-01+ - i5... & i7...  # 4 fiches dédiées par machine
    │   ├── Exercices/                                   # 28 fiches individuelles (EX01 → EX28)
    │   ├── Resultats/                                   # JSON par machine + history/
    │   └── Scripts/                                     # Python, Python+, Rust, Rattle + runner
    ├── 02 - Benchmark GPU Python Rust/
    │   ├── 00 - Dashboard Projet.md                     # Tableau GPU (Kernel vs E2E) + graphique Mermaid
    │   ├── 01 - Exercices.base                          # Base Obsidian dynamique des exercices GPU
    │   ├── 02 - Cartographie & Protocole LAB-02.md      # 16 domaines GPU, 8 cas limites & protocole
    │   ├── 03 - Synthese Globale LAB-02.md              # Rapport de synthèse complet
    │   ├── Synthese - LAB-02 - i5... & i7...            # 2 fiches dédiées par machine (6 piles chacune)
    │   ├── Exercices/                                   # 16 fiches individuelles GPU (EX01 → EX16)
    │   ├── Resultats/                                   # JSON par machine + history/
    │   └── Scripts/                                     # rust_cpu, python_torch, python_triton, rust_cuda, rattle_cuda, rust_wgpu + runners
    ├── 03 - Benchmark Systemes Moteurs & Architectures Completes/
    │   ├── 00 - Dashboard Projet.md                     # Dashboard LAB-03 (4 pistes A/B/C/D, 16 exos)
    │   ├── 01 - Exercices.base                          # Base Obsidian dynamique par piste
    │   ├── 02 - Cartographie & Protocole LAB-03.md      # Sollicitation GPU/CPU, piles & métriques
    │   ├── 03 - Synthese Globale LAB-03.md              # Rapport de synthèse complet (16/16)
    │   ├── Synthese - LAB-03 - i5... & i7...            # 2 fiches dédiées par machine (incl. Rattle 16/16 & Dual-GPU Intel UHD)
    │   ├── Exercices/                                   # 16 fiches individuelles (EX01 → EX16)
    │   ├── Resultats/                                   # JSON par machine + history/
    │   └── Scripts/                                     # Pistes A, B (Rattle), C, D (CUDA + Rattle-CUDA + wgpu) + runners
    ├── 04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/
    │   ├── 00 - Dashboard Projet.md                     # Dashboard LAB-04 (8 familles, 24 architectures)
    │   ├── 01 - Exercices.base                          # Base Obsidian dynamique (MT, 1T, B=1 P99, RSS, Constellation)
    │   ├── 02 - Cartographie & Protocole LAB-04.md      # Protocole 1T+MT & catalogue des 24 architectures
    │   ├── 03 - Synthese Globale LAB-04 & Guide Constellation sLLM.md  # Analyse micro-architecturale & blueprint polyglotte
    │   ├── Synthese - LAB-04 - i5... & i7...            # 2 fiches dédiées par machine (24/24 proved-o3 chacune)
    │   ├── Assets/                                      # Visuels haute résolution (24 archis + Constellation EX24)
    │   ├── Exercices/                                   # 24 fiches individuelles (EX01 → EX24)
    │   ├── Resultats/                                   # JSON complets par machine (MT + 1T + par étage EX24)
    │   └── Scripts/                                     # python_plus, rust (AVX2+Rayon), rattle (proved-o3) + runner & charts
    ├── 05 - Exploration Rattle-CUDA/
    │   ├── 00 - Dashboard Projet.md                     # Dashboard LAB-05 (Phase 0 Voie A, J1, J2, J3)
    │   ├── 02 - Protocole & Verification Phase 0 - LAB-05.md  # Audit Go/No-Go V0.1→V0.4 & plan J1→J3
    │   ├── Synthese - LAB-05 - i5... & i7...            # 2 fiches dédiées par machine (100 % proved-o3, 3/3 rejets AnTT)
    │   ├── Resultats/                                   # results_lab05_i5...json, results_lab05_i7...json + latest_results.json
    │   └── Scripts/                                     # ptx/ (sm_86), rattle/ (rcuda_sys, J1-J3), rust_cuda/, runner
    └── 06 - Constellation sLLM Hybride Reelle/
        ├── 00 - Dashboard Projet.md                     # Dashboard LAB-06 & LAB-06+ (2/2 stations, 5 vrais modèles ~3,29 Go)
        ├── 02 - Protocole & Verification Phase 0 - LAB-06.md  # Protocole & audit Go/No-Go V0.1→V0.4 (2 stations)
        ├── 03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+).md
        ├── Synthese - LAB-06 - i5-10600KF + RTX 3070 + 32 Go DDR4.md  # Fiche Station 2 (WSL2, P4+ 2,00×, 2,79× > Gen3 Swap)
        ├── Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5.md  # Fiche Station 1 (Fedora 44, P4+ 23,6 req/s)
        ├── Assets/                                      # 10 graphiques haute résolution (i7, i5 & duel inter-machines)
        ├── Resultats/                                   # results_lab06_i5...json, results_lab06_i7...json + JSON par jalon
        └── Scripts/                                     # ptx/ (sm_86), rust_constellation/, rattle_constellation/, runner & charts
```

| Ressource | Rôle |
|---|---|
| [repro.py](repro.py) | Point d'entrée unique de reproduction (`doctor`, `verify-refs`, `quick`, `run <lab>`, sorties isolées `repro_runs/`) |
| [pyproject.toml](pyproject.toml) · [uv.lock](uv.lock) | Environnement Python épinglé par profils (`cpu`, `sys`, `gpu`, `charts`) + équivalents [requirements/](requirements/) |
| [01 - Synthèse Globale — LAB-01 → LAB-05](01%20-%20Synthese%20Globale%20-%20LAB-01%2C%20LAB-01%2B%20%26%20LAB-02.md) | Synthèse transversale consolidant `LAB-01` → `LAB-05` (`6` bancs × `2` machines = `12/12`, `6 220+` runs, `84` exos + `3` jalons `LAB-05`, graphe `9` axes) |
| [06 - Constellation sLLM Hybride Réelle (LAB-06)](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/00%20-%20Dashboard%20Projet.md) | Orchestrateur polyglotte (`Rust` + `Rattle proved-o3` + `Rattle-CUDA` + `wgpu`) sur **2 stations (`14/14`)**, 5 vrais modèles `~3,29 Go`, **`P4+` Maître Rattle (`16,0` / `23,6 req/s`, `2,00×` / `+28 %` vs `P1`, `2,79×` / `2,02×` > Swap)**, `3/3` `AnTT` ([Fiche i5](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i7-13700H%20+%20RTX%20A1000%20+%20Intel%20UHD%20+%2032%20Go%20DDR5.md) · [Blueprint v1](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/03%20-%20Blueprint%20Constellation%20Scientifique%20v1%20%28Synthese%20LAB-04%20+%20LAB-05%20+%20LAB-06+%29.md)) |
| [05 - Exploration Rattle-CUDA (LAB-05)](Projets/05%20-%20Exploration%20Rattle-CUDA/00%20-%20Dashboard%20Projet.md) | Portage GPU Driver API (`Voie A`, `100 % proved-o3`), duel hôte pur `J1`/`J2` et preuve formelle Host↔GPU `J3` sur **2 machines** ([Fiche i5](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)) |
| [00 - Dashboard Lab.md](00%20-%20Dashboard%20Lab.md) | Version Obsidian du Dashboard général |
| [00 - Projets.base](00%20-%20Projets.base) | Base de données interactive Obsidian de tous les projets |
| [Guide - Organisation du Lab.md](99%20-%20Docs/Guide%20-%20Organisation%20du%20Lab.md) | Conventions de nommage, statuts, propriétés YAML et workflow |
| [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) | Modèle prêt à l'emploi pour démarrer un nouveau projet |
| [Template - Exercice Benchmark.md](90%20-%20Templates/Template%20-%20Exercice%20Benchmark.md) | Modèle prêt à l'emploi pour documenter un exercice de benchmark |

---

## 🎨 Légende des couleurs du Graphe Obsidian

Pour les utilisateurs ouvrant ce dépôt comme vault Obsidian, les **21 catégories** ci-dessous sont préconfigurées dans `.obsidian/graph.json` :

| Couleur | Code Hex | Catégorie de document / exercice | Tag Graphe | Scope |
|---|---|---|---|---|
| 🟡 **Or** | `#EAB308` | **Dashboards & Pilotage** | `#cat/dashboard` | Dashboards Lab & Projets (`LAB-01` → `LAB-05`) |
| 🩷 **Rose Magenta** | `#EC4899` | **Analyses & Cartographies** | `#cat/analyse` | Synthèses globales & fiches machine (`LAB-01` → `LAB-05`) |
| 🩵 **Cyan** | `#06B6D4` | **Guides & Documentation** | `#cat/documentation` | Guides, protocoles (`LAB-05` Phase 0), scripts, conventions, README |
| 🩶 **Gris Ardoise** | `#94A3B8` | **Templates & Modèles** | `#cat/template` | Modèles dans `90 - Templates/` |
| 🔵 **Bleu Roi** | `#3B82F6` | **Exercices S1 — Fondamentaux / Roofline** | `#exo/s1-fondamentaux` | `LAB-01` (`EX01`–`EX05`) · `LAB-02` (`EX01`–`EX04`) |
| 🟠 **Orange Vif** | `#F97316` | **Exercices S2 — Complexes & Physique** | `#exo/s2-complexes` | `LAB-01` (`EX06`–`EX10`) · `LAB-02` (`EX05`–`EX08`) |
| 🟢 **Vert Émeraude** | `#22C55E` | **Exercices S3 — Machine Learning & DL** | `#exo/s3-ml` | `LAB-01` (`EX11`–`EX15`) · `LAB-02` (`EX09`–`EX12`) |
| 🟣 **Violet Améthyste** | `#A855F7` | **Exercices S4 — ML Avancé** | `#exo/s4-ml-avance` | `LAB-01` (`EX16`–`EX20`) |
| 🔴 **Rouge Carmin** | `#EF4444` | **Exercices Angles Morts (CPU & GPU)** | `#exo/s5-angles-morts` | `LAB-01` (`EX21`–`EX28`) · `LAB-02` (`EX13`–`EX16`) |
| 🟦 **Indigo** | `#6366F1` | **LAB-03 Piste A — Compilation DL & CUDA Graphs** | `#exo/lab03-piste-a` | `LAB-03` (`EX01`–`EX04`, GPU) |
| 🟩 **Turquoise** | `#14B8A6` | **LAB-03 Piste B — Systèmes, Réseau & `io_uring`** | `#exo/lab03-piste-b` | `LAB-03` (`EX05`–`EX08`, CPU/OS) |
| 🍐 **Vert Lime** | `#84CC16` | **LAB-03 Piste C — Inférence LLM Bout-en-Bout** | `#exo/lab03-piste-c` | `LAB-03` (`EX09`–`EX12`, GPU+CPU) |
| 🟪 **Fuchsia** | `#D946EF` | **LAB-03 Piste D — Rendu 3D & Simulation Physique** | `#exo/lab03-piste-d` | `LAB-03` (`EX13`–`EX16`, Hybride CPU+GPU) |
| 🩵 **Bleu Ciel** | `#0EA5E9` | **LAB-04 F1 — Denses & Représentations** | `#exo/lab04-f1-dense` | `LAB-04` (`EX01`–`EX04`) |
| 🟧 **Ambre** | `#FB923C` | **LAB-04 F2 — Convolutions & Spatial** | `#exo/lab04-f2-conv` | `LAB-04` (`EX05`–`EX07`) |
| 🟩 **Émeraude** | `#10B981` | **LAB-04 F3 — Récurrents & État `O(1)`** | `#exo/lab04-f3-recurrent` | `LAB-04` (`EX08`–`EX10`) |
| 🌊 **Sarcelle** | `#2DD4BF` | **LAB-04 F4 — State Space & FFT** | `#exo/lab04-f4-ssm` | `LAB-04` (`EX11`–`EX12`) |
| 🟣 **Violet** | `#8B5CF6` | **LAB-04 F5 — Transformers & MoE** | `#exo/lab04-f5-transformer` | `LAB-04` (`EX13`–`EX16`) |
| 🌺 **Rose Vif** | `#F43F5E` | **LAB-04 F6 — Graphes (GNN / GAT)** | `#exo/lab04-f6-graph` | `LAB-04` (`EX17`–`EX18`) |
| 🟡 **Jaune Solaire** | `#FACC15` | **LAB-04 F7 — Edge, Quantifié & Spécialisés** | `#exo/lab04-f7-edge` | `LAB-04` (`EX19`–`EX23`) |
| 🌸 **Orchidée** | `#E879F9` | **LAB-04 F8 — Intégrateur Constellation sLLM** | `#exo/lab04-f8-constellation` | `LAB-04` (`EX24`) |

---

## 📝 Journal d'activité du Lab

| Date | Projet | Événement |
|---|---|---|
| 2026-12-22 | **Lab** | Initialisation de l'architecture du vault Obsidian (`Dashboard`, `Bases`, `Templates`, `Docs`) |
| 2026-12-22 | **LAB-01** | Création du projet [Benchmark Python vs Rust vs Rattle](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) (5 exercices, 3 langages, runner automatisé) |
| 2026-12-22 | **LAB-01** | Première campagne mesurée (Python 3.13 vs Rust 1.94 `-O3`) : **5/5 checksums identiques**, accélération géométrique moyenne **63,7×** |
| 2026-12-22 | **LAB-01** | Bootstrap complet de **Rattle** sous WSL2 `Ubuntu-26.04` (Stages 0→5 en 5h45, SHA256 `f33002fb...`) + Séries 1 & 2 validées (`30/30` checksums) |
| 2026-12-23 | **LAB-01** | Séries 3, 4 (ML & ML Avancé) et 5 (8 Angles Morts) portant le banc à **28 exercices `proved-o3`** (`504` runs, `84/84` checksums, **Rattle `16 – 12` Rust**, `2,45 Mo` RAM) + [Synthèse Globale LAB-01](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) |
| 2026-12-24 | **LAB-01+** | Finalisation des **28/28 scripts `Python+`** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) et campagne `i7-13700H` (`Python / Python+ / Rust`) — [Analyse complète](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/06%20-%20Analyse%20Python%2B%20%28NumPy%20SciPy%20Numba%29%20-%20Campagne%20i7-13700H.md) |
| 2026-12-24 | **LAB-02** | Création & exécution complète de [LAB-02 — Benchmark GPU](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/00%20-%20Dashboard%20Projet.md) sur `RTX A1000 6GB` + `Intel UHD` (`16/16` ✅, `560` runs, **Rust CUDA `8` · Triton `5` · wgpu `2` · PyTorch `1`**) |
| 2026-12-25 | **LAB-01+** | Campagne finale **4 colonnes** (`Python`, `Python+`, `Rust`, `Rattle proved-o3`) sur `i5-10600KF` WSL2 (`672` runs, `112/112` ✅ : **Rattle `12` · `Python+` `10` · Rust `6`**) |
| 2026-12-25–26 | **LAB-03** | Implémentation & exécution complète des **4 pistes A/B/C/D** sur `i5-10600KF + RTX 3070` + Windows Vulkan `wgpu` (`16/16` ✅, `104` configs : **Rust `13/16`**, `2 820 FPS`, `250 MPart/s`, `2 089 tok/s`, Rattle `7 735 Mo/s` & `0,19 KiB/conn`) |
| 2026-12-27 | **LAB-02 & Lab** | Exécution complète de **LAB-02** sur `i5-10600KF + RTX 3070` (`418 GB/s`, `16/16` ✅) + création des `8` fiches de synthèse dédiées par machine |
| 2026-12-28 | **LAB-01, 01+ & LAB-03 (`i7-13700H`)** | Bootstrap **Rattle** sur Fedora 44 (`2h17`, SHA256 `f33002fb...` bit-à-bit identique) + **campagne 4 colonnes `LAB-01/01+`** (`112/112` ✅ : `Rattle 14–14 Rust`, `Py+ 16 / Rt 7 / Rs 5`) + **exécution complète `LAB-03`** (`16/16` ✅, `104` configs + `4/4` Dual-GPU `Intel UHD` : `io_uring 150,8k/297,2k IOPS`, Rattle **`11 850 Mo/s`**, `tokio 607k RPS`, `sendfile 20,49 GB/s`, `Q4_0+Spec 16,98 tok/J`, `Intel UHD` bat `Triton` sur `RTX A1000` sur `3/4` exos Piste D) — **matrice `4 Labs × 2 Machines` complète à `8/8` (`100 %`)** ! |
| 2026-12-29 | **LAB-04** | Création, implémentation (`72` implémentations *from scratch* en `Python+`, `Rust AVX2+Rayon` et `Rattle proved-o3`) et exécution complète de [LAB-04 — Architectures Réseaux de Neurones & Constellation sLLM](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/00%20-%20Dashboard%20Projet.md) (**24 architectures en 8 familles**, **`24/24` prouvées `proved-o3` & validées** en `MT 8T` + `1T`) : **Rust `10` · `Python+` `8` · Rattle `6`**, temps cumulé **`8,41 s` Rattle** vs `14,29 s` `Py+`, `Max RSS` **`15,4 Mo`** vs `177,4 Mo`, **`EX24` Constellation sLLM** (`Rust 62,2 ms` / `Rattle 74,5 ms` vs `Py+ 460,9 ms`, hybride **`33,2 ms`**) + [Guide Constellation sLLM](Projets/04%20-%20Benchmark%20Architectures%20Reseaux%20de%20Neurones%20&%20Constellation%20sLLM/03%20-%20Synthese%20Globale%20LAB-04%20&%20Guide%20Constellation%20sLLM.md) |
| 2026-12-29 | **LAB-05** | Création, audit **Phase 0 (`4/4` → Voie A directe)** et exécution complète de [LAB-05 — Exploration Rattle-CUDA](Projets/05%20-%20Exploration%20Rattle-CUDA/00%20-%20Dashboard%20Projet.md) (`RTX 3070` WSL2, **`100 % proved-o3`** avec `axioms = ["rcuda_sys"]`) : `J1` bit-exact (`TTFK 200,0 ms`, `Max RSS 1,89 → 114,1 Mo`, **`-32,2 Mo`** vs Rust), `J2` mêmes `.ptx` (`EX02 cuGraph 1 014,7 ns/node` & `P99 10,18 ms`, `EX10 2 087,1 tok/s`, `EX11 Q4_0+cuGraph 736,4 tok/s` pour `105,0 Mo` RAM), et `J3` (`DeviceBuf<T>` prouvé + **`3/3` tests négatifs rejetés à la compilation**) → [Synthèse LAB-05](Projets/05%20-%20Exploration%20Rattle-CUDA/Synthese%20-%20LAB-05%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) |
| 2026-12-29 | **LAB-02 & LAB-03 (`Rattle-CUDA`)** | **Relance intégrale des `28` exercices GPU où Rattle était disqualifié** (`16/16` `LAB-02` + `12/12` GPU / `25` modes `LAB-03`) avec **`rcuda_sys` Driver+cuBLAS** et **`.ptx` AOT `sm_86`**, **`28/28` binaires prouvés `proved-o3`** (`41/41` configs validées sur `RTX 3070`) : en **`LAB-02`**, `Rattle-CUDA` termine **#1 GM Kernel (`37,80×`)**, **#1 GM E2E (`5,78×`)**, **#1 cumul E2E (`621,3 ms`)** et **#1 RSS GPU Linux (`159,1 Mo`)** (`EX13` **`2,84×`** > `Rust/CUDA`) ; en **`LAB-03`**, **`Rattle` couvre `16/16` exos** (`EX03` **#1 `73,6 ms`**, `EX02` direct **`1,80×`**, `EX04` `3/4` modes, `EX14` `+4,1 %`, `EX15` `P99 0,420 ms`, `EX12` SHA-256 bit-exact, `-48` à `-326 Mo` RAM sur `25/25` modes) |
| 2026-12-29 | **Lab (Reproduction)** | Ajout de la **voie de reproduction rapide** : environnement Python épinglé ([`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements/`](requirements/) par profils `cpu`/`sys`/`gpu`/`charts`) et point d'entrée unique [`repro.py`](repro.py) (`doctor`, `verify-refs`, `quick`, `run <lab>` non destructifs dans `repro_runs/` avec comparaison automatique aux checksums de référence) |
| 2026-12-31 | **LAB-02, 03, 04 & 05 (`i7-13700H + RTX A1000`, Fedora 44 natif)** | **Complétion à `12/12` (`100 %`) de la matrice `6 Labs × 2 Machines`** et **`84/84` exercices validés en `Rattle/Rattle-CUDA proved-o3` sur les 2 machines** : **`LAB-05`** (`TTFK 105,6 ms` **`-15,4 %`** vs Rust, taxe FFI `EX02` ramenée à **`+0,7 ns/call`** sans WDDM, `EX11 399,1 tok/s` / `13,28 tok/J`, `-34,0 Mo` RAM, `3/3` rejets `AnTT`), **`LAB-04`** (`24/24 proved-o3`, `864` runs : **Rust `12` · `Py+` `8` · Rattle `4`**, `EX24` `34,7 ms` Rust / `41,9 ms` Rattle `P99 1 103 µs` / hybride **`16,77 ms`**), **`LAB-02` `Rattle-CUDA` `16/16`** (**#1 partout** : `7` K / `6` E2E, `GM 8,37×` / `2,94×`, `EX14 6,29 ms` / `21,33 GB/s`, `-43` à `-211 Mo` RAM) et **`LAB-03` `Rattle-CUDA` `12/12` GPU / `25` modes** (`133` configs : **Rust `8/16` · Rattle `5/16` · Triton `2/16` · `torch.compile` `1/16`**, `EX11 556,1 tok/s` / `17,06 tok/J`, `EX12 174,2 tok/s`, `EX13 150,5 MRays/s`, `EX15 P50 0,948 ms`, `-45` à `-320 Mo` RAM) |
| 2026-12-31 | **LAB-06 (`i7-13700H + Intel UHD + RTX A1000 6GB`)** | Création, implémentation *from scratch* et exécution complète de [LAB-06 — Constellation sLLM Hybride Réelle](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/00%20-%20Dashboard%20Projet.md) (`Phase 0 4/4` → `J1`–`J4` + `LAB-06+` Points 1–4, **`5` vrais modèles ouverts `~3,29 Go`**) : **`P4+` Maître `Rattle proved-o3`** atteint **`23,61 req/s`** (`+28,2 %` vs `P1`, `-60,4 %` P99), **`Mamba Rattle 1T×8 = 198,4 tok/s`** (`1,54×` > RTX), **`P4+ 2,02×` > `PCIe Swap`**, `SHM+futex 0 %` CPU idle, `3/3` rejets `AnTT` + [Blueprint Constellation Scientifique v1](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/03%20-%20Blueprint%20Constellation%20Scientifique%20v1%20%28Synthese%20LAB-04%20+%20LAB-05%20+%20LAB-06+%29.md) |
| 2027-01-01 | **LAB-06 & LAB-06+ (`i5-10600KF + RTX 3070 8GB`, WSL2)** | **Complétion à `14 / 14` (`100 %`) de la matrice `7 Labs × 2 Machines` !** Portage iGPU-optionnel (CPU `KF`) et exécution intégrale `Phase 0` → `J4` + `LAB-06+` Points 1–4 (`9/9` fichiers modèles SHA-256 bit-exact, `7/7` binaires `Rattle proved-o3` + **`3/3` rejets `AnTT`**) : **`Qwen2.5-Coder-1.5B` `117,9 tok/s` (`2,20×` > `RTX A1000`)**, **`Qwen2.5-0.5B` `168,2` / `161,6 tok/s` (`196` pic, `477 Mo` RSS)**, `Warm mmap 133,6×` > `read()`, `FFI`/`SHM` (`0,50 µs`) immunisées contre WSL2 (vs `5×`–`9×` `UDS`/`gRPC`), effondrement `P4` Rayon sur DDR4 (`4,02 req/s`) **spectaculairement renversé par `P4+` Maître `Rattle proved-o3` (`16,04 req/s` à `N=64` = `2,00×` vs `P1`, zéro mur thermique !)**, `Mamba Rattle 1T×8` `74,9 tok/s` (`7,75×` > Rayon, `1,25×` > RTX WSL2), **`P4+ 2,79×` > `PCIe Gen3 Swap`** (`15,18` vs `5,45 req/s`) + 4 nouveaux graphiques `Assets/` → [Synthèse LAB-06 `i5 + RTX 3070`](Projets/06%20-%20Constellation%20sLLM%20Hybride%20Reelle/Synthese%20-%20LAB-06%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) |
