# 🧪 Deep-dives — Dashboard Général du Lab

> **Technical & scientific exploration lab** : benchmarks reproductibles, prototypes, études empiriques et *deep dives* techniques.  
> Ce dépôt est également un **vault Obsidian** prêt à l'emploi (ouvrez simplement la racine `Deep-dives/` dans Obsidian pour profiter des vues dynamiques `.base`, du graphe coloré par catégorie et du [Dashboard Obsidian](00%20-%20Dashboard%20Lab.md)).

> [!NOTE]
> Ce `README.md` reflète le [Dashboard Général du Lab](00%20-%20Dashboard%20Lab.md) dans un format 100 % compatible GitHub afin d'offrir une vue d'ensemble immédiate de l'état des projets et des résultats clés sans avoir à parcourir chaque dossier.

> [!TIP]
> **🌐 Synthèse Globale Transversale (`LAB-01`, `LAB-01+`, `LAB-02` & `LAB-03` — `8 / 8` campagnes terminées)** : consultez [**01 - Synthèse Globale — LAB-01 → LAB-03 (CPU · OS · GPU · Moteurs)**](01%20-%20Synthese%20Globale%20-%20LAB-01%2C%20LAB-01%2B%20%26%20LAB-02.md) — bilan consolidé des **`3 900+` runs sur 2 machines**, **`60` exercices uniques**, **`8` familles de piles**, **`100 %` validés**, avec le **graphe comparatif des forces & faiblesses par langage**, les 7 lois transversales et la matrice de décision unifiée.

---

## 🖥️ Fiches de Synthèse par Machine (`4` Labs × `2` Machines — `8 / 8` 🟢)

| Lab | 🖥️ `i5-10600KF + RTX 3070 + 32 Go DDR4` *(WSL2 + Win Vulkan)* | 💻 `i7-13700H + RTX A1000 + 32 Go DDR5` *(Fedora 44 natif + Dual-GPU UHD)* |
|---|---|---|
| **LAB-01** (`28` exos CPU & Preuve) | 🟢 [Fiche i5 + RTX 3070](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`Rattle 16–12 Rust`, `2,45 Mo`) | 🟢 [Fiche i7 + RTX A1000](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`Rattle 14–14 Rust`, `2,43 Mo`, `28/28 proved-o3`) |
| **LAB-01+** (`28` exos 4 col.) | 🟢 [Fiche i5 + RTX 3070](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`4` col. : `Rattle 12 · Py+ 10 · Rust 6`) | 🟢 [Fiche i7 + RTX A1000](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Synthese%20-%20LAB-01+%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`4` col. : `Py+ 16 · Rattle 7 · Rust 5`, `112/112` ✅) |
| **LAB-02** (`16` exos GPU) | 🟢 [Fiche i5 + RTX 3070](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`16/16` ✅ · `418 GB/s` · `CUDA 7 / wgpu 5 / Tr 2 / PT 2`) | 🟢 [Fiche i7 + RTX A1000](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`16/16` ✅ · Dual-GPU UHD · `CUDA 8 / Tr 5 / wgpu 2 / PT 1`) |
| **LAB-03** (`16` exos Systèmes & Moteurs) | 🟢 [Fiche i5 + RTX 3070](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) (`16/16` ✅ · `104` configs · `Rust 13/16`) | 🟢 [Fiche i7 + RTX A1000](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md) (`16/16` ✅ · `108` configs · `Rust 12/16` · Dual-GPU UHD `4/4`) |

---

## 📊 Vue globale de tous les projets

| ID | Projet | Statut | Priorité | Avancement | Catégorie | Résumé & Accès rapides |
|---|---|---|---|---:|---|---|
| **LAB-01** | [**01 - Benchmark Python vs Rust vs Rattle**](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) | 🟢 Terminé | Haute | `100 %` | `benchmark` | **28 exercices** exécutés sur **2 machines** (`28/28` binaires `proved-o3` identiques bit-à-bit, `168/168` checksums) : `i5` **Rattle `16–12` Rust** · `i7` **Rattle `14–14` Rust** (`2,43–2,45 Mo` RAM). → [Synthèse Globale](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) · [Analyse ML](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/03%20-%20Analyse%20Rattle%20pour%20le%20Machine%20Learning.md) |
| **LAB-01+** | **Variante `Python+` (NumPy / SciPy / Numba)** *(extension LAB-01)* | 🟢 Terminé | Haute | `100 %` | `benchmark` | **Campagnes complètes 4 colonnes** (`1 344` runs, `224/224` checksums) : `i5` (**Rattle `12` · `Py+` `10` · Rust `6`**) & `i7` (**`Py+` `16` · Rattle `7` · Rust `5`**, mais `wall` `9,43 s` vs `0,63 s` Rust / `0,64 s` Rattle). → [Analyse Python+](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/06%20-%20Analyse%20Python%2B%20%28NumPy%20SciPy%20Numba%29%20-%20Campagne%20i7-13700H.md) · [Protocole](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/python_plus/PROTOCOLE.md) |
| **LAB-02** | [**02 - Benchmark GPU Python vs Rust**](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/00%20-%20Dashboard%20Projet.md) *(PyTorch / Triton / CUDA / wgpu)* | 🟢 Terminé | Haute | `100 %` | `gpu` | **16 exercices (4 séries + 4 Angles Morts GPU)** exécutés sur **2 machines** (`RTX 3070 8 Go` `418 GB/s` : `CUDA 7 / wgpu 5 / Triton 2 / PyTorch 2` + `RTX A1000 6 Go` & `Intel UHD` : `CUDA 8 / Triton 5 / wgpu 2 / PyTorch 1`, `160/160` validations). → [Synthèse Globale](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/03%20-%20Synthese%20Globale%20LAB-02.md) |
| **LAB-03** | [**03 - Benchmark Systèmes, Moteurs & Architectures Complètes**](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/00%20-%20Dashboard%20Projet.md) *(DL, OS/IO, LLM, 3D & Physique)* | 🟢 Terminé | Haute | `100 %` | `systemes-moteurs` | **16 exercices en 4 pistes** exécutés sur **2 machines** (`212` configs validées `100 %`) : `i5+3070` (**Rust `13/16`**, `2 820 FPS`, `250 MPart/s`, `2 089 tok/s`) & `i7+A1000+UHD` (**Rust `12/16`**, `io_uring 150,8k/297,2k IOPS`, **Rattle `11 850 Mo/s`**, `tokio 607k RPS`, `Q4_0+Spec 16,98 tok/J`, `Intel UHD` bat `Triton` sur `RTX A1000` sur `3/4` exos Piste D). → [Synthèse Globale](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/03%20-%20Synthese%20Globale%20LAB-03.md) |

*(Dans Obsidian, la base interactive [00 - Projets.base](00%20-%20Projets.base) génère automatiquement les onglets filtrés `Vue globale`, `En cours`, `À faire`, `Terminés`, `En pause & Archivés`.)*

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
*(Aucun projet en cours — les 4 campagnes `LAB-01`, `LAB-01+`, `LAB-02` et `LAB-03` sont terminées à `100 %` sur les 2 machines.)*

### 🟡 À faire
- *(Pour ajouter un nouveau projet, utiliser [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) dans `Projets/`.)*

### 🟢 Terminés / Traités
- **LAB-03** — [03 - Benchmark Systèmes, Moteurs & Architectures Complètes](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — 16 exercices en 4 pistes, `212` configs validées `100 %`) :
  - **Rapports** : [03 - Synthèse Globale LAB-03](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/03%20-%20Synthese%20Globale%20LAB-03.md) · [Fiche i5 + RTX 3070](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7 + RTX A1000](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Synthese%20-%20LAB-03%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)
  - **Données & Runner** : [results_i5_10600kf_rtx_3070.json](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Resultats/results_i5_10600kf_rtx_3070.json) · [results_i7_13700h_rtx_a1000.json](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Resultats/results_i7_13700h_rtx_a1000.json) · [run_lab03_benchmarks.py](Projets/03%20-%20Benchmark%20Systemes%20Moteurs%20&%20Architectures%20Completes/Scripts/run_lab03_benchmarks.py)
- **LAB-02** — [02 - Benchmark GPU Python vs Rust](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/00%20-%20Dashboard%20Projet.md) (`100 %` sur **2 machines** — 16 exercices, `1 040` runs, `160/160` validés + Dual-GPU `Intel UHD`) :
  - **Rapports** : [03 - Synthèse Globale LAB-02](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/03%20-%20Synthese%20Globale%20LAB-02.md) · [Fiche i5 + RTX 3070](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i5-10600KF%20+%20RTX%203070%20+%2032%20Go%20DDR4.md) · [Fiche i7 + RTX A1000](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Synthese%20-%20LAB-02%20-%20i7-13700H%20+%20RTX%20A1000%20+%2032%20Go%20DDR5.md)
  - **Données & Runner** : [results_i5_10600kf_rtx_3070.json](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Resultats/results_i5_10600kf_rtx_3070.json) · [results_i7_13700h_rtx_a1000.json](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Resultats/results_i7_13700h_rtx_a1000.json) · [run_gpu_benchmarks.py](Projets/02%20-%20Benchmark%20GPU%20Python%20Rust/Scripts/run_gpu_benchmarks.py)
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
├── README.md                                            # Vue d'ensemble GitHub (ce fichier)
├── 00 - Dashboard Lab.md                                # Dashboard principal dans Obsidian
├── 00 - Projets.base                                    # Base Obsidian dynamique de tous les projets
├── 01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02.md  # Synthèse transversale 4 Labs × 2 Machines (3 900+ runs)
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
    │   ├── Synthese - LAB-02 - i5... & i7...            # 2 fiches dédiées par machine
    │   ├── Exercices/                                   # 16 fiches individuelles GPU (EX01 → EX16)
    │   ├── Resultats/                                   # JSON par machine + history/
    │   └── Scripts/                                     # rust_cpu, python_torch, python_triton, rust_cuda, rust_wgpu + runner
    └── 03 - Benchmark Systemes Moteurs & Architectures Completes/
        ├── 00 - Dashboard Projet.md                     # Dashboard LAB-03 (4 pistes A/B/C/D, 16 exos)
        ├── 01 - Exercices.base                          # Base Obsidian dynamique par piste
        ├── 02 - Cartographie & Protocole LAB-03.md      # Sollicitation GPU/CPU, piles & métriques
        ├── 03 - Synthese Globale LAB-03.md              # Rapport de synthèse complet (16/16)
        ├── Synthese - LAB-03 - i5... & i7...            # 2 fiches dédiées par machine (incl. Dual-GPU Intel UHD)
        ├── Exercices/                                   # 16 fiches individuelles (EX01 → EX16)
        ├── Resultats/                                   # JSON par machine + history/
        └── Scripts/                                     # Pistes A, B (incl. Rattle), C, D (CUDA + wgpu) + runner
```

| Ressource | Rôle |
|---|---|
| [01 - Synthèse Globale — LAB-01 → LAB-03](01%20-%20Synthese%20Globale%20-%20LAB-01%2C%20LAB-01%2B%20%26%20LAB-02.md) | Synthèse transversale consolidant les `8 / 8` campagnes (`3 900+` runs, `60` exos × `2` machines, `8` familles de piles) |
| [00 - Dashboard Lab.md](00%20-%20Dashboard%20Lab.md) | Version Obsidian du Dashboard général |
| [00 - Projets.base](00%20-%20Projets.base) | Base de données interactive Obsidian de tous les projets |
| [Guide - Organisation du Lab.md](99%20-%20Docs/Guide%20-%20Organisation%20du%20Lab.md) | Conventions de nommage, statuts, propriétés YAML et workflow |
| [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) | Modèle prêt à l'emploi pour démarrer un nouveau projet |
| [Template - Exercice Benchmark.md](90%20-%20Templates/Template%20-%20Exercice%20Benchmark.md) | Modèle prêt à l'emploi pour documenter un exercice de benchmark |

---

## 🎨 Légende des couleurs du Graphe Obsidian

Pour les utilisateurs ouvrant ce dépôt comme vault Obsidian, les **13 catégories** ci-dessous sont préconfigurées dans `.obsidian/graph.json` :

| Couleur | Code Hex | Catégorie de document / exercice | Tag Graphe | Scope |
|---|---|---|---|---|
| 🟡 **Or** | `#EAB308` | **Dashboards & Pilotage** | `#cat/dashboard` | Dashboards Lab & Projets |
| 🩷 **Rose Magenta** | `#EC4899` | **Analyses & Cartographies** | `#cat/analyse` | Synthèses & cartographies transversales |
| 🩵 **Cyan** | `#06B6D4` | **Guides & Documentation** | `#cat/documentation` | Guides, scripts, conventions, README |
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
