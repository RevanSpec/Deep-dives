# 🧪 Deep-dives — Dashboard Général du Lab

> **Technical & scientific exploration lab** : benchmarks reproductibles, prototypes, études empiriques et *deep dives* techniques.  
> Ce dépôt est également un **vault Obsidian** prêt à l'emploi (ouvrez simplement la racine `Deep-dives/` dans Obsidian pour profiter des vues dynamiques `.base`, du graphe coloré par catégorie et du [Dashboard Obsidian](00%20-%20Dashboard%20Lab.md)).

> [!NOTE]
> Ce `README.md` reflète le [Dashboard Général du Lab](00%20-%20Dashboard%20Lab.md) dans un format 100 % compatible GitHub afin d'offrir une vue d'ensemble immédiate de l'état des projets et des résultats clés sans avoir à parcourir chaque dossier.

---

## 📊 Vue globale de tous les projets

| ID | Projet | Statut | Priorité | Avancement | Catégorie | Résumé & Accès rapides |
|---|---|---|---|---:|---|---|
| **LAB-01** | [**01 - Benchmark Python vs Rust vs Rattle**](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) | 🟢 Terminé | Haute | `100 %` | `benchmark` | **28 exercices** (Fondamentaux + Cas limites + 11 algos ML + 8 Angles Morts) · `504` runs · `84/84` checksums · Rattle `proved-o3` **`16 – 12`** Rust `-O3 LTO`. → [Synthèse Globale](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) · [Analyse ML](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/03%20-%20Analyse%20Rattle%20pour%20le%20Machine%20Learning.md) · [Cartographie](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/04%20-%20Cartographie%20des%20Secteurs%20&%20Angles%20Morts%20%2820%20Exercices%29.md) |
| **LAB-01+** | **Variante `Python+` (NumPy / SciPy / Numba)** *(extension LAB-01)* | 🔵 En préparation | Haute | `10 %` | `benchmark` | Ajout d'une 4e colonne **Python+ haute performance** sur les 28 exercices avec checksums strictement identiques ([Protocole](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/python_plus/PROTOCOLE.md)). |
| **LAB-02** | **Calcul sur GPU** *(CUDA / Triton / wgpu)* | 🟡 À faire | Moyenne | `0 %` | `gpu` | Comparatif calcul accéléré GPU (hors périmètre CPU Linux x86-64 actuel de Rattle). |

*(Dans Obsidian, la base interactive [00 - Projets.base](00%20-%20Projets.base) génère automatiquement les onglets filtrés `Vue globale`, `En cours`, `À faire`, `Terminés`, `En pause & Archivés`.)*

---

## 🏆 Aperçu rapide — Résultats clés de LAB-01 (`EX01` → `EX28`)

> [!IMPORTANT]
> **Environnement de référence** : WSL2 `Ubuntu-26.04` (`Linux x86_64`, `Intel Core i5-10600KF @ 4.10GHz`) · **Python `3.14.4`** vs **Rust `1.100.1` (`-O3 fat-LTO`)** vs **Rattle (`proved-o3`, formellement prouvé par AnTT jusqu'aux octets x86-64)**.  
> **Protocole** : `5` runs mesurés + `1` warmup (`504` exécutions) · **`84/84` checksums identiques** · **`28/28` binaires Rattle prouvés**.

| Série | Exercices | Victoires (Rattle / Rust / Py) | GM Rust vs Py | GM Rattle vs Py | Ratio Rattle vs Rust | Max RSS moy. (Py / Rs / Rt) |
|---|---:|---:|---:|---:|---:|---:|
| 🔵 **S1 — Fondamentaux** (`EX01`–`EX05`) | 5 | 2 / 3 / 0 | 52,0× | **52,9×** | **1,02×** | 17,57 / 4,33 / **2,42 Mo** |
| 🟠 **S2 — Complexes & Cas limites** (`EX06`–`EX10`) | 5 | **3** / 2 / 0 | 25,9× | 25,9× | **1,00×** | 13,40 / 2,86 / **1,08 Mo** |
| 🟢 **S3 — ML Classique & DL** (`EX11`–`EX15`) | 5 | **3** / 2 / 0 | 102,6× | **105,9×** | **1,03×** | 14,18 / 3,19 / **1,39 Mo** |
| 🟣 **S4 — ML Avancé & INT8** (`EX16`–`EX20`) | 5 | **3** / 2 / 0 | **66,6×** | 62,7× | 0,94× | 14,26 / 3,21 / **1,04 Mo** |
| 🔴 **S5 — 8 Angles Morts** (`EX21`–`EX28`) | 8 | **5** / 3 / 0 | 72,6× | **90,7×** | **1,25×** | 20,24 / 6,01 / **4,87 Mo** |
| *Sous-total ML (`EX11`–`EX20`, `EX28`)* | *11* | ***7** / 4 / 0* | *82,2×* | ***83,2×*** | ***1,01×*** | *14,46 / 3,31 / **1,25 Mo*** |
| **TOTAL GLOBAL (`EX01`–`EX28`)** | **28** | **16 / 12 / 0** | **59,6×** | **63,4×** | **1,06×** | **16,39 / 4,15 / 2,45 Mo** |

- **Temps cumulé de calcul pur (somme des 28 médianes)** : Python **`49,07 s`** · Rust **`823,0 ms`** · Rattle **`805,7 ms`** (`60,9×` vs Python).
- **Démarrage médian hors calcul** : Python **`65,6 ms`** · Rust **`1,09 ms`** · Rattle **`0,84 ms`**.
- **Empreinte RAM pic (`Max RSS` isolée)** : Rattle descend à **`0,38 Mo`** sans `glibc` sur 7 exercices (`EX04`, `EX06`, `EX07`, `EX08`, `EX10`, `EX21`, `EX26`) contre **`46,07 Mo`** de pic Python sur les 20 000 coroutines `asyncio` d'`EX22`.

---

## 🚦 Suivi détaillé par statut

### 🔵 En cours
- **Extension `LAB-01` — Variante `Python+` (NumPy / SciPy / Numba)** : environnement WSL2 installé (`NumPy 2.5.5`, `SciPy 1.18.1`, `Numba 0.68.1`), [protocole](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/python_plus/PROTOCOLE.md) et premier exercice (`EX01`) initialisés.

### 🟡 À faire
- Finaliser les 28 scripts `Python+` et lancer la campagne à 4 colonnes (`Python pur`, `Python+`, `Rust`, `Rattle`).
- **LAB-02** — Calcul GPU (`CUDA` / `Triton` / `wgpu`).
- *(Pour ajouter un nouveau projet, utiliser [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) dans `Projets/`.)*

### 🟢 Terminés / Traités
- **LAB-01** — [01 - Benchmark Python vs Rust vs Rattle](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) (`100 %` — 28 exercices, 5 séries) :
  - **Rapports complets** : [05 - Synthèse Globale LAB-01](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) · [03 - Analyse Rattle & ML](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/03%20-%20Analyse%20Rattle%20pour%20le%20Machine%20Learning.md) · [04 - Cartographie & Angles Morts](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/04%20-%20Cartographie%20des%20Secteurs%20&%20Angles%20Morts%20%2820%20Exercices%29.md) · [02 - Guide Installation Rattle WSL2](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/02%20-%20Installation%20Rattle%20%28WSL2%29.md)
  - **Données & Runner** : [latest_results.json](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Resultats/latest_results.json) · [run_benchmarks.py](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Scripts/run_benchmarks.py)

#### ✅ Les 8 angles morts couverts par la Série 5 (`EX21` → `EX28`)
- [x] **Angle mort #1 — Multi-Thread, Atomiques & `Mutex`** ([EX21](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX21%20-%20AM%20Multi-Thread%20Atomiques%20&%20Mutex.md)) : Rattle `11,82 ms` (`1,94×` vs Rust, `417,7×` vs GIL Python)
- [x] **Angle mort #2 — Async, Coroutines & `&pin mut`** ([EX22](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX22%20-%20AM%20Async%20Coroutines%20&%20Pinning.md)) : `20 000` coroutines, `3,27 Mo` RAM Rattle vs `46,07 Mo` Python `asyncio`
- [x] **Angle mort #3 — Rattle Pur (`requires` AnTT + `Simd<f64, 4>`)** ([EX23](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX23%20-%20AM%20Contrats%20AnTT%20&%20SIMD%20Explicite.md)) : Rattle `3,43 ms` (`2,46×` plus rapide que Rust stable, 64 *bounds checks* prouvés absents, zéro `unsafe`)
- [x] **Angle mort #4 — OS I/O Disque sans `glibc` & LZ77** ([EX24](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX24%20-%20AM%20OS%20IO%20Disque%20&%20Compression%20LZ77.md)) : quasi-égalité `17,87 ms` vs `17,59 ms` Rust (`2,88 Mo` vs `4,82 Mo` RAM)
- [x] **Angle mort #5 — Empreinte `Max RSS`, Fragmentation & Latence `P99`** ([EX25](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX25%20-%20AM%20Memoire%20Max%20RSS%20&%20Latence%20P99.md)) : Mimalloc `1,51×` plus rapide, `P99 = 24,7 µs` (`Max 325 µs` vs `454 µs` Rust vs `3 645 µs` Python)
- [x] **Angle mort #6 — `Box<dyn Trait>`, Génériques *Swift-Style* & Rebuild** ([EX26](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX26%20-%20AM%20Polymorphisme%20dyn%20&%20Generiques.md)) : surcoût runtime `-25 %` mesuré face à la monomorphisation Rust, mais rebuild `unproved-o3` en `0,41 s` (vs `3,11 s` Rust LTO, `9,85 s` en `proved-o3`)
- [x] **Angle mort #7 — Erreurs `Result`/`?` & Parseur Adversarial** ([EX27](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX27%20-%20AM%20Gestion%20Erreurs%20&%20Parseur%20Adversarial.md)) : Rattle `6,27 ms` (`1,07×` vs Rust, `101,6×` vs `try`/`except` Python sur 50 % de trames corrompues)
- [x] **Angle mort #8 — Niches ML (GNN Creux CSR, MCMC & `INT4 Q4_0`)** ([EX28](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/Exercices/EX28%20-%20AM%20ML%20GNN%20Creux%20MCMC%20&%20INT4.md)) : Rattle `5,19 ms` (`1,31×` vs Rust, bilan ML porté à `7 – 4`)

---

## 🗂️ Arborescence & Ressources du dépôt

```text
Deep-dives/
├── README.md                                        # Vue d'ensemble GitHub (ce fichier)
├── 00 - Dashboard Lab.md                            # Dashboard principal dans Obsidian
├── 00 - Projets.base                                # Base Obsidian dynamique de tous les projets
├── 90 - Templates/                                  # Modèles de projets et d'exercices
├── 99 - Docs/                                       # Guide d'organisation et conventions YAML
└── Projets/
    └── 01 - Benchmark Python Rust Rattle/
        ├── 00 - Dashboard Projet.md                 # Tableau des 28 scores + graphique Mermaid
        ├── 01 - Exercices.base                      # Base Obsidian interactive (scores + Max RSS)
        ├── 02 - Installation Rattle (WSL2).md       # Guide complet de bootstrap Rattle
        ├── 03 - Analyse Rattle pour le Machine Learning.md
        ├── 04 - Cartographie des Secteurs & Angles Morts (20 Exercices).md
        ├── 05 - Synthese Globale LAB-01.md          # Rapport de synthèse complet
        ├── Exercices/                               # 28 fiches individuelles (EX01 → EX28)
        ├── Resultats/                               # JSON brut (latest_results.json + history/)
        └── Scripts/                                 # Code source Python, Python+, Rust, Rattle + runner
```

| Ressource | Rôle |
|---|---|
| [00 - Dashboard Lab.md](00%20-%20Dashboard%20Lab.md) | Version Obsidian du Dashboard général |
| [00 - Projets.base](00%20-%20Projets.base) | Base de données interactive Obsidian de tous les projets |
| [Guide - Organisation du Lab.md](99%20-%20Docs/Guide%20-%20Organisation%20du%20Lab.md) | Conventions de nommage, statuts, propriétés YAML et workflow |
| [Template - Projet Lab.md](90%20-%20Templates/Template%20-%20Projet%20Lab.md) | Modèle prêt à l'emploi pour démarrer un nouveau projet |
| [Template - Exercice Benchmark.md](90%20-%20Templates/Template%20-%20Exercice%20Benchmark.md) | Modèle prêt à l'emploi pour documenter un exercice de benchmark |

---

## 🎨 Légende des couleurs du Graphe Obsidian

Pour les utilisateurs ouvrant ce dépôt comme vault Obsidian, les 9 catégories ci-dessous sont préconfigurées dans `.obsidian/graph.json` :

| Couleur | Code Hex | Catégorie de document / exercice | Tag Graphe | Scope |
|---|---|---|---|---|
| 🟡 **Or** | `#EAB308` | **Dashboards & Pilotage** | `#cat/dashboard` | Dashboards Lab & Projets |
| 🩷 **Rose Magenta** | `#EC4899` | **Analyses & Cartographies** | `#cat/analyse` | Rapports d'analyse transversaux (`03`, `04`, `05`) |
| 🩵 **Cyan** | `#06B6D4` | **Guides & Documentation** | `#cat/documentation` | Guides d'installation, conventions, README |
| 🩶 **Gris Ardoise** | `#94A3B8` | **Templates & Modèles** | `#cat/template` | Modèles dans `90 - Templates/` |
| 🔵 **Bleu Roi** | `#3B82F6` | **Exercices S1 — Fondamentaux** | `#exo/s1-fondamentaux` | `EX01` → `EX05` |
| 🟠 **Orange Vif** | `#F97316` | **Exercices S2 — Complexes & Cas limites** | `#exo/s2-complexes` | `EX06` → `EX10` |
| 🟢 **Vert Émeraude** | `#22C55E` | **Exercices S3 — Machine Learning** | `#exo/s3-ml` | `EX11` → `EX15` |
| 🟣 **Violet Améthyste** | `#A855F7` | **Exercices S4 — ML Avancé** | `#exo/s4-ml-avance` | `EX16` → `EX20` |
| 🔴 **Rouge Carmin** | `#EF4444` | **Exercices S5 — Angles Morts (8/8)** | `#exo/s5-angles-morts` | `EX21` → `EX28` |

---

## 📝 Journal d'activité du Lab

| Date | Projet | Événement |
|---|---|---|
| 2026-12-22 | **Lab** | Initialisation de l'architecture du vault Obsidian (`Dashboard`, `Bases`, `Templates`, `Docs`) |
| 2026-12-22 | **LAB-01** | Création du projet [Benchmark Python vs Rust vs Rattle](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/00%20-%20Dashboard%20Projet.md) (5 exercices, 3 langages, runner automatisé) |
| 2026-12-22 | **LAB-01** | Première campagne mesurée (Python 3.13 vs Rust 1.94 `-O3`) : **5/5 checksums identiques**, accélération géométrique moyenne **63,7×** (de 10,2× à 258,3×) |
| 2026-12-22 | **LAB-01** | Préparation complète de WSL2 `Ubuntu-26.04` (Python 3.14.4, Rust 1.100.1, `nightly-2026-08-15` + `musl`, Bazel 9.3.1, `~/rattle` cloné + Stage 0 **AnTT** compilé, baseline Linux mesurée) |
| 2026-12-22 | **LAB-01** | Bootstrap complet de **Rattle** réussi (Stages 0→5 en 5h45, SHA256 `f33002fb...`) + campagne finale **Python vs Rust vs Rattle** validée (**15/15 checksums identiques**, Rattle `55,1×` vs Python, Rust `54,1×` vs Python) — projet marqué **Terminé** |
| 2026-12-22 | **LAB-01** | Ajout & exécution de la **Série 2 — Calculs complexes & Cas limites (`EX06`→`EX10`)** : **30/30 checksums identiques** sur les 10 exercices, **5 victoires partout Rattle vs Rust** (ratio moyen `1,04×` en faveur de Rattle) |
| 2026-12-23 | **LAB-01** | Ajout de la **Série 3 — Machine Learning (`EX11`→`EX15`, 1 exo = 1 algo)** + validation formelle **`proved-o3`** des 15 binaires Rattle (**45/45 checksums identiques**, Rattle gagne 3/5 exos ML et 9/15 au total) + rapport [Forces & Limites ML de Rattle](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/03%20-%20Analyse%20Rattle%20pour%20le%20Machine%20Learning.md) |
| 2026-12-23 | **LAB-01** | Ajout de la **Série 4 — ML Avancé (`EX16`→`EX20`)** portant le banc à **20 exercices prouvés `proved-o3`** (**60/60 checksums identiques**, score `10 – 10` Rattle vs Rust, `6 – 4` sur le ML) + [Cartographie complète des secteurs & angles morts](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/04%20-%20Cartographie%20des%20Secteurs%20&%20Angles%20Morts%20%2820%20Exercices%29.md) |
| 2026-12-23 | **Lab & LAB-01** | Allocation des **9 couleurs du Graphe Obsidian** (`.obsidian/graph.json` + tags sémantiques + légende dans les dashboards) + ajout et exécution de la **Série 5 — 8 Angles Morts (`EX21`→`EX28`)** portant le banc à **28 exercices prouvés `proved-o3`** (**504 runs**, **84/84 checksums**, **Rattle `16 – 12` Rust**, `Max RSS` moyen `2,45 Mo` vs `4,15 Mo` vs `16,39 Mo`) |
| 2026-12-23 | **LAB-01** | Rédaction de la [Synthèse Globale LAB-01](Projets/01%20-%20Benchmark%20Python%20Rust%20Rattle/05%20-%20Synthese%20Globale%20LAB-01.md) consolidant les 5 séries, la mémoire, la latence `P99`, les temps de build et la matrice de décision |
| 2026-12-23 | **Lab** | Publication du dépôt GitHub public `Deep-dives` et mise en place de ce `README.md` miroir du Dashboard général |
