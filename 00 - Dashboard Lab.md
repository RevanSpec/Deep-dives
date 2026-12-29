---
type: dashboard-lab
titre: Dashboard Général — Deep-dives (Lab)
date_creation: 2026-12-22
date_maj: 2026-12-29
tags:
  - cat/dashboard
  - lab
  - dashboard
---

# 🧪 Dashboard Général — Deep-dives (Lab)

> [!abstract] Objectif du Vault (`Deep-dives`)
> Ce vault Obsidian / dépôt GitHub (`Deep-dives`) centralise mes expérimentations techniques, benchmarks reproductibles, prototypes et études empiriques. Chaque projet vit dans son propre dossier sous `Projets/` avec son dashboard dédié, ses scripts reproductibles et ses synthèses.
> *(Miroir GitHub public : [[README|README.md]].)*

> [!summary] 🌐 Synthèse Transversale du Lab (`LAB-01`, `LAB-01+`, `LAB-02`, `LAB-03` & `LAB-04` — `9 / 10` campagnes machine `100 %` terminées)
> Consultez [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02|01 - Synthèse Globale — LAB-01 → LAB-04 (CPU · OS · GPU · Moteurs · Architectures NN & sLLM)]] : consolidation complète des **`4 750+` exécutions sur 2 machines**, **`84` exercices uniques** (`28` CPU + `16` GPU + `16` Systèmes/Moteurs + `24` Architectures NN & Constellation sLLM), **`8` familles de piles**, **`100 %` validés**, avec le **graphe 9 axes de répartition des points forts et faibles par langage** (`Assets/profil_forces_faiblesses_langages.png`), les 8 lois transversales et la matrice de décision unifiée.

---

## 🖥️ Fiches de Synthèse par Machine (`6` Labs × `2` Machines)

| Lab | 🖥️ `i5-10600KF + RTX 3070 + 32 Go DDR4` *(WSL2 + Win Vulkan)* | 💻 `i7-13700H + RTX A1000 + 32 Go DDR5` *(Fedora 44 natif)* |
|---|---|---|
| **LAB-01** (`28` exos CPU & Preuve) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5 + RTX 3070]] (`Rattle 16–12 Rust`, `2,45 Mo`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5\|Fiche i7 + RTX A1000]] (`Rattle 14–14 Rust`, `2,43 Mo`, `28/28 proved-o3`) |
| **LAB-01+** (`28` exos `Python+`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5 + RTX 3070]] (`4` col. : `Rattle 12 · Py+ 10 · Rust 6`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5\|Fiche i7 + RTX A1000]] (`4` col. : `Py+ 16 · Rattle 7 · Rust 5`, `112/112` ✅) |
| **LAB-02** (`16` exos GPU) | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5 + RTX 3070]] (`16/16` ✅ · `418 GB/s` · `CUDA 7 / wgpu 5 / Tr 2 / PT 2`) | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5\|Fiche i7 + RTX A1000]] (`16/16` ✅ · Dual-GPU UHD · `CUDA 8 / Tr 5 / wgpu 2 / PT 1`) |
| **LAB-03** (`16` exos Systèmes & Moteurs) | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5 + RTX 3070]] (`16/16` ✅ · `104` configs · `Rust 13/16`) | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5\|Fiche i7 + RTX A1000]] (`16/16` ✅ · `108` configs · `Rust 12/16` · Dual-GPU UHD `4/4`) |
| **LAB-04** (`24` Archis NN & Constellation sLLM) | 🟢 [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5-10600KF]] (`24/24` ✅ & `proved-o3` · `Rust 10 · Py+ 8 · Rattle 6` · `EX24 7,4×`) | ⏳ *(Campagne Fedora 44 à exécuter ultérieurement)* |
| **LAB-05** (`Rattle-CUDA` · FFI & Preuve Host-GPU) | 🟢 [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Fiche i5 + RTX 3070]] (`Voie A` · `100 % proved-o3` · `EX11 736 tok/s` · `-32 Mo` RAM · `3/3` rejets `AnTT`) | ⏳ *(Campagne miroir Fedora 44 optionnelle)* |

---

## 📊 Vue dynamique de tous les projets

> [!tip] Vues filtrées (Obsidian Bases)
> Utilisez les onglets de la base ci-dessous (`Vue globale`, `En cours`, `À faire`, `Terminés`, `En pause & Archivés`) ou ouvrez directement [[00 - Projets.base]]. Tout nouveau projet créé avec le template `Template - Projet Lab` remonte ici automatiquement.

![[00 - Projets.base]]

---

## 🚦 Suivi rapide par statut

> [!info] 🔵 En cours
> *(Aucun projet en cours — les 6 campagnes `LAB-01`, `LAB-01+`, `LAB-02`, `LAB-03`, `LAB-04` et `LAB-05` sont terminées à `100 %` sur `i5-10600KF + RTX 3070`.)*

> [!todo] 🟡 À faire
> - *(Optionnel)* Exécuter la campagne miroir `LAB-04` sur la machine 2 (`i7-13700H`, Fedora 44 natif).
> - Ajouter de nouvelles fiches projets dans `Projets/` à partir de [[90 - Templates/Template - Projet Lab|Template - Projet Lab]] avec `statut: a-faire`.

> [!success] 🟢 Terminés / Traités
> - **LAB-05** — [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet|05 - Exploration Rattle-CUDA (FFI Driver API, Overhead Hôte & Contrats Formels Host-GPU)]] (`100 %` — **Phase 0 `4/4` → Voie A directe** via `cc_library` + `dlopen("/usr/lib/wsl/lib/libcuda.so.1")` + verdicts conditionnels **`AnTT proved-o3`**) : **`J1`** (`vector_add.ptx` bit-exact `fnv:923326817ae22325`, `TTFK 200,0 ms` vs `207,8 ms` Rust, `Max RSS` `1,89 → 114,1 Mo` soit **`-32,2 Mo`** vs Rust `146,3 Mo`), **`J2`** sur mêmes `.ptx` (`EX02 cuGraph` **`1 014,7 ns/node`**, `P99 10,18 ms`, `EX10` **`2 087,1 tok/s`**, `EX11 Q4_0+cuGraph` **`736,4 tok/s`** pour **`105,0 Mo`** RAM vs `137,1 Mo` Rust / `680,3 Mo` `LAB-03`), **`J3`** (`DeviceBuf<T>` en Rattle natif `proved-o3` + **`3/3` tests négatifs rejetés à la compilation** : débordement de grille, discordance H2D, aliasing de sortie) → [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthese LAB-05]].
> - **LAB-04** — [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/00 - Dashboard Projet|04 - Benchmark Architectures Réseaux de Neurones & Constellation sLLM]] (`100 %` — **24 architectures en 8 familles (`EX01`→`EX24`)**, **`72` implémentations *from scratch*** en `Python+`, `Rust AVX2+Rayon` et **`Rattle proved-o3`**, **`24/24` prouvées AnTT & validées** en `MT 8T` + `1T`) : **Rust `10` · Python+ `8` · Rattle `6`** (`MT`), temps cumulé **`8,41 s` Rattle** / `8,53 s` Rust vs `14,29 s` `Py+` (`Wall` : **`8,62 s`** vs `40,41 s`), `Max RSS` **`15,4 Mo` Rattle** vs `177,4 Mo` `Py+`, **`EX24` Constellation sLLM** (`6` micro-modèles) : **Rust `62,2 ms`** / **Rattle `74,5 ms`** vs `Py+` `460,9 ms` (hybride `Rust + Rattle` **`33,2 ms`**, `8,98×` vs `Py+`) → [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|03 - Synthèse Globale LAB-04 & Guide Constellation sLLM]].
> - **LAB-03** — [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/00 - Dashboard Projet|03 - Benchmark Systèmes, Moteurs & Architectures Complètes]] (`100 %` — **16 exercices en 4 pistes**, **`104` configurations de piles**, **`16/16` validés** sur `RTX 3070` + `i5-10600KF` + Windows Vulkan `wgpu`) : **Rust `13/16`** (`8` CUDA, `3` CPU/OS, `2` wgpu Vulkan : `EX14 2 820 FPS` & `EX16 250,3 MPart·steps/s`) · **Triton `1/16`** (`EX01`) · **`torch.compile` `1/16`** (`EX04`) · **Rattle `proved-o3` `1/16`** (`EX06 7 735 Mo/s` + record `0,19 KiB/conn` C10K) → [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03|03 - Synthèse Globale LAB-03]].
> - **Extension LAB-01+ — Campagne finale 4 colonnes (`Python pur`, `Python+`, `Rust`, `Rattle proved-o3`)** (`100 %` — WSL2 `Ubuntu-26.04`, `i5-10600KF`, **`672` runs**, **`112/112` checksums identiques**) : **Rattle `12`** (`GM 62,95×`, RAM `2,45 Mo`) · **Python+ `10`** (`GM 56,05×`, `5/11` en ML, mais démarrage `781 ms` et RAM `148,8 Mo`) · **Rust `6`** (`GM 58,55×`, RAM `4,15 Mo`) · Duels : Rattle `17–11` Python+, Rattle `16–12` Rust, Python+ `16–12` Rust → [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet|00 - Dashboard LAB-01]] · [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|06 - Analyse Python+ (i7-13700H)]].
> - **LAB-02** — [[Projets/02 - Benchmark GPU Python Rust/00 - Dashboard Projet|02 - Benchmark GPU Python vs Rust (PyTorch, Triton, CUDA, wgpu)]] (`100 %` — **16 exercices : Roofline + Physique/Irrégulier + DL/LLM/`INT4` + 4 Angles Morts GPU** · *Rattle disqualifié d'office, CPU-only*)
>   - *Résultat clé (`NVIDIA RTX A1000 6GB` `sm_86`, **560 runs**, **80/80 validations conformes**, portabilité **`Intel UHD`** vérifiée `16/16` en `wgpu`)* : **Rust CUDA remporte le banc Kernel `8 – 5 – 2 – 1`** (**GM `8,11×`** vs CPU 20T) devant **Triton (`6,26×`)**, **Rust wgpu (`5,41×`)** et **PyTorch (`1,36×`)** ; en **End-to-End (PCIe inclus)**, **Rust CUDA (`5`, GM `2,77×`)** et **Rust CPU (`5`)** devancent **Triton (`4`)** et **PyTorch (`2`)** ; démarrage `267–340 ms` & RAM `305–313 Mo` en Rust vs `1 553–1 679 ms` & `1 012–1 116 Mo` en Python.
>   - *Analyses* : [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02|03 - Synthèse Globale LAB-02]] · [[Projets/02 - Benchmark GPU Python Rust/02 - Cartographie & Protocole LAB-02|02 - Cartographie & Protocole LAB-02]].
> - **LAB-01** — [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet|01 - Benchmark Python vs Rust vs Rattle]] (`100 %` — **28 exercices : Fondamentaux + Cas limites + 11 Algorithmes ML + 8 Angles Morts résolus**)
>   - *Résultat clé (WSL2 Ubuntu 26.04 x86-64, **504 runs**, **84/84 checksums identiques**, **28/28 binaires Rattle `proved-o3`**)* : **Rattle l'emporte `16 – 12` sur Rust `-O3 fat-LTO`** (moyenne géométrique **`63,4×`** vs **`59,6×`** face à Python, ratio `1,06×`), avec une empreinte mémoire moyenne **`Max RSS` de `2,45 Mo`** pour Rattle contre **`4,15 Mo`** (Rust) et **`16,39 Mo`** (Python).
>   - *Analyses* : [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01|05 - Synthèse Globale]] · [[Projets/01 - Benchmark Python Rust Rattle/03 - Analyse Rattle pour le Machine Learning|03 - Analyse Rattle & ML]] · [[Projets/01 - Benchmark Python Rust Rattle/04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|04 - Cartographie & Résolution des 8 Angles Morts]].

> [!check] ✅ Les 8 angles morts identifiés — Couverts par la Série 5 (`EX21` → `EX28`)
> - [x] **Angle mort #1 — Multi-Thread, Atomiques & `Mutex`** (`EX21`) : Rattle `11,8 ms` (`1,94×` vs Rust, `417,7×` vs GIL Python)
> - [x] **Angle mort #2 — Async, Coroutines & `&pin mut`** (`EX22`) : `20 000` coroutines, `3,27 Mo` RAM Rattle vs `46,07 Mo` Python `asyncio`
> - [x] **Angle mort #3 — Rattle Pur (`requires` AnTT + `Simd<f64, 4>`)** (`EX23`) : Rattle `3,43 ms` (`2,46×` plus rapide que Rust stable, zéro `unsafe`)
> - [x] **Angle mort #4 — OS I/O Disque sans `glibc` & LZ77** (`EX24`) : quasi-égalité `17,87 ms` vs `17,59 ms` Rust (`2,88 Mo` vs `4,82 Mo` RAM)
> - [x] **Angle mort #5 — Empreinte `Max RSS`, Fragmentation & Latence `P99`** (`EX25`) : Mimalloc `1,51×` plus rapide, `P99 = 24,7 µs` (`Max 325 µs` vs `3 645 µs` Python)
> - [x] **Angle mort #6 — `Box<dyn Trait>`, Génériques *Swift-Style* & Rebuild** (`EX26`) : surcoût runtime `-25 %` mesuré, mais rebuild `unproved-o3` en `0,41 s` (vs `3,11 s` Rust LTO)
> - [x] **Angle mort #7 — Erreurs `Result`/`?` & Parseur Adversarial** (`EX27`) : Rattle `6,27 ms` (`1,07×` vs Rust, `101,6×` vs `try`/`except` Python sur 50 % d'erreurs)
> - [x] **Angle mort #8 — Niches ML (GNN Creux CSR, MCMC & `INT4 Q4_0`)** (`EX28`) : Rattle `5,19 ms` (`1,31×` vs Rust, bilan ML porté à `7 – 4`)

---

## 🎨 Légende des couleurs du Graphe Obsidian

Les couleurs ci-dessous sont configurées dans `.obsidian/graph.json` et appliquées automatiquement à chaque note du vault via ses tags de catégorie :

| Couleur | Catégorie de document / exercice | Tag / Requête Graphe | Scope |
|---|---|---|---|
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EAB308;vertical-align:middle;"></span> **Or** `#EAB308` | **Dashboards & Pilotage** | `tag:#cat/dashboard` | Dashboards Lab & Projets |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EC4899;vertical-align:middle;"></span> **Rose Magenta** `#EC4899` | **Analyses & Cartographies** | `tag:#cat/analyse` | Rapports d'analyse transversaux |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#06B6D4;vertical-align:middle;"></span> **Cyan** `#06B6D4` | **Guides & Documentation** | `tag:#cat/documentation` | Guides d'installation, conventions, README |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#94A3B8;vertical-align:middle;"></span> **Gris Ardoise** `#94A3B8` | **Templates & Modèles** | `tag:#cat/template` | Modèles dans `90 - Templates/` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#3B82F6;vertical-align:middle;"></span> **Bleu Roi** `#3B82F6` | **Exercices S1 — Fondamentaux / Roofline** | `tag:#exo/s1-fondamentaux` | `LAB-01` (`EX01`–`EX05`) · `LAB-02` (`EX01`–`EX04`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#F97316;vertical-align:middle;"></span> **Orange Vif** `#F97316` | **Exercices S2 — Complexes & Physique** | `tag:#exo/s2-complexes` | `LAB-01` (`EX06`–`EX10`) · `LAB-02` (`EX05`–`EX08`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#22C55E;vertical-align:middle;"></span> **Vert Émeraude** `#22C55E` | **Exercices S3 — Machine Learning & DL** | `tag:#exo/s3-ml` | `LAB-01` (`EX11`–`EX15`) · `LAB-02` (`EX09`–`EX12`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#A855F7;vertical-align:middle;"></span> **Violet Améthyste** `#A855F7` | **Exercices S4 — ML Avancé** | `tag:#exo/s4-ml-avance` | `LAB-01` (`EX16`–`EX20`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EF4444;vertical-align:middle;"></span> **Rouge Carmin** `#EF4444` | **Exercices Angles Morts (CPU & GPU)** | `tag:#exo/s5-angles-morts` | `LAB-01` (`EX21`–`EX28`) · `LAB-02` (`EX13`–`EX16`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#6366F1;vertical-align:middle;"></span> **Indigo** `#6366F1` | **LAB-03 Piste A — Compilation DL & CUDA Graphs** | `tag:#exo/lab03-piste-a` | `LAB-03` (`EX01`–`EX04`, GPU) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#14B8A6;vertical-align:middle;"></span> **Turquoise** `#14B8A6` | **LAB-03 Piste B — Systèmes, Réseau & `io_uring`** | `tag:#exo/lab03-piste-b` | `LAB-03` (`EX05`–`EX08`, CPU/OS) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#84CC16;vertical-align:middle;"></span> **Vert Lime** `#84CC16` | **LAB-03 Piste C — Inférence LLM Bout-en-Bout** | `tag:#exo/lab03-piste-c` | `LAB-03` (`EX09`–`EX12`, GPU+CPU) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#D946EF;vertical-align:middle;"></span> **Fuchsia** `#D946EF` | **LAB-03 Piste D — Rendu 3D & Simulation Physique** | `tag:#exo/lab03-piste-d` | `LAB-03` (`EX13`–`EX16`, Hybride CPU+GPU) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#0EA5E9;vertical-align:middle;"></span> **Bleu Ciel** `#0EA5E9` | **LAB-04 F1 — Denses & Représentations** | `tag:#exo/lab04-f1-dense` | `LAB-04` (`EX01`–`EX04`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#FB923C;vertical-align:middle;"></span> **Ambre** `#FB923C` | **LAB-04 F2 — Convolutions & Spatial** | `tag:#exo/lab04-f2-conv` | `LAB-04` (`EX05`–`EX07`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#10B981;vertical-align:middle;"></span> **Émeraude** `#10B981` | **LAB-04 F3 — Récurrents & État `O(1)`** | `tag:#exo/lab04-f3-recurrent` | `LAB-04` (`EX08`–`EX10`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#2DD4BF;vertical-align:middle;"></span> **Sarcelle** `#2DD4BF` | **LAB-04 F4 — State Space & FFT** | `tag:#exo/lab04-f4-ssm` | `LAB-04` (`EX11`–`EX12`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#8B5CF6;vertical-align:middle;"></span> **Violet** `#8B5CF6` | **LAB-04 F5 — Transformers & MoE** | `tag:#exo/lab04-f5-transformer` | `LAB-04` (`EX13`–`EX16`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#F43F5E;vertical-align:middle;"></span> **Rose Vif** `#F43F5E` | **LAB-04 F6 — Graphes (GNN / GAT)** | `tag:#exo/lab04-f6-graph` | `LAB-04` (`EX17`–`EX18`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#FACC15;vertical-align:middle;"></span> **Jaune Solaire** `#FACC15` | **LAB-04 F7 — Edge, Quantifié & Spécialisés** | `tag:#exo/lab04-f7-edge` | `LAB-04` (`EX19`–`EX23`) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#E879F9;vertical-align:middle;"></span> **Orchidée** `#E879F9` | **LAB-04 F8 — Intégrateur Constellation sLLM** | `tag:#exo/lab04-f8-constellation` | `LAB-04` (`EX24`) |

---

## 🗂️ Structure & Ressources du Lab

| Ressource | Rôle |
|---|---|
| [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02\|01 - Synthèse Globale (LAB-01 → LAB-04)]] | Synthèse transversale consolidant les 5 bancs (`4 750+` runs, `84` exos, `8` piles CPU · OS · GPU · NN/sLLM) |
| [[README\|README.md]] | Miroir GitHub du Dashboard général (vue d'ensemble publique du dépôt `Deep-dives`) |
| [[00 - Projets.base]] | Base de données interactive de tous les projets du Lab |
| [[99 - Docs/Guide - Organisation du Lab\|Guide - Organisation du Lab]] | Conventions de nommage, statuts, propriétés YAML et workflow |
| [[90 - Templates/Template - Projet Lab\|Template - Projet Lab]] | Modèle prêt à l'emploi pour démarrer un nouveau projet |
| [[90 - Templates/Template - Exercice Benchmark\|Template - Exercice Benchmark]] | Modèle prêt à l'emploi pour documenter un exercice de benchmark |

---

## 📝 Journal d'activité du Lab

| Date | Projet | Événement |
|---|---|---|
| 2026-12-22 | **Lab** | Initialisation de l'architecture du vault Obsidian (`Dashboard`, `Bases`, `Templates`, `Docs`) |
| 2026-12-22 | **LAB-01** | Création du projet [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet\|Benchmark Python vs Rust vs Rattle]] (5 exercices, 3 langages, runner automatisé) |
| 2026-12-22 | **LAB-01** | Première campagne mesurée (Python 3.13 vs Rust 1.94 `-O3`) : **5/5 checksums identiques**, accélération géométrique moyenne **63,7×** (de 10,2× à 258,3×) |
| 2026-12-22 | **LAB-01** | Préparation complète de WSL2 `Ubuntu-26.04` (Python 3.14.4, Rust 1.100.1, `nightly-2026-08-15` + `musl`, Bazel 9.3.1, `~/rattle` cloné + Stage 0 **AnTT** compilé, baseline Linux mesurée) |
| 2026-12-22 | **LAB-01** | Bootstrap complet de **Rattle** réussi (Stages 0→5 en 5h45, SHA256 `f33002fb...`) + campagne finale **Python vs Rust vs Rattle** validée (**15/15 checksums identiques**, Rattle `55,1×` vs Python, Rust `54,1×` vs Python) — projet marqué **Terminé** |
| 2026-12-22 | **LAB-01** | Ajout & exécution de la **Série 2 — Calculs complexes & Cas limites (`EX06`→`EX10`)** : **30/30 checksums identiques** sur les 10 exercices, **5 victoires partout Rattle vs Rust** (ratio moyen `1,04×` en faveur de Rattle) |
| 2026-12-23 | **LAB-01** | Ajout de la **Série 3 — Machine Learning (`EX11`→`EX15`, 1 exo = 1 algo)** + validation formelle **`proved-o3`** des 15 binaires Rattle (**45/45 checksums identiques**, Rattle gagne 3/5 exos ML et 9/15 au total) + rapport [[Projets/01 - Benchmark Python Rust Rattle/03 - Analyse Rattle pour le Machine Learning\|Forces & Limites ML de Rattle]] |
| 2026-12-23 | **LAB-01** | Ajout de la **Série 4 — ML Avancé (`EX16`→`EX20`)** portant le banc à **20 exercices prouvés `proved-o3`** (**60/60 checksums identiques**, score `10 – 10` Rattle vs Rust, `6 – 4` sur le ML) + [[Projets/01 - Benchmark Python Rust Rattle/04 - Cartographie des Secteurs & Angles Morts (20 Exercices)\|Cartographie complète des secteurs & angles morts]] |
| 2026-12-23 | **Lab & LAB-01** | Allocation des **9 couleurs du Graphe Obsidian** (`.obsidian/graph.json` + tags sémantiques + légende dans les dashboards) + ajout et exécution de la **Série 5 — 8 Angles Morts (`EX21`→`EX28`)** portant le banc à **28 exercices prouvés `proved-o3`** (**504 runs**, **84/84 checksums**, **Rattle `16 – 12` Rust**, `Max RSS` moyen `2,45 Mo` vs `4,15 Mo` vs `16,39 Mo`) |
| 2026-12-23 | **LAB-01** | Rédaction de la [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01\|Synthèse Globale LAB-01]] consolidant les 5 séries, la mémoire, la latence `P99`, les temps de build et la matrice de décision |
| 2026-12-23 | **Deep-dives** | Renommage en dépôt GitHub public `Deep-dives` (`C:\Deep-dives`), mise en place du [[README\|README.md]] miroir du Dashboard et mise à jour de tous les chemins internes |
| 2026-12-24 | **LAB-01+** | Finalisation des **28/28 scripts `Python+`** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`, `PROTOCOLE.md`), intégration 4 colonnes dans `run_benchmarks.py` et campagne complète `Python / Python+ / Rust` sur `i7-13700H` (`504` runs, `84/84` checksums, **`Python+ 18 – 10 Rust`** en calcul pur, **`9 – 2`** en ML, mais démarrage `318,7 ms` et RAM `147,2 Mo`) → [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H\|06 - Analyse Python+]] |
| 2026-12-24 | **LAB-02** | Création, exécution complète et clôture de [[Projets/02 - Benchmark GPU Python Rust/00 - Dashboard Projet\|LAB-02 — Benchmark GPU Python vs Rust]] (**16 exercices en 4 séries**, **5 piles**, **`560` runs**, **`80/80` validés**, portabilité **`Intel UHD`** vérifiée) : **Rust CUDA `8`** (`GM 8,11×`) · **Triton `5`** (`6,26×`, `P99 1,20 ms`, `20,4 GB/s` PCIe streams) · **Rust wgpu `2`** (`5,41×`, Dual-GPU) · **PyTorch `1`** (`FlashAttention 15,7 TFLOP/s` FP16) — [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02\|03 - Synthèse Globale LAB-02]] — projet marqué **Terminé** |
| 2026-12-24 | **Lab** | Rédaction de la [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02\|Synthèse Globale Transversale (LAB-01, LAB-01+ & LAB-02)]] consolidant **`1 568` runs**, **`44` exercices** (`28` CPU + `16` GPU), **`8` piles**, **`248/248` validations**, les 6 lois transversales CPU/GPU et la matrice de décision unifiée |
| 2026-12-24 | **LAB-03** | Création de l'ossature et des **16 descriptions d'exercices** de [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/00 - Dashboard Projet\|LAB-03 — Systèmes, Moteurs & Architectures Complètes]] couvrant **4 pistes** : Piste A Compilation DL & `CUDA Graphs` (GPU), Piste B Systèmes/Réseau/`io_uring` (CPU/OS), Piste C Inférence LLM bout-en-bout (GPU+CPU) et Piste D Rendu 3D & Simulation Physique (Hybride CPU+GPU) — statut `a-faire` (`0 %`) |
| 2026-12-25 | **LAB-01+** | Exécution de la campagne finale **4 colonnes** (`Python`, `Python+`, `Rust`, `Rattle proved-o3`) sur WSL2 `Ubuntu-26.04` (`i5-10600KF`, **`672` runs**, **`112/112` checksums identiques**) : **Rattle `12`** (`GM 62,95×`, `2,45 Mo`) · **Python+ `10`** (`GM 56,05×`, `148,8 Mo`, `781 ms` startup) · **Rust `6`** (`GM 58,55×`, `4,15 Mo`) — extension `LAB-01+` terminée à `100 %` |
| 2026-12-25 | **LAB-03** | Implémentation & campagne complète **Piste A — Compilation DL & CUDA Graphs (`EX01`→`EX04`)** sur `RTX 3070` WSL2 (`26` configurations de piles, `4/4` validations conformes) : `EX01` Triton `2,39 ms` / Rust CUDA FP16 `0,80 ms` (`357 GB/s`) · `EX02` Rust `cuGraph` `985 ns/node` (`77×` vs eager) · `EX03` Rust `76,1 ms` vs tempête `torch.compile` `25 895 ms` (`P99 2 938 ms`) · `EX04` `torch.compile (std)` `108,5 ms/step` (`11,40 TFLOP/s`) & `(ckpt)` `842 Mo` VRAM (`-56 %`) — `LAB-03` à `25 %` |
| 2026-12-26 | **LAB-03** | Implémentation & campagne complète **Piste B — Systèmes, Réseau & Stockage Asynchrone (`EX05`→`EX08`)** sous WSL2 `Ubuntu-26.04` (`27` piles, `4/4` validations bit-à-bit dont **`4/4` binaires Rattle `proved-o3`**) : `EX05` Rust `io_uring (fixed)` **`87,8k IOPS`** (`0,055 syscalls/op`, `22 %` sys vs `294 %` `tokio::fs`) · `EX06` **Rattle `7 735 Mo/s` (`54,6M msgs/s`)** devant `rkyv` (`4 825 Mo/s`) · `EX07` C10K `Rust tokio` **`418k RPS`**, `monoio` **`1 020 Mo/s` POST**, **Rattle `epoll` `153k RPS` pour `0,19 KiB/conn`** (`15,5 Mo` vs `212 Mo` Granian) · `EX08` `Rust sendfile` **`12,38 GB/s`** — `LAB-03` à `50 %` |
| 2026-12-26 | **LAB-03** | Implémentation & campagne complète **Piste C — Inférence LLM Complète Bout-en-Bout (`EX09`→`EX12`)** sur `RTX 3070` WSL2 (`28` configurations de piles, `4/4` validations bit-à-bit) : `EX09` Rust `cuGraph` **`495,5 tok/s`** (`8,84×` vs eager) · `EX10` Rust `PagedAttention` **`2 089 tok/s`** (`P99 5,92 ms`, `99,24 %` VRAM utile, ordonnanceur `1,30 µs` vs `53,4 µs` Python) · `EX11` (`~352M` params) Rust `Q4_0 + cuGraph` **`748 tok/s`** (`233 Mo` VRAM, `-66 %`) et **`Speculative K=4` `1 174 tok/s`** (`1 940 tok/s` à `α=0,9`, `9,30 tok/J`) · `EX12` Pipeline BPE `32k` + Sampling GPU Rust **`290,3 tok/s E2E`** (`3,4 %` hors-GPU vs `41,3 %` en PyTorch CPU sampling) — `LAB-03` à `75 %` |
| 2026-12-26 | **LAB-03** | Implémentation & campagne complète **Piste D — Rendu 3D & Simulation Physique (`EX13`→`EX16`)** sur `RTX 3070` CUDA + Windows Vulkan `wgpu` (`23` configurations de piles, `4/4` validés) : `EX13` Rust CUDA **`523,7 MRays/s`** (`PSNR 82,7 dB`, `wgpu 345,6 MRays/s`, `PyTorch 0,38`) · `EX14` **`Rust/wgpu` GPU-Driven `2 820 FPS`** (`CPU 49 µs`, `30,4×` vs draw calls CPU, `5/5` bit-exact) · `EX15` Rust CUDA `cuGraph` **`P50 0,398 / P99 0,428 ms/step`** (`Rust CPU` bat `Triton` en `P99`) · `EX16` **`Rust/wgpu` SPH 262k + Tissu `250,3 MPart·steps/s`** (`1,047 ms`, preuve Z-order `4,11×`) — **clôture `LAB-03` à `100 %`** + rédaction [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03\|03 - Synthèse Globale LAB-03]] |
| 2026-12-26 | **Lab** | Mise à jour complète de la [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02\|Synthèse Globale du Lab (`LAB-01` → `LAB-03`, 60 exercices)]] + génération du graphe haute résolution de répartition des forces & faiblesses par langage (`Assets/profil_forces_faiblesses_langages.png`) |
| 2026-12-27 | **LAB-02 & Lab** | Exécution complète de **LAB-02** (`16/16` exos, `480` runs, `80/80` validés) sur **`i5-10600KF + RTX 3070 + 32 Go DDR4`** (`418 GB/s` `wgpu`, `385 GB/s` `Q4_0`, `11,2 TFLOP/s` FP32, `GM 35,7×` CUDA, taxe WDDM WSL2 prouvée `8,4×` sur `EX13` et PCIe Gen3 vs Gen4 `10,6` vs `20,4 GB/s` sur `EX14`) + création des **`8` fiches de synthèse dédiées par machine** (`4 labs × 2 machines`) et standardisation des JSON par machine (`results_i5_10600kf_rtx_3070.json` / `results_i7_13700h_rtx_a1000.json`) |
| 2026-12-28 | **LAB-01, LAB-01+ & LAB-03 (`i7-13700H`)** | Bootstrap complet **Rattle** sur Fedora 44 (`2h17`, SHA256 `f33002fb...` bit-à-bit identique à Ubuntu WSL2) + **campagne 4 colonnes `LAB-01/01+`** sur `i7-13700H` (`672` runs, `112/112` ✅ : `Rattle 14–14 Rust` en 3 col., `Py+ 16 · Rattle 7 · Rust 5` en 4 col., `2,43 Mo` RAM Rattle) + **exécution complète `LAB-03`** (`16/16` ✅, `104` configs + `4/4` sondes Dual-GPU `Intel UHD` : `io_uring 150,8k/297,2k IOPS`, Rattle **`11 850 Mo/s`**, `tokio 607k RPS`, `sendfile 20,49 GB/s`, `Q4_0+Spec 16,98 tok/J` à `32,4 W`, `wgpu` `1 892 FPS` & `98,3 MPart/s`, `Intel UHD` bat `Triton` sur `RTX A1000` sur `3/4` exos Piste D) — **matrice `4 Labs × 2 Machines` complète à `8/8` (`100 %`)** ! |
| 2026-12-29 | **LAB-04** | Création, implémentation (`72` implémentations *from scratch* en `Python+`, `Rust AVX2+Rayon` et `Rattle proved-o3`) et exécution complète de [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/00 - Dashboard Projet\|LAB-04 — Architectures Réseaux de Neurones & Constellation sLLM]] (**24 architectures en 8 familles**, **`24/24` prouvées `proved-o3` & validées** en `MT 8T` + `1T`) : **Rust `10` · `Python+` `8` · Rattle `6`** (`MT`), temps cumulé **`8,41 s` Rattle** / `8,53 s` Rust vs `14,29 s` `Py+`, `Max RSS` **`15,4 Mo`** vs `177,4 Mo`, **`EX24` Constellation sLLM** (`6` micro-modèles : `Rust 62,2 ms`, `Rattle 74,5 ms` vs `Py+ 460,9 ms`, hybride `Rust + Rattle` **`33,2 ms`** en streaming) + [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM\|Guide Constellation sLLM]] et `2` graphiques haute résolution |
| 2026-12-29 | **LAB-05** | Création, audit **Phase 0 (`4/4` → Voie A directe)** et exécution complète de [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet\|LAB-05 — Exploration Rattle-CUDA]] (`RTX 3070` WSL2, **`100 % proved-o3`** avec `axioms = ["rcuda_sys"]`) : **`J1`** (`vector_add.ptx` bit-exact, `TTFK 200,0 ms` vs `207,8 ms` Rust, `Max RSS` `1,89 → 114,1 Mo`, **`-32,2 Mo`** vs Rust), **`J2`** sur mêmes `.ptx` (`EX02 cuGraph 1 014,7 ns/node` & `P99 10,18 ms`, `EX10 2 087,1 tok/s`, `EX11 Q4_0+cuGraph 736,4 tok/s` pour `105,0 Mo` RAM vs `137,1 Mo` Rust / `680,3 Mo` `LAB-03`), et **`J3`** (`DeviceBuf<T>` en Rattle natif `proved-o3` + **`3/3` tests négatifs rejetés à la compilation** par `AnTT` & le borrow checker) → [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthèse LAB-05]] |
