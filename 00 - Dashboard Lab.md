---
type: dashboard-lab
titre: Dashboard Général — Deep-dives (Lab)
date_creation: 2026-12-22
date_maj: 2026-12-23
tags:
  - cat/dashboard
  - lab
  - dashboard
---

# 🧪 Dashboard Général — Deep-dives (Lab)

> [!abstract] Objectif du Vault (`Deep-dives`)
> Ce vault Obsidian / dépôt GitHub (`Deep-dives`) centralise mes expérimentations techniques, benchmarks reproductibles, prototypes et études empiriques. Chaque projet vit dans son propre dossier sous `Projets/` avec son dashboard dédié, ses scripts reproductibles et ses synthèses.
> *(Miroir GitHub public : [[README|README.md]].)*

---

## 📊 Vue dynamique de tous les projets

> [!tip] Vues filtrées (Obsidian Bases)
> Utilisez les onglets de la base ci-dessous (`Vue globale`, `En cours`, `À faire`, `Terminés`, `En pause & Archivés`) ou ouvrez directement [[00 - Projets.base]]. Tout nouveau projet créé avec le template `Template - Projet Lab` remonte ici automatiquement.

![[00 - Projets.base]]

---

## 🚦 Suivi rapide par statut

> [!info] 🔵 En cours
> - **Extension LAB-01 — Variante `Python+` (NumPy / SciPy / Numba)** (`10 %`) : environnement WSL2 prêt, protocole (`Scripts/python_plus/PROTOCOLE.md`) et `EX01` initialisés.

> [!todo] 🟡 À faire
> - Finaliser les 28 scripts `Python+` pour la campagne à 4 colonnes (`Python pur`, `Python+`, `Rust`, `Rattle`).
> - **LAB-02** — Calcul sur GPU (`CUDA` / `Triton` / `wgpu`).
> - Ajouter de nouvelles fiches projets dans `Projets/` à partir de [[90 - Templates/Template - Projet Lab|Template - Projet Lab]] avec `statut: a-faire`.

> [!success] 🟢 Terminés / Traités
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
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#3B82F6;vertical-align:middle;"></span> **Bleu Roi** `#3B82F6` | **Exercices S1 — Fondamentaux** | `tag:#exo/s1-fondamentaux` | `EX01` → `EX05` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#F97316;vertical-align:middle;"></span> **Orange Vif** `#F97316` | **Exercices S2 — Complexes & Cas limites** | `tag:#exo/s2-complexes` | `EX06` → `EX10` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#22C55E;vertical-align:middle;"></span> **Vert Émeraude** `#22C55E` | **Exercices S3 — Machine Learning** | `tag:#exo/s3-ml` | `EX11` → `EX15` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#A855F7;vertical-align:middle;"></span> **Violet Améthyste** `#A855F7` | **Exercices S4 — ML Avancé** | `tag:#exo/s4-ml-avance` | `EX16` → `EX20` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EF4444;vertical-align:middle;"></span> **Rouge Carmin** `#EF4444` | **Exercices S5 — Angles Morts (8/8)** | `tag:#exo/s5-angles-morts` | `EX21` → `EX28` |

---

## 🗂️ Structure & Ressources du Lab

| Ressource | Rôle |
|---|---|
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
