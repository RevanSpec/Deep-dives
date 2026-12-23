---
type: analyse-projet
projet: LAB-01
titre: Rattle face au Machine Learning — Capacités prouvées & Vraies limitations
date_creation: 2026-12-23
date_maj: 2026-12-23
tags:
  - cat/analyse
  - lab
  - rattle
  - machine-learning
  - analyse
  - verification-formelle
---

# 🧠 Analyse — Rattle sur le Machine Learning : Forces mesurées & Vraies limitations

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!abstract] Question étudiée (Séries 3 & 4 : `EX11` → `EX20` — 10 algorithmes ML)
> À travers **10 algorithmes représentatifs des grandes familles du Machine Learning** (**1 exercice = 1 algorithme**), quelles sont les performances réelles et les vraies limitations techniques de **Rattle (`anthropics/rattle`)** pour faire du Machine Learning face à **Rust (`-O3 fat-LTO`)** et **Python** ?
> *(Voir aussi [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|04 - Cartographie complète des 20 exercices & angles morts]].)*

---

## 📊 Récapitulatif des 10 algorithmes ML (`proved-o3`, Linux x86-64 WSL2)

| ID | Algorithme ML | Famille | Python (ms) | Rust `-O3 LTO` (ms) | Rattle `proved-o3` (ms) | Rattle vs Py | Rattle vs Rust | Gagnant |
|---|---|---|---:|---:|---:|---:|---:|---|
| **EX11** | [[Exercices/EX11 - ML Regression Logistique\|Régression Logistique (SGD L2)]] | Linéaire / Proba | 1 496,8 | 28,35 | **24,75** | **60,5×** | **1,15× (+15 %)** | 🔔 **Rattle** |
| **EX12** | [[Exercices/EX12 - ML K-Means++\|Clustering K-Means++ (D=32, K=16)]] | Non-supervisé | 753,0 | **5,499** | 7,753 | **97,1×** | **0,71× (-29 %)** | 🦀 **Rust** |
| **EX13** | [[Exercices/EX13 - ML Gradient Boosted Trees\|Histogram-GBDT (40 arbres prof. 4)]] | Tabulaire / Arbres | 454,0 | **11,65** | 12,38 | **36,7×** | **0,94× (-6 %)** | 🦀 **Rust** |
| **EX14** | [[Exercices/EX14 - ML Reseau de Neurones MLP Adam\|Réseau MLP (16→48→4) + Backprop + Adam]] | Deep Learning | 8 083,9 | 34,86 | **29,14** | **277,4×** | **1,20× (+20 %)** | 🔔 **Rattle** |
| **EX15** | [[Exercices/EX15 - ML Transformer Self-Attention\|Transformer Causal Multi-Head Attention]] | LLM / Séquences | 2 149,7 | 11,91 | **9,660** | **222,5×** | **1,23× (+23 %)** | 🔔 **Rattle** |
| **EX16** | [[Exercices/EX16 - ML SVM Noyau RBF (SMO)\|SVM à Noyau RBF (SMO de Platt)]] | Noyaux & QP Dual | 204,8 | 3,584 | **2,882** | **71,1×** | **1,24× (+24 %)** | 🔔 **Rattle** |
| **EX17** | [[Exercices/EX17 - ML PCA & Decomposition Spectrale\|PCA / SVD Spectrale (Power + Déflation)]] | Spectral / Alg. Lin. | 255,8 | **1,727** | 2,088 | **122,5×** | **0,83× (-17 %)** | 🦀 **Rust** |
| **EX18** | [[Exercices/EX18 - ML KD-Tree & KNN Spatial\|KD-Tree Spatial + 5-NN Branch-and-Bound]] | Spatial / Non-param. | 1 288,2 | 29,86 | **28,27** | **45,6×** | **1,06× (+6 %)** | 🔔 **Rattle** |
| **EX19** | [[Exercices/EX19 - ML Hidden Markov Model (Viterbi)\|Hidden Markov Model (Forward + Viterbi)]] | Modèles Graphiques | 1 033,2 | 50,31 | **37,60** | **27,5×** | **1,34× (+34 %)** | 🔔 **Rattle** |
| **EX20** | [[Exercices/EX20 - ML CNN 2D & Quantification INT8\|Vision CNN 2D + Dense Quantifié INT8]] | Vision & TinyML INT8 | 3 946,5 | **23,40** | 40,93 | **96,4×** | **0,57× (-43 %)** | 🦀 **Rust** |

*(Bilan sur les 10 algorithmes ML : **6 victoires Rattle `proved-o3` vs 4 victoires Rust `-O3 fat-LTO`**, 10/10 binaires prouvés sans preuve manuelle !)*

---

## ✅ 1. Ce qui N'EST PAS une limitation (mythes réfutés par l'expérience)

1. **« Sans `glibc`/`libm`, les fonctions `exp()` et `ln()` du ML vont être lentes ou imprécises » → FAUX**
   - En inspectant `library/core/src/num/elementary/`, on constate qu'Anthropic a porté et prouvé en **Rattle pur** les algorithmes de **Inria CORE-MATH** et **Arm Optimized Routines** (avec même des variantes SIMD `Simd<f64, N>::exp_faithful()` et arrondies au bit exact `exp_nearest()`).
   - Résultat sur `EX11` (480 000 sigmoïdes) et `EX15` (Softmax d'attention) : Rattle est **14 % à 23 % plus rapide que Rust** car `exp()`/`ln()` s'inlinent directement dans la boucle chaude au lieu de passer par un appel externe `libm` !
2. **« Le prouveur formel AnTT va refuser du code ML complexe ou ralentir l'exécutable » → FAUX**
   - Les **5 algorithmes ML** (y compris la récursion de construction d'arbres GBDT de `EX13` et la rétropropagation complète de `EX14`) ont passé **`proved-o3` à 100 % sans aucune preuve manuelle** en dialecte `#![dialect(Rust)]`.
   - Mieux : un binaire Rattle **`proved-o3` est 10 à 18 % plus rapide qu'en `unproved-o3`** (`EX15` passe de `11,84 ms` à `9,58 ms`), car `proved = True` active la compilation unifiée *whole-program* (`whole_program_object`) à travers toute la bibliothèque standard.
3. **« Le backend maison de Rattle ne tiendra pas face à LLVM sur des boucles matricielles CPU » → FAUX sur noyaux denses `i-k-j`**
   - Sur `EX14` (MLP Forward + Backprop + Adam) et `EX15` (projections $Q,K,V,O$ + Self-Attention + LayerNorm), Rattle devance `rustc -O3 fat-LTO` de **+22 % et +23 %** grâce à son ciblage x86-64 AVX2 natif.

---

## ⚠️ 2. Les VRAIES limitations de Rattle sur le Machine Learning

Nos tests et l'audit du compilateur mettent en évidence **5 vraies limites** (1 au niveau génération de code CPU, et 4 structurelles) :

### Limite A — Auto-vectorisation des réductions courtes (`EX12 K-Means++` -29 %, `EX17 PCA/SVD` -17 %) & pochoirs 2D `INT8` (`EX20 CNN 2D` -43 %)
Nos 10 tests ML révèlent précisément les **deux motifs de boucles où LLVM devance nettement l'optimiseur `-O3` actuel de Rattle** :
1. **Réductions scalaires horizontales courtes (`D = 32..40` dans `EX12` et `EX17`)** : LLVM déplie plusieurs accumulateurs vectoriels parallèles pour masquer la latence d'addition flottante, là où Rattle conserve davantage de latence série.
2. **Convolutions 2D imbriquées à effets de bord (`padding`) + produits élargis `i8 × i8 → i32` (`EX20`, `23,4 ms` en Rust vs `40,9 ms` en Rattle)** : sur 7 boucles imbriquées avec tests de bord `if cc >= 0 && cc < W`, LLVM sépare automatiquement le cœur de l'image des bordures (*loop unswitching / peeling*), supprime tous les branchements et *bounds checks* internes et vectorise le produit scalaire entier `i8 → i32`. Rattle exécute encore les gardes de bord à chaque pas du filtre `3×3`.
- *Contournement en Rattle* : séparer manuellement la boucle intérieure sans bord + écrire explicitement `Simd<T, N>` et des contrats `requires`/`ensures` éliminant les *bounds checks*.

### Limite B — Pas de GPU (CUDA / ROCm / Metal) & FFI C/BLAS incompatible avec la preuve de bout en bout
C'est **la limite n°1 pour le ML industriel à grande échelle** :
- En production, Python (via PyTorch/JAX) et Rust (via `candle`/`tch`/`ort`) n'exécutent pas les gros GEMM en boucles CPU : ils appellent **cuBLAS, FlashAttention, TensorRT, MKL ou OpenBLAS**.
- Rattle ne cible aujourd'hui **qu'un processus utilisateur CPU Linux x86-64** (aucune cible GPU/PTX/Vulkan).
- Surtout, dans le modèle de menace de Rattle (`THREAT_MODEL.md`), **tout appel FFI vers du C/C++/CUDA prend son contrat comme axiome non vérifié, et aucun théorème ne couvre plus l'exécutable final** : appeler OpenBLAS ou cuBLAS fait perdre tout l'intérêt fondamental de Rattle (la preuve jusqu'aux octets machine).

### Limite C — Zéro écosystème ML, pas d'autograd ni de macros procédurales
- Comme expérimenté sur `EX14 (MLP + Adam)`, il n'existe ni graphe d'autodifférentiation (*autograd*), ni `proc-macro` pour dériver automatiquement les passes arrière, ni gestionnaire de paquets (tout repose sur un monorepo Bazel).
- De plus, l'encodage de tenseurs fortement typés par *const-generics* imbriqués se heurte à une limite de profondeur de types génériques (128 par défaut, sans vérification statique complète contre l'abort runtime).

### Limite D — Latence de re-vérification formelle & coût des preuves sur flottants hors dialecte Rust
- Une fois `std` en cache (~6 min la toute première fois), recompiler et **prouver** les 15 binaires prend **~50 s** (contre **~4,7 s** pour Rust et **~2–8 s** pour Rattle `--unproved`). L'itération rapide impose donc de développer en `--unproved` puis de prouver en fin de cycle.
- Nos 5 algorithmes ML sont prouvés **sûrs en mémoire** via `#![dialect(Rust)]`. Si l'on voulait prouver en **Rattle pur** la *correction mathématique fonctionnelle* d'un algorithme ML (absence garantie de `NaN` sans `MaybeNan`, bornes d'erreur d'arrondi IEEE-754 sur `Adam` ou `Softmax`), il faudrait écrire des spécifications et preuves substantielles en **AnTT**.

### Limite E — Pas de types bas-niveau ML spécialisés (`f16`, `bf16`, `fp8`, intrinsèques AMX/AVX-512 VNNI)
- Rattle ne fournit que `f32` et `f64` (ainsi que `Simd<T, N>` jusqu'à 64 voies sur les types standards), sans support natif des formats demi-précision IA (`bf16`, `fp16`, `fp8`) ni d'assembleur inline libre `asm!` (seules des `asm fn` entièrement prouvées contre le modèle x86 sont admises).

---

## 🧭 Verdict : Quand utiliser (ou non) Rattle pour du ML ?

| Cas d'usage Machine Learning | Pertinence de Rattle | Pourquoi ? |
|---|---|---|
| **Entraînement Deep Learning / LLM massif (GPU)** | ❌ **Inadapté** | Pas de cible GPU/CUDA, pas de `bf16`/`fp8`, FFI vers cuBLAS hors preuve, pas d'autograd. |
| **Prototypage Data Science & Recherche ML** | ❌ **Inadapté** | Pas d'écosystème type NumPy/PyTorch/scikit-learn ni de notebooks interactifs. |
| **Inférence CPU critique & sûre (Edge, Médical, Aéro, Défense, Garde-fous IA)** | ✅ **Excellent candidat** | Performances CPU `-O3` égales ou supérieures à Rust (+14 % à +23 % sur LogReg, MLP, Self-Attention), **zéro dépendance `glibc`/`libm`**, binaire statique prouvé sans corruption mémoire jusqu'aux octets x86-64 ! |
| **Pré/Post-processing ML, Tokenizers BPE, Rag/Scoring GBDT embarqué** | ✅ **Très fort** | Allocateur **Mimalloc** vérifié ultra-rapide sur les chaînes/tables (`EX05` +44 %) et GBDT à 5 % de LLVM (`EX13`). |
