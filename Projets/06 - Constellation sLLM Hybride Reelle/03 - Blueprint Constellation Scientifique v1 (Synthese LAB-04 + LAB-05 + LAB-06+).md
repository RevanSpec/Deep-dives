---
type: analyse-globale
projet: LAB-06
titre: Blueprint d'Architecture — 1ʳᵉ Constellation Scientifique v1 (Synthèse LAB-04 + LAB-05 + LAB-06+)
date_creation: 2026-12-31
date_maj: 2027-01-01
statut: termine
tags:
  - cat/analyse
  - lab
  - lab04
  - lab05
  - lab06
  - constellation-sllm
  - architecture
  - sciences
  - lean4
  - rattle
  - rust
  - cuda
---

# 🧬 Blueprint d'Architecture — 1ʳᵉ Constellation Scientifique v1 (`Math · Physique · Code Sciences · Validation · Lean 4 · Rédaction Académique`)

← [[00 - Dashboard Projet|Dashboard LAB-06]] | [[Synthese - LAB-06 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse i5 + RTX 3070]] | [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|Synthèse i7 + RTX A1000]] | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|Synthèse LAB-04]] | [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet|LAB-05 Rattle-CUDA]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!abstract] Objectif de ce Document
> Consolider **toutes les lois empiriques mesurées** dans **`LAB-04`** (`24` architectures NN *from scratch* en `Python+` / `Rust` / `Rattle proved-o3`), **`LAB-05`** (`Rattle-CUDA proved-o3` sur `RTX 3070` et `RTX A1000`) et **`LAB-06` + `LAB-06+`** (vrais modèles ouverts `~3,29 Go`, 6 frontières IPC, `mmap`, 5 placements hétérogènes, séquences longues `2 048` et saturation réelle `6 GiB VRAM`) en une **spécification technique actionnable** pour construire la **1ʳᵉ Constellation Scientifique** sur tes deux machines réelles :
> - **Profil Nomade (`6 GiB` VRAM)** : `i7-13700H (14C/20T) + Intel UHD (RPL-P) + RTX A1000 6GB + 32 Go DDR5` (Linux natif),
> - **Profil Fixe (`8 GiB` VRAM)** : `i5-10600KF (6C/12T) + RTX 3070 8GB + 32 Go DDR4` (sans plafond thermique partagé).

---

## 1. Les 8 Lois Empiriques qui Fixent les Spécifications (`LAB-04` + `LAB-05` + `LAB-06+`)

Aucune décision d'architecture ci-dessous n'est arbitraire — chacune découle directement d'une mesure vérifiée :

| # | Loi empirique mesurée | Chiffres clés prouvés (`LAB-04` / `LAB-05` / `LAB-06+`) | Conséquence directe pour la Constellation Scientifique |
|---|---|---|---|
| **L1** | **Inversion de maîtrise `P4+` (`Rattle proved-o3` Maître → `dlopen` FFI `Rust/CUDA`)** | `i7` : **`23,61 req/s`** (`+28,2 %` vs `P1`, `TTFT P99 -60,4 %`) ; **`i5+RTX 3070` : `16,04 req/s` à `N=64` (`2,00×` vs `P1` `8,02 req/s`, zéro mur thermique, `3,6×` > `P4` Rayon !)** ; FFI `1,5`–`4,8 ns/call` | **`Rattle proved-o3` doit être le processus maître** (plan contrôle, `AnTT`, routeur, vérif, `Mamba 1T` concurrent), appelant `Rust` / `CUDA` via `dlopen` zéro-copie — **indispensable sur DDR4 où `Rayon` s'effondre**. |
| **L2** | **Loi des deux régimes IPC** | Micro-étages `<= 3 ms` & tenseurs `>= 384 KiB` : seuls **`FFI` (`1,5–4,8 ns`)**, **`SHM+futex` (`0,45–0,50 µs`, `0 %` CPU idle)** survivent (même sous WSL2 où `UDS`/`gRPC` paient `5×`–`9×`). `HTTP/1.1 JSON` explose (`46,7–80,7 ms` à `2 MiB`). | **Interdiction absolue de `HTTP/JSON` entre experts internes ou sur des tenseurs.** Utiliser **`FFI`** en in-process et **`SHM+futex`** (ou `UDS binaire` sous Linux natif) vers les oracles isolés (`Lean 4`, `SymPy`, sandbox code). |
| **L3** | **Interdiction du *PCIe Swapping* de gros modèles** | Rechargement PCIe réel : `56–126 ms` (Gen4) et **`81–274 ms` (Gen3)** → **`29,3 %`–`31,3 %` du temps brûlé en swap** (`P4+` bat `P1 Swap` par **`2,02×` Gen4** et **`2,79×` Gen3**, `15,18` vs `5,45 req/s`). | **Ne PAS charger 6 modèles distincts de 2–3B en VRAM !** Utiliser **1 à 2 troncs GQA résidents + adaptateurs Multi-LoRA dynamiques (`~25–60 Mo`/expert)** qui ne nécessitent **aucun swap de modèle**. |
| **L4** | **Règle d'or de placement CPU vs dGPU GDDR6** | `BitNet-2B` : `10,6–21,6 ms` dGPU vs `64–400 ms` CPU (`6×–18,5×`) → **dGPU obligatoire** (+ `cuGraph` sous WSL2). `Mamba-130M` : **`Rattle 1T × 8` bat le dGPU sur les 2 stations** (`198,4` > `128,6 tok/s` `i7` ; **`74,9` > `59,9 tok/s` `i5`**, `0 MiB` VRAM) ! | **dGPU** = tous les décodeurs GQA (`1,5B`–`7B` `Q4_0`, `117,9 tok/s` sur `RTX 3070` `1,5B`!) + `BitNet-2B` (`497 MiB`). **CPU** = `Mamba SSM` (**`Rattle 1T` obligatoire**, jamais Rayon), `MiniLM`, `Routeur/AnTT`, `GNN/GAT`, `KAN`, `Neural ODE`, oracles `Lean 4`/CAS. |
| **L5** | **Point de croisement Long Contexte $L^* = 512$–$1\,024$ (`Mamba O(1)` vs `GQA O(L)`)** | À `L = 2 048` : `Qwen-1.5B` tombe à `14,3–17,0 tok/s` (`TPOT 58,7–70,1 ms`, **`3 640 MiB` KV** / 32 sess.) ; **`Mamba` reste plat (`17,9 ms` `i7` / `30,2 ms` `i5 Rattle 1T`, `90 MiB` état = `40×`–`108×` plus petit !)** | **Tout document / article / log `> 1 024` tokens passe d'abord par `Mamba SSM` sur CPU `Rattle 1T`** (compression/résumé/extraction structurée à état $O(1)$) avant d'alimenter les décodeurs GQA en contexte court et propre (`<= 2 048` tokens, **KV-cache `FP16` ou `Q8_0` obligatoire**). |
| **L6** | **`Rattle-CUDA proved-o3` à parité/devant `Rust/CUDA` avec `-70` à `-90 Mo` RAM + `cuGraph` vital sous WSL2** | `Qwen2.5-0.5B Q4_0` : `137,0` (`RTX A1000`, `-18,8 %` TTFT, `-90 Mo` RAM) et **`161,6 tok/s` (`196` pic, `477 Mo` RSS sur `RTX 3070`)** ; `BitNet`/`Mamba` eager subissent `2,1×` de taxe WDDM sous WSL2 sans `cuGraph`. | Piloter les kernels PTX `Q4_0`/`Q6_K`/`I2_S` + **`cuGraph` obligatoire sous WSL2** depuis **`Rattle-CUDA proved-o3`** (avec garde-fou statique VRAM `AnTT`). |
| **L7** | **Spécialistes Non-LLM natifs (`LAB-04` F1/F4/F6/F7)** | `Rust` écrase `Python+` sur **`GNN CSR` (`5,2×`, `12,9 µs`)**, **`KAN B-Splines` (`3,0×`, `5,8 µs`)**, **`Neural ODE` (`8,2×`)**, **`NTM` (`5,3×`)** ; `Rattle` écrase sur **`GAT` (`6,7×`, `3,2 Mo`)**, **`BitNet`/`Mamba`**, **`SNN garde-fou` (`0,8 Mo`)**. | Ne pas demander à un LLM de faire ce qu'un **spécialiste structurel natif** fait `1 000×` plus vite : `GNN/GAT` pour les graphes `Mathlib4`/AST, `KAN`/`ODE`/`FFT` pour la physique numérique, `SNN`/`ResMLP` pour le garde-fou. |
| **L8** | **Rôle sain de l'iGPU `Intel UHD` + `Warm mmap`** | `Warm mmap` **`10×`–`35×`** > `read()` (`48,7 ms` / `2,22 Go`). L'iGPU `Intel UHD` inflige `+14,6 %` à `+21,7 %` de contention DDR5 au CPU sur 2B mais abaisse le CPU de `27 °C`. | **Jamais d'expert interactif sur l'iGPU.** Réserver l'iGPU `wgpu` à l'**indexation vectorielle *background*** (embeddings de corpus PDF/arXiv/Mathlib hors chemin critique) et charger tous les poids/LoRA par **`mmap` zéro-copie**. |

---

## 2. Architecture Globale — Topologie `P4+` de la 1ʳᵉ Constellation Scientifique

```mermaid
flowchart TD
    USER["Requête Scientifique\n(Math · Physique · Code · Hypothèse · Lean 4 · Article LaTeX)"] --> MASTER

    subgraph CPU_RATTLE["CPU DDR5 — Processus Maître Rattle proved-o3 (AnTT · 0 unsafe logique · ~150 Mo + Mamba)"]
        MASTER["Orchestrateur Maître + Garde-fou VRAM AnTT\n(budget <= 6 144 / 8 192 MiB prouvé compile-time)"]
        RTR["Routeur Multi-Tâches ResMLP + Hopfield\n(12,8 µs · 2,4 Mo · routage multi-experts & DAG)"]
        VERIF_FAST["Vérificateur Rapide & Analyse Dimensionnelle SI\n(SNN/ResMLP + vérif unités prouvée AnTT)"]
        MAMBA["Expert Ingestion & Long Contexte (8k → 64k+ tok)\nMamba-2 SSM (130M–780M) · Rattle 1T Simd8 × K\n(198 tok/s CPU · état O(1) 2,8–12 MiB · 0 MiB VRAM)"]
        GAT["Sélecteur de Prémisses & Graphe Citations\nGAT 4-Head (Rattle 3,2 Mo) + GNN CSR (Rust 12,9 µs)"]
    end

    subgraph CPU_RUST["CPU DDR5 — Backend Rust cdylib (dlopen FFI 1,5 ns/call · zéro-copie)"]
        ENC["Encodeur Sémantique (MiniLM / bge-small)\n15 ms/req · Warm mmap 0,8 ms"]
        SCI_NAT["Moteurs Scientifiques Natifs (LAB-04)\nKAN B-Splines (5,8 µs) · Neural ODE (8,2×) · rustfft"]
    end

    subgraph ORACLES["CPU DDR5 — Oracles Déterministes Isolés (UDS Binaire / SHM+futex · 0 % hallucination)"]
        LEAN["Noyau Lean 4 (lean --server / lake)\nK = 4–8 branches de preuve en parallèle"]
        CAS["Oracle Symbolique & Numérique\nSymPy / CAS Rust + Sandbox Python/Rust/CUDA"]
    end

    subgraph DGPU["dGPU RTX A1000 6GB / RTX 3070 8GB — Rattle-CUDA proved-o3 (PTX Q4_0/Q6_K/I2_S + cuGraph + KV FP16)"]
        TRUNK["Tronc Principal Résident GQA Q4_0/Q4_K_M\n(Profil 6 GiB : Qwen2.5-Math/Coder-3B ~1,9 GiB\nou Duo 1,5B Math + 1,5B Coder ~2,0 GiB · Profil 8 GiB : 7B ~4,4 GiB)"]
        LORA["Banque Multi-LoRA Hot-Swap (< 1 ms, ~30 Mo/adaptateur)\nLoRA-Math · LoRA-Physique · LoRA-Code · LoRA-Lean4 · LoRA-LaTeX · LoRA-Critic"]
        BITNET["Spécialiste Rapide & Critic BitNet-b1.58-2B I2_S\n(497 MiB VRAM · 94,6 tok/s · KV court <= 512 tok)"]
    end

    subgraph IGPU["iGPU Intel UHD (wgpu Vulkan — Hors Chemin Critique)"]
        IDX["Indexation Corpus ArXiv / Mathlib4 / PDFs\n(batch embeddings asynchrone la nuit / au repos)"]
    end

    MASTER -->|"FFI 1,5 ns"| ENC --> RTR
    RTR -->|"Doc/Article > 1k tok"| MAMBA
    RTR -->|"Graphe Mathlib / AST / Biblio"| GAT
    RTR -->|"Loi physique / ODE / FFT"| SCI_NAT
    RTR -->|"Raisonnement / Code / Preuve / LaTeX"| TRUNK
    LORA -. "Injection rang r=16..32" .-> TRUNK
    RTR -->|"Filtre rapide / Tri / JSON"| BITNET
    TRUNK <-->|"UDS Bin / SHM+futex (5–15 µs)\nBoucle Best-of-N"| LEAN
    TRUNK <-->|"UDS Bin\nVérif symbolique & tests"| CAS
    TRUNK & MAMBA & LEAN & CAS --> VERIF_FAST --> OUT["Réponse Vérifiée\n(Preuve Lean 4 / Code testé / Équations homogènes / LaTeX sourcé)"]
```

---

## 3. Spécification Détaillée par Expert (Les 6 Experts de la Constellation Scientifique)

### Tableau Maître — Quoi Utiliser pour Chaque Expert (Modèle, Architecture, Langage, Placement, Vérification)

| Expert | Architecture & Modèle Recommandé *(Profil 6 GiB / Profil 8 GiB)* | Format & Quant | Langage / Runtime | Placement Silicium | Frontière IPC | Vérificateur / Oracle Associé |
|---|---|---|---|---|---|---|
| **0. Plan Contrôle, Routeur & Garde-fou** | `all-MiniLM-L6-v2` / `bge-small` (Encodeur) + `ResMLP/Hopfield` (Routeur) + `AnTT` Budget Gate | `SafeTensors FP32` (`mmap`) | **`Rattle proved-o3`** (Maître + Routeur) + `Rust` (Encodeur) | **CPU DDR5** (`0 MiB` VRAM, `~95 Mo` RAM) | **`FFI dlopen` (`1,5 ns/call`)** | Preuve statique **`AnTT`** (`VRAM <= budget`, `route < K`, `mmap` borné) |
| **1. Mathématiques** *(algèbre, analyse, preuves informelles, étapes)* | **6 GiB** : **`Qwen2.5-Math-1.5B-Instruct`** (`~1,0 GiB`) ou tronc **`3B` + `LoRA-Math`** · **8 GiB** : **`Qwen2.5-Math-7B-Instruct`** (`~4,4 GiB`) | `GGUF Q4_0` / `Q4_K_M` (+ `Q6_K` head) · **KV `FP16`** | **`Rattle-CUDA proved-o3`** (`PTX` + `cuGraph`) | **dGPU RTX** | `FFI` (maître → CUDA) + **`UDS Bin`** → CAS | **CAS Symbolique** (`SymPy` / moteur symbolique Rust) vérifiant chaque identité algébrique & dérivée/intégrale |
| **2. Physique** *(modélisation, EDP, ordres de grandeur, homogénéité)* | **Langage** : Tronc GQA + **`LoRA-Physique`** (`~35 Mo`) · **Calcul natif** : **`KAN B-Splines`** (`EX03`), **`Neural ODE LTC`** (`EX22`), **`FFT/FNO`** (`EX12`) | `LoRA FP16` + poids natifs `FP32` (`mmap`) | **`Rattle-CUDA`** (LLM) + **`Rust`** (`KAN`/`ODE`/`rustfft`) + **`Rattle proved-o3`** (vérif SI) | **dGPU** (LLM) **\|\| CPU DDR5** (`KAN`/`ODE`/SI) | **`FFI` (`1,5 ns`)** | **Analyse Dimensionnelle SI déterministe (`Rattle proved-o3`)** + vérification numérique d'invariants (énergie, flux, limites asymptotiques) |
| **3. Code Orienté Sciences** *(`Python/NumPy`, `Rust`, `CUDA/PTX`, algos numériques)* | **6 GiB** : **`Qwen2.5-Coder-1.5B-Instruct`** *(déjà validé `LAB-06+` : `53,6 tok/s`, `890 MiB`)* ou **`Qwen2.5-Coder-3B`** (`1,9 GiB`) · **8 GiB** : **`Qwen2.5-Coder-7B`** (`4,4 GiB`) + **`GNN AST`** (`EX17`) | `GGUF Q4_0` / `Q4_K_M` + graphe `CSR` | **`Rattle-CUDA proved-o3`** (générateur) + **`Rust`** (`GNN CSR` `12,9 µs` + runner) | **dGPU** (Coder) **\|\| CPU DDR5** (`GNN` + sandbox) | `FFI` + **`UDS Bin`** → Sandbox compilateur/tests | **Exécution réelle en sandbox isolée** (`cargo test`, `pytest`, vérif `max_abs_diff < 1e-5`, stabilité numérique, `nvcc`/NVRTC) |
| **4. Validation d'Hypothèses** *(critique logique, contre-exemples, détection d'erreurs)* | **3 niveaux** : (1) **`BitNet-b1.58-2B-4T`** (`497 MiB`, `94,6 tok/s`, KV court) · (2) **Moteur contre-exemples & intervalles** · (3) **`LoRA-Critic / PRM 1,5B`** | `GGUF I2_S` (`BitNet`) + `LoRA FP16` | **`Rattle-CUDA`** (`BitNet`/Critic) + **`Rattle proved-o3`** (contrôles déterministes) | **dGPU** (`BitNet` + `Critic`) **\|\| CPU** (sondes numériques) | `FFI` + **`UDS Bin`** | **Principe anti-auto-validation** : un générateur ne se note jamais seul ; chaque étape est testée par contre-exemple numérique aléatoire + vérif dimensionnelle + score *Process Reward Model* |
| **5. Lean 4** *(formalisation, tactiques, sélection de lemmes `Mathlib4`)* | **Générateur tactiques** : **`DeepSeek-Prover-V1.5-RL`** / **`Goedel-Prover`** / **`Qwen2.5-Coder + LoRA-Lean4`** (`1,5B`–`7B`) + **`GAT 4-Head` + `GNN CSR`** (*Premise Selection* sur le graphe `Mathlib4`) | `GGUF Q4_0` / `Q4_K_M` + index `Mathlib4` `CSR` (`mmap`) | **`Rattle-CUDA`** (tactiques) + **`Rattle proved-o3`** (`GAT` `3,2 Mo`) + **`Rust`** (arbre MCTS/Best-First) | **dGPU** (tactiques) **\|\| CPU DDR5** (`K=4..8` serveurs **`lean`** en parallèle !) | **`UDS Bin` / `SHM+futex`** (`~5–15 µs`, `0 %` CPU idle) | **Noyau `Lean 4` (`lean --server` / `lake`) = Oracle absolu (`0 %` d'hallucination)** : une preuve n'est acceptée que si `sorry = 0` et `exit 0` du noyau ! |
| **6. Rédaction Académique** *(synthèse longue, LaTeX, biblio, cohérence `8k–64k` tok)* | **Ingestion long contexte** : **`Mamba / Mamba-2 SSM` (`130M` → `780M` / `1,4B`)** · **Rédaction LaTeX** : Tronc **`Qwen2.5-3B/7B` + `LoRA-Academic-LaTeX`** · **Index biblio** : `MiniLM` + `GAT` citations | `SafeTensors`/`Q8_0` (`Mamba`) + `LoRA FP16` | **`Rattle proved-o3 1T Simd<f32, 8> × K`** (`Mamba` `198 tok/s`!) + **`Rattle-CUDA`** (`LaTeX`) | **CPU DDR5** (`Mamba` `0 MiB` VRAM) **\|\| dGPU** (`LaTeX`) **+ iGPU UHD** (indexation PDF/arXiv asynchrone) | **`FFI`** (en processus maître `Rattle`) | **Compilateur `pdflatex`/`tectonic` + vérificateur de citations/chiffres en `Rust`** (chaque nombre cité dans le texte est vérifié contre le JSON source, zéro chiffre inventé !) |

---

## 4. Pourquoi chaque Choix d'Expert Est Optimal (Analyse Technique Approfondie)

### 4.1 Pourquoi **1 Tronc Mutualisé + Multi-LoRA** au lieu de 6 Modèles GQA Séparés ?
`LAB-06+` Point 1 vient de le chiffrer sans appel : recharger un seul modèle `1,5B` sur PCIe coûte **`126,2 ms`** (et `~280 ms` pour un `3B`, `~600 ms` pour un `7B`). Avec 6 experts chargés/évincés à la demande sur `6 GiB VRAM`, **30 % à 50 % du temps est détruit en *PCIe thrashing*** (`P1_spillover` chute de `12,13` à `6,01 req/s`).
En revanche, un adaptateur **LoRA rang `r = 16` sur `Qwen2.5-3B`** pèse seulement **`~28–45 Mo`** (`< 1,5 %` du modèle de base) : on peut garder **TOUS les 6 adaptateurs LoRA (`~200 Mo` au total) résidents en VRAM en permanence** et commuter d'expert (`Math` ↔ `Physique` ↔ `Code` ↔ `Lean4` ↔ `Critic` ↔ `LaTeX`) en **`< 0,1 ms` (zéro swap PCIe !)**.

### 4.2 Pourquoi **Mathématiques + Physique** ont besoin d'un Couplage Neuro-Symbolique (`LAB-04` + `LAB-06+`)
Un sLLM de `1,5B`–`7B` est brillant pour **proposer** un changement de variable, une dérivation ou un ansatz physique, mais faillible sur l'algèbre longue et l'arithmétique flottante.
- En **Mathématiques** : le tronc GQA `Rattle-CUDA` génère la stratégie et les étapes, tandis qu'un oracle CAS (`SymPy` / Rust) vérifie symboliquement `simplify(lhs - rhs) == 0` à chaque égalité via `UDS binaire` (`5 µs` de transport, hors calcul CAS).
- En **Physique** :
  1. Le **vérificateur dimensionnel SI** écrit en **`Rattle proved-o3`** (0 `unsafe`, unités encodées en vecteurs d'exposants `[M, L, T, I, Θ, N, J]`) intercepte instantanément toute équation non homogène.
  2. Pour la modélisation continue et la découverte de lois depuis des données expérimentales, **`LAB-04`** a prouvé que **`KAN B-Splines` (`EX03`, Rust `5,8 µs` P99, `3,0×` vs `Python+`)**, **`Neural ODE LTC` (`EX22`, Rust `8,2×`)** et **FFT (`EX12`, `rustfft`)** tournent nativement sur CPU DDR5 avec une empreinte `< 15 Mo` RAM — offrant à l'expert Physique de vrais outils de calcul différentiel et spectral à côté du LLM.

### 4.3 Pourquoi **Lean 4** est l'Archétype Parfait de l'Architecture Hybride `P4+`
Une recherche de preuve Lean 4 (*Best-First / MCTS*) alterne :
1. **Sélection de prémisses (`Premise Selection`)** dans le graphe `Mathlib4` (`~150k` théorèmes) → **`GNN CSR` (`Rust`, `12,9 µs`) + `GAT 4-Head` (`Rattle proved-o3`, `3,2 Mo` RAM)** sur CPU DDR5 (`LAB-04 F6`).
2. **Génération de $B = 4..8$ tactiques candidates** → **dGPU RTX (`Rattle-CUDA`)** sur contexte très court (`goal state <= 512` tokens → zone où `Qwen2.5` tourne à pleine vitesse `47–137 tok/s` et consomme `< 30 MiB` KV!).
3. **Vérification simultanée des $K = 4..8$ branches par le noyau `Lean 4`** → **CPU DDR5** (`14C/20T` sur `i7-13700H`) en parallèle complet avec le dGPU qui génère déjà les tactiques de la branche suivante !
> **Synergie parfaite** : le dGPU reste saturé en génération courte (`TTFT < 250 ms`), pendant que les cœurs CPU vérifient formellement les preuves dans `Lean 4` via `UDS`/`SHM+futex` (`0 %` CPU idle quand le noyau attend).

### 4.4 Pourquoi **Rédaction Académique** exige `Mamba SSM` en `Rattle 1T` sur CPU DDR5 (`LAB-06+` Points 2 & 4)
La rédaction académique ingère des **contextes très longs** (articles PDF `8k–32k` tokens, notes de labo, tableaux de résultats, bibliographie).
- `LAB-06+` Point 4 a montré qu'à **`L = 2 048`** tokens seulement, `Qwen2.5-Coder-1.5B` chute à **`14,3 tok/s`** (`TPOT 70,1 ms`) et consomme **`3 640 MiB`** de KV-cache (FP32) / **`1 820 MiB`** (FP16) sur 32 sessions — rendant le long contexte pur Transformer intenable sur `6 GiB VRAM`.
- À l'inverse, **`Mamba` en `Rattle proved-o3 1T Simd<f32, 8>`** garde un état strictement constant **`O(1)` (`2,81 MiB/session`)** et atteint **`198,4 tok/s`** sur `8` cœurs CPU DDR5 (**`1,54×` plus vite que la `RTX A1000`**, pour **`0 MiB` de VRAM**!).
- **Pipeline en 2 temps** : `Mamba SSM` (CPU `Rattle 1T`) digère et structure les longs corpus (`8k–64k` tok) en fiches factuelles sourcées `< 1 500` tokens, puis le tronc GQA + `LoRA-LaTeX` (dGPU `Rattle-CUDA`) rédige la prose académique proprement formatée, suivie d'un passeur `Rust` qui **vérifie que chaque valeur numérique et chaque clé BibTeX correspond exactement aux JSON / références sources**.

### 4.5 Pourquoi **Validation d'Hypothèses** combine `BitNet-2B` (dGPU) + Oracles Déterministes
- `LAB-06` J3 a tranché : **`BitNet-b1.58-2B-4T I2_S` doit résider sur dGPU** (`497 MiB` VRAM, **`94,6 tok/s`**) et **jamais sur CPU (`64,4 ms`) ni iGPU (`126,6 ms`)**, et doit rester **strictement confiné aux contextes courts (`<= 512` tokens)** car son KV-cache (`30L, 5 KV`) explose à `4 875–9 750 MiB` à `L = 2 048`.
- Sur contextes courts (`<= 512` tokens), il forme un **pré-vérificateur / routeur critique ultra-rapide** (`497 MiB`, `< 11 ms/tok`) devant l'adaptateur `LoRA-Critic` et les oracles symboliques/numériques (génération automatique de cas limites, tests dimensionnels, contre-exemples Monte-Carlo en `Rust`).

---

## 5. Budgets Mémoire Vérifiés (`6 GiB` Laptop vs `8 GiB` Desktop)

### Profil A — Station Nomade `i7-13700H + Intel UHD + RTX A1000 6GB + 32 Go DDR5` *(Budget strict `<= 6 144 MiB` VRAM)*

| Composant | Tier | Empreinte VRAM (`RTX A1000`) | Empreinte RAM (`DDR5 32 Go`) | Rôle |
|---|---|---:|---:|---|
| Contexte CUDA + PTX + buffers scratch | **dGPU** | `~220 MiB` | `~180 Mo` | `Rattle-CUDA proved-o3` (`-90 Mo` vs Rust) |
| **Tronc 1** : `Qwen2.5-Math-1.5B-Instruct Q4_0` *(ou tronc unique `3B Q4_0`)* | **dGPU** | `~980 MiB` *(ou `1 905`)* | `mmap` partagé | Mathématiques · Physique · Validation (`PRM`) |
| **Tronc 2** : `Qwen2.5-Coder-1.5B-Instruct Q4_0` *(déjà validé !)* | **dGPU** | `890 MiB` *(ou inclus dans `3B`)* | `mmap` partagé | Code Sciences · Lean 4 tactiques · LaTeX |
| **Banque 6 LoRA** (`Math`, `Phys`, `Code`, `Lean4`, `Critic`, `LaTeX`, `r=16`) | **dGPU** | `~210 MiB` | `~210 Mo` | Commutation d'expert `< 0,1 ms`, **0 swap PCIe** |
| **Spécialiste rapide** : `BitNet-b1.58-2B-4T I2_S` *(KV court `<= 512`)* | **dGPU** | `497 MiB` | `mmap` partagé | Filtrage rapide · Tri · Extraction JSON (`94,6 tok/s`) |
| **Pool KV-Cache `FP16` PagedAttention** *(16 sessions × `2 048` tok + BitNet court)* | **dGPU** | **`~1 950 MiB`** | — | **Obligation `FP16`/`Q8_0` KV** (divise par `2×`–`4×` le coût `FP32` mesuré en `LAB-06+`) |
| **Maître `Rattle proved-o3`** (`Routeur` + `AnTT` + `Vérif SI` + `GAT Mathlib`) | **CPU DDR5** | **`0 MiB`** | `~25 Mo` | Contrôle formel `0 unsafe` (`12,8 µs`) |
| **Encodeur + Spécialistes Natifs** (`MiniLM` + `GNN CSR` + `KAN` + `ODE`) | **CPU DDR5** | **`0 MiB`** | `~180 Mo` | Embeddings + AST/Mathlib + Physique numérique |
| **Expert Long Contexte** : `Mamba / Mamba-2 SSM` (`130M` → `780M`, `Rattle 1T × 4–8`) | **CPU DDR5** | **`0 MiB`** | `~550–1 600 Mo` | `198 tok/s` (`130M`), état $O(1)$ `90 MiB` / 32 sess. |
| **Oracles Déterministes** (`Lean 4 × 4` + `SymPy` + Sandbox tests) | **CPU DDR5** | **`0 MiB`** | `~4 000–6 000 Mo` | Vérification formelle et numérique parallèle |
| **Indexation Corpus *Background*** (`wgpu` embeddings PDF/arXiv) | **iGPU UHD** | **`0 MiB`** | `~500 Mo` | Actif uniquement hors chemin critique |
| **TOTAL PROFIL A (`6 GiB`)** | **Hybride `P4+`** | **`~4 747 MiB / 6 144 MiB` (`77 %` ✅)** | **`~6,5–8,5 Go / 32 Go` (`26 %` ✅)** | **Marge sécurité `~1,4 GiB` · `0` swap PCIe · `0` OOM (`AnTT`)** |

### Profil B — Station Fixe `i5-10600KF + RTX 3070 8GB + 32 Go DDR4` *(Validé empiriquement `LAB-06` & `LAB-06+`)*

- **Bande passante GDDR6 mesurée (`2,20×` > `RTX A1000`)** : `Qwen2.5-Coder-1.5B Q4_0` tourne déjà à **`117,9 tok/s`** sur la `RTX 3070` (`2,20×` vs `53,6 tok/s` sur laptop), et un tronc `Qwen2.5-3B` / `7B` (`~4,40 GiB Q4_0`) + 6 LoRA (`~350 MiB`) + `BitNet-2B` (`497 MiB`) + KV `FP16` (`~1,5–2,0 GiB`) tient sous Linux natif (`~7,50 / 8,19 GiB`).
- **Attention budget WDDM sous Windows + WSL2** : le bureau Windows consomme `~1,9–2,0 GiB` de VRAM sur la `RTX 3070` (`~6,1 GiB` utiles pour WSL2) — soit **exactement le même budget utile que le Profil A (`6 GiB`)** tant que la station reste sous Windows+WSL2 (passer en dual-boot Linux natif récupère `+2 GiB` VRAM et supprime la taxe WDDM `2,1×` sur les lancements *eager* !).
- **Avantage thermique Desktop vérifié empiriquement** : aucune baisse de cadence entre `N = 16` (`15,49 req/s`) et `N = 64` (**`16,04 req/s`**, **`2,00×`** devant `P1 Tout-dGPU` `8,02 req/s`), et sur `DDR4-2400`, le moteur **`Rattle 1T Simd8`** (`74,9 tok/s` vs `9,7 tok/s` `Rust Rayon`) est la clé qui rend `P4+` gagnant (`2,79×` > `PCIe Gen3 Swap`).

---

## 6. Feuille de Route Pragmatique d'Implémentation (De `LAB-06+` vers la `v1` Fonctionnelle)

| Phase | Objectif concret | Briques déjà prêtes (issues de `LAB-04` → `LAB-06+`) | Nouvelles briques à construire |
|---|---|---|---|
| **Phase 1 — Socle `P4+` Production** | Passer le prototype `rattle_master_orchestrator` en service utilisable avec **KV-cache `FP16` + *PagedAttention* + `cuGraph` + Multi-LoRA** | `rattle_master_orchestrator` (`proved-o3`), `rcuda_sys`, `lab06_llm_kernels.ptx` (`Q4_0`/`Q6_K`/`I2_S`), `AnTT` contracts (`3/3`), `PagedAttention` (`LAB-05 EX10`), `SHM+futex`/`UDS` | Kernel CUDA `KV FP16` + préfill *chunked* GEMM (`cuBLAS` `LAB-05`, supprimant le préfill token-par-token $O(L^2)$ lent de `Point 4` !) + injection `LoRA` dans `qwen_cuda.rs` |
| **Phase 2 — Couche Neuro-Symbolique (Code + Math + Physique)** | Connecter les premiers vrais oracles déterministes derrière `UDS binaire` | `Qwen2.5-Coder-1.5B Q4_0` (déjà validé à `53,6 tok/s`), `KAN`/`ODE`/`GNN` (`LAB-04`) | Connecteur `UDS` vers `SymPy` + vérificateur dimensionnel SI en **`Rattle proved-o3`** + sandbox `cargo`/`pytest` |
| **Phase 3 — Expert `Lean 4` en Boucle Fermée** | Preuve automatique assistée (`Best-of-N` + sélection de prémisses `Mathlib4`) | `GAT 4-Head` (`Rattle`), `GNN CSR` (`Rust`), orchestrateur concurrent `P4+` | Pool `K = 4` processus `lean --server` via `UDS`/`SHM+futex` + index `CSR` des dépendances `Mathlib4` + fine-tuning `LoRA-Lean4` (en `Python+`/PyTorch) |
| **Phase 4 — Expert Rédaction Académique & Validation Globale** | Pipeline complet `Mamba` (long contexte CPU `Rattle 1T`) → `LoRA-LaTeX` (dGPU) → vérif chiffres/citations (`Rust`) + `tectonic` | `Mamba-130M` `Rattle 1T × 8` (`198 tok/s`), `BitNet-2B` dGPU (`94,6 tok/s`), `MiniLM` | Upgrade `Mamba-130M` → `Mamba-2 780M` (ou `Falcon-Mamba` / `Zamba2` quantifié `Q8_0`) sur CPU DDR5 + fine-tuning des 6 adaptateurs LoRA sur corpus scientifique (arXiv / Mathlib / code scientifique) |

> [!tip] Point d'attention d'ingénierie #1 pour la Phase 1
> Dans `LAB-06+` Point 4, notre prototype a fait le préfill token-par-token (`GEMV`), d'où les `10–83 s` de `TTFT` à `L = 512..2 048`. En **Phase 1**, remplacer le préfill par un **préfill *batched* `GEMM` via `cuBLAS` (déjà prouvé dans `LAB-05` `rcuda_sys`!) + `FlashAttention` / `KV FP16`** ramènera le `TTFT` de `Qwen2.5-1.5B` à `L = 2 048` de `83 s` à **`< 0,8 s`**, tout en conservant **exactement** le crossover mémoire `O(L)` vs `O(1)` qui justifie `Mamba` sur CPU DDR5 !

---

## 7. Chiffrage Économique — Coût d'Écriture & d'Entraînement Sur Mesure de Chaque NN

> [!info] Hypothèses de Calcul (Lois d'Échelle & Matériel Réel)
> - **Coût FLOPs d'un pré-entraînement dense *from scratch*** : $C \approx 6 \cdot N \cdot D$ ($N$ = paramètres, $D$ = tokens).
> - **1× `H100 80GB SXM` cloud** (`~2,30 €/h`, `~400 TFLOP/s` effectifs en entraînement) = **`1,44 × 10¹⁸` FLOP/h**.
> - **`RTX 3070 8GB` locale** (`~0,07 €/h` d'électricité à `320 W` système, `~15–20 TFLOP/s` effectifs) : `~20–25×` plus lente qu'une `H100` et plafonnée à `8 GiB` VRAM — **idéale pour tous les NN structuraux `<= 30M` *from scratch* et les `QLoRA` jusqu'à `3B`**, mais physiquement insuffisante pour pré-entraîner un `1,5B+` en poids pleins.

Il existe **deux familles de réseaux** dont les coûts d'entraînement diffèrent d'un facteur **`10 000×`** :

### 7.1 Catégorie A — NN Structuraux, de Contrôle & Physiques (`< 1M` → `33M`) : **100 % *From Scratch* Ultra-Rentable**

| Réseau sur mesure | Taille | Coût *From Scratch* (compute) | Cible d'entraînement | Temps d'ingénierie (code + data) | Recommandation |
|---|---:|---:|---|---|---|
| **Routeur Multi-Tâches** (`ResMLP` + `Hopfield`) | `0,5M–2M` | **`< 1 €`** (`10–30 min`) | `RTX 3070` locale | `2–4 jours` | **100 % *From Scratch*** (moteur prêt dans `LAB-06`) |
| **Garde-fou & Vérif rapide** (`SNN`/`ResMLP` + vérif SI `AnTT`) | `< 1M` | **`< 1 €`** (`15 min`) | `RTX 3070` locale | `3–5 jours` | **100 % *From Scratch*** (noyau SI = 0 poids, prouvé `AnTT`) |
| **Sélecteur de prémisses `Mathlib4` & AST** (`GAT 4-Head` + `GNN CSR`) | `2M–15M` | **`1 – 15 €`** (`2–8 h`) | `RTX 3070` locale | `1–2 semaines` *(extraction graphe `Mathlib4`)* | **100 % *From Scratch*** — différenciateur scientifique majeur |
| **Spécialistes Physique Numérique** (`KAN B-Splines`, `Neural ODE`, `FNO/FFT`) | `50k–5M` | **`1 – 20 €`** *(par famille d'EDP)* | `RTX 3070` locale | `1–2 semaines` | **100 % *From Scratch*** — irremplaçable par un LLM |
| **Encodeur Sémantique Scientifique** (`MiniLM`/`bge-small`) | `22M–33M` | `15 – 40 €` *(from scratch 20B tok)* · **`< 2 €`** *(contrastive FT)* | 1× `H100` ou `RTX 3070` *(FT)* | `3–5 jours` | **Fine-tune contrastif** sur `bge-small` (meilleur & `< 2 €`) |
| **SOUS-TOTAL CATÉGORIE A** | — | **`5 – 50 €`** *(quasi 100 % local)* | **`RTX 3070` locale** | **`3 – 6 semaines`** | **À bâtir intégralement maison** |

### 7.2 Catégorie B — Modèles Génératifs, SSM & Raisonnement (`130M` → `7B`) : ***From Scratch* vs Sur-Mesure Chirurgical**

> [!warning] Piège de la loi de Chinchilla sur les petits LLM (`1,5B–3B`)
> Le minimum Chinchilla ($20 \times N = 30\text{B}$ tokens pour `1,5B`, soit `~500 €`) produit un modèle **très inférieur** au standard moderne : les modèles ouverts performants sont sur-entraînés sur **`2T` à `18T` tokens** (`Qwen2.5` = `18T`, `SmolLM2` = `11T`, `BitNet-2B-4T` = `4T`). Pré-entraîner un `1,5B–3B` compétitif de zéro coûte donc **`35 k€` à `130 k€` par modèle**.

| Expert / Tronc | Taille | **100 % *From Scratch*** *(poids de zéro, niveau pro)* | **Sur-Mesure Chirurgical** *(Base ouverte + `Multi-LoRA` / Distillation + `RL` sur oracles)* | Faisable sur `RTX 3070 8GB` ? |
|---|---:|---:|---:|---|
| **Tronc GQA (`Math`/`Code`/`Phys`/`LaTeX`)** | `1,5B` / `3B` | **`35 000 – 130 000 €`** (`12,5k–37,5k h H100`, `2T–3T` tok) | **`0 €` base** (`Qwen2.5` Apache-2.0) · option *CPT 10B tok* : **`150 – 400 €`** | Base : Non · **`QLoRA` : OUI (`6–24 h`/expert)** |
| **Tronc GQA Desktop (`7B`)** | `7B` | **`330 000 – 500 000 €`** (`~145k h H100`, `5T` tok) | **`0 €` base** (`Qwen2.5-Math/Coder-7B`) + `LoRA` (`10–30 €` cloud) | Cloud (`A100/H100` quelques heures) |
| **1. `LoRA-Math`** + `SymPy` RL | `~35 Mo` (`r=16–32`) | *(inclus dans un `1,5B–3B` dédié)* | **`15 – 50 €`** cloud *(ou **`~2 €`** local `QLoRA`)* | **OUI** (`RTX 3070`) |
| **2. `LoRA-Physique`** + vérif SI | `~35 Mo` | *(inclus dans un `1,5B–3B` dédié)* | **`10 – 30 €`** cloud *(ou **`~2 €`** local)* | **OUI** (`RTX 3070`) |
| **3. `LoRA-Code Sciences`** + `pytest`/`cargo` | `~35 Mo` | *(inclus dans un `1,5B–3B` dédié)* | **`15 – 40 €`** cloud *(ou **`~2 €`** local)* | **OUI** (`RTX 3070`) |
| **4. Validation : `BitNet-b1.58` + `LoRA-Critic`** | `2B` ternaire + `35 Mo` | **`40 000 – 120 000 €`** (`4T` tok requis en 1,58-bit) | **`15 – 50 €`** *(base `BitNet-2B` MIT + `LoRA-Critic/PRM`)* | `PRM`/`LoRA` : **OUI** (`RTX 3070`) |
| **5. `Lean 4`** (`LoRA-Lean4` + *Expert Iteration*) | `~45 Mo` *(ou micro-tacticien `100M`)* | **`40 000 – 130 000 €`** (`1,5B–3B`) · *Micro-tacticien `100M` pur `Mathlib4` : **`100 – 400 €`*** | **`25 – 80 €`** cloud *(ou **`~5 €`** local en boucle `GRPO` avec `lean --server`)* | **OUI** (`RTX 3070` + CPU `i7`/`i5` pour `lean`) |
| **6. Rédaction / Ingestion `Mamba-2 SSM`** | `130M` → `780M` | `1 000 – 2 000 €` (`130M`, 300B tok) · **`10 000 – 25 000 €`** (`780M`, 1T tok) | **`40 – 120 €`** *(distillation/FT sur `Mamba-2-780M` ou `Zamba2`)* + **`10 – 30 €`** `LoRA-LaTeX` | `LoRA-LaTeX` : **OUI** · `Mamba-780M` FT : 1× `H100` (`~20 h`) |

### 7.3 Synthèse des 3 Scénarios Budgétaires Globaux

| Scénario | Périmètre « Sur Mesure » | Coût GPU / Compute | Data Synthétique *(distillation)* | Temps Humain *(solo)* | Verdict Stratégique |
|---|---|---:|---:|---|---|
| **Scénario 1 — Artisanal Optimal *(Recommandé)*** | **Moteur `Rattle/CUDA`** + **Tous les NN Cat. A *from scratch*** (`Routeur`, `SI/AnTT`, `GAT/GNN`, `KAN/ODE`) + **6 `Multi-LoRA` + `RL/GRPO` sur oracles** (`Lean 4`, `SymPy`, `pytest`) + `Mamba` FT | **`30 – 300 €`** *(~50 % local sur `RTX 3070`)* | **`50 – 200 €`** *(optionnel)* | **`2 – 4 mois`** | **Meilleur ROI mondial** : `0 %` hallucination sur preuves/code/SI, niveau `1,5B–7B` état de l'art |
| **Scénario 2 — Labo Semi-Custom** | Scénario 1 **+** *CPT `10B` tok* (arXiv/Mathlib/Code) sur tronc `1,5B–3B` **+** `Mamba-780M` distillé **+** micro-tacticien `Lean 4` `100M` *from scratch* | **`1 500 – 4 000 €`** | **`300 – 800 €`** | **`4 – 7 mois`** | Idéal si le projet passe en stade produit / publication dédiée |
| **Scénario 3 — 100 % *From Scratch* Intégral** | Zéro poids HuggingFace : tous les 6 experts pré-entraînés depuis une initialisation aléatoire | **`250 000 – 1 000 000+ €`** | **`10 000 – 50 000 €`** | **`12 – 18 mois`** *(équipe 3–5 pers.)* | **Non rentable** : à `< 500 k€`, risque fort de rester sous `Qwen2.5` (`18T` tok) |

> [!important] L'Arme Secrète de la Constellation Scientifique : l'*Expert Iteration* Auto-Vérifié (`0 €` d'annotation humaine)
> Le vrai coût caché en IA est habituellement le dataset annoté. Sur notre constellation, **4 experts sur 6 disposent d'un oracle déterministe gratuit et exact** (`lean --server`, `SymPy`, `cargo test`/`pytest`, vérificateur SI `Rattle proved-o3`). La machine locale (`RTX 3070`/`RTX A1000` + CPU) peut donc générer des milliers de trajectoires la nuit, **ne conserver que celles validées à 100 % par l'oracle**, et ré-entraîner les adaptateurs `LoRA` en boucle fermée pour **quelques euros d'électricité**.
>
> **Bonus recherche *from scratch* accessible (`< 400 €`)** : les deux seuls modèles génératifs réellement entraînables de zéro en solo avec un vrai gain scientifique sont un **micro-tacticien `Lean 4` (`100M`)** entraîné exclusivement sur `Mathlib4`/`LeanDojo`, et un **modèle de régression symbolique physique (`50M`)** entraîné sur équations synthétiques `SymPy`.
