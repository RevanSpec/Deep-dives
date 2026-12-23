---
type: guide-projet
projet: LAB-01
titre: Installation & Bootstrap de Rattle sous WSL2
date_creation: 2026-12-22
date_maj: 2026-12-23
tags:
  - cat/documentation
  - lab
  - rattle
  - wsl2
  - installation
---

# 🐍➡️🦀➡️🔔 Guide — Installer Rattle (`anthropics/rattle`) sous WSL2

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]]

---

## 📋 Ce qu'il faut savoir sur Rattle

**Rattle** (`https://github.com/anthropics/rattle`, licence Apache 2.0) est le langage système expérimental open-source d'Anthropic couplé à l'assistant de preuves **AnTT** et à un backend x86-64 O3 formellement vérifié.

Points techniques vérifiés sur cette machine :

| Prérequis officiel Rattle | État de cette machine | Verdict |
|---|---|---|
| OS **Linux x86-64** uniquement | WSL2 `Ubuntu-26.04` (kernel 6.18 x86_64) | ✅ Opérationnel |
| CPU avec instructions **AVX2** | Intel Core i5-10600KF (AVX2 confirmé) | ✅ Opérationnel |
| **32 GiB RAM** pour le bootstrap (16 GiB pour exécuter) | 31,9 GiB RAM hôte (`memory=24GB` + 6 GiB swap dans `.wslconfig`) | ✅ OK avec `JOBS=4` (ajustable à `swap=12GB` si besoin) |
| **~15-20 Go disque libre** | **891 Go libres** sur `/` (`ext4`) dans Ubuntu-26.04 | ✅ Large marge |
| **Binaires précompilés** | Aucune release binaire officielle sur GitHub | ⚠️ Bootstrap depuis les sources requis (~4 à 6 h) |
| **Dépendances WSL2** | `python 3.14.4`, `gcc 15.2`, `rustup` (`stable 1.100.1` + `nightly-2026-08-15` + `musl`), `bazel 9.3.1`, `~/rattle` | ✅ Déjà installées dans `Ubuntu-26.04` |

---

## 🛠️ Étape 1 — Vérifier `.wslconfig` (recommandé avant bootstrap)

Dans `C:\Users\<utilisateur>\.wslconfig`, vous avez actuellement `memory=24GB` et `processors=10`. Pour éviter tout OOM lors du Stage 1 (où chaque tâche AnTT consomme jusqu'à ~4 GiB), il est recommandé d'ajouter un swap généreux (ou limiter `JOBS=4` pendant le bootstrap, ce que fait déjà notre script automatiquement selon la RAM disponible) :

```ini
[wsl2]
memory=26GB
swap=12GB
processors=10
networkingMode=nat
```

*(Après modification de `.wslconfig`, relancer `wsl --shutdown` en PowerShell.)*

---

## 🚀 Étape 2 — Lancer le bootstrap complet de Rattle en arrière-plan (`tmux`)

L'environnement `Ubuntu-26.04` est **déjà préparé** (`rustup`, `nightly-2026-08-15` + `musl`, `Bazel 9.3.1`, `~/rattle`, dépôt monté sous `/mnt/c/Deep-dives`).

Pour lancer les 4 à 6 heures de compilation du compilateur Rattle dans une session `tmux` persistante (`rattle-bootstrap`, qui continue même si le terminal est fermé) :

```powershell
wsl -d Ubuntu-26.04 -- bash "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/setup_rattle_wsl.sh" --tmux
```

Commandes utiles pour suivre l'avancement :

```powershell
# Tableau de bord visuel en direct (barres de progression Stages 0->5, fichiers écrits, RAM/CPU)
wsl -d Ubuntu-26.04 -- python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/monitor_rattle.py" --watch

# Suivre la session brute dans tmux (détacher avec Ctrl+B puis D)
wsl -d Ubuntu-26.04 -- tmux attach -t rattle-bootstrap

# Ou consulter les dernières lignes du log
wsl -d Ubuntu-26.04 -- tail -n 30 ~/rattle/bootstrap.log
```

> [!note] Durée du bootstrap
> Le script `./bootstrap.sh` compile AnTT (Stage 0), un premier compilateur Rattle (Stage 1), puis auto-compile Rattle jusqu'à ce que les Stages 4 et 5 (O3) soient identiques octet par octet. **Durée attendue : 4 à 6 heures.** Le terminal peut rester silencieux pendant ~1 heure sur les phases lourdes — c'est normal.

---

## ✅ Étape 3 — Vérifier & Exécuter les benchmarks des 3 langages sous WSL2

Une fois `~/rattle/rattle/build/rattle` généré, testez d'abord un exemple officiel :

```bash
cd ~/rattle/rattle
echo hello | bazel run //tests/programs/cat
```

Puis lancez le benchmark complet **Python + Rust + Rattle** dans le même environnement Linux x86-64 :

```bash
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/run_benchmarks.py" --rattle-repo ~/rattle
```

### Modes de compilation Rattle supportés par le runner

Le runner supporte deux modes pour Rattle :
- **Par défaut (`--rattle-mode unproved-o3`)** : utilise `bazel build` avec `proved = False, o3 = True` sur les cibles `*_unproved` (compilation rapide en quelques secondes avec le **même backend optimiseur O3**, idéal pour itérer sur les benchmarks).
- **Mode formellement prouvé (`--rattle-mode proved-o3`)** : utilise `bazel build` avec `proved = True, o3 = True` sur les cibles vérifiées (prouve la sûreté mémoire jusqu'aux octets x86-64 émis !).

```bash
# Exemple en mode formellement vérifié (O3 + preuves AnTT) :
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/run_benchmarks.py" \
  --rattle-repo ~/rattle --rattle-mode proved-o3
```
