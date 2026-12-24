---
type: exercice-lab03
projet: LAB-03
piste: Piste B
serie: Série 2 — Piste B : Systèmes, Réseau & Stockage Async
exercice_id: EX05
titre: Stockage Asynchrone io_uring vs Threadpool & Zéro-Copie Disque
sollicite_gpu: CPU / OS Linux (NVMe)
regime: Async Disk IOPS & Syscall Batching
metrique_cle: IOPS & P99.9 (µs)
statut: a-faire
parametres: "100 000 I/O aléatoires 4 KiB (256 MiB · QD = 1, 16, 64, 256 · O_DIRECT)"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-b
  - lab
  - lab03
  - piste-b
  - cpu
  - systeme
  - io-uring
  - stockage
  - p99
  - exercice
---

# 💾 EX05 — Stockage Asynchrone `io_uring` vs Threadpool & Zéro-Copie Disque

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-01 EX24`, les I/O disque étaient séquentielles et synchrones (`read`/`write`). Sur un SSD NVMe moderne sous Linux `7.3`, la vraie frontière de performance se situe dans l'**I/O aléatoire asynchrone à forte profondeur de file (*Queue Depth*)**, où le *submission/completion ring* de **`io_uring`** (avec tampons pré-enregistrés `REGISTER_BUFFERS`) s'oppose aux *threadpools* classiques (`tokio::fs`, `asyncio` + `executor`).

## 📐 Spécification technique

- **Fichier de travail** : `256 MiB` pré-alloué avec motifs déterministes alignés `4 KiB` (`O_DIRECT` pour contourner le *page cache* OS, plus sonde *buffered* optionnelle).
- **Charge mesurée** : `100 000` opérations mixtes (`80 %` lectures aléatoires `4 KiB`, `20 %` écritures aléatoires `4 KiB`) selon une séquence PRNG déterministe identique, balayée sur `QD ∈ {1, 16, 64, 256}`.
- Vérification d'intégrité par hash `FNV-1a 64` incrémental sur chaque bloc lu.

## 🧪 Cas limites éprouvés

1. **Effondrement des appels système (`syscalls/op`)** : `io_uring` en soumission groupée (*batching* + `IOSQE_FIXED_FILE`) vs `1` syscall + changement de contexte thread par I/O sur `tokio::fs` / `asyncio`.
2. **Montée en profondeur de file (`QD = 1 → 256`)** : saturation NVMe et latence tail **`P50 / P99 / P99.9` (µs)**.
3. **Alignement mémoire `4 KiB` & zéro-copie** : gestion des tampons alignés sans recopie espace utilisateur.
4. **Intégration Rattle (`proved-o3`, bonus)** : appels `io_uring_setup` / `io_uring_enter` directs sans `glibc`.

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust` (`io_uring` natif + tampons enregistrés) · `Rust` (`tokio::fs` threadpool) · `Python` (`asyncio` + `ThreadPoolExecutor` / `pread`/`pwrite`) · `Rattle` *(bonus 28/12)*.
- **Métriques** : `IOPS`, `Mo/s`, `P50 / P99 / P99.9 (µs)`, `syscalls/op`, `%sys` vs `%user`, `Max RSS`.
- **Validation** : checksum **`FNV-1a 64` bit-à-bit exact** sur l'ensemble des `80 000` blocs lus et du fichier final.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
