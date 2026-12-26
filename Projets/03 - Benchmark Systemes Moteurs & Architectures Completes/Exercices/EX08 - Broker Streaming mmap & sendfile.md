---
type: exercice-lab03
projet: LAB-03
piste: Piste B
serie: Série 2 — Piste B : Systèmes, Réseau & Stockage Async
exercice_id: EX08
titre: Broker de Streaming Persistant (Log-Structured mmap, sendfile & CRC32C)
sollicite_gpu: CPU / OS Linux (Disque + Réseau)
regime: Zero-Copy Kernel Pipeline (GB/s)
metrique_cle: GB/s & %sys CPU
statut: termine
parametres: "Journal append-only 512 MiB segmenté · 4 producteurs · 4 consommateurs · CRC32C"
meilleur_score: "12.38 GB/s (40.4 ms)"
gagnant: "Rust sendfile + mmap + CRC32C"
validation_ok: true
tags:
  - exo/lab03-piste-b
  - lab
  - lab03
  - piste-b
  - cpu
  - systeme
  - streaming
  - mmap
  - sendfile
  - zero-copy
  - exercice
---

# 🚂 EX08 — Broker de Streaming Persistant (`mmap` · `sendfile` · `CRC32C`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Les moteurs de streaming modernes (Kafka, Redpanda) atteignent plusieurs `GB/s` en évitant toute copie de données dans l'espace utilisateur grâce aux primitives noyau Linux **`mmap`**, **`sendfile`** et **`splice`**. Cet exercice construit un mini-broker *log-structured* persistant pour comparer la maîtrise bas niveau du noyau en **Rust**, **Python** (`mmap`/`memoryview`/`os.sendfile`) et **Rattle**.

## 📐 Spécification technique

- **Flux total** : `512 MiB` découpés en segments de `64 MiB` + fichiers d'index creux par offset, alimentés par `4` producteurs concurrents et relus simultanément par `4` consommateurs sur socket TCP/Unix.
- **Format de trame** : en-tête `16 octets` (`offset`, `len`, `flags`, `CRC32C` matériel x86 SSE4.2) + charge utile variable (`256 B` à `64 KiB`).
- **Deux modes de diffusion** :
  1. Lecture/écriture classique avec copie espace utilisateur (`read` → buffer → `write`),
  2. **Pipeline zéro-copie noyau** (`sendfile` / `splice` depuis le segment disque vers le socket consommateur).

## 🧪 Cas limites éprouvés

1. **Rotation de segments (`64 MiB`) en vol** sans rupture de flux ni blocage des consommateurs en retard (*tailing* temps réel).
2. **Reprise après coupure simulée** : détection et troncature propre d'un enregistrement partiellement écrit en fin de segment via `CRC32C`.
3. ***Page faults* majeurs/mineurs & pression cache OS** : comportement mémoire lors de lectures séquentielles rapides (`madvise`).
4. **Coût `CRC32C` matériel** : instructions `crc32q` intrinsèques vs calcul logiciel / extension C en Python.

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust` (`mmap` + `sendfile`/`io_uring` + `CRC32C` matériel) · `Python` (`mmap` + `memoryview` + `os.sendfile` + `zlib`/`crc32c`) · `Rattle` *(bonus 28/12)*.
- **Métriques** : débit soutenu `GB/s` (ingestion + diffusion), latence bout-en-bout producteur→consommateur `P50 / P99 (µs)`, *page faults*, `%user` vs `%sys`, `Max RSS`.
- **Validation** : `100 %` des enregistrements reçus dans l'ordre exact des offsets, `CRC32C` vérifié bit-à-bit.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-26 00:13:08` — `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (**`512 MiB`** en `8 × 64 MiB` segments · `4` producteurs / `4` consommateurs sur sockets Unix · reprise après coupure `CRC32C` vérifiée)
> - **Validation** : ✅ 100 % des `30 723` enregistrements ordonnés + `CRC32C` bit-à-bit + troncature coupure OK · **Gagnant** : **Rust sendfile + mmap + CRC32C**

| Pile | Diffusion (GB/s) | Temps diffusion (ms) | Ingestion (GB/s) | Latence `P50 / P99` (µs) | `%user / %sys` | *Page faults* (min/maj) | `Max RSS` (Mo) | Reprise | Checksum |
|---|---:|---:|---:|---|---|---|---|---|---|
| **Rust sendfile + mmap + CRC32C** | **12.38** | 40.4 | 12.55 | 0.30 / 69.1 | 102.7% / 292.3% | 1 928 / 0 | 68.5 | ✅ | ✅ |
| **Rust copy + CRC32C** | **9.85** | 50.8 | 11.38 | 0.45 / 94.0 | 118.1% / 373.6% | 1 987 / 0 | 68.5 | ✅ | ✅ |
| **Rattle proved-o3 (sendfile)** | **4.17** | 119.9 | 3.95 | 2.80 / 61.2 | 0.0% / 0.0% | 0 / 0 | 67.9 | ✅ | ✅ |
| **Python os.sendfile + crc32c** | **1.65** | 303.0 | 1.49 | 2.60 / 684.5 | 42.6% / 111.1% | 67 062 / 0 | 86.8 | ✅ | ✅ |
| **Python copy + crc32c** | **1.01** | 492.9 | 1.49 | 2.70 / 836.7 | 41.1% / 128.4% | 67 437 / 0 | 86.9 | ✅ | ✅ |
<!-- BENCH_TABLE_END -->
