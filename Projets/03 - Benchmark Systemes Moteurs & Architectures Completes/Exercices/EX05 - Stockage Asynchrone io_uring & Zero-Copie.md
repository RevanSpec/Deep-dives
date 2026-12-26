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
statut: termine
parametres: "100 000 I/O aléatoires 4 KiB (256 MiB · QD = 1, 16, 64, 256 · O_DIRECT)"
meilleur_score: "87 822 IOPS (343 Mo/s)"
gagnant: "Rust io_uring (fixed bufs/fd)"
validation_ok: true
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
> [!summary] Campagne mesurée le `2026-12-26 00:13:08` — `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`  `ext4 O_DIRECT`  `100 000` I/O aléatoires `4 KiB` = `80 %` lectures / `20 %` écritures  `QD = 64` + balayage `QD = 1..256`)
> - **Validation** : ✅ Checksum `FNV-1a 64` 100 % bit-à-bit exact sur les 80 000 blocs lus (`exact:446a5c246a231180:4ee107345a1079c0`) · **Gagnant (`O_DIRECT`)** : **Rust io_uring (fixed bufs/fd)**
> - **Note Rattle (`proved-o3`)** : le modèle formel Linux de Rattle (`Signatures.antt`) interdit par théorème `O_DIRECT` (`0x4000`) et `io_uring` ; la ligne Rattle mesure donc une sonde `pread64/pwrite64` *buffered* (hors classement `O_DIRECT`).

| Pile | Mode | `IOPS` (`QD=64`) | Débit (Mo/s) | `P50 / P99 / P99.9` (µs) | `syscalls/op` | `%user / %sys` | `QD=1 → 16 → 64 → 256` (kIOPS) | `Max RSS` (Mo) | Checksum |
|---|---|---:|---:|---|---:|---|---|---:|---|
| **Rust io_uring (fixed bufs/fd)** | `O_DIRECT` | **87 822** | 343.1 | 713 / 1057 / **1268** | `0.0548` | 2.7% / 22.0% | 6.0 → 59.8 → **87.8** → 91.1 | 5.2 | ✅ |
| **Rust io_uring (standard)** | `O_DIRECT` | **85 280** | 333.1 | 733 / 1072 / **1342** | `0.0551` | 4.3% / 22.3% | 5.9 → 58.5 → **85.3** → 88.9 | 5.2 | ✅ |
| **Rust pread/pwrite (16 threads)** | `O_DIRECT` | **76 140** | 297.4 | 205 / 397 / **550** | `1.0000` | 16.7% / 162.9% | 6.0 → 76.1 → **76.1** → 75.9 | 5.0 | ✅ |
| **Rust tokio::fs (spawn_blocking)** | `O_DIRECT` | **61 039** | 238.4 | 252 / 714 / **1532** | `1.0000` | 35.6% / 294.3% | 4.7 → 44.6 → **61.0** → 126.6 | 41.7 | ✅ |
| **Python uvloop + ThreadPool** | `O_DIRECT` | **12 230** | 47.8 | 1150 / 4022 / **14126** | `1.0000` | 62.6% / 67.6% | 3.4 → 6.8 → **12.2** → 12.4 | 39.6 | ✅ |
| **Python asyncio + ThreadPool** | `O_DIRECT` | **8 471** | 33.1 | 870 / 4359 / **6566** | `1.0000` | 54.3% / 84.1% | 3.1 → 5.7 → **8.5** → 9.3 | 36.6 | ✅ |
| **Rattle proved-o3 (pread64 buffered)** | *Buffered* (AnTT) | **4 150 428** | 16212.6 | 1 / 13 / **50** | `1.0000` | 0.0% / 0.0% | 1128.9 → 3632.3 → **4150.4** → 4150.4 | 2.6 | ✅ |
<!-- BENCH_TABLE_END -->
