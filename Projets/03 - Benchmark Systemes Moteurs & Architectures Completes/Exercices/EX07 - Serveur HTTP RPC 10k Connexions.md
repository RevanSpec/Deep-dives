---
type: exercice-lab03
projet: LAB-03
piste: Piste B
serie: Série 2 — Piste B : Systèmes, Réseau & Stockage Async
exercice_id: EX07
titre: Serveur HTTP/1.1 & RPC Haute Concurrence (10 000 Connexions Loopback)
sollicite_gpu: CPU / OS Linux (Réseau)
regime: High-Concurrency Async & P99.9
metrique_cle: RPS & P99.9 (µs)
statut: termine
parametres: "10 000 connexions persistantes keep-alive · 64 B ping + 16 KiB payload + backpressure"
meilleur_score: "418 145 RPS (P99 885 µs)"
gagnant: "Rust tokio (4 workers)"
validation_ok: true
tags:
  - exo/lab03-piste-b
  - lab
  - lab03
  - piste-b
  - cpu
  - systeme
  - reseau
  - async
  - http
  - p99
  - exercice
---

# 🌐 EX07 — Serveur HTTP/1.1 & RPC Haute Concurrence (`10 000` Connexions)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-01/01+ EX22`, `20 000` coroutines en mémoire ont montré un facteur `25×` en vitesse et `14×` en RAM entre `Rust`/`Rattle` et `Python`. Cet exercice passe à une **vraie pile réseau Linux (`10 000` sockets TCP `loopback` ouverts simultanément)** en comparant les architectures *work-stealing* (`tokio`), *thread-per-core `io_uring`* (`monoio`), et les serveurs Python modernes (`asyncio`, `uvloop`, `granian`).

## 📐 Spécification technique

- **Topologie reproductible en local** : générateur de charge natif Rust dédié (isolé sur un sous-ensemble de cœurs CPU via `taskset`, avec correction de la *coordinated omission*) dialoguant avec le serveur testé sur `127.0.0.1` (`ulimit -n >= 65536`).
- **Trois profils de trafic enchaînés** :
  1. **Micro-requêtes `64 B`** sur `10 000` connexions *keep-alive* (débit maximal `RPS`),
  2. **Charge utile `16 KiB` structurée** avec vérification checksum et réponse dynamique,
  3. **Clients lents (*Slowloris / backpressure*)** : `10 %` des connexions lisent volontairement lentement pour éprouver l'isolation de latence `P99.9` des autres clients.

## 🧪 Cas limites éprouvés

1. **Problème C10K en empreinte RAM (`Max RSS` à `10 000` connexions)** : coût mémoire exact par socket/tâche ouverte (`KiB/conn`).
2. **Latence tail `P99` & `P99.9` sous *backpressure*** : un client lent ne doit pas bloquer l'event loop ni provoquer de fuite de tampons.
3. **Architecture *Work-Stealing* (`tokio`) vs *Thread-per-Core `io_uring`* (`monoio`)** : impact de la contention inter-cœurs sur `i7-13700H`.
4. **Limite du pont Python↔Rust (`granian`)** : quelle fraction du débit natif survit quand le handler métier reste en Python ?

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust` (`tokio` + `hyper`) · `Rust` (`monoio` *thread-per-core `io_uring`*) · `Python` (`asyncio` pur · `uvloop` · `granian`) · `Rattle` *(serveur `epoll` direct, bonus 28/12)*.
- **Métriques** : `RPS`, `P50 / P99 / P99.9 (µs)`, `Max RSS` (`KiB/conn`), taux d'erreurs/timeouts (`0 %` exigé), `%CPU`.
- **Validation** : `100 %` réponses HTTP `200` + validation checksum sur chaque payload retourné.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-26 00:13:08` — `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (**`10 000` connexions TCP `keep-alive` simultanées** · `40 000` ping `64 B` + `1 500` POST `16 KiB` FNV-1a + `8 000` reqs sous `10 %` clients *Slowloris*)
> - **Validation** : ✅ 100 % HTTP 200  0 erreur/timeout  checksums identiques (`49 500` req/run) · **Gagnant (`RPS` / `RAM/conn`)** : **Rust tokio (4 workers)**

| Serveur | `RPS` (`64 B` C10K) | `P50 / P99 / P99.9` (µs) | `POST 16 KiB` (Mo/s · `P99`) | *Backpressure* `P99 / P99.9` (µs) | RAM serveur (Mo) | **`KiB / conn`** | Erreurs | Checksum |
|---|---:|---|---|---|---:|---:|---:|---|
| **Rust tokio (4 workers)** | **418 145** | 463 / 885 / **1062** | 738.2 Mo/s · 7.79 ms | 1402 / 1731 | 83.1 | **5.73** | 0 | ✅ |
| **Rust monoio (4 io_uring cores)** | **353 458** | 539 / 1278 / **1950** | 1019.8 Mo/s · 6.32 ms | 2141 / 2363 | 80.9 | **5.74** | 0 | ✅ |
| **Rattle proved-o3 (epoll 1T)** | **153 146** | 1262 / 1872 / **2439** | 214.5 Mo/s · 16.44 ms | 1705 / 1810 | 15.5 | **0.19** | 0 | ✅ |
| **Python uvloop** | **49 848** | 3782 / 7118 / **8975** | 9.8 Mo/s · 382.44 ms | 5651 / 6419 | 39.7 | **3.98** | 0 | ✅ |
| **Python asyncio** | **31 923** | 6217 / 8345 / **8768** | 9.8 Mo/s · 350.48 ms | 7418 / 7587 | 53.6 | **5.12** | 0 | ✅ |
| **Python Granian (ASGI Rust+Py)** | **50 300** | 3959 / 5599 / **6615** | 9.8 Mo/s · 367.97 ms | 5592 / 6095 | 211.6 | **19.44** | 0 | ✅ |
<!-- BENCH_TABLE_END -->
