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
statut: a-faire
parametres: "10 000 connexions persistantes keep-alive · 64 B ping + 16 KiB payload + backpressure"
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
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
