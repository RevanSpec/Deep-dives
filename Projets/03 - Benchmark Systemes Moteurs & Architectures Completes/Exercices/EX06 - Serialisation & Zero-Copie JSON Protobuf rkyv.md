---
type: exercice-lab03
projet: LAB-03
piste: Piste B
serie: Série 2 — Piste B : Systèmes, Réseau & Stockage Async
exercice_id: EX06
titre: Sérialisation & Zéro-Copie Haute Fréquence (JSON, Protobuf, rkyv)
sollicite_gpu: CPU / OS Linux
regime: Parsing, Zero-Copy & Heap Allocs
metrique_cle: Mo/s & allocs/msg
statut: a-faire
parametres: "200 000 messages hétérogènes imbriqués + 10 % trames adversariales"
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
  - serialisation
  - zero-copy
  - rkyv
  - exercice
---

# 📦 EX06 — Sérialisation & Zéro-Copie (`JSON` · `Protobuf` · `rkyv`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans les pipelines de microservices et de télémétrie, la sérialisation/désérialisation absorbe souvent **30 % à 70 % du temps CPU**. Cet exercice prolonge le parseur adversarial de `LAB-01 EX27` en opposant les **formats texte (`JSON`)**, **binaires schématisés (`Protobuf`)** et **zéro-copie pur (`rkyv` / vue binaire directe)** entre Python (stdlib & extensions Rust/C) et Rust / Rattle.

## 📐 Spécification technique

- **Jeu de données déterministe (`200 000` messages)** modélisant un flux mixte (télémétrie + carnet d'ordres) :
  - champs entiers `u64`/`i64`, flottants `f64`, chaînes UTF-8 (incluant accents, emojis, caractères échappés), tableaux imbriqués de longueur variable (`1` à `16` items) et champs optionnels.
- **Pipeline mesuré en deux phases** :
  1. **Sérialisation** des `200 000` structures en flux d'octets,
  2. **Désérialisation + Validation + Filtrage + Agrégation** sur un sous-ensemble de champs (où le **zéro-copie `rkyv`** évite de reconstruire les objets non consultés !).

## 🧪 Cas limites éprouvés

1. **10 % de trames *adversariales*** : UTF-8 invalide, JSON échappé profondément imbriqué, trames tronquées, entiers hors bornes, `NaN`/`Inf` interdits — gestion d'erreurs sans crash ni fuite mémoire.
2. **Coût d'accès sélectif** : lire seulement 2 champs sur 12 par message (`JSON` doit tout parser vs `rkyv` accès direct en $O(1)$ après validation `bytecheck`).
3. **Python stdlib vs Python accéléré en Rust** (`json` vs `orjson` / `msgspec`) face à `Rust` natif (`serde_json` / `prost` / `rkyv`).
4. **Pression allocateur & `Max RSS`** : nombre d'allocations tas par message (`0 alloc/msg` en `rkyv` / Rattle).

## ⚙️ Piles comparées & Métriques

- **Piles** : `Python` (`json` stdlib · `orjson` · `msgspec` · `protobuf`) · `Rust` (`serde_json` · `prost` · **`rkyv` zéro-copie**) · `Rattle` *(parseur binaire prouvé zéro-alloc, bonus 28/12)*.
- **Métriques** : débit `Mo/s` (encode & decode), `msgs/s`, `Max RSS`, temps de démarrage, nombre de trames rejetées.
- **Validation** : agrégat déterministe + décompte exact des trames valides/rejetées (**bit-exact**).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
