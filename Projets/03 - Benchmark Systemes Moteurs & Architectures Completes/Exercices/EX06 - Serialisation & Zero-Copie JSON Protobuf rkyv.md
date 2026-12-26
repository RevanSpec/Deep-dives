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
statut: termine
parametres: "200 000 messages hétérogènes imbriqués + 10 % trames adversariales"
meilleur_score: "7 735 Mo/s (54.6M msgs/s)"
gagnant: "Rattle proved-o3 (zéro-alloc)"
validation_ok: true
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
> [!summary] Campagne mesurée le `2026-12-26 00:13:08` — `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`200 000` messages : `180 000` valides + `20 000` adversariaux `10 %` en 5 classes d'attaques)
> - **Validation** : ✅ Agrégat & comptes exacts bit-à-bit (`180 000` valides / `20 000` rejetés) · **Gagnant (décodage zéro-copie)** : **Rattle proved-o3 (zéro-alloc)**

| Pile | Décode (ms) | Débit décode (Mo/s) | Débit (`M msgs/s`) | Encode (ms / Mo/s) | Taille flux (Mo) | `Max RSS` (Mo) | Rejetés | Checksum |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Python json (stdlib)** | **912.32** | **53.3** | **0.22** | 1102.0 ms / 43 Mo/s | 48.6 | 284.6 | 20 000 | ✅ |
| **Python orjson** | **289.72** | **149.7** | **0.69** | 324.8 ms / 129 Mo/s | 43.4 | 923.5 | 20 000 | ✅ |
| **Python msgspec (JSON)** | **201.14** | **215.6** | **0.99** | 126.2 ms / 331 Mo/s | 43.4 | 222.0 | 20 000 | ✅ |
| **Python msgspec (MsgPack)** | **156.13** | **214.4** | **1.28** | 71.4 ms / 453 Mo/s | 33.5 | 207.8 | 20 000 | ✅ |
| **Python protobuf** | **345.87** | **57.1** | **0.58** | 88.9 ms / 211 Mo/s | 19.7 | 523.1 | 20 000 | ✅ |
| **Rust serde_json** | **137.25** | **315.9** | **1.46** | 84.7 ms / 493 Mo/s | 43.4 | 174.1 | 20 000 | ✅ |
| **Rust prost (Protobuf)** | **42.88** | **460.3** | **4.66** | 27.2 ms / 691 Mo/s | 19.7 | 108.5 | 20 000 | ✅ |
| **Rust rkyv (zéro-copy + bytecheck)** | **7.17** | **4 824.8** | **27.89** | 31.8 ms / 1029 Mo/s | 34.6 | 145.9 | 20 000 | ✅ |
| **Rattle proved-o3 (zéro-alloc)** | **3.66** | **7 735.1** | **54.63** | 16.2 ms / 1656 Mo/s | 28.3 | 58.2 | 20 000 | ✅ |
<!-- BENCH_TABLE_END -->
