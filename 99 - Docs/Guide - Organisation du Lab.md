---
type: doc-lab
titre: Guide d'organisation du Lab
date_creation: 2026-12-22
date_maj: 2026-12-22
tags:
  - cat/documentation
  - lab
  - documentation
---

# 📚 Guide — Organisation du Lab

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]]

---

## 🗂️ Arborescence du Vault

```text
c:\Lab\
├── 00 - Dashboard Lab.md            # Point d'entrée global (activité, statuts, liens)
├── 00 - Projets.base                # Base Obsidian dynamique filtrée par statut
├── 90 - Templates/                  # Modèles Obsidian pour nouveaux projets / exercices
├── 99 - Docs/                       # Conventions et documentation du vault
└── Projets/
    ├── 01 - Benchmark Python Rust Rattle/
    │   ├── 00 - Dashboard Projet.md # Dashboard spécifique du projet (type: projet-lab)
    │   ├── 01 - Exercices.base      # Base Obsidian des scores par exercice
    │   ├── Exercices/               # Synthèses individuelles (EX01..EX05)
    │   ├── Resultats/               # Exports JSON bruts des runs
    │   └── Scripts/                 # Code source reproductible + orchestrateur
    └── 02 - <Prochain Projet>/
```

---

## 🏷️ Conventions des propriétés YAML

### Pour un projet (`00 - Dashboard Projet.md`)

Toute note contenant `type: projet-lab` remonte automatiquement dans [[00 - Projets.base]] et dans le [[00 - Dashboard Lab|Dashboard Général]].

| Propriété | Valeurs autorisées | Rôle |
|---|---|---|
| `type` | `projet-lab` | Identifie la note comme projet pour la Base globale |
| `id` | `LAB-01`, `LAB-02`, ... | Identifiant court unique |
| `statut` | `a-faire`, `en-cours`, `termine`, `en-pause`, `archive` | Pilote les vues filtrées du Dashboard |
| `priorite` | `haute`, `moyenne`, `basse` | Ordre de priorité |
| `avancement` | `0` à `100` | Pourcentage estimé d'avancement |
| `categorie` | `benchmark`, `ia`, `systeme`, `prototype`, ... | Thématique |
| `date_creation` | `YYYY-MM-DD` | Date de création |
| `date_maj` | `YYYY-MM-DD` | Dernière mise à jour |
| `resume` | Texte court | Résumé affiché dans le tableau global |

### Pour un exercice de benchmark (`EX01..EX0N`)

Toute note contenant `type: exercice-benchmark` remonte dans `01 - Exercices.base` du projet correspondant, avec les colonnes numériques (`python_ms`, `rust_ms`, `rattle_ms`) utilisées par les formules de ratio/speedup.

---

## ⚙️ Configuration recommandée dans Obsidian

1. **Modèles (Templates)** : dans *Paramètres → Modules principaux → Modèles*, pointer le dossier de modèles vers `90 - Templates`.
2. **Bases** : le module principal `Bases` est déjà activé dans ce vault — les fichiers `.base` et les intégrations `![[...base]]` fonctionnent nativement sans plugin communautaire.
3. **Graph View** : les liens `[[...]]` entre le Dashboard général, chaque projet et chaque exercice créent une cartographie claire de l'activité du Lab.
