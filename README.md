Voici une proposition de `README.md` complet, structuré et prêt à être copié-collé dans ton dépôt GitHub. Il met en valeur l'aspect analytique du projet, son utilité et les conclusions méthodologiques.

---

# 📊 GraphCompare : Évaluation et Élagage de Graphes de Connaissances Locaux

> **Une comparaison expérimentale entre l'extraction non supervisée (Microsoft GraphRAG) et l'extraction supervisée (Parsing JSON) via un SLM local (Ollama).**

Ce projet annexe s'inscrit dans le cadre du développement d'un système d'analyse réglementaire (ex: IA Act, RGPD). Son but est de comparer deux méthodes de construction de Graphes de Connaissances (Knowledge Graphs) pour identifier les limites des petits modèles de langage (SLM) en extraction libre, et définir des stratégies d'optimisation ("pruning").

---

## 🎯 Utilité et But Final

Lorsqu'on utilise un SLM (Small Language Model) de quelques milliards de paramètres pour extraire un graphe à partir d'un texte, les résultats varient grandement selon la méthode employée.

Ce projet démontre pourquoi et comment **optimiser les sorties de Microsoft GraphRAG** en utilisant une approche structurée comme vérité de terrain :

* **APPROCHE A — Microsoft GraphRAG (Non supervisé) :** Le SLM extrait librement les entités et les relations, inventant ses propres types.
* *Problème avec un SLM :* Génère énormément de bruit (types incohérents, doublons, nœuds isolés, liens faibles).


* **APPROCHE B — Parsing JSON (Supervisé) :** Le SLM est contraint par un schéma métier strict (types de nœuds et relations prédéfinis).
* *Avantage :* Produit un graphe propre, contrôlé et exploitable.



**Le but final :** Utiliser les métriques du Graphe B (propre) pour mesurer objectivement le bruit du Graphe A (GraphRAG), et proposer des algorithmes d'élagage (suppression des arêtes faibles, nettoyage des nœuds isolés) applicables aux pipelines GraphRAG standards.

---

## 🛠️ Architecture et Fichiers Clés

L'application repose sur une interface Flask permettant de générer, visualiser et comparer les graphes en temps réel.

* `app.py` : Interface web (Flask - port 5020) gérant les actions de génération et de comparaison.
* `config_local.py` : Configuration centralisée (URL Ollama, modèle `qwen3.5:2b`, définition du schéma métier strict).
* `parser_json.py` : (Approche B) Pipeline d'extraction contrainte via JSON avec garde-fous.
* `graphrag_local.py` : (Approche A) Simulation de l'extraction GraphRAG non supervisée avec pondération des relations (1 à 10).
* `graph_builder.py` : Conversion des extractions en graphes NetworkX et export vers `vis-network` (UI).
* `compare.py` : Cœur analytique calculant les métriques (densité, degrés, isolés) et implémentant les stratégies d'élagage.

---

## 🚀 Prérequis et Installation

Ce projet est conçu pour tourner **100% en local**, sans clé API, via Ollama. Il réutilise l'environnement virtuel de votre projet principal pour éviter les conflits de dépendances lourdes (notamment celles du package officiel Microsoft GraphRAG).

### 1. Modèles Locaux (Ollama)

Assurez-vous qu'Ollama est installé et en cours d'exécution, puis téléchargez les modèles :

```bash
ollama pull qwen3.5:2b
ollama pull nomic-embed-text

```

### 2. Environnement Python

Activez votre environnement virtuel et installez les dépendances requises :

```bash
# Activation (Windows)
.\venv\Scripts\Activate.ps1

# Dépendances de manipulation de graphes et d'interface
pip install flask networkx pandas pyarrow

```

*(Note : Le package officiel `graphrag` n'est pas strictement requis pour utiliser l'Approche A simulée via notre script, préservant ainsi la stabilité de votre venv).*

---

## ⚙️ Utilisation

1. Lancez l'application Flask :
```bash
python app.py

```


2. Ouvrez votre navigateur sur `http://localhost:5020`.
3. Collez un extrait de réglementation (1 à 2 pages, ex: extrait du RGPD ou IA Act) dans la zone de texte.
4. Générez les graphes :
* Cliquez sur **"Approche B · Ollama (JSON)"** pour générer la vérité de terrain.
* Cliquez sur **"Approche A · GraphRAG (Libre)"** pour lancer l'extraction non supervisée. *(Patience : l'extraction via un SLM local prend environ 1 à 2 minutes).*


5. Cliquez sur **"Comparer A vs B"** pour afficher les métriques et les recommandations d'élagage.

---

## 📊 Métriques et Stratégies d'Élagage

L'outil de comparaison génère un tableau de ce type pour objectiver le bruit :

| Métrique | A · GraphRAG (Non supervisé) | B · JSON (Supervisé / Schéma) |
| --- | --- | --- |
| **Nb. Nœuds** | 45 | 18 |
| **Nb. Arêtes** | 82 | 21 |
| **Densité** | 0.082 | 0.130 |
| **Nœuds isolés** | 6 | 0 |
| **Degré moyen** | 3.6 | 2.3 |

### ✂️ Règles d'optimisation implémentées (`compare.py`)

Face au constat ci-dessus (Graphe A trop dense et bruité), les stratégies suivantes sont proposées et testées pour nettoyer le graphe libre :

1. **Filtrage par poids :** Suppression des arêtes ayant une force (weight) inférieure à un seuil donné.
2. **Nettoyage topologique :** Suppression stricte des nœuds isolés (degré 0) issus d'hallucinations d'entités sans relations.
3. **Analyse Différentielle :** Identification des relations présentes dans A mais absentes du schéma B, permettant d'isoler le hors-sujet.

---

## ⚠️ Note Méthodologique

**Pourquoi utiliser `qwen3.5:2b` ?** Ce modèle (~3 milliards de paramètres) est délibérément sous-dimensionné pour la tâche complexe qu'est l'extraction de graphes à la volée (pour laquelle GraphRAG recommande généralement GPT-4).
Ce choix est **volontaire** : il permet d'amplifier artificiellement les erreurs (bruit, hallucinations de relations) afin de rendre la démonstration des algorithmes de "pruning" (élagage) beaucoup plus visible et mesurable.
