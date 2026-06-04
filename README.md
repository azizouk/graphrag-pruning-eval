# 🕸️ GraphRAG vs Parsing JSON supervisé

Comparaison de deux façons de construire un **graphe de connaissances** à partir
d'une réglementation (RGPD, NIS2, DSA, AI Act…), afin de décider **quoi optimiser**
dans une approche type *Microsoft GraphRAG* (élagage des liens inutiles, doublons,
nœuds isolés).

Projet annexe du *IA Act Compliance Checker*. Fonctionne en **local via Ollama**
(aucune clé requise) **ou** via **NVIDIA NIM** (cloud) au choix dans l'interface.

---

## 🎯 But

| Approche | Principe | Résultat attendu |
|----------|----------|------------------|
| **A — « façon Microsoft GraphRAG »** | Extraction **non supervisée** : le LLM invente librement les types d'entités et de relations (chaque relation porte une « force » 1–10). | Graphe riche mais **bruité** (types incohérents, doublons, liens faibles, nœuds isolés). |
| **B — Parsing JSON supervisé** | On impose un **schéma fermé** (types de nœuds/relations autorisés) ; le LLM remplit ce schéma en JSON. | Graphe **propre et contrôlé**, sert de « vérité de référence ». |

On mesure objectivement l'écart (densité, nœuds isolés, doublons, self-loops, liens
faibles…) et on en déduit des **règles d'optimisation** (pruning) applicables à GraphRAG.

---

## 🆕 Fonctionnalités

- **Choix du modèle dans l'UI** : `Ollama local` (qwen3.5:2b) **ou** `NVIDIA NIM`
  (llama-3.1-70b). La clé NVIDIA est lue automatiquement depuis le `.env` du projet de base.
- **Approche A en pipeline 2 étapes** (comme Microsoft GraphRAG) :
  1. le document brut est **parsé en JSON structuré** (unités de texte, sans IA) ;
  2. le LLM construit le graphe **à partir de ce JSON**.
- **Visualisation du JSON intermédiaire** (`{ } Voir JSON`) pour chaque approche.
- **Vue comparée côte à côte** : les graphes A et B affichés en parallèle au clic sur *Comparer*.
- **Comparaison détaillée** : 13 métriques avec explications + diff des entités
  (communes / propres à A / propres à B) et des types de nœuds.

---

## 📁 Structure

```
graphrag_compare/
├── config_local.py        Config : Ollama + NVIDIA NIM, choix du fournisseur, schéma fermé.
├── parser_json.py         APPROCHE B — extraction JSON supervisée (schéma fermé).
├── graphrag_local.py      APPROCHE A — pipeline 2 étapes (parse JSON -> graphe non supervisé).
├── graph_builder.py       JSON -> graphe NetworkX -> export vis-network (+ lecture .parquet GraphRAG).
├── compare.py             Métriques A vs B, diff des nœuds, détection des liens inutiles, pruning.
├── app.py                 Interface Flask (port 5020) : Approche B / Approche A / Comparer.
├── templates/index.html   UI web : sélecteur de modèle, graphe vis-network, JSON, comparaison.
├── input/                 Exemple de réglementation pour tester.
├── approche_A_microsoft/  settings.yaml du vrai Microsoft GraphRAG (optionnel).
└── output/                Sorties (créé automatiquement).
```

---

## ⚙️ Prérequis

```powershell
# 1) Modèle Ollama local (rapide, sans thinking)
ollama pull qwen2.5:3b        # recommandé pour l'extraction structurée
ollama list

# 2) Activer le venv du projet principal (partagé)
cd C:\Users\aziz.fritis\Downloads\Prototype_v2
.\venv\Scripts\Activate.ps1
```

> `openai`, `flask`, `networkx` sont déjà dans `requirements.txt`.
> `pandas` / `pyarrow` ne sont nécessaires que pour lire les `.parquet` du vrai GraphRAG.

### Utiliser NVIDIA NIM (optionnel)
Renseigner la clé dans le `.env` du projet de base (`Prototype_v2/.env`) :
```
NVIDIA_API_KEY=nvapi-xxxxxxxx
LLM_MODEL=meta/llama-3.1-70b-instruct
```
L'option « NVIDIA NIM » apparaît alors automatiquement dans le menu déroulant.

---

## ▶️ Utilisation

```powershell
cd graphrag_compare
python app.py
# -> http://localhost:5020
```

1. Coller le texte d'une réglementation (1–2 pages).
2. Choisir le **modèle** dans le menu déroulant (Ollama local ou NVIDIA NIM).
3. **Approche B · Ollama** → graphe supervisé (schéma propre).
4. **Approche A · GraphRAG** → graphe non supervisé (pipeline 2 étapes).
5. **Comparer A vs B** → métriques + diff + **vue côte à côte**.
6. **`{ } Voir JSON`** → inspecter le JSON produit avant le graphe.

> ⚠️ En local, chaque extraction prend ~1–2 min (le spinner tourne). C'est normal.
> Pour aller vite et/ou gagner en qualité, choisir **NVIDIA NIM** dans le menu.

---

## 📊 Métriques de comparaison

| Métrique | Ce qu'elle révèle |
|----------|-------------------|
| `nb_types_noeuds` | A explose (types libres) vs B (schéma fermé) |
| `noeuds_isoles` / `pct_isoles` | entités extraites mais reliées à rien = bruit |
| `noeuds_degre_1` | nœuds périphériques faiblement intégrés |
| `composantes` | fragmentation du graphe |
| `doublons_labels` | même entité extraite plusieurs fois |
| `self_loops` | relations d'un nœud vers lui-même (bruit typique) |
| `poids_moyen_aretes` | confiance moyenne des relations |
| `densite`, `degre_moyen`, `plus_grande_composante` | structure générale |

**Stratégies de pruning** (`compare.py`) : suppression des arêtes de poids faible,
des nœuds isolés, et comparaison différentielle A \ B (liens en trop vs schéma).

---

## ⚠️ Choix du modèle Ollama (performance)

| Modèle | Taille | Vitesse | Remarque |
|--------|--------|---------|----------|
| `qwen2.5:3b` | 1.9 GB (Q4) | **rapide** ✅ | recommandé, pas de mode *thinking* |
| `qwen3.5:2b` | 2.7 GB (Q8) | lent ❌ | modèle de **raisonnement** (`thinking`) → génère de longues traces avant de répondre |
| `llama3.2:1b` | 1.3 GB | très rapide | extraction moins fine |

> Malgré son nom, `qwen3.5:2b` est **plus lent** que `qwen2.5:3b` : c'est un modèle
> *thinking* quantisé en Q8. Pour de l'extraction JSON, préférer `qwen2.5:3b`.

---

## 🧾 Conclusion (rapport)

Avec un petit modèle (≤ 3B), GraphRAG auto-généré produit **plus de bruit** (densité,
doublons, isolés) qu'un graphe contraint par un schéma métier. L'approche B sert de
**référence** pour mesurer ce bruit et définir des règles d'optimisation applicables
à GraphRAG. C'est volontairement un petit modèle : ça **amplifie le bruit** et rend la
démonstration « quoi optimiser » plus visible (GraphRAG est calibré pour GPT-4).
