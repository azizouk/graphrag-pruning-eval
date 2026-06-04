"""
Construction du graphe NetworkX à partir du JSON (approche B)
et chargement du graphe Microsoft GraphRAG (approche A) depuis les parquet.

Les deux finissent en nx.DiGraph pour pouvoir être comparés de façon équitable.
"""
from pathlib import Path

import networkx as nx


# ══════════════════════════════════════
# APPROCHE B — JSON -> graphe
# ══════════════════════════════════════

def construire_graphe_depuis_json(data: dict) -> nx.DiGraph:
    """Transforme {noeuds, relations} en graphe orienté."""
    G = nx.DiGraph()

    for n in data["noeuds"]:
        G.add_node(
            n["id"],
            type=n.get("type", "Inconnu"),
            label=n.get("label", n["id"]),
            texte=n.get("texte", ""),
        )

    for r in data["relations"]:
        G.add_edge(
            r["source"], r["cible"],
            relation=r.get("type", "LIE_A"),
            weight=float(r.get("force", 1)),
        )

    return G


# ══════════════════════════════════════
# APPROCHE A — Microsoft GraphRAG -> graphe
# ══════════════════════════════════════

def charger_graphe_graphrag(dossier_sortie: Path) -> nx.DiGraph:
    """
    Charge le graphe produit par Microsoft GraphRAG.

    GraphRAG écrit des fichiers parquet dans output/<timestamp>/artifacts/ :
      - create_final_entities.parquet      (les nœuds)
      - create_final_relationships.parquet (les arêtes, avec un 'weight')

    Renvoie un nx.DiGraph vide si aucune sortie GraphRAG n'est trouvée
    (utile tant que tu n'as pas encore lancé l'indexation GraphRAG).
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas requis pour lire les parquet GraphRAG : pip install pandas pyarrow") from e

    G = nx.DiGraph()

    # Cherche les parquet où qu'ils soient sous le dossier de sortie
    entites = list(dossier_sortie.rglob("*entities*.parquet"))
    relations = list(dossier_sortie.rglob("*relationships*.parquet"))

    if not entites or not relations:
        return G  # rien à charger pour l'instant

    df_e = pd.read_parquet(entites[0])
    df_r = pd.read_parquet(relations[0])

    for _, row in df_e.iterrows():
        nom = str(row.get("title") or row.get("name") or row.get("id"))
        G.add_node(
            nom,
            type=str(row.get("type", "Entity")),
            label=nom,
            texte=str(row.get("description", "")),
        )

    for _, row in df_r.iterrows():
        src = str(row.get("source"))
        tgt = str(row.get("target"))
        poids = float(row.get("weight", 1) or 1)
        G.add_edge(src, tgt, relation="RELATED", weight=poids)

    return G


# ══════════════════════════════════════
# Export pour visualisation (vis-network)
# ══════════════════════════════════════

_COULEURS = {
    "Article": "#1e3a8a", "Definition": "#0e7490", "Obligation": "#b45309",
    "Acteur": "#475569", "Sanction": "#b91c1c", "Entity": "#15803d",
}


def graphe_vers_visjs(G: nx.DiGraph) -> dict:
    """Convertit un graphe en {nodes, edges} pour vis-network (front)."""
    nodes = [
        {
            "id": n,
            "label": d.get("label", n),
            "group": d.get("type", "Inconnu"),
            "color": _COULEURS.get(d.get("type", ""), "#64748b"),
            "title": (d.get("texte", "") or "")[:200],
        }
        for n, d in G.nodes(data=True)
    ]
    edges = [
        {
            "from": u, "to": v,
            "label": d.get("relation", ""),
            "value": d.get("weight", 1),
            "arrows": "to",
        }
        for u, v, d in G.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}
