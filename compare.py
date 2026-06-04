"""
Comparaison des deux graphes + détection des liens "inutiles".

But : mesurer objectivement le sur-bruit du graphe Microsoft GraphRAG (A)
par rapport au graphe supervisé/schématisé (B), et proposer un graphe
"optimisé" en supprimant les liens candidats au bruit.
"""
import re
from collections import Counter

import networkx as nx


# ══════════════════════════════════════
# Métriques de comparaison
# ══════════════════════════════════════

def _norm(label: str) -> str:
    """Normalise un label pour comparer/repérer les doublons."""
    return re.sub(r"\s+", " ", str(label).lower().strip())


def _metriques(G: nx.DiGraph) -> dict:
    n = G.number_of_nodes()
    e = G.number_of_edges()

    # Diversité des types de nœuds (A = libre/bruité, B = schéma fermé)
    types = Counter(d.get("type", "?") for _, d in G.nodes(data=True))

    # Doublons de labels (même entité écrite 2x -> bruit d'extraction)
    labels = Counter(_norm(d.get("label", node)) for node, d in G.nodes(data=True))
    doublons = sum(c - 1 for c in labels.values() if c > 1)

    # Poids des arêtes (force des relations)
    poids = [float(d.get("weight", 1)) for _, _, d in G.edges(data=True)]
    poids_moyen = round(sum(poids) / len(poids), 2) if poids else 0

    # Self-loops (relation d'un nœud vers lui-même = bruit)
    self_loops = nx.number_of_selfloops(G)

    # Plus grande composante connexe (cohésion du graphe)
    if n:
        plus_grande = max(
            (len(c) for c in nx.weakly_connected_components(G)), default=0
        )
        pct_isoles = round(100 * nx.number_of_isolates(G) / n, 1)
    else:
        plus_grande, pct_isoles = 0, 0

    return {
        "nb_noeuds": n,
        "nb_aretes": e,
        "nb_types_noeuds": len(types),
        "densite": round(nx.density(G), 4) if n > 1 else 0,
        "degre_moyen": round(sum(d for _, d in G.degree()) / n, 2) if n else 0,
        "noeuds_isoles": nx.number_of_isolates(G),
        "pct_isoles": pct_isoles,
        "noeuds_degre_1": sum(1 for _, deg in G.degree() if deg == 1),
        "composantes": nx.number_weakly_connected_components(G) if n else 0,
        "plus_grande_composante": plus_grande,
        "doublons_labels": doublons,
        "self_loops": self_loops,
        "poids_moyen_aretes": poids_moyen,
    }


# Libellés lisibles + interprétation de chaque métrique (pour l'UI / le rapport)
EXPLICATIONS = {
    "nb_noeuds": "Nombre d'entités extraites",
    "nb_aretes": "Nombre de relations extraites",
    "nb_types_noeuds": "Diversité des types (A libre = souvent + élevé = bruit)",
    "densite": "Proportion de liens réels / liens possibles",
    "degre_moyen": "Connexions moyennes par nœud",
    "noeuds_isoles": "Entités sans aucun lien (extraites pour rien)",
    "pct_isoles": "% de nœuds isolés",
    "noeuds_degre_1": "Nœuds à peine connectés (souvent du bruit)",
    "composantes": "Sous-graphes déconnectés (1 = graphe cohérent)",
    "plus_grande_composante": "Taille du plus gros bloc connecté",
    "doublons_labels": "Mêmes entités dupliquées (bruit d'extraction)",
    "self_loops": "Relations d'un nœud vers lui-même (incohérent)",
    "poids_moyen_aretes": "Force moyenne des relations (1=faible, 10=fort)",
}


def comparer(G_a: nx.DiGraph, G_b: nx.DiGraph) -> dict:
    """Renvoie les métriques côte à côte pour les deux approches."""
    return {
        "microsoft_graphrag": _metriques(G_a),
        "json_supervise": _metriques(G_b),
        "explications": EXPLICATIONS,
    }


def diff_noeuds(G_a: nx.DiGraph, G_b: nx.DiGraph) -> dict:
    """Compare les ensembles d'entités (par label normalisé)."""
    labels_a = {_norm(d.get("label", n)) for n, d in G_a.nodes(data=True)}
    labels_b = {_norm(d.get("label", n)) for n, d in G_b.nodes(data=True)}
    return {
        "communs": sorted(labels_a & labels_b),
        "seulement_A": sorted(labels_a - labels_b),
        "seulement_B": sorted(labels_b - labels_a),
        "types_A": sorted({d.get("type", "?") for _, d in G_a.nodes(data=True)}),
        "types_B": sorted({d.get("type", "?") for _, d in G_b.nodes(data=True)}),
    }


# ══════════════════════════════════════
# Détection des liens / nœuds inutiles
# ══════════════════════════════════════

def detecter_liens_inutiles(G: nx.DiGraph, seuil_poids: float = 2.0) -> dict:
    """
    Identifie (sans supprimer) les éléments candidats au bruit :

    1. aretes_faibles  : weight < seuil (relations peu supportées)
    2. noeuds_isoles   : aucune connexion -> entité extraite pour rien
    3. noeuds_degre_1  : à peine connectés, souvent du bruit d'extraction
    """
    aretes_faibles = [
        (u, v) for u, v, d in G.edges(data=True)
        if float(d.get("weight", 1)) < seuil_poids
    ]
    noeuds_isoles = list(nx.isolates(G))
    noeuds_degre_1 = [n for n, deg in G.degree() if deg == 1]

    return {
        "aretes_faibles": aretes_faibles,
        "noeuds_isoles": noeuds_isoles,
        "noeuds_degre_1": noeuds_degre_1,
        "resume": {
            "nb_aretes_faibles": len(aretes_faibles),
            "nb_noeuds_isoles": len(noeuds_isoles),
            "nb_noeuds_degre_1": len(noeuds_degre_1),
        },
    }


def optimiser_graphe(G: nx.DiGraph, seuil_poids: float = 2.0) -> nx.DiGraph:
    """
    Renvoie une COPIE élaguée du graphe :
      - supprime les arêtes de poids < seuil
      - supprime les nœuds devenus isolés
    """
    H = G.copy()
    a_supprimer = [
        (u, v) for u, v, d in H.edges(data=True)
        if float(d.get("weight", 1)) < seuil_poids
    ]
    H.remove_edges_from(a_supprimer)
    H.remove_nodes_from(list(nx.isolates(H)))
    return H


def liens_en_trop(G_a: nx.DiGraph, G_b: nx.DiGraph) -> list:
    """
    Comparaison différentielle : relations présentes dans le graphe
    Microsoft (A) mais ABSENTES du graphe supervisé (B).
    Ce sont les meilleurs candidats "liens inutiles".

    On compare sur les labels (insensible à la casse) car les deux
    approches ne nomment pas forcément les nœuds avec les mêmes id.
    """
    def labels_aretes(G):
        out = set()
        for u, v in G.edges():
            lu = str(G.nodes[u].get("label", u)).lower().strip()
            lv = str(G.nodes[v].get("label", v)).lower().strip()
            out.add((lu, lv))
        return out

    return sorted(labels_aretes(G_a) - labels_aretes(G_b))
