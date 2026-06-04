"""
Petite interface Flask pour comparer deux approches de construction de graphe :

  Approche A : Microsoft GraphRAG (auto-généré, chargé depuis ses parquet)
  Approche B : Parsing JSON supervisé via Ollama local (qwen2.5:3b)

Tout tourne en LOCAL. Lancer depuis le dossier graphrag_compare :
    python app.py
Puis ouvrir http://localhost:5001
"""
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")

from flask import Flask, render_template, request, jsonify

sys.path.insert(0, str(Path(__file__).parent))

from config_local import INPUT_DIR, GRAPHRAG_DIR, OLLAMA_MODEL, modeles_disponibles
import parser_json
import graphrag_local
import graph_builder
import compare

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
app.json.ensure_ascii = False

# Derniers graphes construits (gardés en mémoire pour la comparaison)
_dernier_graphe_b = None   # JSON supervisé
_dernier_graphe_a = None   # GraphRAG (extraction libre)
_json_b = None             # JSON brut (parsing supervisé)
_json_a = None             # JSON brut (extraction GraphRAG)


@app.route("/")
def index():
    return render_template("index.html", modele=OLLAMA_MODEL,
                           fournisseurs=modeles_disponibles())


@app.route("/api/parser", methods=["POST"])
def api_parser():
    """Approche B : reçoit du texte, renvoie le graphe JSON construit via Ollama."""
    global _dernier_graphe_b, _json_b
    try:
        body = request.json or {}
        texte = body.get("texte", "").strip()
        fournisseur = body.get("fournisseur")
        if not texte:
            return jsonify({"erreur": "Document vide."}), 400

        data = parser_json.parser_document(texte, fournisseur=fournisseur)
        G = graph_builder.construire_graphe_depuis_json(data)
        _dernier_graphe_b = G
        _json_b = data

        return jsonify({
            "graphe": graph_builder.graphe_vers_visjs(G),
            "json": data,
            "stats": {
                "noeuds": G.number_of_nodes(),
                "aretes": G.number_of_edges(),
            },
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"erreur": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/graphrag", methods=["POST"])
def api_graphrag():
    """
    Approche A : extraction "façon GraphRAG" (NON supervisée, sans schéma)
    sur le texte fourni, via le même SLM Ollama local.
    """
    global _dernier_graphe_a, _json_a
    try:
        body = request.json or {}
        texte = body.get("texte", "").strip()
        fournisseur = body.get("fournisseur")
        if not texte:
            return jsonify({"erreur": "Document vide."}), 400

        # Étape 1 : on parse le document brut en JSON structuré (unités de texte)
        doc_json = graphrag_local.parser_document_en_json(texte)
        # Étape 2 : le LLM construit le graphe À PARTIR de ce JSON
        data = graphrag_local.extraire_graphe_auto(texte, doc_json=doc_json,
                                                   fournisseur=fournisseur)
        G = graph_builder.construire_graphe_depuis_json(data)
        _dernier_graphe_a = G
        _json_a = data

        return jsonify({
            "graphe": graph_builder.graphe_vers_visjs(G),
            "json_parse": doc_json,
            "json": data,
            "stats": {"noeuds": G.number_of_nodes(), "aretes": G.number_of_edges()},
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"erreur": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/comparer", methods=["GET"])
def api_comparer():
    """Compare A vs B + détecte les liens inutiles côté A."""
    try:
        G_b = _dernier_graphe_b
        if G_b is None:
            return jsonify({"erreur": "Construis d'abord le graphe B (Approche B · Ollama)."}), 400

        G_a = _dernier_graphe_a
        if G_a is None:
            return jsonify({"erreur": "Construis d'abord le graphe A (Approche A · GraphRAG)."}), 400

        return jsonify({
            "metriques": compare.comparer(G_a, G_b),
            "diff": compare.diff_noeuds(G_a, G_b),
            "liens_inutiles_A": compare.detecter_liens_inutiles(G_a)["resume"],
            "liens_en_trop_vs_B": compare.liens_en_trop(G_a, G_b)[:50],
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"erreur": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    print(f"Modèle Ollama local : {OLLAMA_MODEL}")
    print("Interface : http://localhost:5020")
    app.run(host="127.0.0.1", port=5020, debug=True)
