"""
APPROCHE B — Parsing supervisé : Document -> JSON structuré via Ollama local.

On demande à qwen2.5:3b d'extraire les entités et relations EN RESPECTANT
un schéma fermé (config_local.TYPES_NOEUDS / TYPES_RELATIONS).
Le JSON est ensuite transformé en graphe (voir graph_builder.py).

C'est le point fort des petits modèles : extraction structurée contrainte.
"""
import json
import re
from openai import OpenAI

from config_local import (
    OLLAMA_BASE_URL, OLLAMA_API_KEY, OLLAMA_MODEL,
    TYPES_NOEUDS, TYPES_RELATIONS, creer_client,
)


PROMPT_SYSTEME = """Tu es un extracteur d'entités juridiques.
Tu reçois le texte d'une réglementation et tu dois en extraire un graphe de connaissances.

Tu DOIS répondre UNIQUEMENT avec un objet JSON valide, sans texte autour, au format :
{{
  "noeuds": [
    {{"id": "art_1", "type": "Article", "label": "Article 1", "texte": "..."}},
    {{"id": "def_donnee", "type": "Definition", "label": "donnée personnelle", "texte": "..."}}
  ],
  "relations": [
    {{"source": "art_1", "cible": "def_donnee", "type": "DEFINIT"}}
  ]
}}

Règles STRICTES :
- "type" d'un nœud ∈ {types_noeuds}
- "type" d'une relation ∈ {types_relations}
- Chaque "id" est unique, en minuscules, sans espace (utilise _).
- Chaque relation doit pointer vers des "id" qui existent dans "noeuds".
- N'invente rien : reste fidèle au texte fourni.
"""


def _extraire_json(texte: str) -> dict:
    """Récupère le premier bloc JSON valide dans la réponse du modèle."""
    # Enlève d'éventuels fences ```json ... ```
    texte = re.sub(r"^```(?:json)?|```$", "", texte.strip(), flags=re.MULTILINE).strip()
    debut = texte.find("{")
    fin = texte.rfind("}")
    if debut == -1 or fin == -1:
        raise ValueError("Aucun JSON trouvé dans la réponse du modèle.")
    return json.loads(texte[debut:fin + 1])


def parser_document(texte_doc: str, fournisseur: str = None) -> dict:
    """
    Envoie le document au modèle choisi et renvoie le dict {noeuds, relations}.

    fournisseur : "ollama" (local) ou "nvidia" (NIM). None -> défaut.
    Lève une exception si le JSON est invalide après nettoyage.
    """
    client, modele = creer_client(fournisseur)
    prompt = PROMPT_SYSTEME.format(
        types_noeuds=TYPES_NOEUDS,
        types_relations=TYPES_RELATIONS,
    )

    reponse = client.chat.completions.create(
        model=modele,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": texte_doc},
        ],
        temperature=0.0,            # déterministe = extraction stable
        response_format={"type": "json_object"},  # qwen2.5 supporte le mode JSON
    )

    contenu = reponse.choices[0].message.content
    data = _extraire_json(contenu)

    # Garde-fous : on ne garde que les nœuds/relations conformes au schéma
    ids_valides = set()
    noeuds_propres = []
    for n in data.get("noeuds", []):
        if n.get("type") in TYPES_NOEUDS and n.get("id"):
            noeuds_propres.append(n)
            ids_valides.add(n["id"])

    relations_propres = [
        r for r in data.get("relations", [])
        if r.get("type") in TYPES_RELATIONS
        and r.get("source") in ids_valides
        and r.get("cible") in ids_valides
    ]

    return {"noeuds": noeuds_propres, "relations": relations_propres}
