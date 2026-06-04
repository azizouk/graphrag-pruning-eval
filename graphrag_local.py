"""
APPROCHE A — Extraction "façon Microsoft GraphRAG" (NON supervisée).

Pipeline en 2 ÉTAPES (comme Microsoft GraphRAG : documents -> text units -> graphe) :

  ÉTAPE 1  parser_document_en_json()  : le document BRUT est découpé/structuré
           en JSON (des "unités de texte"). Aucune IA ici, juste de la structure.

  ÉTAPE 2  extraire_graphe_auto()     : le LLM reçoit CE JSON structuré et en
           extrait LIBREMENT les entités + relations (il invente les types,
           chaque relation porte une "force" 1..10).

Contrairement à l'approche B (parser_json.py) qui impose un SCHÉMA fermé,
ici on laisse le modèle extraire librement -> graphe plus riche mais plus
bruité (doublons, types incohérents, relations faibles). C'est ce bruit
qu'on veut mesurer et optimiser.

Tout tourne en LOCAL via le même SLM Ollama (qwen2.5:3b).
"""
import json
import re
from openai import OpenAI

from config_local import OLLAMA_BASE_URL, OLLAMA_API_KEY, OLLAMA_MODEL, creer_client


PROMPT_SYSTEME = """Tu es un système d'extraction de graphe de connaissances (style GraphRAG).
On te donne un DOCUMENT déjà structuré en JSON (une liste d'unités de texte).
À partir de ces unités, extrais TOUTES les entités et TOUTES les relations,
SANS te limiter à une liste de types prédéfinie : invente les types pertinents.

Réponds UNIQUEMENT avec un objet JSON valide :
{
  "entites": [
    {"nom": "...", "type": "...", "description": "..."}
  ],
  "relations": [
    {"source": "...", "cible": "...", "description": "...", "force": 7}
  ]
}

Règles :
- "force" est un entier de 1 (lien faible/incertain) à 10 (lien fort/explicite).
- "source" et "cible" doivent être des "nom" d'entités présentes dans "entites".
- Sois exhaustif : extrais le plus d'entités et de relations possible.
- N'ajoute aucun texte en dehors du JSON.
"""


def parser_document_en_json(texte_doc: str) -> dict:
    """
    ÉTAPE 1 — Structure le document BRUT en JSON, SANS LLM.

    Découpe le texte en "unités" (les articles s'il y en a, sinon les
    paragraphes). C'est CE JSON qui sera ensuite donné au LLM à l'étape 2
    pour construire le graphe.

    Renvoie : {"titre": str, "nb_unites": int, "unites": [{"id","titre","texte"}]}
    """
    texte = texte_doc.strip()

    # Titre = 1re ligne non vide
    lignes = [l.strip() for l in texte.splitlines() if l.strip()]
    titre = lignes[0] if lignes else "Document"

    unites: list = []

    # Cas 1 : le document contient des "Article N ..." -> on découpe dessus
    decoupes = re.split(r"(?im)^\s*(article\s+\d+[^\n]*)\s*$", texte)
    if len(decoupes) > 1:
        # decoupes = [avant, entete1, corps1, entete2, corps2, ...]
        for i in range(1, len(decoupes), 2):
            entete = decoupes[i].strip()
            corps = decoupes[i + 1].strip() if i + 1 < len(decoupes) else ""
            contenu = (entete + "\n" + corps).strip()
            if contenu:
                unites.append({
                    "id": f"u{len(unites) + 1}",
                    "titre": entete,
                    "texte": contenu,
                })
    else:
        # Cas 2 : pas d'articles -> on découpe par paragraphes (lignes vides)
        for bloc in re.split(r"\n\s*\n", texte):
            bloc = bloc.strip()
            if bloc:
                unites.append({
                    "id": f"u{len(unites) + 1}",
                    "titre": bloc.split("\n", 1)[0][:60],
                    "texte": bloc,
                })

    if not unites:  # filet de sécurité
        unites.append({"id": "u1", "titre": titre, "texte": texte})

    return {"titre": titre, "nb_unites": len(unites), "unites": unites}


def _extraire_json(texte: str) -> dict:
    texte = re.sub(r"^```(?:json)?|```$", "", texte.strip(), flags=re.MULTILINE).strip()
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut == -1 or fin == -1:
        raise ValueError("Aucun JSON trouvé dans la réponse du modèle.")
    return json.loads(texte[debut:fin + 1])


def _slug(nom: str) -> str:
    """Identifiant normalisé à partir d'un nom d'entité."""
    s = re.sub(r"\s+", "_", nom.strip().lower())
    return re.sub(r"[^\w]", "", s) or "entite"


def extraire_graphe_auto(texte_doc: str, nb_passes: int = 1, doc_json: dict = None,
                         fournisseur: str = None) -> dict:
    """
    ÉTAPE 2 — À partir du JSON structuré (étape 1), le LLM bâtit le graphe.

    Renvoie {noeuds, relations} au même format que parser_json (pour réutiliser
    graph_builder).

    doc_json : JSON structuré de l'étape 1. Si None, on le calcule ici.
    fournisseur : "ollama" (local) ou "nvidia" (NIM). None -> défaut.
    nb_passes : 'gleanings' à la GraphRAG. >1 = on relance pour capter plus
    d'entités (et... plus de bruit). On garde 1 par défaut (SLM local lent).
    """
    client, modele = creer_client(fournisseur)
    if doc_json is None:
        doc_json = parser_document_en_json(texte_doc)

    # Le LLM reçoit le DOCUMENT STRUCTURÉ EN JSON, pas le texte brut.
    contenu_json = json.dumps(doc_json, ensure_ascii=False, indent=2)

    messages = [
        {"role": "system", "content": PROMPT_SYSTEME},
        {"role": "user", "content": "DOCUMENT STRUCTURÉ (JSON) :\n" + contenu_json},
    ]

    noeuds_par_id: dict = {}
    relations: list = []

    for passe in range(max(1, nb_passes)):
        if passe > 0:
            messages.append({
                "role": "user",
                "content": "Continue : ajoute les entités et relations MANQUANTES, "
                           "au même format JSON. Ne répète pas les précédentes.",
            })

        reponse = client.chat.completions.create(
            model=modele,
            messages=messages,
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        contenu = reponse.choices[0].message.content
        messages.append({"role": "assistant", "content": contenu})

        try:
            data = _extraire_json(contenu)
        except Exception:
            continue  # passe ratée -> on ignore

        for e in data.get("entites", []):
            nom = (e.get("nom") or "").strip()
            if not nom:
                continue
            nid = _slug(nom)
            if nid not in noeuds_par_id:
                noeuds_par_id[nid] = {
                    "id": nid,
                    "type": (e.get("type") or "Entity").strip() or "Entity",
                    "label": nom,
                    "texte": e.get("description", ""),
                }

        for r in data.get("relations", []):
            src = _slug((r.get("source") or "").strip())
            cib = _slug((r.get("cible") or "").strip())
            if not src or not cib:
                continue
            try:
                force = float(r.get("force", 5))
            except (TypeError, ValueError):
                force = 5.0
            relations.append({
                "source": src,
                "cible": cib,
                "type": (r.get("description") or "RELATED")[:40],
                "force": force,
            })

    # Garde-fous : relations vers des noeuds existants uniquement
    ids = set(noeuds_par_id)
    relations = [r for r in relations if r["source"] in ids and r["cible"] in ids]

    return {"noeuds": list(noeuds_par_id.values()), "relations": relations}
