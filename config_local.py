"""
Configuration du mini-projet de comparaison de graphes.

Deux fournisseurs de modèle possibles :
  - "ollama" : SLM en LOCAL via Ollama (http://localhost:11434/v1), sans clé.
  - "nvidia" : NVIDIA NIM dans le cloud, avec la clé NVIDIA_API_KEY (.env du
    projet de base Prototype_v2).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    # On réutilise le .env du projet de base (dossier parent)
    load_dotenv(Path(__file__).parent.parent / ".env")
except Exception:
    pass

from openai import OpenAI

# ── Dossiers ──
BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
GRAPHRAG_DIR = BASE_DIR / "approche_A_microsoft"   # sortie GraphRAG (parquet)

for d in (INPUT_DIR, OUTPUT_DIR, GRAPHRAG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Ollama local (API compatible OpenAI) ──
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"          # valeur factice, ignorée en local
OLLAMA_MODEL = "qwen3.5:2b"        # le SLM que tu as téléchargé

# ── NVIDIA NIM (cloud, clé réutilisée du projet de base) ──
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("LLM_MODEL", "meta/llama-3.1-70b-instruct")

# Fournisseur par défaut
FOURNISSEUR_DEFAUT = "ollama"


def creer_client(fournisseur: str = None):
    """
    Renvoie (client OpenAI, nom_du_modèle) selon le fournisseur demandé.

    fournisseur : "ollama" (local) ou "nvidia" (NIM). None -> défaut.
    Lève ValueError si "nvidia" est demandé sans clé API.
    """
    fournisseur = (fournisseur or FOURNISSEUR_DEFAUT).lower()
    if fournisseur == "nvidia":
        if not NVIDIA_API_KEY:
            raise ValueError(
                "Clé NVIDIA_API_KEY introuvable (vérifie le .env du projet de base)."
            )
        return OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY), NVIDIA_MODEL
    return OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY), OLLAMA_MODEL


def modeles_disponibles():
    """Liste des fournisseurs proposés à l'UI (NVIDIA seulement si clé présente)."""
    items = [{"id": "ollama", "label": f"Ollama local · {OLLAMA_MODEL}"}]
    if NVIDIA_API_KEY:
        items.append({"id": "nvidia", "label": f"NVIDIA NIM · {NVIDIA_MODEL}"})
    return items


# ── Schéma de graphe (approche B = parsing JSON supervisé) ──
# On impose un schéma fermé : c'est ce qui rend le graphe "propre"
# comparé au graphe auto-généré de Microsoft GraphRAG.
TYPES_NOEUDS = [
    "Article",        # une règle/clause du règlement
    "Definition",     # un terme défini
    "Obligation",     # une exigence concrète
    "Acteur",         # qui est concerné (fournisseur, déployeur...)
    "Sanction",       # pénalité associée
]

TYPES_RELATIONS = [
    "CONTIENT",          # Article -> Obligation
    "DEFINIT",           # Article -> Definition
    "CONCERNE",          # Obligation -> Acteur
    "SANCTIONNE_PAR",    # Obligation -> Sanction
    "RENVOIE_A",         # Article -> Article
]
