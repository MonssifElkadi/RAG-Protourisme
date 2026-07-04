"""
taxonomy.py
===========

Python mirror of the PROTOURISME marketplace taxonomy (the 12 categories that
live in code in the main app at ``server/src/taxonomy/taxonomy.js``).

Categories are **not** a MongoDB collection. Documents in ``acteurs`` and
``products`` reference a category by the *string* ``categoryId``. A *service*
is a ``products`` document with ``itemType == "service"``; a *product* has
``itemType == "product"``.

This module provides:
- the canonical list of categories (id, label, family, scope, itemType),
- legacy ``products.category`` -> taxonomy id mapping,
- keyword -> categoryId resolution (multilingual FR/EN + synonyms),
- light city extraction helpers for Moroccan cities.

It performs NO database access and NO network calls. It is the shared
vocabulary used by ``marketplace.py`` to turn free text into structured
MongoDB filters.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# The 12 categories (source of truth in the main app's code).
# scope: which UI/filter context the category belongs to.
# itemType: marketplace nature when applicable (product | service).
# ---------------------------------------------------------------------------
CATEGORIES: List[Dict] = [
    {"id": "hebergement", "label": "Hébergement", "family": "Hébergement",
     "scope": ["annuaire"], "itemType": None},
    {"id": "restauration-chr", "label": "Restauration / CHR", "family": "Restauration / CHR",
     "scope": ["annuaire"], "itemType": None},
    {"id": "agences-voyage", "label": "Agences de voyage / DMC",
     "family": "Agences de voyage / DMC / voyagistes", "scope": ["annuaire"], "itemType": None},
    {"id": "transport-touristique", "label": "Transport touristique", "family": "Transport touristique",
     "scope": ["annuaire", "marketplace"], "itemType": "service"},
    {"id": "guides-activites", "label": "Guides & activités touristiques",
     "family": "Guides et activités touristiques", "scope": ["annuaire", "marketplace"], "itemType": "service"},
    {"id": "mobilier-agencement", "label": "Mobilier & agencement hôtelier",
     "family": "Mobilier et agencement hôtelier", "scope": ["annuaire", "marketplace"], "itemType": "product"},
    {"id": "linge-blanchisserie", "label": "Linge, literie & blanchisserie",
     "family": "Linge, literie et blanchisserie", "scope": ["marketplace"], "itemType": "product"},
    {"id": "equipements-chr", "label": "Équipements CHR / cuisine pro",
     "family": "Équipements CHR / cuisine professionnelle", "scope": ["annuaire", "marketplace"], "itemType": "product"},
    {"id": "logiciels-digital", "label": "Logiciels & solutions digitales",
     "family": "Logiciels et solutions digitales", "scope": ["marketplace"], "itemType": "product"},
    {"id": "agroalimentaire-hygiene", "label": "Agroalimentaire, emballage & hygiène",
     "family": "Agroalimentaire, emballage et hygiène", "scope": ["marketplace"], "itemType": "product"},
    {"id": "nettoyage-maintenance", "label": "Nettoyage, sécurité & maintenance",
     "family": "Nettoyage, sécurité et maintenance", "scope": ["marketplace"], "itemType": "service"},
    {"id": "formation-conseil", "label": "Formation, conseil & services pro",
     "family": "Formation, conseil et services professionnels", "scope": ["marketplace"], "itemType": "service"},
]

VALID_CATEGORY_IDS = {c["id"] for c in CATEGORIES}
CATEGORY_LABEL: Dict[str, str] = {c["id"]: c["label"] for c in CATEGORIES}
CATEGORY_ITEMTYPE: Dict[str, Optional[str]] = {c["id"]: c["itemType"] for c in CATEGORIES}
CATEGORY_SCOPE: Dict[str, List[str]] = {c["id"]: c["scope"] for c in CATEGORIES}

# Legacy products.category enum -> taxonomy id.
LEGACY_CATEGORY_TO_ID: Dict[str, str] = {
    "furniture": "mobilier-agencement",
    "linen": "linge-blanchisserie",
    "equipment": "equipements-chr",
    "tech": "logiciels-digital",
    "food": "agroalimentaire-hygiene",
    # "services" is ambiguous (nettoyage-maintenance | formation-conseil); resolved by keywords.
    "services": "nettoyage-maintenance",
}

# ---------------------------------------------------------------------------
# Keyword -> categoryId resolution.
# Each categoryId maps to a list of lowercase, accent-free trigger substrings
# (FR + EN + common synonyms). Order matters only for readability; matching
# scans all categories and picks the best (most specific) hit.
# ---------------------------------------------------------------------------
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "hebergement": [
        "hebergement", "hotel", "hotels", "riad", "maison d'hote", "maison d hote",
        "resort", "lodge", "guesthouse", "accommodation", "accomodation", "logement",
    ],
    "restauration-chr": [
        "restauration", "restaurant", "resto", "chr", "cafe", "bar", "traiteur",
        "catering", "food service", "snack", "brasserie",
    ],
    "agences-voyage": [
        "agence de voyage", "agences de voyage", "agence", "voyagiste", "dmc",
        "travel agency", "tour operator", "tour-operator", "voyage organise",
    ],
    "transport-touristique": [
        "transport", "transfert", "transfer", "navette", "shuttle", "chauffeur",
        "bus", "minibus", "autocar", "car", "location de voiture", "location de voitures",
        "car rental", "vtc", "taxi", "fleet", "vehicule", "vehicle",
    ],
    "guides-activites": [
        "guide", "guides", "activite", "activites", "activity", "activities",
        "excursion", "excursions", "visite guidee", "tour guide", "guidage",
        "randonnee", "trek", "experience touristique",
    ],
    "mobilier-agencement": [
        "mobilier", "meuble", "meubles", "furniture", "agencement", "amenagement",
        "decoration", "deco", "chaise", "table", "lit", "fit-out", "fit out", "fitout",
    ],
    "linge-blanchisserie": [
        "linge", "literie", "blanchisserie", "linen", "laundry", "bedding",
        "serviette", "towel", "drap", "draps", "textile hotel", "textile hotelier",
    ],
    "equipements-chr": [
        "equipement chr", "equipements chr", "equipement", "equipements", "equipment",
        "cuisine pro", "cuisine professionnelle", "kitchen equipment", "materiel cuisine",
        "four", "frigo", "refrigeration", "ustensile", "machine a cafe",
    ],
    "logiciels-digital": [
        "logiciel", "logiciels", "software", "digital", "pms", "crm", "channel manager",
        "wifi", "site web", "application", "app", "solution digitale", "booking engine",
        "saas", "it ", "informatique",
    ],
    "agroalimentaire-hygiene": [
        "agroalimentaire", "alimentaire", "emballage", "packaging", "hygiene",
        "produits alimentaires", "food", "boisson", "epicerie", "consommable",
    ],
    "nettoyage-maintenance": [
        "nettoyage", "menage", "cleaning", "proprete", "maintenance", "entretien",
        "securite", "security", "gardiennage", "desinfection", "pest control",
        "deratisation",
    ],
    "formation-conseil": [
        "formation", "training", "conseil", "consulting", "consultant", "coaching",
        "audit", "service pro", "services professionnels", "accompagnement",
        "expertise", "recrutement",
    ],
}

# Words that strongly indicate the user wants directory entries (suppliers /
# companies / actors) rather than catalog items, and vice-versa.
ACTOR_HINTS = [
    "supplier", "suppliers", "fournisseur", "fournisseurs", "provider", "providers",
    "prestataire", "prestataires", "company", "companies", "societe", "entreprise",
    "actor", "actors", "acteur", "acteurs", "annuaire", "directory", "agence",
    "agences", "hotel", "hotels", "restaurant", "vendor", "vendors",
]
PRODUCT_HINTS = [
    "product", "products", "produit", "produits", "article", "articles", "item",
    "items", "catalogue", "catalog", "acheter", "buy", "price", "prix", "promo",
    "promotion", "en solde", "on sale", "cheap", "pas cher", "stock",
]
SERVICE_HINTS = [
    "service", "services", "prestation", "prestations",
]

# ---------------------------------------------------------------------------
# Moroccan cities (for light city extraction from free text).
# Stored accent-free; matching is accent-insensitive.
# ---------------------------------------------------------------------------
MOROCCAN_CITIES = [
    "Casablanca", "Rabat", "Marrakech", "Fès", "Fes", "Tanger", "Agadir",
    "Essaouira", "Meknès", "Meknes", "Oujda", "Tétouan", "Tetouan", "Kénitra",
    "Kenitra", "Mohammedia", "El Jadida", "Nador", "Béni Mellal", "Beni Mellal",
    "Khouribga", "Safi", "Ouarzazate", "Dakhla", "Laâyoune", "Laayoune",
    "Chefchaouen", "Ifrane", "Settat", "Berrechid", "Taza", "Taroudant",
]


# ---------------------------------------------------------------------------
# Normalization helpers.
# ---------------------------------------------------------------------------
def strip_accents(text: str) -> str:
    """Lowercase + remove diacritics for accent-insensitive matching."""
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def label_for(category_id: Optional[str]) -> str:
    """Human label for a categoryId (falls back to the id itself)."""
    if not category_id:
        return ""
    return CATEGORY_LABEL.get(category_id, category_id)


def normalize_legacy_category(legacy: Optional[str]) -> Optional[str]:
    """Map a legacy products.category value to a taxonomy id."""
    if not legacy:
        return None
    return LEGACY_CATEGORY_TO_ID.get(strip_accents(legacy))


def resolve_category_id(text: str) -> Optional[str]:
    """
    Best-effort resolution of a free-text query to a single taxonomy categoryId.

    Returns the categoryId with the most/longest keyword hits, or None if no
    keyword matches. Longer keyword matches are weighted higher so that, e.g.,
    "equipements chr" beats a generic "equipement".
    """
    norm = strip_accents(text)
    if not norm:
        return None

    best_id: Optional[str] = None
    best_score = 0
    for cat_id, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in norm:
                # Weight by keyword length to prefer specific matches.
                score += len(kw)
        if score > best_score:
            best_score = score
            best_id = cat_id
    return best_id


def resolve_item_type(text: str, category_id: Optional[str] = None) -> Optional[str]:
    """
    Decide whether the user is asking for a 'service' or a 'product'.

    Priority:
    1. Explicit service/product words in the text.
    2. The category's intrinsic itemType (when it is marketplace-scoped).
    Returns 'service', 'product', or None (unknown / search both).
    """
    norm = strip_accents(text)
    has_service = any(h in norm for h in SERVICE_HINTS)
    has_product = any(h in norm for h in PRODUCT_HINTS if h not in ("service", "services"))

    if has_service and not has_product:
        return "service"
    if has_product and not has_service:
        return "product"

    if category_id:
        return CATEGORY_ITEMTYPE.get(category_id)
    return None


def wants_actors(text: str) -> bool:
    """True if the text leans toward directory entries (acteurs)."""
    norm = strip_accents(text)
    return any(h in norm for h in ACTOR_HINTS)


def wants_products(text: str) -> bool:
    """True if the text leans toward catalog items/services (products)."""
    norm = strip_accents(text)
    return any(h in norm for h in PRODUCT_HINTS + SERVICE_HINTS)


def extract_city(text: str) -> Optional[str]:
    """
    Extract a known Moroccan city from free text (accent-insensitive).
    Returns the canonical city name as listed (first match), or None.
    """
    norm = strip_accents(text)
    for city in MOROCCAN_CITIES:
        if strip_accents(city) in norm:
            return city
    return None


def taxonomy_prompt_block() -> str:
    """
    Compact, LLM-friendly description of the 12 categories. Used inside the
    query-planner prompt so the model can pick an exact categoryId.
    """
    lines = []
    for c in CATEGORIES:
        scope = "+".join(c["scope"])
        it = c["itemType"] or "-"
        lines.append(f'- {c["id"]} : {c["label"]} (scope: {scope}; itemType: {it})')
    return "\n".join(lines)
