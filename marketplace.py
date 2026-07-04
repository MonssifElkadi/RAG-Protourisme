"""
marketplace.py
==============

Live, **read-only** MongoDB retrieval for PROTOURISME marketplace questions.

This is the second retrieval backend of the chatbot. While ``ask.py`` answers
legal / financial / application questions from the Chroma vector store, this
module answers *marketplace* questions (professional actors, products and
services) by querying the **same MongoDB Atlas database** the main app uses —
but in read-only mode and at query time. Nothing here is embedded in the
vector DB and no exported JSON file is used as a source of truth.

Pipeline (called via :func:`answer_marketplace`):
    1. plan_query()    -> turn free text into structured Mongo filters
    2. run_marketplace_query() -> execute live read-only find() queries
    3. format_records()-> build a grounded [R1]..[Rn] context block
    4. ask.run_chain() -> LLM answers ONLY from the retrieved records

Safety:
    - Only ``find`` reads are issued. No insert/update/delete/aggregate-write.
    - The DB user configured in ``MONGODB_URI`` should itself be read-only
      (Atlas: "Only read any database"). This is the real guarantee; the code
      additionally never calls any write method.
    - ``users`` and ``newsletters`` collections are never queried.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

import ask  # reuse the loaded Groq LLM + helpers (run_chain, extract_json_object, ...)
import taxonomy

# override=True so the project's .env wins over any stale/empty MONGODB_URI or
# MONGODB_DB variables already present in the OS environment (otherwise an empty
# system MONGODB_DB shadows the .env and pymongo raises "No default database").
load_dotenv(override=True)

# =========================
# CONFIG
# =========================

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
# Optional explicit DB name. If empty, the name is taken from the URI path
# (e.g. ".../protourisme?..." -> "protourisme"); Mongo defaults to "test".
MONGODB_DB = os.getenv("MONGODB_DB", "").strip()

# Max records returned per collection and overall (keeps prompts small).
MARKETPLACE_LIMIT = int(os.getenv("MARKETPLACE_LIMIT", "8"))
MARKETPLACE_MAX_RECORDS = int(os.getenv("MARKETPLACE_MAX_RECORDS", "12"))
MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "8000"))

# Collections we are allowed to read. Everything else (users, newsletters,
# quotes, orders, contactmessages) is intentionally excluded.
ALLOWED_COLLECTIONS = {"acteurs", "products"}

# Curated, safe projections (business contact info for acteurs is meant to be
# surfaced per the schema docs; no user PII is ever read).
ACTEUR_PROJECTION = {
    "_id": 0, "id": 1, "name": 1, "type": 1, "categoryId": 1, "description": 1,
    "fullDescription": 1, "location": 1, "city": 1, "phone": 1, "email": 1,
    "website": 1, "rating": 1, "reviews": 1, "specialties": 1, "certifications": 1,
    "etablissement": 1, "employees": 1, "verified": 1,
}
PRODUCT_PROJECTION = {
    "_id": 0, "id": 1, "name": 1, "category": 1, "categoryId": 1, "itemType": 1,
    "price": 1, "originalPrice": 1, "discount": 1, "supplier": 1, "rating": 1,
    "reviews": 1, "stock": 1, "onSale": 1,
}


class MarketplaceUnavailable(RuntimeError):
    """Raised when the live database cannot be reached or is not configured."""


# =========================
# READ-ONLY MONGO CLIENT (lazy singleton)
# =========================

_client = None
_db = None
_client_lock = threading.Lock()


def _connect():
    """Create (once) and return the live MongoDB database handle (read-only use)."""
    global _client, _db
    if _db is not None:
        return _db

    with _client_lock:
        if _db is not None:
            return _db
        if not MONGODB_URI:
            raise MarketplaceUnavailable(
                "MONGODB_URI is not set. Add a read-only Atlas connection string "
                "to the RAG project's .env to enable live marketplace answers."
            )
        try:
            from pymongo import MongoClient
        except ImportError as exc:  # pragma: no cover
            raise MarketplaceUnavailable(
                "pymongo is not installed. Run: pip install \"pymongo[srv]\""
            ) from exc

        client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
            connectTimeoutMS=MONGO_TIMEOUT_MS,
            appname="protourisme-rag-readonly",
        )
        # Force an early connection check so failures surface clearly.
        client.admin.command("ping")

        db = client.get_database(MONGODB_DB) if MONGODB_DB else client.get_database()
        if db is None:
            raise MarketplaceUnavailable(
                "Could not resolve a database name. Add it to MONGODB_URI path "
                "or set MONGODB_DB in .env."
            )
        _client, _db = client, db
        return _db


def _collection(name: str):
    if name not in ALLOWED_COLLECTIONS:
        raise MarketplaceUnavailable(f"Collection '{name}' is not allowed for the RAG.")
    return _connect()[name]


def is_configured() -> bool:
    return bool(MONGODB_URI)


# =========================
# QUERY PLANNER
# =========================

_VALID_SORTS = {"rating", "reviews", "price_asc", "price_desc", "default"}


def plan_query(user_input: str) -> Dict[str, Any]:
    """
    Turn a free-text marketplace question into a structured query plan.

    Combines an LLM slot-extraction pass (which sees the full taxonomy so it
    can pick an exact categoryId) with deterministic keyword/city resolution
    from :mod:`taxonomy`. Deterministic results fill any gaps the LLM leaves
    and validate whatever the LLM proposes.
    """
    text = ask.normalize_text(user_input)

    # ---- 1) LLM slot extraction (best-effort) ----
    llm_plan: Dict[str, Any] = {}
    system_prompt = f"""
You convert a B2B tourism marketplace search into a JSON query plan.

The PROTOURISME database has two collections:
- "acteurs"  : professional directory entries (suppliers / companies / providers).
- "products" : marketplace catalog items; a SERVICE is a products document with itemType="service", a PRODUCT has itemType="product".

Categories (use the exact id on the left for categoryId):
{taxonomy.taxonomy_prompt_block()}

Return ONLY valid JSON (no markdown) with these keys:
{{
  "targets": [ "acteurs" and/or "products" ],   // which collections to search
  "categoryId": one of the ids above or null,
  "itemType": "product" | "service" | null,
  "city": a Moroccan city name or null,
  "text": short free-text keywords for name/supplier/description matching (may be ""),
  "minPrice": number or null,
  "maxPrice": number or null,
  "onSale": true or null,
  "sort": "rating" | "reviews" | "price_asc" | "price_desc" | "default"
}}

Rules:
- If the user asks for suppliers/providers/companies/agencies/hotels -> include "acteurs".
- If the user asks for products/items to buy, prices, or services -> include "products".
- Services live in "products" with itemType="service".
- If unsure which collection, include BOTH.
- Do not invent categories; pick the closest id or null.
"""
    human_prompt = "Marketplace question:\n{q}"
    try:
        raw = ask.run_chain(system_prompt, human_prompt, {"q": text})
        llm_plan = ask.extract_json_object(raw) or {}
    except Exception:
        llm_plan = {}

    # ---- 2) Deterministic resolution (taxonomy) ----
    det_category = taxonomy.resolve_category_id(text)
    det_city = taxonomy.extract_city(text)

    # ---- 3) Merge: validate LLM output, fall back to deterministic ----
    category_id = ask.normalize_text(llm_plan.get("categoryId")) or None
    if category_id not in taxonomy.VALID_CATEGORY_IDS:
        category_id = det_category

    item_type = ask.normalize_text(llm_plan.get("itemType")).lower() or None
    if item_type not in ("product", "service"):
        item_type = taxonomy.resolve_item_type(text, category_id)

    city = ask.normalize_text(llm_plan.get("city")) or det_city or None

    free_text = ask.normalize_text(llm_plan.get("text"))

    sort = ask.normalize_text(llm_plan.get("sort")).lower() or "default"
    if sort not in _VALID_SORTS:
        sort = "default"

    on_sale = True if llm_plan.get("onSale") is True else None
    if on_sale is None and any(
        w in taxonomy.strip_accents(text) for w in ("promo", "solde", "on sale", "discount", "reduction")
    ):
        on_sale = True

    min_price = _to_number(llm_plan.get("minPrice"))
    max_price = _to_number(llm_plan.get("maxPrice"))

    # ---- 4) Decide target collections ----
    targets = _normalize_targets(llm_plan.get("targets"))
    if not targets:
        targets = _infer_targets(text, category_id, item_type)

    # A pure service request must hit products (services are products).
    if item_type == "service" and "products" not in targets:
        targets.append("products")

    return {
        "targets": targets,
        "categoryId": category_id,
        "itemType": item_type,
        "city": city,
        "text": free_text,
        "minPrice": min_price,
        "maxPrice": max_price,
        "onSale": on_sale,
        "sort": sort,
    }


def _to_number(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_targets(value: Any) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    out = [t for t in (str(v).strip().lower() for v in value) if t in ALLOWED_COLLECTIONS]
    # preserve order, dedupe
    seen, result = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            result.append(t)
    return result


def _infer_targets(text: str, category_id: Optional[str], item_type: Optional[str]) -> List[str]:
    actors = taxonomy.wants_actors(text)
    products = taxonomy.wants_products(text)
    scope = taxonomy.CATEGORY_SCOPE.get(category_id, []) if category_id else []
    both_scoped = "annuaire" in scope and "marketplace" in scope

    # A service request is always answered from the products collection.
    if item_type == "service":
        return ["products"]

    if actors and not products:
        if scope == ["marketplace"]:
            return ["products"]
        # Directory-and-marketplace categories (e.g. mobilier, équipements CHR)
        # expose both suppliers AND catalog items -> surface both.
        if both_scoped:
            return ["acteurs", "products"]
        return ["acteurs"]

    if products and not actors:
        if scope == ["annuaire"]:
            return ["acteurs"]
        return ["products"]

    # No clear directional hint: use category scope as a tie-breaker.
    if category_id:
        if scope == ["annuaire"]:
            return ["acteurs"]
        if scope == ["marketplace"]:
            return ["products"]
    # Default: search both so the user sees suppliers AND catalog items.
    return ["acteurs", "products"]


# =========================
# MONGO FILTER BUILDERS
# =========================

def _regex(value: str):
    """Case-insensitive, accent-tolerant-ish substring regex."""
    return {"$regex": re.escape(value), "$options": "i"}


def _build_acteur_filter(plan: Dict[str, Any]) -> Dict[str, Any]:
    conditions: List[Dict[str, Any]] = []

    category_id = plan.get("categoryId")
    if category_id and "annuaire" in taxonomy.CATEGORY_SCOPE.get(category_id, []):
        conditions.append({"categoryId": category_id})

    city = plan.get("city")
    if city:
        conditions.append({"$or": [{"city": _regex(city)}, {"location": _regex(city)}]})

    # Free-text terms: explicit text + the category label when the category is
    # not annuaire-scoped (so the term still narrows results).
    text_terms: List[str] = []
    if plan.get("text"):
        text_terms.append(plan["text"])
    if category_id and "annuaire" not in taxonomy.CATEGORY_SCOPE.get(category_id, []):
        text_terms.append(taxonomy.label_for(category_id))

    for term in text_terms:
        term = term.strip()
        if not term:
            continue
        conditions.append({"$or": [
            {"name": _regex(term)},
            {"type": _regex(term)},
            {"description": _regex(term)},
            {"fullDescription": _regex(term)},
            {"location": _regex(term)},
            {"specialties": _regex(term)},
        ]})

    return {"$and": conditions} if conditions else {}


def _build_product_filter(plan: Dict[str, Any]) -> Dict[str, Any]:
    conditions: List[Dict[str, Any]] = []

    category_id = plan.get("categoryId")
    if category_id:
        cat_or: List[Dict[str, Any]] = [{"categoryId": category_id}]
        # Include legacy category ids that map to this taxonomy id.
        for legacy, mapped in taxonomy.LEGACY_CATEGORY_TO_ID.items():
            if mapped == category_id:
                cat_or.append({"category": legacy})
        conditions.append({"$or": cat_or})

    item_type = plan.get("itemType")
    if item_type in ("product", "service"):
        conditions.append({"itemType": item_type})

    price_cond: Dict[str, Any] = {}
    if plan.get("minPrice") is not None:
        price_cond["$gte"] = plan["minPrice"]
    if plan.get("maxPrice") is not None:
        price_cond["$lte"] = plan["maxPrice"]
    if price_cond:
        conditions.append({"price": price_cond})

    if plan.get("onSale") is True:
        conditions.append({"onSale": True})

    if plan.get("text"):
        term = plan["text"].strip()
        conditions.append({"$or": [{"name": _regex(term)}, {"supplier": _regex(term)}]})

    return {"$and": conditions} if conditions else {}


def _sort_spec(collection: str, sort: str):
    import pymongo
    if sort == "price_asc":
        return [("price", pymongo.ASCENDING)]
    if sort == "price_desc":
        return [("price", pymongo.DESCENDING)]
    if sort == "reviews":
        return [("reviews", pymongo.DESCENDING)]
    if sort == "rating":
        return [("rating", pymongo.DESCENDING)]
    # default: highest rated first for both collections.
    return [("rating", pymongo.DESCENDING)]


# =========================
# LIVE QUERY EXECUTION (read-only)
# =========================

def run_marketplace_query(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Execute the plan against MongoDB using ONLY read (find) operations.
    Returns a flat list of records, each tagged with its source collection.
    """
    records: List[Dict[str, Any]] = []
    sort = plan.get("sort", "default")

    if "acteurs" in plan["targets"]:
        flt = _build_acteur_filter(plan)
        cursor = (
            _collection("acteurs")
            .find(flt, ACTEUR_PROJECTION)
            .sort(_sort_spec("acteurs", sort))
            .limit(MARKETPLACE_LIMIT)
        )
        for doc in cursor:
            doc["_collection"] = "acteurs"
            records.append(doc)

    if "products" in plan["targets"]:
        flt = _build_product_filter(plan)
        cursor = (
            _collection("products")
            .find(flt, PRODUCT_PROJECTION)
            .sort(_sort_spec("products", sort))
            .limit(MARKETPLACE_LIMIT)
        )
        for doc in cursor:
            doc["_collection"] = "products"
            records.append(doc)

    return records[:MARKETPLACE_MAX_RECORDS]


# =========================
# FORMATTING
# =========================

def _fmt_price(doc: Dict[str, Any]) -> str:
    price = doc.get("price")
    if price is None:
        return ""
    original = doc.get("originalPrice")
    discount = doc.get("discount")
    if original and original > price:
        disc = f", -{discount}%" if discount else ""
        return f"{price} MAD (au lieu de {original} MAD{disc})"
    return f"{price} MAD"


def _acteur_line(idx: int, doc: Dict[str, Any]) -> str:
    cat = taxonomy.label_for(doc.get("categoryId"))
    bits = [f"[R{idx}] ACTOR: {doc.get('name', '?')}"]
    if doc.get("type"):
        bits.append(f"type={doc['type']}")
    if cat:
        bits.append(f"category={cat}")
    if doc.get("city") or doc.get("location"):
        bits.append(f"location={doc.get('location') or doc.get('city')}")
    if doc.get("rating") is not None:
        bits.append(f"rating={doc['rating']}/5 ({doc.get('reviews', 0)} reviews)")
    if doc.get("phone"):
        bits.append(f"phone={doc['phone']}")
    if doc.get("email"):
        bits.append(f"email={doc['email']}")
    if doc.get("website"):
        bits.append(f"website={doc['website']}")
    if doc.get("specialties"):
        bits.append(f"specialties={', '.join(doc['specialties'][:5])}")
    if doc.get("verified") is not None:
        bits.append(f"verified={doc['verified']}")
    line = " | ".join(bits)
    if doc.get("description"):
        line += f"\n     {doc['description']}"
    return line


def _product_line(idx: int, doc: Dict[str, Any]) -> str:
    cat = taxonomy.label_for(doc.get("categoryId")) or doc.get("category", "")
    kind = "SERVICE" if doc.get("itemType") == "service" else "PRODUCT"
    bits = [f"[R{idx}] {kind}: {doc.get('name', '?')}"]
    if cat:
        bits.append(f"category={cat}")
    if doc.get("supplier"):
        bits.append(f"supplier={doc['supplier']}")
    price = _fmt_price(doc)
    if price:
        bits.append(f"price={price}")
    if doc.get("stock"):
        bits.append(f"availability={doc['stock']}")
    if doc.get("rating") is not None:
        bits.append(f"rating={doc['rating']}/5 ({doc.get('reviews', 0)} reviews)")
    if doc.get("onSale"):
        bits.append("on_sale=yes")
    return " | ".join(bits)


def format_records(records: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for idx, doc in enumerate(records, start=1):
        if doc.get("_collection") == "acteurs":
            lines.append(_acteur_line(idx, doc))
        else:
            lines.append(_product_line(idx, doc))
    return "\n".join(lines)


def serialize_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Shape records for the web UI's 'sources' panel (no score/page)."""
    out: List[Dict[str, Any]] = []
    for idx, doc in enumerate(records, start=1):
        if doc.get("_collection") == "acteurs":
            detail = doc.get("city") or doc.get("location") or taxonomy.label_for(doc.get("categoryId"))
            label = f"{doc.get('name', '?')}"
            if detail:
                label += f" — {detail}"
            kind = "acteur"
        else:
            kind = "service" if doc.get("itemType") == "service" else "product"
            label = doc.get("name", "?")
            if doc.get("supplier"):
                label += f" — {doc['supplier']}"
        out.append({
            "index": idx,
            "source": label,
            "collection": doc.get("_collection"),
            "kind": kind,
            "page": None,
            "score": None,
        })
    return out


def plan_summary(plan: Dict[str, Any]) -> str:
    """Short human description of the live query, for transparency."""
    parts = [f"collections={'+'.join(plan['targets'])}"]
    if plan.get("categoryId"):
        parts.append(f"category={taxonomy.label_for(plan['categoryId'])}")
    if plan.get("itemType"):
        parts.append(f"type={plan['itemType']}")
    if plan.get("city"):
        parts.append(f"city={plan['city']}")
    if plan.get("text"):
        parts.append(f"text='{plan['text']}'")
    if plan.get("minPrice") is not None:
        parts.append(f"minPrice={plan['minPrice']}")
    if plan.get("maxPrice") is not None:
        parts.append(f"maxPrice={plan['maxPrice']}")
    if plan.get("onSale"):
        parts.append("onSale=true")
    if plan.get("sort") and plan["sort"] != "default":
        parts.append(f"sort={plan['sort']}")
    return ", ".join(parts)


# =========================
# GROUNDED ANSWER GENERATION
# =========================

MARKETPLACE_RULES = """
You are the TouriLink marketplace assistant (TouriLink is the platform formerly
known as PROTOURISME; treat both names as the same platform and use "TouriLink"
in answers). You answer questions about
professional actors (suppliers/companies), products and services using ONLY
the live database records provided below.

STRICT GROUNDING RULES:
- Use ONLY the records in "Retrieved records". They come live from the database.
- NEVER invent or guess actors, suppliers, products, services, prices, ratings,
  availability, certifications, phone numbers, emails, or websites.
- Only state a price/rating/contact if it appears explicitly in a record.
- Prices are in MAD.
- Cite each record you use with its tag, e.g. [R1], [R2]. Cite only what you use.
- If the records do not contain a good match, say so clearly and do not fabricate.
- Answer in the same language as the user's question.
- Be concise and practical. Prefer a short intro + a list of matches with the
  key details (name, type/category, city or supplier, price, rating, contact).
""".strip()


def answer_marketplace(user_input: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Full marketplace pipeline. Returns ``(answer_text, records)`` where
    ``records`` is the raw list (tagged with _collection) used as grounding.
    """
    # 0) Configuration / connectivity guard.
    if not is_configured():
        return (
            "Live marketplace data is not available right now because the database "
            "connection is not configured (missing `MONGODB_URI`). I can still help "
            "with platform, legal, and financial questions.",
            [],
        )

    # 1) Plan + 2) live query.
    try:
        plan = plan_query(user_input)
        records = run_marketplace_query(plan)
    except MarketplaceUnavailable as exc:
        return (f"I couldn't reach the marketplace database: {exc}", [])
    except Exception as exc:  # noqa: BLE001
        return (
            "I couldn't query the marketplace database right now "
            f"({type(exc).__name__}). Please try again shortly.",
            [],
        )

    # 3) No results -> clear, honest answer (no LLM invention possible).
    if not records:
        searched = plan_summary(plan)
        return (
            "I searched the live marketplace database but found **no matching "
            f"records** for this request ({searched}). "
            "Try a different category, city, or wording.",
            [],
        )

    # 4) Grounded answer from records only.
    context = format_records(records)
    human_prompt = """
Retrieved records (live from the database):
{records}

Live query used: {plan}

User question:
{question}

Answer using ONLY the records above.
"""
    text = ask.run_chain(
        MARKETPLACE_RULES,
        human_prompt,
        {"records": context, "plan": plan_summary(plan), "question": user_input},
    )
    return text, records
