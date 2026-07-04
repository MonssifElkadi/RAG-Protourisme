"""
PROTOURISME RAG Assistant - improved ask.py

Modes:
- knowledge  : answer questions from the embedded documents
- validate   : validate a supplier marketplace offer
- generate   : generate an offer, then automatically validate it
- onboard    : guide supplier onboarding and required documents

Commands:
- exit / quit / q        : quit
- restart / reset        : restart current interaction
- /mode validate <text>  : force a mode
- /mode generate <text>
- /mode onboard <text>
- /mode knowledge <text>
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import taxonomy  # shared marketplace vocabulary (no DB access, no circular import)

load_dotenv()

# =========================
# CONFIG
# =========================

DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Chroma returns a distance score for this setup. Lower score is usually better.
# If your relevant results are rejected, increase this value or set it empty in .env.
RAG_MAX_SCORE_RAW = os.getenv("RAG_MAX_SCORE", "1.6").strip()
RAG_MAX_SCORE: Optional[float] = float(RAG_MAX_SCORE_RAW) if RAG_MAX_SCORE_RAW else None

DEFAULT_K_PER_QUERY = int(os.getenv("RAG_K_PER_QUERY", "5"))
DEFAULT_MAX_DOCS = int(os.getenv("RAG_MAX_DOCS", "10"))
MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "18000"))

RESTART_WORDS = {"restart", "reset", "start over", "startover"}
EXIT_WORDS = {"exit", "quit", "q"}
VALID_INTENTS = {"knowledge", "validate", "generate", "onboard", "marketplace", "unclear"}

# =========================
# MODELS
# =========================

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings,
)

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=TEMPERATURE,
)


# =========================
# DATA STRUCTURES
# =========================

@dataclass
class RetrievedDoc:
    index: int
    source: str
    score: float
    content: str
    metadata: Dict[str, Any]


class StartOver(Exception):
    pass


# =========================
# GENERIC HELPERS
# =========================

def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def input_or_restart(prompt: str) -> str:
    value = input(prompt).strip()
    if value.lower() in RESTART_WORDS:
        raise StartOver
    return value


def print_section(title: str) -> None:
    print("\n" + "=" * 57)
    print(title)
    print("=" * 57 + "\n")


def compact(text: str, max_chars: int = 4000) -> str:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated]"


def run_chain(system_prompt: str, human_prompt: str, variables: Dict[str, Any]) -> str:
    """Runs the LLM chain and always returns plain text."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt),
    ])
    chain = prompt | llm
    response = chain.invoke(variables)
    return normalize_text(getattr(response, "content", response))


def extract_json_object(text: str) -> Dict[str, Any]:
    """Best-effort JSON parser for LLM outputs."""
    text = normalize_text(text)
    if not text:
        return {}

    # Remove markdown fences if present.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*```$", "", text).strip()

    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass

    # Try to extract the first {...} block.
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    return {}


def json_dumps(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def merge_text_blocks(*blocks: str) -> str:
    return "\n\n".join(block.strip() for block in blocks if block and block.strip())


# =========================
# RETRIEVAL HELPERS
# =========================

def _doc_identity(doc: Any) -> str:
    source = normalize_text(doc.metadata.get("source", "unknown")) if getattr(doc, "metadata", None) else "unknown"
    page = normalize_text(doc.metadata.get("page", "")) if getattr(doc, "metadata", None) else ""
    content = normalize_text(doc.page_content)[:250]
    return f"{source}|{page}|{content}"


def retrieve_context_multi(
    queries: Sequence[str],
    k_per_query: int = DEFAULT_K_PER_QUERY,
    max_docs: int = DEFAULT_MAX_DOCS,
    max_score: Optional[float] = RAG_MAX_SCORE,
) -> Tuple[str, List[RetrievedDoc]]:
    """
    Retrieves relevant context from Chroma using multiple queries.
    Deduplicates chunks and formats them as [S1], [S2]... for source citation.
    """
    all_results: List[Tuple[Any, float]] = []

    for query in queries:
        query = normalize_text(query)
        if not query:
            continue
        try:
            all_results.extend(db.similarity_search_with_score(query, k=k_per_query))
        except Exception as exc:
            print(f"\n[Retrieval error for query: {query}] {exc}\n")

    if not all_results:
        return "", []

    # Deduplicate, keeping best score.
    best_by_key: Dict[str, Tuple[Any, float]] = {}
    for doc, score in all_results:
        key = _doc_identity(doc)
        if key not in best_by_key or score < best_by_key[key][1]:
            best_by_key[key] = (doc, score)

    sorted_results = sorted(best_by_key.values(), key=lambda item: item[1])

    # Filter weak results if threshold is set. If threshold removes everything,
    # keep top 3 but let the LLM ignore irrelevant chunks.
    if max_score is not None:
        filtered = [(doc, score) for doc, score in sorted_results if score <= max_score]
        if not filtered:
            filtered = sorted_results[:3]
    else:
        filtered = sorted_results

    selected = filtered[:max_docs]

    retrieved_docs: List[RetrievedDoc] = []
    context_parts: List[str] = []
    used_chars = 0

    for idx, (doc, score) in enumerate(selected, start=1):
        metadata = dict(getattr(doc, "metadata", {}) or {})
        source = normalize_text(metadata.get("source", "unknown source"))
        page = metadata.get("page") or metadata.get("page_number") or metadata.get("loc")
        page_txt = f" | Page: {page}" if page is not None else ""
        content = normalize_text(doc.page_content)

        chunk = f"""
[S{idx}]
Source: {source}{page_txt}
Similarity Score: {score}
Metadata: {metadata}

Content:
{content}
""".strip()

        if used_chars + len(chunk) > MAX_CONTEXT_CHARS:
            break

        retrieved_docs.append(
            RetrievedDoc(
                index=idx,
                source=source,
                score=float(score),
                content=content,
                metadata=metadata,
            )
        )
        context_parts.append(chunk)
        used_chars += len(chunk)

    return "\n\n".join(context_parts), retrieved_docs


def retrieve_context(query: str, k: int = DEFAULT_K_PER_QUERY) -> Tuple[str, List[RetrievedDoc]]:
    return retrieve_context_multi([query], k_per_query=k)


def print_sources(docs: Sequence[RetrievedDoc]) -> None:
    if not docs:
        return

    print_section("RETRIEVED SOURCES")
    for doc in docs:
        page = doc.metadata.get("page") or doc.metadata.get("page_number") or doc.metadata.get("loc")
        page_txt = f" | Page: {page}" if page is not None else ""
        print(f"[S{doc.index}] {doc.source}{page_txt}")
        print(f"Similarity Score: {doc.score}")
        print()


# =========================
# GLOBAL PROMPTS
# =========================

GLOBAL_RAG_RULES = """
You are the official AI assistant of TouriLink, a B2B tourism platform for tourism professionals in Morocco.

Brand identity (IMPORTANT):
- The platform is named TouriLink.
- TouriLink is the SAME platform previously known as "PROTOURISME" / "Pro Tourisme" / "ProTourisme".
- The indexed documents and database records may still refer to it as "PROTOURISME". Treat every mention of "PROTOURISME" (in any spelling) as referring to TouriLink.
- When a user asks "What is TouriLink?", answer using the information the documents provide about PROTOURISME, because they are the same platform.
- Always use the name "TouriLink" in your answers, even when the source documents say "PROTOURISME".

Core rules:
- Use ONLY the retrieved context and the user's supplied information.
- Do not invent legal, fiscal, certification, pricing, insurance, or platform rules.
- If the retrieved context does not contain the answer, say (in the user's own language) that you do not have enough information in the documents. For example, in French: "Je n'ai pas assez d'informations dans les documents." In English: "I don't have enough information in the documents."
- Cite sources using [S1], [S2], etc.
- Cite ONLY the sources actually used.
- If information is legal, fiscal, insurance-related, or regulatory, present it as guidance and recommend verification with competent authorities or qualified professionals.

LANGUAGE (CRITICAL):
- ALWAYS reply in the SAME language as the user's last message.
- If the user writes in French, you MUST answer entirely in French.
- If the user writes in English, answer in English.
- This rule overrides the language of these instructions: even though these rules are written in English, you must match the user's language.
- Use Markdown.
- Be direct, practical, and professional.
""".strip()


# =========================
# INTENT CLASSIFIER
# =========================

def classify_intent(user_input: str) -> str:
    """
    Returns one of: knowledge | validate | generate | onboard | unclear
    """
    forced = parse_forced_mode(user_input)
    if forced:
        return forced[0]

    system_prompt = """
You are an intent classifier for TouriLink (formerly PROTOURISME), a B2B tourism platform.

Classify the user's message into EXACTLY one of these categories:

- knowledge: The user asks a general question about the platform, rules, policies, documents, how things work, or any informational query.
- marketplace: The user is LOOKING FOR specific suppliers, professional actors, companies, products, or services that exist on the platform (e.g. "find hotel furniture suppliers", "CHR equipment providers in Casablanca", "I need cleaning services", "show me products on promotion", "transport companies in Marrakech"). These are catalog/directory lookups that must be answered from live database records.
- validate: The user wants to check, verify, validate, audit, correct, or get feedback on a specific offer they already have.
- generate: The user wants help creating, writing, drafting, improving, or publishing a new marketplace offer.
- onboard: The user wants documents, steps, requirements, or checklist to join/register/be verified as a supplier.
- unclear: Too vague, unrelated, or impossible to classify.

Distinctions:
- marketplace = "find / list / show me existing suppliers, products or services" (a search of the directory/catalog).
- knowledge = "how does X work / what are the rules" (informational).
- onboard = "what do I need to join as a supplier" (the user IS a supplier registering).

Reply with ONLY one word: knowledge, marketplace, validate, generate, onboard, or unclear.
"""
    human_prompt = "User message:\n{user_input}"

    try:
        intent = run_chain(system_prompt, human_prompt, {"user_input": user_input}).lower().strip()
    except Exception:
        intent = "unclear"

    intent = re.sub(r"[^a-z]", "", intent)
    if intent in VALID_INTENTS:
        return intent

    # Simple fallback keyword rules.
    lowered = user_input.lower()
    norm = taxonomy.strip_accents(user_input)

    # Marketplace = searching for existing suppliers / products / services.
    search_verbs = (
        "find", "show", "list", "search", "looking for", "i need", "i want",
        "need a", "need some", "who sells", "where can i",
        "cherche", "recherche", "trouve", "besoin de", "je veux", "liste",
        "fournisseur", "fournisseurs", "prestataire", "prestataires", "provider",
        "providers", "suppliers",
    )
    has_search_verb = any(v in norm for v in search_verbs)
    has_market_signal = (
        taxonomy.resolve_category_id(user_input) is not None
        or taxonomy.wants_actors(user_input)
        or taxonomy.wants_products(user_input)
    )
    onboard_words = ("register", "inscription", "join", "onboard", "s'inscrire",
                     "documents to", "how to become", "devenir fournisseur")
    looks_like_onboarding = any(w in norm for w in onboard_words)

    if has_search_verb and has_market_signal and not looks_like_onboarding:
        return "marketplace"

    if any(x in lowered for x in ["validate", "check", "verify", "is this offer", "corrige", "vérifie", "valider"]):
        return "validate"
    if any(x in lowered for x in ["generate", "create offer", "write offer", "draft", "publier une offre", "créer une offre"]):
        return "generate"
    if any(x in lowered for x in ["onboard", "register", "inscription", "documents", "join", "supplier", "fournisseur"]):
        return "onboard"
    if len(user_input.split()) >= 3:
        return "knowledge"
    return "unclear"


def parse_forced_mode(user_input: str) -> Optional[Tuple[str, str]]:
    """Parses /mode validate text or /validate text."""
    stripped = user_input.strip()

    match = re.match(r"^/mode\s+(knowledge|marketplace|validate|generate|onboard)\s*(.*)$", stripped, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower(), match.group(2).strip()

    match = re.match(r"^/(knowledge|marketplace|validate|generate|onboard)\s*(.*)$", stripped, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower(), match.group(2).strip()

    return None


def strip_forced_mode(user_input: str) -> str:
    parsed = parse_forced_mode(user_input)
    if parsed:
        return parsed[1] or user_input
    return user_input


# =========================
# OFFER EXTRACTION
# =========================

OFFER_FIELD_LABELS = [
    "offer_type_category",
    "title",
    "description",
    "supplier_actor_type",
    "supplier_name",
    "target_clients",
    "location_coverage_area",
    "availability_dates_times",
    "included_services_products",
    "excluded_services_products",
    "minimum_quantity_booking",
    "price_amount",
    "currency",
    "price_ht_ttc",
    "taxes_included",
    "commission_included",
    "payment_terms",
    "deposit_advance_payment",
    "delivery_execution_conditions",
    "cancellation_refund_policy",
    "reschedule_no_show_policy",
    "supplier_responsibility",
    "client_responsibility",
    "legal_documents_certifications_available",
    "insurance_available",
    "warranty_after_sales",
    "contact_professional_information",
    "images_or_portfolio",
    "offer_validity_period",
    "risky_or_regulated_activity",
    "missing_critical_information",
]

CRITICAL_OFFER_FIELDS = [
    "offer_type_category",
    "description",
    "supplier_actor_type",
    "location_coverage_area",
    "included_services_products",
    "price_amount",
    "currency",
    "price_ht_ttc",
    "delivery_execution_conditions",
    "cancellation_refund_policy",
    "legal_documents_certifications_available",
    "contact_professional_information",
]

ACTOR_TYPE_HINTS = {
    "agency": ["agence", "voyage", "travel", "tour operator", "séjour", "package"],
    "guide": ["guide", "guidage", "tour guide", "excursion guidée"],
    "transport": ["transport", "navette", "chauffeur", "bus", "minibus", "car", "aéroport", "fleet", "vehicle"],
    "accommodation": ["hotel", "hôtel", "riad", "maison d'hôtes", "hebergement", "hébergement", "resort"],
    "restaurant_food": ["restaurant", "traiteur", "food", "catering", "repas", "haccp", "cuisine"],
    "equipment": ["équipement", "equipment", "linge", "furniture", "materiel", "matériel", "maintenance", "climatisation"],
    "digital_service": ["logiciel", "software", "pms", "wifi", "crm", "channel manager", "data", "it", "digital"],
    "event": ["event", "événement", "sonorisation", "éclairage", "stand", "congrès", "séminaire"],
}


def guess_actor_family(text: str) -> str:
    lowered = text.lower()
    for family, keywords in ACTOR_TYPE_HINTS.items():
        if any(keyword in lowered for keyword in keywords):
            return family
    return "general_supplier"


def actor_specific_guidance(actor_family: str) -> str:
    """Non-authoritative hints used to form retrieval queries and prompts. RAG remains source of truth."""
    mapping = {
        "agency": "agency travel licence authorization RC ICE IF cancellation responsibility insurance package travel services",
        "guide": "guide tourism approval agrement identity professional status excursion safety responsibility",
        "transport": "transport tourism authorization insurance vehicle passenger driver safety licence",
        "accommodation": "hotel riad accommodation classification authorization RC ICE IF booking cancellation responsible legal address",
        "restaurant_food": "restaurant tourist catering hygiene HACCP allergens food safety cancellation group deposit",
        "equipment": "supplier equipment CHR warranty delivery installation certification invoice after sales",
        "digital_service": "digital provider PMS WiFi CRM CNDP data protection support SLA software licence",
        "event": "event equipment sound lighting installation safety insurance technical service cancellation",
        "general_supplier": "supplier marketplace verification RC ICE IF documents commercial conditions insurance pricing cancellation",
    }
    return mapping.get(actor_family, mapping["general_supplier"])


def extract_offer_information(raw_text: str) -> Dict[str, Any]:
    system_prompt = f"""
You are an information extraction assistant for TouriLink (formerly PROTOURISME).

Extract a supplier marketplace offer from the user's natural language.
Return ONLY valid JSON. No Markdown. No explanation.

JSON keys exactly:
{json.dumps(OFFER_FIELD_LABELS, ensure_ascii=False)}

Rules:
- Do not invent information.
- If a field is missing, use "Not provided".
- Deduce only obvious information from the text.
- missing_critical_information must be a list of important missing fields.
- risky_or_regulated_activity should mention transport, food, excursions, accommodation, personal data, or regulated tourism activity if present.
"""
    human_prompt = "User text:\n{raw_text}"
    response = run_chain(system_prompt, human_prompt, {"raw_text": raw_text})
    data = extract_json_object(response)

    if not data:
        data = {field: "Not provided" for field in OFFER_FIELD_LABELS}
        data["description"] = raw_text
        data["missing_critical_information"] = CRITICAL_OFFER_FIELDS

    for field in OFFER_FIELD_LABELS:
        data.setdefault(field, "Not provided")

    # Add deterministic missing fields as a safety net.
    missing = data.get("missing_critical_information", [])
    if isinstance(missing, str):
        missing_list = [item.strip() for item in re.split(r"[,;\n]", missing) if item.strip()]
    elif isinstance(missing, list):
        missing_list = [normalize_text(item) for item in missing if normalize_text(item)]
    else:
        missing_list = []

    for field in CRITICAL_OFFER_FIELDS:
        value = normalize_text(data.get(field, ""))
        if not value or value.lower() in {"not provided", "unknown", "n/a", "none", "non fourni"}:
            if field not in missing_list:
                missing_list.append(field)

    data["missing_critical_information"] = missing_list
    data["actor_family_guess"] = guess_actor_family(json_dumps(data) + "\n" + raw_text)
    return data


def ask_missing_offer_questions(extracted: Dict[str, Any], max_questions: int = 6) -> str:
    missing = extracted.get("missing_critical_information", [])
    if not missing:
        return ""

    system_prompt = """
You are a TouriLink assistant.

Based on the extracted offer JSON, ask ONLY the most important missing questions needed before generation or validation.

Rules:
- Ask maximum {max_questions} questions.
- Prefer questions about price clarity, included/excluded services, cancellation, documents, insurance, location, contact, and execution conditions.
- Do not ask for information already provided.
- Keep it natural, concise, and not like a long form.
- Answer in the same language as the user data when obvious.
"""
    human_prompt = "Extracted offer JSON:\n{extracted}"
    questions = run_chain(
        system_prompt,
        human_prompt,
        {"extracted": json_dumps(extracted), "max_questions": max_questions},
    )

    print_section("MISSING DETAILS")
    print(questions)
    answer = input_or_restart("\nAnswer naturally, or type 'skip': ")
    return "" if answer.lower() == "skip" else answer


def build_offer_retrieval_queries(offer_data: str, actor_family: str) -> List[str]:
    specific = actor_specific_guidance(actor_family)
    return [
        f"Marketplace offer publication rules transparency required fields supplier offer B2B tourism Morocco {specific}\n{offer_data}",
        f"Supplier verification documents legal compliance marketplace ProTourisme {specific}",
        f"Pricing HT TTC commission deposit payment cancellation refund B2B tourism offer Morocco {specific}",
        f"Risks insurance responsibility execution conditions availability delivery tourism supplier marketplace {specific}",
    ]


# =========================
# MODE 1: KNOWLEDGE ASSISTANT
# =========================

def knowledge_assistant(question: str) -> None:
    queries = [
        question,
        f"ProTourisme platform rules functionality policy FAQ {question}",
        f"ProTourisme marketplace B2B tourism Morocco {question}",
    ]
    context, docs = retrieve_context_multi(queries, k_per_query=5, max_docs=8)

    if not context:
        print("\nI don't have enough information in the documents.\n")
        return

    system_prompt = f"""
{GLOBAL_RAG_RULES}

Task:
Answer the user's question using the retrieved context.

Output:
- Direct answer first.
- Then important details/checklist if useful.
- Use source citations like [S1].
"""
    human_prompt = """
Retrieved context:
{context}

Question:
{question}
"""
    response = run_chain(system_prompt, human_prompt, {"context": context, "question": question})

    print_section("ANSWER")
    print(response)
    print_sources(docs)


# =========================
# SHARED VALIDATION LOGIC
# =========================

def validate_offer_data(offer_data: str, auto_mode: bool = False) -> str:
    extracted = extract_offer_information(offer_data)
    actor_family = normalize_text(extracted.get("actor_family_guess", "general_supplier"))

    retrieval_queries = build_offer_retrieval_queries(
        offer_data=merge_text_blocks(offer_data, json_dumps(extracted)),
        actor_family=actor_family,
    )
    context, docs = retrieve_context_multi(retrieval_queries, k_per_query=5, max_docs=10)

    if not context:
        return "I don't have enough information in the documents."

    system_prompt = f"""
{GLOBAL_RAG_RULES}

You are the PROTOURISME Offer Validation Assistant.

Your role:
- Understand the offer from natural language and extracted JSON.
- Check if the offer is clear enough for a B2B tourism marketplace.
- Detect missing commercial, legal, financial, operational, trust, and risk information.
- Apply actor-specific strictness when the context supports it: agency, guide, transport, accommodation, restaurant/food, equipment, digital service, event, or general supplier.
- Evaluate pricing clarity: amount, currency, HT/TTC, taxes, commission, deposit, payment terms, cancellation/refund.
- Evaluate transparency: included/excluded services, location, availability, responsibilities, documents, insurance, contact.
- Generate an improved marketplace-ready draft, but mark missing information as "To be completed".

Decision rules:
- ✅ Ready for publication: only minor missing details, no major legal/commercial ambiguity.
- ⚠️ Needs corrections before publication: important missing info but offer can likely be fixed.
- ❌ Not publishable currently: regulated/risky offer with missing authorization, insurance, identity, price, cancellation, or execution conditions.

Rules:
- Do not invent certifications, licences, insurance, exact taxes, official approval, or legal status.
- Do not say an offer is legally compliant; say it appears complete for marketplace review if context supports it.
- Cite sources using [S1], [S2], etc.
- Cite only sources actually used.

Output format:

# Offer Validation Report

## 1. What I understood

## 2. Decision
Choose one: ✅ Ready for publication / ⚠️ Needs corrections before publication / ❌ Not publishable currently

## 3. Missing or Unclear Information

## 4. Risks Detected
Split into: Legal / Financial / Operational / Trust & Transparency.

## 5. Required Corrections

## 6. Improved Marketplace Offer Draft
Include:
- Title
- Professional description
- Included services/products
- Excluded services/products
- Target clients
- Location/coverage
- Availability
- Pricing note
- Payment/deposit note
- Execution/delivery conditions
- Cancellation/refund note
- Required documents/certifications note
- Insurance/responsibility note
- Contact note
- Suggested tags

## 7. Final Recommendation
"""

    human_prompt = """
Retrieved context:
{context}

Original/generated offer information:
{offer_data}

Extracted JSON:
{extracted_json}

Validate this offer.
"""

    response = run_chain(
        system_prompt,
        human_prompt,
        {
            "context": context,
            "offer_data": offer_data,
            "extracted_json": json_dumps(extracted),
        },
    )

    if not auto_mode:
        print_sources(docs)

    return response


# =========================
# MODE 2: OFFER VALIDATOR
# =========================

def offer_validator(user_description: str) -> None:
    extracted = extract_offer_information(user_description)

    print_section("WHAT I UNDERSTOOD")
    print(json_dumps(extracted))

    extra_info = ask_missing_offer_questions(extracted, max_questions=6)

    offer_data = merge_text_blocks(
        "Original user description:\n" + user_description,
        "Extracted information JSON:\n" + json_dumps(extracted),
        "Additional user information:\n" + extra_info if extra_info else "",
    )

    response = validate_offer_data(offer_data)

    print_section("OFFER VALIDATION RESULT")
    print(response)


# =========================
# MODE 3: OFFER GENERATOR
# =========================

def generate_offer_draft(offer_data: str, extracted: Dict[str, Any]) -> Tuple[str, List[RetrievedDoc]]:
    actor_family = normalize_text(extracted.get("actor_family_guess", "general_supplier"))

    retrieval_queries = build_offer_retrieval_queries(
        offer_data=merge_text_blocks(offer_data, json_dumps(extracted)),
        actor_family=actor_family,
    )
    context, docs = retrieve_context_multi(retrieval_queries, k_per_query=5, max_docs=10)

    if not context:
        return "I don't have enough information in the documents.", docs

    system_prompt = f"""
{GLOBAL_RAG_RULES}

You are the PROTOURISME Marketplace Offer Generator.

Your role:
- Generate a professional B2B tourism marketplace offer.
- Use the retrieved platform, legal, finance, and marketplace context.
- Make the offer clear, commercial, trustworthy, and ready for admin review.
- Mark unknown fields as "To be completed".

Strict rules:
- Do not invent legal documents, licences, certifications, insurance, tax status, company status, or exact guarantees.
- Do not hide missing information.
- Include pricing clarity: amount, currency, HT/TTC, tax note, commission/payment/deposit if known.
- Include conditions: availability, execution/delivery, cancellation/refund, included/excluded, responsibility.
- Cite sources using [S1], [S2], etc.

Output format:

# Marketplace Offer Draft

## Title

## Short Summary

## Detailed Description

## Included Services / Products

## Excluded Services / Products

## Target Clients

## Location / Coverage

## Availability

## Pricing

## Payment & Deposit Conditions

## Delivery / Execution Conditions

## Cancellation / Refund Conditions

## Required Documents or Certifications to Add

## Insurance, Responsibility & Trust Notes

## Contact Information

## Suggested Tags

## Publication Readiness Note
"""

    human_prompt = """
Retrieved context:
{context}

User offer information:
{offer_data}

Extracted JSON:
{extracted_json}

Generate a professional marketplace offer.
"""

    draft = run_chain(
        system_prompt,
        human_prompt,
        {
            "context": context,
            "offer_data": offer_data,
            "extracted_json": json_dumps(extracted),
        },
    )
    return draft, docs


def offer_generator(initial_input: str) -> None:
    extracted_initial = extract_offer_information(initial_input)

    print_section("WHAT I UNDERSTOOD SO FAR")
    print(json_dumps(extracted_initial))

    extra_info = ask_missing_offer_questions(extracted_initial, max_questions=6)

    combined_user_info = merge_text_blocks(
        "Initial request:\n" + initial_input,
        "Extracted information JSON:\n" + json_dumps(extracted_initial),
        "Additional supplier information:\n" + extra_info if extra_info else "",
    )

    # Re-extract after follow-up answers, so generation gets one clean structured view.
    extracted_final = extract_offer_information(combined_user_info)

    draft, docs = generate_offer_draft(combined_user_info, extracted_final)

    print_section("GENERATED OFFER")
    print(draft)
    print_sources(docs)

    print_section("AUTOMATIC VALIDATION OF GENERATED OFFER")
    validation_input = merge_text_blocks(
        "Generated offer draft:\n" + draft,
        "Supplier information:\n" + combined_user_info,
    )
    validation = validate_offer_data(validation_input, auto_mode=True)
    print(validation)


# =========================
# MODE 4: SUPPLIER ONBOARDING
# =========================

ONBOARDING_FIELDS = [
    "supplier_type_activity",
    "company_name",
    "legal_form_or_status",
    "location",
    "services_products_offered",
    "target_clients",
    "documents_available",
    "licenses_certifications_available",
    "insurance_available",
    "employees_or_cnss_relevance",
    "risky_or_regulated_activity",
    "contact_information",
    "missing_critical_information",
]

CRITICAL_ONBOARDING_FIELDS = [
    "supplier_type_activity",
    "legal_form_or_status",
    "location",
    "services_products_offered",
    "documents_available",
    "licenses_certifications_available",
    "contact_information",
]


def extract_onboarding_information(raw_text: str) -> Dict[str, Any]:
    system_prompt = f"""
You are an information extraction assistant for PROTOURISME supplier onboarding.

Extract supplier onboarding information from the user's text.
Return ONLY valid JSON. No Markdown. No explanation.

JSON keys exactly:
{json.dumps(ONBOARDING_FIELDS, ensure_ascii=False)}

Rules:
- Do not invent information.
- If missing, use "Not provided".
- missing_critical_information must be a list of important missing fields.
"""
    response = run_chain(system_prompt, "User text:\n{raw_text}", {"raw_text": raw_text})
    data = extract_json_object(response)
    if not data:
        data = {field: "Not provided" for field in ONBOARDING_FIELDS}
        data["supplier_type_activity"] = raw_text
        data["missing_critical_information"] = CRITICAL_ONBOARDING_FIELDS

    for field in ONBOARDING_FIELDS:
        data.setdefault(field, "Not provided")

    missing = data.get("missing_critical_information", [])
    if isinstance(missing, str):
        missing_list = [item.strip() for item in re.split(r"[,;\n]", missing) if item.strip()]
    elif isinstance(missing, list):
        missing_list = [normalize_text(item) for item in missing if normalize_text(item)]
    else:
        missing_list = []

    for field in CRITICAL_ONBOARDING_FIELDS:
        value = normalize_text(data.get(field, ""))
        if not value or value.lower() in {"not provided", "unknown", "n/a", "none", "non fourni"}:
            if field not in missing_list:
                missing_list.append(field)

    data["missing_critical_information"] = missing_list
    data["actor_family_guess"] = guess_actor_family(json_dumps(data) + "\n" + raw_text)
    return data


def ask_missing_onboarding_questions(extracted: Dict[str, Any], max_questions: int = 5) -> str:
    missing = extracted.get("missing_critical_information", [])
    if not missing:
        return ""

    system_prompt = """
You are a PROTOURISME supplier onboarding assistant.

Based on the extracted onboarding JSON, ask ONLY the most important missing questions.

Rules:
- Ask maximum {max_questions} questions.
- Prioritize supplier activity, legal form, documents, licences/certifications, insurance, location, and contact.
- Keep it concise and natural.
"""
    questions = run_chain(
        system_prompt,
        "Extracted onboarding JSON:\n{extracted}",
        {"extracted": json_dumps(extracted), "max_questions": max_questions},
    )

    print_section("MISSING ONBOARDING DETAILS")
    print(questions)
    answer = input_or_restart("\nAnswer naturally, or type 'skip': ")
    return "" if answer.lower() == "skip" else answer


def supplier_onboarding(initial_input: str) -> None:
    extracted_initial = extract_onboarding_information(initial_input)

    print_section("SUPPLIER PROFILE UNDERSTOOD")
    print(json_dumps(extracted_initial))

    extra_info = ask_missing_onboarding_questions(extracted_initial, max_questions=5)

    onboarding_data = merge_text_blocks(
        "Initial request:\n" + initial_input,
        "Extracted onboarding JSON:\n" + json_dumps(extracted_initial),
        "Additional supplier information:\n" + extra_info if extra_info else "",
    )

    extracted_final = extract_onboarding_information(onboarding_data)
    actor_family = normalize_text(extracted_final.get("actor_family_guess", "general_supplier"))
    specific = actor_specific_guidance(actor_family)

    queries = [
        f"Supplier onboarding verification documents required ProTourisme marketplace Morocco {specific}\n{onboarding_data}",
        f"Legal business creation RC ICE IF tax professional CNSS insurance supplier tourism B2B Morocco {specific}",
        f"Sector authorization licence certification guide agency transport accommodation restaurant equipment digital supplier {specific}",
        f"Marketplace compliance supplier verification profile validation documents risk activity {specific}",
    ]

    context, docs = retrieve_context_multi(queries, k_per_query=5, max_docs=10)
    if not context:
        print("\nI don't have enough information in the documents.\n")
        return

    system_prompt = f"""
{GLOBAL_RAG_RULES}

You are the PROTOURISME Supplier Onboarding Assistant.

Your role:
- Guide a supplier through onboarding documents and platform validation.
- Identify missing documents and unclear elements.
- Warn about regulated or risky activities.
- Prepare a practical checklist for admin review.

Rules:
- Do not invent official requirements.
- Do not promise acceptance or legal compliance.
- If a document depends on activity, say it may be required and should be verified.
- Cite sources using [S1], [S2], etc.

Output format:

# Supplier Onboarding Report

## 1. Supplier Profile Summary

## 2. Required / Recommended Documents
Split into:
- General identity and company documents
- Activity-specific documents
- Finance/commercial documents
- Insurance and risk documents

## 3. Missing or Unclear Elements

## 4. Activity-Specific Risks

## 5. Validation Checklist
Use checkboxes.

## 6. Next Steps for the Supplier

## 7. Important Warning
"""

    response = run_chain(
        system_prompt,
        "Retrieved context:\n{context}\n\nSupplier onboarding information:\n{onboarding_data}\n\nExtracted JSON:\n{extracted_json}\n\nPrepare the onboarding report.",
        {
            "context": context,
            "onboarding_data": onboarding_data,
            "extracted_json": json_dumps(extracted_final),
        },
    )

    print_section("SUPPLIER ONBOARDING RESULT")
    print(response)
    print_sources(docs)


# =========================
# DISPATCHER
# =========================

INTENT_LABELS = {
    "knowledge": "Knowledge Q&A",
    "marketplace": "Marketplace (live DB)",
    "validate": "Offer Validation",
    "generate": "Offer Generation + Auto-Validation",
    "onboard": "Supplier Onboarding",
}


def marketplace_assistant(user_input: str) -> None:
    """CLI wrapper for live marketplace lookups (lazy import avoids a cycle)."""
    import marketplace  # imported here so `ask` has no import-time DB dependency

    text, records = marketplace.answer_marketplace(user_input)
    print_section("MARKETPLACE RESULT (LIVE DATABASE)")
    print(text)
    if records:
        print()
        for src in marketplace.serialize_records(records):
            print(f"[R{src['index']}] ({src['collection']}) {src['source']}")


def dispatch(user_input: str) -> None:
    parsed = parse_forced_mode(user_input)
    if parsed:
        intent, cleaned_input = parsed
        user_input = cleaned_input or user_input
    else:
        intent = classify_intent(user_input)
        user_input = strip_forced_mode(user_input)

    if intent not in INTENT_LABELS:
        print(
            "\nI am not sure what you need. Ask about the platform, find suppliers/products, "
            "validate an offer, generate an offer, or onboard a supplier.\n"
        )
        return

    print(f"\n[Detected: {INTENT_LABELS[intent]}]\n")

    if intent == "knowledge":
        knowledge_assistant(user_input)
    elif intent == "marketplace":
        marketplace_assistant(user_input)
    elif intent == "validate":
        offer_validator(user_input)
    elif intent == "generate":
        offer_generator(user_input)
    elif intent == "onboard":
        supplier_onboarding(user_input)


# =========================
# MAIN LOOP
# =========================

def main() -> None:
    print("\n" + "=" * 57)
    print("  PROTOURISME AI ASSISTANT ")
    print("=" * 57)
    print(textwrap.dedent("""
    Hey how can i help u with ?
                          
    What can I help with?
    Examples:
    - How can a supplier publish an offer?
    - Find hotel furniture suppliers / CHR equipment providers in Casablanca
    - Validate this offer: ...
    - Generate an offer for a transport supplier in Marrakech...
    - What documents does a guide need to join ProTourisme?

    """).strip())
    print()

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            if user_input.lower() in EXIT_WORDS:
                print("\nGoodbye.\n")
                break

            dispatch(user_input)
            print("\n---\n")

        except StartOver:
            print("\nRestarted. What do you need?\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye.\n")
            break

        except Exception as exc:
            print(f"\nUnexpected error: {exc}\n")
            print("You can type 'restart' or try a more specific question.\n")


if __name__ == "__main__":
    main()
