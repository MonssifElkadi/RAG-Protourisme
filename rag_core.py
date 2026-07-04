"""
rag_core.py
============

Non-interactive, string-returning wrappers around the existing PROTOURISME
RAG logic in `ask.py`. This module is what the web interface (server.py)
calls. It reuses the loaded models, retrieval, extraction and prompts from
`ask.py` so nothing is duplicated except the few prompts that live inside
interactive CLI functions.

All functions here are SAFE for a web/API context:
- no `input()` calls,
- no `print()` for results (they return strings),
- each returns the answer text plus the list of retrieved sources.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import ask  # reuses db, llm, embeddings, prompts and helpers (no CLI loop runs)
import marketplace  # live read-only MongoDB retrieval for marketplace questions

# Public labels for each detected/forced mode.
INTENT_LABELS = {
    "knowledge": "Knowledge Q&A",
    "marketplace": "Marketplace (live DB)",
    "validate": "Offer Validation",
    "generate": "Offer Generation + Auto-Validation",
    "onboard": "Supplier Onboarding",
}


# =========================
# SOURCE SERIALIZATION
# =========================

def serialize_sources(docs) -> List[Dict[str, Any]]:
    """Turn RetrievedDoc objects into plain dicts for JSON."""
    out: List[Dict[str, Any]] = []
    for doc in docs or []:
        page = (
            doc.metadata.get("page")
            or doc.metadata.get("page_number")
            or doc.metadata.get("loc")
        )
        out.append(
            {
                "index": doc.index,
                "source": doc.source,
                "page": page,
                "score": round(float(doc.score), 4),
            }
        )
    return out


# =========================
# MODE 1: KNOWLEDGE
# =========================

def answer_knowledge(question: str) -> Tuple[str, list]:
    queries = [
        question,
        f"ProTourisme platform rules functionality policy FAQ {question}",
        f"ProTourisme marketplace B2B tourism Morocco {question}",
    ]
    context, docs = ask.retrieve_context_multi(queries, k_per_query=5, max_docs=8)

    if not context:
        return "I don't have enough information in the documents.", []

    system_prompt = f"""
{ask.GLOBAL_RAG_RULES}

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
    text = ask.run_chain(system_prompt, human_prompt, {"context": context, "question": question})
    return text, docs


# =========================
# MODE: MARKETPLACE (LIVE MONGODB)
# =========================

def answer_marketplace(question: str) -> Tuple[str, list]:
    """
    Live, read-only MongoDB retrieval. Returns the grounded answer plus the
    raw DB records (tagged with `_collection`) used as grounding. Records are
    serialized for the UI in `route()` via `marketplace.serialize_records`.
    """
    text, records = marketplace.answer_marketplace(question)
    return text, records


# =========================
# MODE 2: VALIDATE
# =========================

def answer_validate(description: str) -> Tuple[str, list]:
    extracted = ask.extract_offer_information(description)

    offer_data = ask.merge_text_blocks(
        "Original user description:\n" + description,
        "Extracted information JSON:\n" + ask.json_dumps(extracted),
    )

    # auto_mode=True -> validate_offer_data does not print sources itself.
    text = ask.validate_offer_data(offer_data, auto_mode=True)

    # Retrieve the same documents again (cheap: similarity search only) for display.
    actor_family = ask.normalize_text(extracted.get("actor_family_guess", "general_supplier"))
    queries = ask.build_offer_retrieval_queries(
        ask.merge_text_blocks(offer_data, ask.json_dumps(extracted)),
        actor_family,
    )
    _, docs = ask.retrieve_context_multi(queries, k_per_query=5, max_docs=10)
    return text, docs


# =========================
# MODE 3: GENERATE (+ auto validate)
# =========================

def answer_generate(description: str) -> Tuple[str, list]:
    extracted_initial = ask.extract_offer_information(description)

    combined = ask.merge_text_blocks(
        "Initial request:\n" + description,
        "Extracted information JSON:\n" + ask.json_dumps(extracted_initial),
    )

    extracted_final = ask.extract_offer_information(combined)
    draft, docs = ask.generate_offer_draft(combined, extracted_final)

    validation_input = ask.merge_text_blocks(
        "Generated offer draft:\n" + draft,
        "Supplier information:\n" + combined,
    )
    validation = ask.validate_offer_data(validation_input, auto_mode=True)

    text = (
        "# Generated Offer\n\n"
        + draft
        + "\n\n---\n\n# Automatic Validation\n\n"
        + validation
    )
    return text, docs


# =========================
# MODE 4: ONBOARD
# =========================

def answer_onboard(description: str) -> Tuple[str, list]:
    extracted_initial = ask.extract_onboarding_information(description)

    onboarding_data = ask.merge_text_blocks(
        "Initial request:\n" + description,
        "Extracted onboarding JSON:\n" + ask.json_dumps(extracted_initial),
    )

    extracted_final = ask.extract_onboarding_information(onboarding_data)
    actor_family = ask.normalize_text(extracted_final.get("actor_family_guess", "general_supplier"))
    specific = ask.actor_specific_guidance(actor_family)

    queries = [
        f"Supplier onboarding verification documents required ProTourisme marketplace Morocco {specific}\n{onboarding_data}",
        f"Legal business creation RC ICE IF tax professional CNSS insurance supplier tourism B2B Morocco {specific}",
        f"Sector authorization licence certification guide agency transport accommodation restaurant equipment digital supplier {specific}",
        f"Marketplace compliance supplier verification profile validation documents risk activity {specific}",
    ]

    context, docs = ask.retrieve_context_multi(queries, k_per_query=5, max_docs=10)
    if not context:
        return "I don't have enough information in the documents.", []

    system_prompt = f"""
{ask.GLOBAL_RAG_RULES}

You are the TouriLink Supplier Onboarding Assistant (TouriLink is the platform
formerly known as PROTOURISME; treat both names as the same platform and always
use "TouriLink" in your answers).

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

    human_prompt = (
        "Retrieved context:\n{context}\n\n"
        "Supplier onboarding information:\n{onboarding_data}\n\n"
        "Extracted JSON:\n{extracted_json}\n\n"
        "Prepare the onboarding report."
    )

    text = ask.run_chain(
        system_prompt,
        human_prompt,
        {
            "context": context,
            "onboarding_data": onboarding_data,
            "extracted_json": ask.json_dumps(extracted_final),
        },
    )
    return text, docs


# =========================
# ROUTER
# =========================

_HANDLERS = {
    "knowledge": answer_knowledge,
    "marketplace": answer_marketplace,
    "validate": answer_validate,
    "generate": answer_generate,
    "onboard": answer_onboard,
}


def route(user_input: str, forced_mode: str = "auto") -> Dict[str, Any]:
    """
    Main entry point for the web API.

    - forced_mode: "auto" (classify) or one of knowledge/marketplace/validate/generate/onboard.
    - Inline `/mode <m> text` or `/<m> text` in the message always wins.

    Returns a dict:
      { "intent", "label", "answer", "sources" }
    """
    user_input = (user_input or "").strip()
    if not user_input:
        return {
            "intent": "unclear",
            "label": "Unclear",
            "answer": "Please type a message.",
            "sources": [],
        }

    # 1) Inline forced mode in the text (e.g. "/validate ...") takes priority.
    parsed = ask.parse_forced_mode(user_input)
    if parsed:
        intent, cleaned = parsed
        user_input = cleaned or user_input
    # 2) UI mode selector.
    elif forced_mode and forced_mode in _HANDLERS:
        intent = forced_mode
    # 3) Otherwise classify automatically.
    else:
        intent = ask.classify_intent(user_input)
        user_input = ask.strip_forced_mode(user_input)

    if intent not in _HANDLERS:
        return {
            "intent": "unclear",
            "label": "Unclear",
            "answer": (
                "I'm not sure what you need. Ask about the platform, find suppliers/products/services, "
                "validate an offer, generate an offer, or onboard a supplier."
            ),
            "sources": [],
        }

    answer, docs = _HANDLERS[intent](user_input)

    # Marketplace returns live DB records (dicts); everything else returns
    # RetrievedDoc vector-store hits. Serialize each appropriately.
    if intent == "marketplace":
        sources = marketplace.serialize_records(docs)
    else:
        sources = serialize_sources(docs)

    return {
        "intent": intent,
        "label": INTENT_LABELS[intent],
        "answer": answer,
        "sources": sources,
    }
