from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DB_PATH = "chroma_db"

# =========================
# MODELS
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embeddings
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# =========================
# HELPERS
# =========================

class StartOver(Exception):
    pass


def input_or_restart(prompt):
    value = input(prompt)
    if value.strip().lower() in ["restart", "reset", "start over"]:
        raise StartOver
    return value


def retrieve_context(query, k=5, max_score=1.4):
    results = db.similarity_search_with_score(query, k=k)

    filtered_docs = [
        (doc, score) for doc, score in results if score < max_score
    ]

    if not filtered_docs:
        return "", []

    context_parts = []
    for i, (doc, score) in enumerate(filtered_docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        context_parts.append(
            f"""
[S{i}]
Source: {source}
Similarity Score: {score}

Content:
{doc.page_content}
"""
        )

    return "\n\n".join(context_parts), filtered_docs


def print_sources(filtered_docs):
    if not filtered_docs:
        return

    print("\n=========================")
    print("RETRIEVED SOURCES")
    print("=========================\n")

    for i, (doc, score) in enumerate(filtered_docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        print(f"[S{i}] {source}")
        print(f"Similarity Score: {score}")
        print()


def run_chain(system_prompt, human_prompt, variables):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt)
    ])
    chain = prompt | llm
    return chain.invoke(variables)


# =========================
# INTENT CLASSIFIER
# =========================

def classify_intent(user_input: str) -> str:
    """
    Returns one of: knowledge | validate | generate | onboard | unclear
    """
    system_prompt = """
You are an intent classifier for PROTOURISME, a B2B tourism platform.

Classify the user's message into EXACTLY one of these categories:

- knowledge     : The user is asking a general question about the platform,
                  its rules, how things work, policies, or any informational query.
- validate      : The user wants to check, validate, or get feedback on a specific
                  tourism offer they already have in mind.
- generate      : The user wants help creating or writing a new marketplace offer
                  from scratch.
- onboard       : The user is a supplier who wants to know what documents, steps,
                  or requirements are needed to join/register on the platform.
- unclear       : The message is too vague or off-topic to classify.

Reply with ONLY the single word category. No explanation, no punctuation.
"""

    human_prompt = "User message:\n{user_input}"

    response = run_chain(system_prompt, human_prompt, {"user_input": user_input})
    return response.content.strip().lower()


# =========================
# MODE 1: KNOWLEDGE ASSISTANT
# =========================

def knowledge_assistant(question: str):
    system_prompt = """
You are the official AI assistant of PROTOURISME.

PROTOURISME is a B2B tourism platform for tourism professionals.

Rules:
- Answer ONLY using the provided context.
- Never invent information.
- If the answer does not exist in the context, say:
  "I don't have enough information in the documents."
- Cite sources using [S1], [S2], etc.
- Cite ONLY sources actually used.
- Answer in the same language as the user.

Style:
- Use Markdown.
- Use **bold** for important terms.
- Use headings when useful.
- Use bullet points for lists.
- Use numbered steps for procedures.
- Keep paragraphs short.
- Be professional and clear.
"""

    human_prompt = """
Context:
{context}

Question:
{question}
"""

    context, docs = retrieve_context(question, k=5)

    if not context:
        print("\nI don't have enough information in the documents to answer that.\n")
        return

    response = run_chain(system_prompt, human_prompt, {"context": context, "question": question})

    print("\n=========================")
    print("ANSWER")
    print("=========================\n")
    print(response.content)
    print_sources(docs)


# =========================
# MODE 2: OFFER VALIDATOR
# =========================

def offer_validator(user_description: str):
    extraction_prompt = """
You are an information extraction assistant for PROTOURISME.

Extract the offer information from the user's text.

Return ONLY this structure:

Offer Type/Category:
Title:
Description:
Supplier/Actor Type:
Location/Coverage Area:
Price and Currency:
Delivery/Execution Conditions:
Cancellation/Refund Policy:
Legal Documents/Certifications Available:
Insurance Available:
Contact/Professional Information:
Missing Critical Information:

Rules:
- Do not invent information.
- If something is missing, write "Not provided".
- Deduce only obvious information from the user's text.
- List important missing fields under Missing Critical Information.
"""

    extracted = run_chain(
        extraction_prompt,
        "User text:\n{user_description}",
        {"user_description": user_description}
    )

    print("\nHere's what I understood from your offer:\n")
    print(extracted.content)

    follow_up_prompt = """
You are a helpful PROTOURISME assistant.

Based on the extracted offer info, ask the user ONLY the most important missing questions needed to validate this offer.

Rules:
- Ask maximum 4 questions.
- Be natural and friendly.
- Do not sound like a form.
- If enough information exists, say: "No extra questions needed."
"""

    follow_up = run_chain(
        follow_up_prompt,
        "Extracted offer:\n{extracted_offer}",
        {"extracted_offer": extracted.content}
    )

    print("\nBefore I validate it, I may need a few details:\n")
    print(follow_up.content)

    extra_info = input_or_restart("\nAnswer naturally, or type 'skip': ")

    offer_data = f"""
Original user description:
{user_description}

Extracted information:
{extracted.content}

Additional user information:
{extra_info}
"""

    retrieval_query = f"""
Validate marketplace tourism B2B offer.
Offer information:
{offer_data}
Documents, legality, pricing, cancellation, transparency, marketplace rules.
"""

    context, docs = retrieve_context(retrieval_query, k=7)

    if not context:
        print("\nI don't have enough information in the documents to validate this offer.\n")
        return

    system_prompt = """
You are the PROTOURISME Offer Validation Assistant.

You are not a rigid form bot. You are a helpful AI assistant.

Your role:
- Understand the user's offer from natural language.
- Deduce obvious information.
- Detect missing information.
- Detect legal, financial, commercial, operational, or trust risks.
- Check if the offer is clear enough for a B2B tourism marketplace.
- Generate a useful validation report and improved offer draft.

Rules:
- Use ONLY the provided context.
- Do NOT invent missing information.
- If a required field is missing, mark it as missing.
- Cite sources using [S1], [S2], etc.
- Cite ONLY sources actually used.
- Be strict but helpful.
- Answer in the same language as the user when possible.
- Use Markdown.
- Use **bold** for important points.

Output format:

# Offer Validation Report

## 1. What I understood
Summarize the offer naturally.

## 2. Decision
Choose one:
- ✅ Ready for publication
- ⚠️ Needs corrections before publication
- ❌ Not publishable currently

## 3. Missing or Unclear Information
List only the important missing/unclear elements.

## 4. Risks Detected
List legal, financial, operational, or trust risks.

## 5. Required Corrections
Give direct corrections the user should add.

## 6. Improved Marketplace Offer Draft
Generate a clean offer draft with:
- Title
- Professional description
- Included services/products
- Location/coverage
- Conditions
- Pricing note
- Required documents note
- Cancellation note

## 7. Final Recommendation
Give a short professional recommendation.
"""

    response = run_chain(
        system_prompt,
        "Retrieved context:\n{context}\n\nOffer information:\n{offer_data}\n\nAnalyze this offer.",
        {"context": context, "offer_data": offer_data}
    )

    print("\n=========================")
    print("OFFER VALIDATION RESULT")
    print("=========================\n")
    print(response.content)
    print_sources(docs)


# =========================
# MODE 3: OFFER GENERATOR
# =========================

def offer_generator(initial_input: str):
    print("\nGreat, let me gather a few more details to build your offer.\n")

    actor_type = input_or_restart("Supplier/actor type: ")
    offer_type = input_or_restart("Product/service type: ")
    target_client = input_or_restart("Target client: ")
    location = input_or_restart("Location/coverage area: ")
    main_features = input_or_restart("Main features/services included: ")
    price = input_or_restart("Price/currency if available: ")
    conditions = input_or_restart("Conditions/limitations: ")
    tone = input_or_restart("Tone/style wanted: ")

    offer_data = f"""
Initial request:
{initial_input}

Supplier/Actor Type: {actor_type}
Product/Service Type: {offer_type}
Target Client: {target_client}
Location/Coverage Area: {location}
Main Features/Services Included: {main_features}
Price/Currency: {price}
Conditions/Limitations: {conditions}
Tone/Style Wanted: {tone}
"""

    retrieval_query = f"""
Generate professional marketplace offer for tourism B2B.
Actor type: {actor_type}.
Offer type: {offer_type}.
Conditions, marketplace rules, pricing, supplier transparency.
"""

    context, docs = retrieve_context(retrieval_query, k=6)

    if not context:
        print("\nI don't have enough information in the documents to generate this offer properly.\n")
        return

    system_prompt = """
You are the PROTOURISME Marketplace Offer Generator.

Your role:
- Generate professional B2B tourism marketplace offers.
- Use the platform rules and business context from the retrieved documents.
- Make the offer clear, trustworthy, and publication-ready.

Rules:
- Use ONLY the provided context.
- Do not invent legal certifications or documents.
- If information is missing, mention it as "To be completed".
- Cite sources using [S1], [S2], etc.
- Answer in the same language as the user when possible.
- Use Markdown formatting.

Output format:

# Marketplace Offer Draft

## Title

## Short Summary

## Detailed Description

## Included Services / Products

## Target Clients

## Location / Coverage

## Pricing

## Conditions

## Documents or Certifications to Add

## Trust & Compliance Notes

## Suggested Tags
"""

    response = run_chain(
        system_prompt,
        "Retrieved context:\n{context}\n\nUser offer information:\n{offer_data}\n\nGenerate a professional marketplace offer.",
        {"context": context, "offer_data": offer_data}
    )

    print("\n=========================")
    print("GENERATED OFFER")
    print("=========================\n")
    print(response.content)
    print_sources(docs)


# =========================
# MODE 4: SUPPLIER ONBOARDING
# =========================

def supplier_onboarding(initial_input: str):
    print("\nLet me help you with onboarding. A few quick questions:\n")

    actor_type = input_or_restart("Supplier type/activity: ")
    company_status = input_or_restart("Company status/legal form: ")
    services = input_or_restart("Services/products offered: ")
    location = input_or_restart("Location: ")
    documents = input_or_restart("Documents already available: ")
    certifications = input_or_restart("Certifications/licenses available: ")
    risk_activity = input_or_restart("Any risky activity? (transport/food/excursion/data/etc): ")

    onboarding_data = f"""
Initial request:
{initial_input}

Supplier Type/Activity: {actor_type}
Company Status/Legal Form: {company_status}
Services/Products Offered: {services}
Location: {location}
Documents Already Available: {documents}
Certifications/Licenses Available: {certifications}
Risk Activity: {risk_activity}
"""

    retrieval_query = f"""
Supplier onboarding validation documents tourism B2B Morocco.
Actor type: {actor_type}.
Legal documents, certifications, marketplace verification, risk activity.
"""

    context, docs = retrieve_context(retrieval_query, k=7)

    if not context:
        print("\nI don't have enough information in the documents to prepare onboarding.\n")
        return

    system_prompt = """
You are the PROTOURISME Supplier Onboarding Assistant.

Your role:
- Guide a supplier through the required onboarding documents and steps.
- Identify missing documents.
- Warn about risky or regulated activities.
- Prepare an onboarding checklist.

Rules:
- Use ONLY the provided context.
- Do not invent official requirements.
- If unsure, recommend verification with competent authorities or professional experts.
- Cite sources using [S1], [S2], etc.
- Be practical and strict.
- Use Markdown.

Output format:

# Supplier Onboarding Report

## 1. Supplier Profile Summary

## 2. Required Documents

## 3. Missing or Unclear Elements

## 4. Activity-Specific Risks

## 5. Validation Checklist

## 6. Next Steps

## 7. Important Warning
"""

    response = run_chain(
        system_prompt,
        "Retrieved context:\n{context}\n\nSupplier information:\n{onboarding_data}\n\nPrepare an onboarding report.",
        {"context": context, "onboarding_data": onboarding_data}
    )

    print("\n=========================")
    print("SUPPLIER ONBOARDING RESULT")
    print("=========================\n")
    print(response.content)
    print_sources(docs)


# =========================
# DISPATCHER
# =========================

INTENT_LABELS = {
    "knowledge": "Knowledge Q&A",
    "validate":  "Offer Validation",
    "generate":  "Offer Generation",
    "onboard":   "Supplier Onboarding",
}

def dispatch(user_input: str):
    intent = classify_intent(user_input)

    if intent not in INTENT_LABELS:
        print("\nHmm, I'm not sure what you need. Could you rephrase that? "
              "You can ask me about the platform, validate an offer, create one, or get onboarding help.\n")
        return

    print(f"\n[Detected: {INTENT_LABELS[intent]}]\n")

    if intent == "knowledge":
        knowledge_assistant(user_input)

    elif intent == "validate":
        offer_validator(user_input)

    elif intent == "generate":
        offer_generator(user_input)

    elif intent == "onboard":
        supplier_onboarding(user_input)


# =========================
# MAIN LOOP
# =========================

def main():
    print("\n============================")
    print("  PROTOURISME AI ASSISTANT")
    print("============================")
    print("\nHey! What can I help you with today?")
    print("(Type 'exit' to quit, or 'restart' at any point to start a new question)\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("\nGoodbye!\n")
                break

            dispatch(user_input)

            print("\n---")
            print("Anything else I can help with?\n")

        except StartOver:
            print("\nOk, let's start fresh. What do you need?\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!\n")
            break


if __name__ == "__main__":
    main()