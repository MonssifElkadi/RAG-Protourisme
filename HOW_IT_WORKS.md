# How the PROTOURISME RAG Chatbot Works

This document explains, task by task, how the chatbot answers a user. It covers
two completely different data sources:

1. **Static documents** (PDF / DOCX) → embedded into a **Chroma vector DB**.
2. **Live business data** (suppliers, products) → queried **directly from MongoDB** at question time.

---

## 1. The Big Picture

```
                         ┌─────────────────────────────────────────┐
   User types a message  │              server.py                  │
   ────────────────────► │   (POST /api/ask, loads models once)    │
                         └───────────────────┬─────────────────────┘
                                             │ calls
                                             ▼
                         ┌─────────────────────────────────────────┐
                         │              rag_core.route()           │
                         │  decides WHICH "mode" handles the task  │
                         └───────────────────┬─────────────────────┘
                       ┌─────────────────────┼──────────────────────┐
                       ▼                     ▼                      ▼
              KNOWLEDGE / VALIDATE     MARKETPLACE             (intent
              GENERATE / ONBOARD       (live MongoDB)          classifier
                    │                       │                  picks one)
                    ▼                       ▼
         ┌────────────────────┐   ┌────────────────────────┐
         │  Chroma vector DB  │   │   MongoDB Atlas (live)  │
         │ (embedded PDFs/    │   │   acteurs + products    │
         │  DOCX chunks)      │   │   read-only find()      │
         └────────────────────┘   └────────────────────────┘
                    │                       │
                    └───────────┬───────────┘
                                ▼
                      ChatGroq LLM writes the
                      final grounded answer
```

There are **two separate retrieval backends**:

| Backend | Source of data | File | Used for |
|---------|----------------|------|----------|
| Vector store | Embedded PDF/DOCX chunks in `chroma_db/` | `ask.py` | knowledge, validate, generate, onboard |
| Live database | MongoDB Atlas (`acteurs`, `products`) | `marketplace.py` | marketplace lookups |

---

## 2. How Static Data (PDFs / DOCX) Gets In — the Ingestion Step

This happens **once, offline**, before any chat. It is done by `ingest.py`.

The documents live in the `Docs/` folder (e.g.
`ProTourisme_RAG_KnowledgeBase.pdf`, `FAQ_ Protourisme.docx`, the finance and
legal `.docx` files).

`ingest.py` runs four steps:

```python
# 1. LOAD the .docx files from the Docs/ folder
loader = DirectoryLoader("Docs", glob="**/*.docx", loader_cls=Docx2txtLoader)
documents = loader.load()

# 2. SPLIT each document into small overlapping chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(documents)

# 3. EMBED each chunk into a vector using a local HuggingFace model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. STORE the chunks + vectors in the Chroma database on disk
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)
```

### What each step means

1. **Load** – the raw text is extracted from each document. (The loader is
   configured for `*.docx`; the embedding model itself does not "read" a PDF —
   text is extracted first.)
2. **Split** – LLMs and search work better on small pieces. Each document is
   cut into ~800-character chunks, with a 150-character overlap so a sentence
   that crosses a boundary is not lost.
3. **Embed** – every chunk is turned into a list of numbers (a *vector*) by the
   `all-MiniLM-L6-v2` model. Chunks with similar meaning end up close together
   in vector space. This runs **locally**, no API call.
4. **Store** – the chunks, their vectors, and their metadata (source file, etc.)
   are written into `chroma_db/` (a SQLite file plus a vector index). This is
   the persistent "memory" of the static documents.

> You only re-run `ingest.py` when the documents in `Docs/` change.

---

## 3. How the App Starts Up

When you run `python server.py`:

1. `server.py` imports `rag_core`, which imports `ask.py`.
2. At import time, `ask.py` loads the heavy objects **once**:

```python
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)   # same model as ingest
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)  # opens the vector DB
llm = ChatGroq(model=GROQ_MODEL, temperature=0)                  # the LLM that writes answers
```

3. The web server starts on `http://127.0.0.1:8000` and serves `index.html`.
4. Each chat message is sent as `POST /api/ask` with `{"message": ..., "mode": ...}`.
   A lock (`_rag_lock`) serializes calls so the model/DB are used safely by one
   request at a time.

> Note: this server is local-only and has **no authentication** — it is meant
> for development, not public exposure.

---

## 4. Routing: Deciding What Each Task Is

Every message goes through `rag_core.route()`, which figures out the **intent**
(`ask.classify_intent`) unless the UI forces a mode or the user types an inline
command like `/marketplace ...` or `/mode validate ...`.

The five intents:

| Intent | Meaning | Data source |
|--------|---------|-------------|
| `knowledge` | "How does X work? What are the rules?" | Chroma vector DB |
| `marketplace` | "Find suppliers / products / services" | Live MongoDB |
| `validate` | "Check / verify this offer I have" | Chroma vector DB |
| `generate` | "Write me a new marketplace offer" | Chroma vector DB |
| `onboard` | "What do I need to join as a supplier?" | Chroma vector DB |

Intent classification is itself an LLM call (with a keyword-based fallback in
`classify_intent`). Once the intent is known, `route()` dispatches to the
matching handler in `rag_core.py`.

---

## 5. Task Type A — Vector-DB Tasks (knowledge / validate / generate / onboard)

These tasks all follow the same **RAG (Retrieval-Augmented Generation)** pattern
and use the embedded documents in Chroma. The core function is
`ask.retrieve_context_multi()`.

### Step-by-step (using `knowledge` as the example)

```python
def answer_knowledge(question):
    # 1. Build several query variations to improve recall
    queries = [
        question,
        f"ProTourisme platform rules functionality policy FAQ {question}",
        f"ProTourisme marketplace B2B tourism Morocco {question}",
    ]
    # 2. Retrieve the most similar chunks from Chroma
    context, docs = ask.retrieve_context_multi(queries, k_per_query=5, max_docs=8)

    # 3. Feed those chunks + the question to the LLM
    text = ask.run_chain(system_prompt, human_prompt,
                         {"context": context, "question": question})
    return text, docs
```

### What `retrieve_context_multi` actually does

1. For each query, it calls `db.similarity_search_with_score(query, k=5)`.
   - The query text is embedded with the **same** `all-MiniLM-L6-v2` model.
   - Chroma compares that vector to the stored chunk vectors and returns the
     closest `k` chunks plus a **distance score** (lower = more similar).
2. **Deduplicate** chunks that came back from multiple queries, keeping the best
   (lowest) score for each.
3. **Sort** by score and **filter** out weak matches above `RAG_MAX_SCORE`
   (default `1.6`). If everything gets filtered, it keeps the top 3 anyway.
4. Take up to `max_docs` chunks, and stop once the combined text would exceed
   `MAX_CONTEXT_CHARS` (18000 chars) so the prompt stays a reasonable size.
5. Format each chunk as a citation block `[S1]`, `[S2]`, … including its source
   file and similarity score.

### Then the LLM answers

`run_chain()` builds a prompt (`system` + `human`) and calls the Groq LLM:

```python
prompt = ChatPromptTemplate.from_messages([("system", system_prompt),
                                            ("human", human_prompt)])
chain = prompt | llm
response = chain.invoke(variables)
```

The system prompt (`GLOBAL_RAG_RULES`) forces the model to:
- use **only** the retrieved context,
- cite sources like `[S1]`,
- say *"I don't have enough information in the documents."* when the context
  doesn't contain the answer (no hallucination).

### The other vector-DB tasks differ only in their prompts and queries

- **validate** (`answer_validate`): first runs `extract_offer_information()` (an
  LLM call that turns the user's free text into structured JSON about the
  offer), then retrieves relevant rules using `build_offer_retrieval_queries()`,
  then asks the LLM to produce a validation report.
- **generate** (`answer_generate`): extracts info, retrieves context, drafts a
  marketplace offer, then **auto-validates** that draft.
- **onboard** (`answer_onboard`): extracts onboarding info, retrieves
  document/legal requirements, and produces an onboarding checklist.

All four share the same retrieval engine and the same "answer only from
retrieved context" rule.

---

## 6. Task Type B — Marketplace Task (live MongoDB, NOT the vector DB)

When the intent is `marketplace` ("find hotel furniture suppliers in
Casablanca", "show me products on promotion"), the chatbot does **not** use the
vector DB at all. Instead `marketplace.py` queries the live MongoDB database in
**read-only** mode, at question time. This is handled by
`marketplace.answer_marketplace()`.

### The 4-stage pipeline

```
plan_query()  →  run_marketplace_query()  →  format_records()  →  ask.run_chain()
 (text→filters)    (live read-only find)      (build [R1]..[Rn])   (LLM answers)
```

#### Stage 1 — `plan_query()`: turn free text into a structured query plan

It combines two things:
- An **LLM slot-extraction** call that, given the full taxonomy, picks a
  `categoryId`, `itemType` (product/service), `city`, price range, sort, etc.
- **Deterministic resolution** from `taxonomy.py` (keyword → category, city
  detection) that fills gaps and validates the LLM's guesses.

The result is a plan like:

```json
{
  "targets": ["acteurs", "products"],
  "categoryId": "mobilier-agencement",
  "itemType": "product",
  "city": "Casablanca",
  "text": "",
  "minPrice": null, "maxPrice": null,
  "onSale": null,
  "sort": "default"
}
```

`taxonomy.py` is the shared vocabulary. It defines the **12 categories** (id,
label, scope, itemType) and decides whether the user wants directory entries
(`acteurs`) or catalog items (`products`). Categories are **not** a collection —
documents just reference a category by its string `categoryId`.

#### Stage 2 — `run_marketplace_query()`: live read-only queries

Only two collections are allowed: `acteurs` (suppliers/companies) and
`products` (catalog items; a *service* is a product with
`itemType="service"`). `users`, `newsletters`, etc. are never touched.

The plan is turned into MongoDB filters (`_build_acteur_filter`,
`_build_product_filter`) using case-insensitive regex for text, category match,
city match, price range, and `onSale`. Then:

```python
cursor = (_collection("acteurs")
          .find(filter, ACTEUR_PROJECTION)   # only read; curated fields only
          .sort(...)                          # rating / reviews / price
          .limit(MARKETPLACE_LIMIT))          # default 8 per collection
```

Safety guarantees:
- **Only `find()` reads** — no insert/update/delete is ever issued.
- A **projection** restricts which fields come back (no user PII).
- Connection is a lazy singleton with a ping check and timeouts.
- The Atlas DB user itself should be read-only (defence in depth).

#### Stage 3 — `format_records()`: build the grounding block

Each record becomes a tagged line `[R1]`, `[R2]`, … with its name, type,
category label, city, price (formatted as MAD, with discount if any), rating,
and contact info. These records — fetched seconds ago from the live DB — are the
**only** ground truth for the answer.

#### Stage 4 — `ask.run_chain()`: grounded answer

The same Groq LLM is called, but with `MARKETPLACE_RULES`, which forbid it from
inventing any supplier, product, price, rating, or contact, and require it to
cite `[R1]`, `[R2]`. If `run_marketplace_query()` returns **no records**, the
code returns an honest "no matches found" message *without* calling the LLM, so
it cannot make anything up.

---

## 7. What Comes Back to the UI

Every handler returns `(answer_text, sources)`. `rag_core.route()` packages it:

```json
{
  "intent": "knowledge",
  "label": "Knowledge Q&A",
  "answer": "...markdown answer with [S1] citations...",
  "sources": [ { "index": 1, "source": "FAQ_ Protourisme.docx", "score": 0.83 } ]
}
```

- For **vector-DB tasks**, `serialize_sources()` returns the chunk source file,
  page, and similarity score.
- For **marketplace tasks**, `marketplace.serialize_records()` returns the live
  record name, its collection (`acteurs`/`products`), and kind.

The frontend (`index.html`) renders the answer and shows the sources panel.

---

## 8. Bonus: `backend_acces/` (offline export tool — not used at chat time)

`backend_acces/extract-for-rag.mjs` is a separate **Node.js, read-only**
extractor. It connects to the same MongoDB, reads the customer-facing
collections, and writes RAG-ready files (`acteurs.json`, `products.json`,
`rag-documents.ndjson`, `rag-corpus.md`, …) into `backend_acces/output/`.

This is a tooling/inspection step. The **live** chatbot path for marketplace
questions does **not** read these JSON files — it queries MongoDB directly via
`marketplace.py`. `DATABASE_STRUCTURE.md` documents the schema the planner
relies on.

---

## 9. Summary Table — Per-Task Data Flow

| Task | Where the data comes from | How it's fetched | How the answer is grounded |
|------|---------------------------|------------------|----------------------------|
| **knowledge** | Embedded PDF/DOCX chunks | Vector similarity search in Chroma | Context chunks `[S1]…`, "no info" guard |
| **validate** | Embedded chunks + extracted offer JSON | LLM extraction + vector search | Validation report cites `[S1]…` |
| **generate** | Embedded chunks + extracted offer JSON | LLM extraction + vector search | Draft + auto-validation, cites `[S1]…` |
| **onboard** | Embedded chunks + extracted profile JSON | LLM extraction + vector search | Checklist cites `[S1]…` |
| **marketplace** | Live MongoDB (`acteurs`, `products`) | LLM plan → read-only `find()` | Live records `[R1]…`, no-invention rule |

### Two embedding facts worth remembering
- **Same model** (`all-MiniLM-L6-v2`) is used to embed documents at ingest time
  **and** to embed the query at search time — that's what makes similarity work.
- The **vector DB** holds *static knowledge* (rules, FAQ, legal, finance). The
  **live MongoDB** holds *changing business data* (who sells what, at what
  price). The router sends each task to the right one.
