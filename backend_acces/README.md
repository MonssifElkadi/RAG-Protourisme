# rag/ — Database knowledge for the RAG chatbot

This folder is **standalone** and does **not** modify the backend.

## Files
- **`DATABASE_STRUCTURE.md`** — full technical reference of the MongoDB/Mongoose
  data model: collections, schemas, fields, relationships, example documents,
  API routes, searchable fields, filters, and how the RAG should query the DB.
- **`extract-for-rag.mjs`** — **read-only** extractor. Connects with the same
  `MONGODB_URI` (read from `../server/.env`), reads the customer-facing
  collections, and writes RAG-ready files to `rag/output/`. It never writes to
  the DB and never touches backend code.

## Usage
```bash
# from the project root
node rag/extract-for-rag.mjs
```

Outputs (in `rag/output/`):
- `acteurs.json`, `products.json`, `articles.json`, `evenements.json`, `forums.json` — raw arrays
- `categories.json` — the 12 taxonomy classifications
- `rag-documents.ndjson` — one embedding-ready document per record (`{id,collection,title,text,metadata}`)
- `rag-corpus.md` — readable version of the same summaries

## Excluded (privacy)
`users`, `newsletters`, and PII fields of `quotes`/`orders`/`contactmessages`
are intentionally left out of the corpus.

## Requirements
- `server/` dependencies installed (`cd server && npm install`) — the script
  borrows the `mongodb` driver from `server/node_modules`.
- Your IP whitelisted in MongoDB Atlas (Network Access) so the read can connect.
