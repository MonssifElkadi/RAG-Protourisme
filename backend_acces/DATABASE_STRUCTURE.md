# PROTOURISME / TouriLink — Database Structure for RAG

> **Purpose:** reference document for a Retrieval-Augmented-Generation (RAG)
> chatbot living in a **separate directory**. It describes the live MongoDB /
> Mongoose backend so the RAG can (a) understand the data model and (b) query
> the database to answer customer questions.
>
> **Scope:** documentation + a **read-only** extraction script
> (`rag/extract-for-rag.mjs`). **No backend code is modified.**

---

## 1. Connection

- **Engine:** MongoDB (Atlas or local), accessed via Mongoose 8 from the Express backend.
- **Connection string:** `MONGODB_URI` in `server/.env`.
- **Database name:** taken from the path of the `MONGODB_URI`
  (e.g. `.../protourisme?...` → database `protourisme`). If no path is present,
  Mongo uses `test`.
- The RAG should connect **read-only** (only `find` / aggregation reads). Never write.

---

## 2. Collections (exact names in MongoDB)

Mongoose lowercases + pluralizes the model name to get the collection name.

| Mongoose model | MongoDB collection | Purpose | RAG relevance |
|----------------|--------------------|---------|---------------|
| `Acteur`         | **`acteurs`**         | Professional directory entries (annuaire) | **HIGH** — primary |
| `Product`        | **`products`**        | Marketplace items: **products AND services** | **HIGH** — primary |
| `Article`        | **`articles`**        | Blog / news articles | medium |
| `Evenement`      | **`evenements`**      | Events | medium |
| `Forum`          | **`forums`**          | Community forums | low |
| `User`           | **`users`**           | Accounts (auth) | **EXCLUDE** (PII / secrets) |
| `Quote`          | **`quotes`**          | "Demander un devis" requests | low (internal) |
| `Order`          | **`orders`**          | Cart checkouts | low (internal) |
| `ContactMessage` | **`contactmessages`** | Contact form messages | low (internal) |
| `Newsletter`     | **`newsletters`**     | Newsletter subscribers | **EXCLUDE** (PII) |

> **Categories are NOT a MongoDB collection.** The 12 classifications (the
> "taxonomy") live in code only: `server/src/taxonomy/taxonomy.js`. Documents
> reference them by the **string** `categoryId`. See §5.
>
> **Services are NOT a separate collection.** A *service* is a `products`
> document with `itemType: "service"`. A *product* has `itemType: "product"`.

---

## 3. Models / Schemas (fields)

All collections have Mongoose `timestamps` → `createdAt`, `updatedAt` (ISO dates),
plus the Mongo `_id` (ObjectId). Most app documents also carry a **numeric `id`**
used by the frontend (distinct from `_id`).

### 3.1 `acteurs` (directory entry) — PRIMARY
| Field | Type | Notes |
|-------|------|-------|
| `id` | Number | unique, frontend id (used in `/acteurs/:id`) |
| `name` | String | required |
| `type` | String | required — human label, e.g. `Hôtel`, `Agence de voyage`, `Transport touristique`, `Location de voitures`, `Équipements CHR`, `Mobilier hôtelier` |
| `categoryId` | String | taxonomy id (annuaire scope). enum = the 12 ids |
| `description` | String | short tagline |
| `fullDescription` | String | long description |
| `location` | String | e.g. `"Essaouira, Marrakech"` |
| `city` | String | derived from `location` (first segment), indexed |
| `phone` | String | |
| `email` | String | |
| `website` | String | |
| `rating` | Number | 0–5 |
| `reviews` | Number | count |
| `logo` | String | initial letter |
| `bgGradient`, `bgImage`, `profileImage`, `accentColor` | String | presentation only |
| `etablissement` | String | founding year (string) |
| `employees` | String | e.g. `"500+"` |
| `specialties` | String[] | e.g. `["Spa & Wellness", ...]` |
| `certifications` | String[] | e.g. `["ISO 9001", ...]` |
| `verified` | Boolean | default `true` |

Indexes: unique `id`; `categoryId`; `city`; **text index** on
`name, type, location, description`.

### 3.2 `products` (products + services) — PRIMARY
| Field | Type | Notes |
|-------|------|-------|
| `id` | Number | unique, frontend id |
| `name` | String | required |
| `category` | String | **legacy** enum: `furniture`, `linen`, `equipment`, `tech`, `food`, `services` |
| `categoryId` | String | taxonomy id (marketplace scope) |
| `itemType` | String | `product` \| `service` (default `product`) |
| `price` | Number | required, MAD |
| `originalPrice` | Number | optional (before discount) |
| `discount` | Number | 0–100 (%) |
| `image` | String | |
| `supplier` | String | supplier/brand name |
| `rating` | Number | 0–5 |
| `reviews` | Number | count |
| `stock` | String | enum: `Disponible`, `Sur commande`, `Bientôt disponible` |
| `onSale` | Boolean | true when on promotion |

Indexes: unique `id`; `category`; `categoryId`; `itemType`; `stock`; `onSale`;
**text index** on `name, supplier`.

### 3.3 `articles`
`id` (Number, unique), `title`, `category`, `author`, `date` (display string),
`image`, `excerpt`, `readTime`, `featured` (Boolean). Text index: `title, excerpt`.

### 3.4 `evenements`
`id` (Number, unique), `title`, `date`, `time`, `location`, `category`,
`participants` (Number), `image`, `description`, `featured` (Boolean).
Text index: `title, description, location`.

### 3.5 `forums`
`id` (Number, unique), `title`, `description`, `members` (Number), `posts`
(Number), `image`, `category`, `trending` (Boolean). Text index: `title, description`.

### 3.6 `users` — **do not expose**
`name`, `email` (unique), `passwordHash` (**bcrypt, `select:false`**),
`role` (`user`|`admin`), `acteurId` (Number|null). RAG must skip this collection.

### 3.7 `quotes`
`productId` (Number), `productName`, `name`, `email`, `phone`, `company`,
`quantity` (Number), `message`, `status` (`pending`|`processing`|`sent`|`closed`).

### 3.8 `orders`
`items` [ `{ id, name, price, quantity, image, supplier }` ], `subtotal`,
`tax`, `total`, `customer` `{ name, email, phone }`, `userId` (ObjectId→users),
`status` (`pending`|`confirmed`|`shipped`|`delivered`|`cancelled`).

### 3.9 `contactmessages`
`acteurId` (Number|null), `name`, `email`, `message`, `handled` (Boolean).

### 3.10 `newsletters` — **do not expose**
`email` (unique). PII only; skip.

---

## 4. Relationships

There are **no hard foreign keys** (typical MongoDB). Relations are by value:

```
                 taxonomy.js (CODE, not DB)
                 12 categories (id, label, family, scope, itemType)
                          ▲                         ▲
        categoryId (string)│                         │ categoryId (string)
                          │                         │
   ┌──────────────┐   ┌───┴─────────┐        ┌──────┴────────────────┐
   │   acteurs    │   │  acteurs    │        │       products        │
   │ categoryId ──┼──►│  (annuaire) │        │  itemType: product    │
   │ type         │   └─────────────┘        │  itemType: service    │
   └──────────────┘                          └───────────────────────┘
                                                 ▲            ▲
                          quotes.productId ──────┘            │
                          orders.items[].id ───────(by numeric id)
                          contactmessages.acteurId ──► acteurs.id
                          orders.userId (ObjectId) ──► users._id
                          users.acteurId (Number)  ──► acteurs.id
```

- **Acteur ⇄ Category:** `acteurs.categoryId` → taxonomy id (annuaire-scoped). Also `acteurs.type` is the human label.
- **Product/Service ⇄ Category:** `products.categoryId` → taxonomy id (marketplace-scoped); `products.category` is the legacy id; `products.itemType` splits product vs service.
- **Quote → Product:** `quotes.productId` matches `products.id` (numeric).
- **Order → Products:** each `orders.items[].id` matches `products.id` (numeric).
- **ContactMessage → Acteur:** `contactmessages.acteurId` matches `acteurs.id` (numeric, optional).
- **User → Acteur:** `users.acteurId` matches `acteurs.id`. **Services do not have their own collection — they are products.**

---

## 5. The 12 categories (taxonomy — source of truth in code)

`id` is the value stored in `categoryId`. `scope` tells which UI filter shows it.

| # | id | label | scope | itemType |
|---|----|-------|-------|----------|
| 1 | `hebergement` | Hébergement | annuaire | — |
| 2 | `restauration-chr` | Restauration / CHR | annuaire | — |
| 3 | `agences-voyage` | Agences de voyage / DMC | annuaire | — |
| 4 | `transport-touristique` | Transport touristique | annuaire + marketplace | service |
| 5 | `guides-activites` | Guides & activités touristiques | annuaire + marketplace | service |
| 6 | `mobilier-agencement` | Mobilier & agencement hôtelier | annuaire + marketplace | product |
| 7 | `linge-blanchisserie` | Linge, literie & blanchisserie | marketplace | product |
| 8 | `equipements-chr` | Équipements CHR / cuisine pro | annuaire + marketplace | product |
| 9 | `logiciels-digital` | Logiciels & solutions digitales | marketplace | product |
| 10 | `agroalimentaire-hygiene` | Agroalimentaire, emballage & hygiène | marketplace | product |
| 11 | `nettoyage-maintenance` | Nettoyage, sécurité & maintenance | marketplace | service |
| 12 | `formation-conseil` | Formation, conseil & services pro | marketplace | service |

**Legacy → taxonomy product mapping:** `furniture→mobilier-agencement`,
`linen→linge-blanchisserie`, `equipment→equipements-chr`, `tech→logiciels-digital`,
`food→agroalimentaire-hygiene`, `services→nettoyage-maintenance | formation-conseil`.

---

## 6. Example JSON documents (one per collection)

### `acteurs`
```json
{
  "_id": "6a36a50e8f172828700930f1",
  "id": 1,
  "name": "Mogador Hotels & Resorts",
  "type": "Hôtel",
  "categoryId": "hebergement",
  "description": "Hébergement haut de gamme avec services premium et vue panoramique",
  "fullDescription": "Mogador Hotels & Resorts est une chaîne d'hôtels de prestige ...",
  "location": "Essaouira, Marrakech",
  "city": "Essaouira",
  "phone": "+212529635300",
  "email": "MogadorContact@gmail.com",
  "website": "www.mogador.com",
  "rating": 4.8,
  "reviews": 245,
  "specialties": ["Hébergement de luxe", "Spa & Wellness", "Gastronomie"],
  "certifications": ["ISO 9001", "Green Key"],
  "etablissement": "1998",
  "employees": "500+",
  "verified": true,
  "createdAt": "2026-06-20T14:34:54.906Z",
  "updatedAt": "2026-06-20T14:34:54.906Z"
}
```

### `products` (product)
```json
{
  "_id": "6a36a50f8f172828700930ff",
  "id": 1,
  "name": "Chaise de Restaurant Élégante",
  "category": "furniture",
  "categoryId": "mobilier-agencement",
  "itemType": "product",
  "price": 1200,
  "originalPrice": 1800,
  "discount": 33,
  "supplier": "Mobilier Pro",
  "rating": 4.4,
  "reviews": 58,
  "stock": "Disponible",
  "onSale": true,
  "image": "https://images.unsplash.com/photo-1765775635143-...",
  "createdAt": "2026-06-20T14:34:55.155Z",
  "updatedAt": "2026-06-20T14:34:55.155Z"
}
```

### `products` (service)
```json
{
  "id": 12,
  "name": "Service Nettoyage Professionnel",
  "category": "services",
  "categoryId": "nettoyage-maintenance",
  "itemType": "service",
  "price": 3200,
  "supplier": "Clean Pro",
  "rating": 4.7,
  "reviews": 87,
  "stock": "Disponible",
  "onSale": false
}
```

### `articles`
```json
{ "id": 1, "title": "Optimiser La Gestion Des Avis Clients...", "category": "Conseils Pratiques",
  "author": "User 01", "date": "May 22, 2025", "excerpt": "Découvrez comment ...",
  "readTime": "5 min", "featured": true, "image": "https://..." }
```

### `evenements`
```json
{ "id": 1, "title": "Salon International du Tourisme Durable", "date": "15 Juin 2025",
  "time": "09:00 - 18:00", "location": "Palais des Congrès, Casablanca", "category": "Salon",
  "participants": 250, "featured": true, "description": "Rencontre des acteurs ...", "image": "https://..." }
```

### `forums`
```json
{ "id": 1, "title": "Innovation & Digitalisation Dans Le Tourisme",
  "description": "Discussions autour des nouvelles technologies ...", "members": 125,
  "posts": 342, "category": "Technologie", "trending": true, "image": "https://..." }
```

### `quotes`
```json
{ "_id": "…", "productId": 1, "productName": "Chaise de Restaurant Élégante",
  "name": "Karim B.", "email": "karim@example.ma", "phone": "+2126...", "company": "Hôtel X",
  "quantity": 20, "message": "Devis pour 20 chaises", "status": "pending",
  "createdAt": "…", "updatedAt": "…" }
```

### `orders`
```json
{ "_id": "…", "items": [{ "id": 2, "name": "Ensemble de Linge Luxe", "price": 3500,
  "quantity": 4, "supplier": "Textile Hôtel", "image": "https://..." }],
  "subtotal": 14000, "tax": 2800, "total": 16800,
  "customer": { "name": "…", "email": "…", "phone": "…" },
  "userId": null, "status": "pending", "createdAt": "…", "updatedAt": "…" }
```

### `contactmessages`
```json
{ "_id": "…", "acteurId": 1, "name": "Sara", "email": "sara@example.ma",
  "message": "Bonjour, êtes-vous disponibles en juillet ?", "handled": false,
  "createdAt": "…", "updatedAt": "…" }
```

---

## 7. API routes (actors / products / services)

Base URL: `http://localhost:5000`. Envelope: `{ success, data, meta }`.
Services are queried through the **products** routes with `itemType=service`.

### Acteurs (annuaire)
| Method | Path | Query params | Auth |
|--------|------|--------------|------|
| GET | `/api/acteurs` | `q`, `category`, `city`, `sort`(`rating`\|`reviews`\|`default`), `page`, `limit` | public |
| GET | `/api/acteurs/:id` | (numeric id) | public |
| POST/PUT/DELETE | `/api/acteurs[...]` | — | admin |

### Products & Services (marketplace)
| Method | Path | Query params | Auth |
|--------|------|--------------|------|
| GET | `/api/products` | `q`, `category` (taxonomy **or** legacy id), `itemType`(`product`\|`service`) or `type`(`products`\|`services`), `minPrice`, `maxPrice`, `stock` (csv), `onSale`(`true`), `sort`(`pertinence`\|`rating`\|`price_asc`\|`price_desc`\|`promo`), `page`, `limit` | public |
| GET | `/api/products/promotions` | `limit` | public |
| GET | `/api/products/:id` | (numeric id) | public |
| POST/PUT/DELETE | `/api/products[...]` | — | admin |

### Taxonomy (categories)
| Method | Path |
|--------|------|
| GET | `/api/taxonomy` (all 12) |
| GET | `/api/taxonomy/annuaire` (acteurs filter options) |
| GET | `/api/taxonomy/marketplace` (marketplace filter options) |
| GET | `/api/taxonomy/:id` |

Examples:
- Services only: `GET /api/products?itemType=service`
- Products on sale, cheapest first: `GET /api/products?type=products&onSale=true&sort=price_asc`
- Hotels in Fès: `GET /api/acteurs?category=hebergement&city=Fès`

---

## 8. Fields the chatbot should make searchable

### `acteurs`
- **Full-text / semantic:** `name`, `type`, `description`, `fullDescription`, `specialties`, `certifications`, `city`, `location`.
- **Exact/structured filters:** `categoryId`, `city`, `type`, `rating`, `verified`.
- Surface to the user: `name`, `type`, `city`, `phone`, `email`, `website`, `rating`, `reviews`.

### `products` (products + services)
- **Full-text / semantic:** `name`, `supplier`, category **label** (resolve `categoryId` → label via §5).
- **Exact/structured filters:** `categoryId`, `category` (legacy), `itemType`, `stock`, `onSale`, price range (`price`), `rating`.
- Surface to the user: `name`, `supplier`, `price` (+`originalPrice`/`discount`), `stock`, `rating`, `itemType`.

### Content (optional)
- `articles`: `title`, `excerpt`, `category`. `evenements`: `title`, `description`, `location`, `category`, `date`. `forums`: `title`, `description`, `category`.

**Skip entirely for customer-facing RAG:** `users`, `newsletters`, and the PII
fields of `quotes`/`orders`/`contactmessages` (emails, phones).

---

## 9. Available filters (summary for query planning)

| Dimension | Acteurs | Products/Services |
|-----------|---------|-------------------|
| free text | `q` (name/type/location/description) | `q` (name/supplier) |
| category | `categoryId` (annuaire) | `categoryId` (marketplace) or legacy `category` |
| type | `type` (human label) | `itemType` = product \| service |
| city / location | `city` | — |
| price | — | `minPrice`, `maxPrice` |
| availability/status | `verified` | `stock` (Disponible / Sur commande / Bientôt disponible) |
| promotion | — | `onSale` |
| sort | rating, reviews, default | pertinence, rating, price_asc, price_desc, promo |

---

## 10. How the RAG should query the DB

Two complementary strategies:

1. **Structured query (preferred for precise asks).** Map the user intent to the
   filters in §9 and either call the REST API (§7) or query Mongo directly
   (read-only). Examples:
   - "Hôtels de luxe à Marrakech" → `acteurs` where `categoryId=hebergement`,
     `city≈Marrakech`, sort by `rating`.
   - "Fournisseurs de mobilier" → `acteurs` where `categoryId=mobilier-agencement`
     **or** `products` where `categoryId=mobilier-agencement`.
   - "Services de maintenance pas chers" → `products` where `itemType=service`,
     `categoryId=nettoyage-maintenance`, sort `price_asc`.
   - "Produits en promotion" → `products` where `onSale=true`.

2. **Semantic retrieval (preferred for fuzzy asks).** Use the prebuilt embedding
   documents produced by `extract-for-rag.mjs` (see §11). Each document is a
   natural-language summary + structured `metadata` for post-filtering.

**Resolution rules for the RAG:**
- Always resolve `categoryId` → human label using the table in §5.
- Treat **services** as `products` with `itemType="service"`; never look for a
  `services` collection.
- Prices are in **MAD**.
- Never read or reveal `users`, `newsletters`, or contact PII.

---

## 11. Extraction script (`rag/extract-for-rag.mjs`)

A **read-only** Node script that connects with the same `MONGODB_URI`, reads the
customer-facing collections, and writes to `rag/output/`:

- `acteurs.json`, `products.json`, `articles.json`, `evenements.json`, `forums.json`
  — raw arrays (verbatim documents).
- `categories.json` — the 12 taxonomy entries (id, label, family, scope, itemType).
- `rag-documents.ndjson` — **one line per record**, ready for embedding:
  ```json
  {"id":"acteur:1","collection":"acteurs","title":"Mogador Hotels & Resorts",
   "text":"Mogador Hotels & Resorts — Hôtel à Essaouira. Hébergement haut de gamme ... Note 4.8/5 (245 avis). Spécialités: ... Contact: ...",
   "metadata":{"categoryId":"hebergement","category_label":"Hébergement","city":"Essaouira","type":"Hôtel","rating":4.8,"verified":true}}
  ```
- `rag-corpus.md` — the same summaries as readable Markdown (for quick inspection).

It excludes `users`, `newsletters`, and strips PII (email/phone) from quotes/orders/contact.

**Run it** (from the project root; resolves `mongoose` from `server/node_modules`):
```bash
node rag/extract-for-rag.mjs
```
Outputs land in `rag/output/`. Re-run anytime to refresh the corpus.
