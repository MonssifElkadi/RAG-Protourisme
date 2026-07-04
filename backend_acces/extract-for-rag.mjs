/**
 * ============================================================================
 *  extract-for-rag.mjs  —  READ-ONLY MongoDB extractor for the RAG chatbot
 * ============================================================================
 *
 *  Reads the PROTOURISME database and writes RAG-ready files to rag/output/.
 *  It performs ONLY reads (find). It NEVER writes to MongoDB and does NOT
 *  import or modify any backend source code.
 *
 *  Run from the project root (so `mongodb` resolves from server/node_modules):
 *      node rag/extract-for-rag.mjs
 *
 *  Requires server/.env to contain MONGODB_URI.
 * ============================================================================
 */
import { createRequire } from 'node:module';
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = resolve(__dirname, '..');
const SERVER_DIR = join(PROJECT_ROOT, 'server');
const OUTPUT_DIR = join(__dirname, 'output');

// Resolve the official MongoDB driver from the backend's node_modules,
// without coupling to backend code. (mongodb ships as a mongoose dependency.)
const require = createRequire(join(SERVER_DIR, 'package.json'));
let MongoClient;
try {
  ({ MongoClient } = require('mongodb'));
} catch {
  try {
    ({ MongoClient } = require('mongoose').mongo);
  } catch (e) {
    console.error(
      'Could not load the mongodb driver. Run `npm install` inside server/ first.'
    );
    process.exit(1);
  }
}

// ---------------------------------------------------------------------------
// Read MONGODB_URI from server/.env (no dotenv dependency needed).
// ---------------------------------------------------------------------------
function readEnv(key) {
  const envPath = join(SERVER_DIR, '.env');
  if (!existsSync(envPath)) return process.env[key];
  const line = readFileSync(envPath, 'utf8')
    .split(/\r?\n/)
    .find((l) => l.trim().startsWith(`${key}=`));
  if (!line) return process.env[key];
  return line.slice(line.indexOf('=') + 1).trim().replace(/^["']|["']$/g, '');
}

const MONGODB_URI = readEnv('MONGODB_URI');
if (!MONGODB_URI) {
  console.error('MONGODB_URI not found in server/.env');
  process.exit(1);
}

// ---------------------------------------------------------------------------
// The 12 taxonomy categories (static copy — keeps this script self-contained
// and read-only; mirror of server/src/taxonomy/taxonomy.js).
// ---------------------------------------------------------------------------
const CATEGORIES = [
  { id: 'hebergement', label: 'Hébergement', family: 'Hébergement', scope: ['annuaire'] },
  { id: 'restauration-chr', label: 'Restauration / CHR', family: 'Restauration / CHR', scope: ['annuaire'] },
  { id: 'agences-voyage', label: 'Agences de voyage / DMC', family: 'Agences de voyage / DMC / voyagistes', scope: ['annuaire'] },
  { id: 'transport-touristique', label: 'Transport touristique', family: 'Transport touristique', scope: ['annuaire', 'marketplace'], itemType: 'service' },
  { id: 'guides-activites', label: 'Guides & activités touristiques', family: 'Guides et activités touristiques', scope: ['annuaire', 'marketplace'], itemType: 'service' },
  { id: 'mobilier-agencement', label: 'Mobilier & agencement hôtelier', family: 'Mobilier et agencement hôtelier', scope: ['annuaire', 'marketplace'], itemType: 'product' },
  { id: 'linge-blanchisserie', label: 'Linge, literie & blanchisserie', family: 'Linge, literie et blanchisserie', scope: ['marketplace'], itemType: 'product' },
  { id: 'equipements-chr', label: 'Équipements CHR / cuisine pro', family: 'Équipements CHR / cuisine professionnelle', scope: ['annuaire', 'marketplace'], itemType: 'product' },
  { id: 'logiciels-digital', label: 'Logiciels & solutions digitales', family: 'Logiciels et solutions digitales', scope: ['marketplace'], itemType: 'product' },
  { id: 'agroalimentaire-hygiene', label: 'Agroalimentaire, emballage & hygiène', family: 'Agroalimentaire, emballage et hygiène', scope: ['marketplace'], itemType: 'product' },
  { id: 'nettoyage-maintenance', label: 'Nettoyage, sécurité & maintenance', family: 'Nettoyage, sécurité et maintenance', scope: ['marketplace'], itemType: 'service' },
  { id: 'formation-conseil', label: 'Formation, conseil & services pro', family: 'Formation, conseil et services professionnels', scope: ['marketplace'], itemType: 'service' },
];
const CATEGORY_LABEL = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.label]));

// ---------------------------------------------------------------------------
// Helpers to build natural-language summaries for embedding.
// ---------------------------------------------------------------------------
function acteurToDoc(a) {
  const catLabel = CATEGORY_LABEL[a.categoryId] || a.type || '';
  const parts = [
    `${a.name} — ${a.type || catLabel}${a.city ? ` à ${a.city}` : ''}.`,
    a.description || '',
    a.fullDescription || '',
    a.specialties?.length ? `Spécialités : ${a.specialties.join(', ')}.` : '',
    a.certifications?.length ? `Certifications : ${a.certifications.join(', ')}.` : '',
    typeof a.rating === 'number' ? `Note ${a.rating}/5 (${a.reviews || 0} avis).` : '',
    a.location ? `Localisation : ${a.location}.` : '',
    a.website ? `Site web : ${a.website}.` : '',
  ].filter(Boolean);
  return {
    id: `acteur:${a.id}`,
    collection: 'acteurs',
    title: a.name,
    text: parts.join(' '),
    metadata: {
      numericId: a.id,
      type: a.type,
      categoryId: a.categoryId,
      category_label: catLabel,
      city: a.city || '',
      location: a.location || '',
      rating: a.rating ?? null,
      reviews: a.reviews ?? null,
      verified: a.verified ?? null,
      website: a.website || '',
      phone: a.phone || '',
      email: a.email || '',
    },
  };
}

function productToDoc(p) {
  const catLabel = CATEGORY_LABEL[p.categoryId] || p.category || '';
  const kind = p.itemType === 'service' ? 'Service' : 'Produit';
  const priceTxt =
    p.originalPrice && p.originalPrice > p.price
      ? `Prix : ${p.price} MAD (au lieu de ${p.originalPrice} MAD, -${p.discount || ''}%).`
      : `Prix : ${p.price} MAD.`;
  const parts = [
    `${p.name} — ${kind} (${catLabel}).`,
    p.supplier ? `Fournisseur : ${p.supplier}.` : '',
    priceTxt,
    p.stock ? `Disponibilité : ${p.stock}.` : '',
    typeof p.rating === 'number' ? `Note ${p.rating}/5 (${p.reviews || 0} avis).` : '',
    p.onSale ? 'En promotion.' : '',
  ].filter(Boolean);
  return {
    id: `product:${p.id}`,
    collection: 'products',
    title: p.name,
    text: parts.join(' '),
    metadata: {
      numericId: p.id,
      itemType: p.itemType,
      categoryId: p.categoryId,
      category_label: catLabel,
      legacyCategory: p.category,
      supplier: p.supplier || '',
      price: p.price ?? null,
      originalPrice: p.originalPrice ?? null,
      discount: p.discount ?? null,
      stock: p.stock || '',
      onSale: !!p.onSale,
      rating: p.rating ?? null,
      reviews: p.reviews ?? null,
    },
  };
}

function articleToDoc(a) {
  return {
    id: `article:${a.id}`, collection: 'articles', title: a.title,
    text: [`Article : ${a.title}.`, a.category ? `Catégorie : ${a.category}.` : '', a.excerpt || '', a.author ? `Auteur : ${a.author}.` : '', a.date ? `Date : ${a.date}.` : ''].filter(Boolean).join(' '),
    metadata: { numericId: a.id, category: a.category || '', author: a.author || '', date: a.date || '', featured: !!a.featured },
  };
}

function evenementToDoc(e) {
  return {
    id: `evenement:${e.id}`, collection: 'evenements', title: e.title,
    text: [`Événement : ${e.title}.`, e.description || '', e.date ? `Date : ${e.date}${e.time ? ' ' + e.time : ''}.` : '', e.location ? `Lieu : ${e.location}.` : '', e.category ? `Type : ${e.category}.` : '', e.participants ? `${e.participants} participants.` : ''].filter(Boolean).join(' '),
    metadata: { numericId: e.id, category: e.category || '', date: e.date || '', location: e.location || '', participants: e.participants ?? null, featured: !!e.featured },
  };
}

function forumToDoc(f) {
  return {
    id: `forum:${f.id}`, collection: 'forums', title: f.title,
    text: [`Forum : ${f.title}.`, f.description || '', f.category ? `Catégorie : ${f.category}.` : '', `${f.members || 0} membres, ${f.posts || 0} posts.`].filter(Boolean).join(' '),
    metadata: { numericId: f.id, category: f.category || '', members: f.members ?? null, posts: f.posts ?? null, trending: !!f.trending },
  };
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function main() {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const client = new MongoClient(MONGODB_URI, { serverSelectionTimeoutMS: 10000 });

  try {
    await client.connect();
    const db = client.db(); // db name comes from the URI path
    console.log(`[rag] connected to "${db.databaseName}" (read-only)`);

    const read = (name) => db.collection(name).find({}).toArray();

    const [acteurs, products, articles, evenements, forums] = await Promise.all([
      read('acteurs'),
      read('products'),
      read('articles'),
      read('evenements'),
      read('forums'),
    ]);

    // Raw dumps (verbatim) — useful for inspection / alternative ingestion.
    writeFileSync(join(OUTPUT_DIR, 'acteurs.json'), JSON.stringify(acteurs, null, 2));
    writeFileSync(join(OUTPUT_DIR, 'products.json'), JSON.stringify(products, null, 2));
    writeFileSync(join(OUTPUT_DIR, 'articles.json'), JSON.stringify(articles, null, 2));
    writeFileSync(join(OUTPUT_DIR, 'evenements.json'), JSON.stringify(evenements, null, 2));
    writeFileSync(join(OUTPUT_DIR, 'forums.json'), JSON.stringify(forums, null, 2));
    writeFileSync(join(OUTPUT_DIR, 'categories.json'), JSON.stringify(CATEGORIES, null, 2));

    // RAG documents (one summary per record).
    const docs = [
      ...acteurs.map(acteurToDoc),
      ...products.map(productToDoc),
      ...articles.map(articleToDoc),
      ...evenements.map(evenementToDoc),
      ...forums.map(forumToDoc),
    ];

    // NDJSON (one JSON object per line) — ready for embedding pipelines.
    writeFileSync(
      join(OUTPUT_DIR, 'rag-documents.ndjson'),
      docs.map((d) => JSON.stringify(d)).join('\n') + '\n'
    );

    // Human-readable Markdown corpus.
    const md = [
      '# PROTOURISME — RAG corpus',
      '',
      `Generated: ${new Date().toISOString()}`,
      '',
      ...docs.map((d) => `## ${d.title}\n\n- **id:** \`${d.id}\`\n- **collection:** ${d.collection}\n- **metadata:** \`${JSON.stringify(d.metadata)}\`\n\n${d.text}\n`),
    ].join('\n');
    writeFileSync(join(OUTPUT_DIR, 'rag-corpus.md'), md);

    console.log(
      `[rag] wrote ${docs.length} documents to rag/output/ ` +
        `(${acteurs.length} acteurs, ${products.length} products, ` +
        `${articles.length} articles, ${evenements.length} evenements, ${forums.length} forums)`
    );
    console.log('[rag] NOTE: users, newsletters, quotes, orders and contact PII are intentionally excluded.');
  } catch (err) {
    console.error('[rag] extraction failed:', err.message);
    if (/whitelist|ENOTFOUND|ETIMEDOUT|querySrv|connect/i.test(err.message)) {
      console.error('[rag] tip: ensure your IP is whitelisted in MongoDB Atlas (Network Access).');
    }
    process.exitCode = 1;
  } finally {
    await client.close();
  }
}

main();
