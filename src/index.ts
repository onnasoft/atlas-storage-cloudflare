/**
 * Atlas Storage: API HTTP para guardar documentos rastreados por Atlas.
 *
 * - D1 guarda el documento completo (URL, título, contenido, metadatos, versión y hash),
 *   sus fragmentos (chunks) y un índice FTS5 para búsqueda léxica.
 * - Workers AI (@cf/baai/bge-m3, multilingüe) genera los vectores. Cada fragmento tiene su vector
 *   (id del vector = id del fragmento); un documento sin fragmentos tiene un vector con su id.
 *   Es el único modelo del sistema: cada fila guarda el nombre del modelo que produjo su vector.
 * - Vectorize guarda los vectores y responde a la búsqueda semántica. D1 es la fuente de verdad:
 *   un vector cuya fila ya no existe en D1 nunca se devuelve.
 *
 * Todas las rutas /v1/* exigen `Authorization: Bearer <STORAGE_TOKEN>`.
 * Las escrituras son idempotentes: reenviar el mismo documento deja el mismo estado.
 */

export interface Env {
  DB: D1Database;
  VECTORS: VectorizeIndex;
  AI: Ai;
  STORAGE_TOKEN: string;
}

const EMBEDDING_MODEL = "@cf/baai/bge-m3";
const EMBEDDING_DIMENSIONS = 1024; // debe coincidir con el índice de Vectorize
const MAX_EMBED_CHARS = 4_000; // título + fragmento; el modelo admite más, pero el vector no mejora con ello
const EMBED_BATCH = 20; // textos por llamada a Workers AI
const VECTOR_BATCH = 100; // vectores por llamada a Vectorize upsert
const VECTOR_DELETE_BATCH = 500; // ids por llamada a Vectorize deleteByIds
const MAX_REINDEX_BATCH = 100;
const MAX_BODY_CHARS = 2_000_000;
const MAX_URL_LENGTH = 2048;
const MAX_TITLE_LENGTH = 500;
const MAX_CONTENT_LENGTH = 900_000;
const MAX_METADATA_LENGTH = 10_000;
const MAX_CHUNKS = 2_000;
const MAX_CHUNK_TEXT = 10_000;
const MAX_HEADING_LENGTH = 500;
const CHUNK_ROWS_PER_INSERT = 8; // 7 parámetros por fila: 56 por sentencia
const SNIPPET_CHARS = 400;
const DEFAULT_SEARCH_LIMIT = 10;
const DEFAULT_PENDING_LIMIT = 100;
const MAX_PENDING_LIMIT = 500;
const MAX_SEARCH_LIMIT = 50;
const HASH_PATTERN = /^[0-9a-f]{64}$/;
const LANGUAGE_PATTERN = /^[a-z]{2,3}$/; // subetiqueta principal de BCP 47: "es", "en", "zho"
// Con filtro de idioma, la búsqueda semántica consulta más vecinos y filtra en D1 (Vectorize no filtra sin índice de metadatos).
const LANGUAGE_FILTER_TOP_K = 50;
// Búsqueda híbrida: cuántos candidatos aporta cada lista antes de fusionarlas, y la constante k de Reciprocal Rank Fusion.
const HYBRID_CANDIDATES = 50;
const RRF_K = 60;

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    try {
      if (req.method === "GET" && url.pathname === "/health") {
        return json({ status: "ok" });
      }
      if (!url.pathname.startsWith("/v1/")) {
        return json({ error: "no encontrado" }, 404);
      }
      if (!authorized(req, env)) {
        return json({ error: "no autorizado" }, 401);
      }
      return await route(req, url, env);
    } catch (err) {
      if (err instanceof HttpError) {
        return json({ error: err.message }, err.status);
      }
      console.error("error interno", err);
      return json({ error: "error interno" }, 500);
    }
  },
} satisfies ExportedHandler<Env>;

async function route(req: Request, url: URL, env: Env): Promise<Response> {
  const path = url.pathname;

  if (path === "/v1/documents" && req.method === "PUT") {
    return putDocument(req, env);
  }
  if (path === "/v1/search" && req.method === "POST") {
    return search(req, env);
  }
  if (path === "/v1/search/lexical" && req.method === "POST") {
    return searchLexical(req, env);
  }
  if (path === "/v1/search/hybrid" && req.method === "POST") {
    return searchHybrid(req, env);
  }
  if (path === "/v1/rerank" && req.method === "POST") {
    return rerank(req, env);
  }
  if (path === "/v1/index/pending" && req.method === "GET") {
    return listPending(url, env);
  }
  if (path === "/v1/index/reindex" && req.method === "POST") {
    return reindex(req, env);
  }

  const match = /^\/v1\/documents\/([0-9a-f]{64})(\/chunks)?$/.exec(path);
  if (match) {
    const id = match[1];
    if (match[2] === "/chunks" && req.method === "GET") return getChunks(id, env);
    if (!match[2] && req.method === "GET") return getDocument(id, env);
    if (!match[2] && req.method === "DELETE") return deleteDocument(id, env);
  }

  return json({ error: "no encontrado" }, 404);
}

/**
 * PUT /v1/documents: crea o actualiza un documento identificado por su URL.
 *
 * Si `chunks` viene en el cuerpo, reemplaza los fragmentos del documento; si no viene, los deja como están.
 * Una versión menor que la guardada se rechaza con 409: un reintento viejo no pisa un contenido más nuevo.
 *
 * Vectores: solo se vectorizan los fragmentos nuevos o cambiados (y los que no tienen vector del modelo
 * actual). Los vectores de fragmentos que ya no existen se borran. Si Vectorize falla después de escribir
 * en D1, el documento queda `pending` y `reindex` completa lo que falta, porque los ids son deterministas.
 */
async function putDocument(req: Request, env: Env): Promise<Response> {
  const body = await readJSON(req);
  const url = requireURL(body.url);
  const title = optionalString(body.title, "title", MAX_TITLE_LENGTH);
  const content = requireString(body.content, "content", MAX_CONTENT_LENGTH);
  const metadata = optionalObject(body.metadata, "metadata");
  const metadataJSON = JSON.stringify(metadata);
  if (metadataJSON.length > MAX_METADATA_LENGTH) {
    throw new HttpError(400, "metadata too large");
  }
  // language es un campo propio; si falta, se usa el que venía en metadata (formato anterior).
  const language = optionalLanguage(body.language ?? metadata.language);
  const version = optionalInt(body.version, "version", 1, 1, Number.MAX_SAFE_INTEGER);
  const contentHash = optionalHash(body.content_hash, "content_hash") ?? (await sha256Hex(content));
  const duplicateOf = optionalHash(body.duplicate_of, "duplicate_of") ?? "";
  const chunks = body.chunks === undefined || body.chunks === null ? undefined : parseChunks(body.chunks);
  const id = await sha256Hex(url);
  const embeddingModel = EMBEDDING_MODEL;
  const now = new Date().toISOString();

  const stored = await env.DB.prepare(`SELECT version FROM documents WHERE id = ?`)
    .bind(id)
    .first<{ version: number }>();
  if (stored && stored.version > version) {
    throw new HttpError(409, `ya hay una versión más nueva (${stored.version})`);
  }

  const prior = chunks === undefined ? new Map<string, StoredChunk>() : await storedChunksMap(env, id);
  const units = vectorUnits({ id, title, content }, chunks ?? null);
  // Un fragmento sin cambios y con vector del modelo actual conserva su vector.
  const reusable = new Set<string>();
  for (const c of chunks ?? []) {
    const p = prior.get(c.id);
    if (p && p.heading === c.heading && p.text === c.text && p.hash === c.hash && p.embedding_model === EMBEDDING_MODEL) {
      reusable.add(c.id);
    }
  }
  const toEmbed = units.filter((u) => !reusable.has(u.vectorId));
  // Primero los vectores: si Workers AI falla, no se escribe nada.
  const vectors = await embedUnits(env, toEmbed);

  // Vectores de fragmentos que dejan de existir. Se borran antes de escribir en D1: si esa escritura falla,
  // el documento anterior se reintenta y vuelve a crear los vectores que falten.
  const newIds = new Set(units.map((u) => u.vectorId));
  const stale = chunks === undefined ? [] : [...prior.keys()].filter((cid) => !newIds.has(cid));
  await deleteVectors(env, stale);

  // Documento y fragmentos en un solo lote de D1, que se aplica completo o no se aplica.
  // El documento queda `pending` hasta que Vectorize confirme sus vectores.
  const statements: D1PreparedStatement[] = [
    env.DB.prepare(
      `INSERT INTO documents (id, url, title, content, language, metadata, version, content_hash, duplicate_of, chunk_count, embedding_model, index_state, indexed_at, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, ?, ?)
       ON CONFLICT(id) DO UPDATE SET
         index_state = 'pending',
         indexed_at = NULL,
         title = excluded.title,
         content = excluded.content,
         language = excluded.language,
         metadata = excluded.metadata,
         version = excluded.version,
         content_hash = excluded.content_hash,
         duplicate_of = excluded.duplicate_of,
         chunk_count = CASE WHEN ? = 1 THEN excluded.chunk_count ELSE documents.chunk_count END,
         embedding_model = excluded.embedding_model,
         updated_at = excluded.updated_at`,
    ).bind(
      id,
      url,
      title,
      content,
      language,
      metadataJSON,
      version,
      contentHash,
      duplicateOf,
      chunks?.length ?? 0,
      embeddingModel,
      now,
      now,
      chunks ? 1 : 0,
    ),
  ];
  if (chunks) {
    statements.push(env.DB.prepare(`DELETE FROM chunks WHERE document_id = ?`).bind(id));
    for (let i = 0; i < chunks.length; i += CHUNK_ROWS_PER_INSERT) {
      const group = chunks.slice(i, i + CHUNK_ROWS_PER_INSERT);
      const placeholders = group.map(() => "(?, ?, ?, ?, ?, ?, ?)").join(", ");
      statements.push(
        env.DB.prepare(
          `INSERT INTO chunks (id, document_id, ordinal, heading, text, hash, embedding_model) VALUES ${placeholders}`,
        ).bind(
          ...group.flatMap((c) => [c.id, id, c.ordinal, c.heading, c.text, c.hash, reusable.has(c.id) ? EMBEDDING_MODEL : ""]),
        ),
      );
    }
  }
  await env.DB.batch(statements);

  await upsertVectors(env, id, url, language, toEmbed, vectors);
  if (chunks && chunks.length > 0) {
    // El vector del documento completo de versiones anteriores ya no se usa.
    await deleteVectors(env, [id]);
  }

  // Solo se marca indexado la versión que se acaba de subir: si otra escritura llegó antes, no se toca.
  const indexedAt = new Date().toISOString();
  const confirm: D1PreparedStatement[] = [
    env.DB.prepare(
      `UPDATE documents SET index_state = 'indexed', indexed_at = ?
        WHERE id = ? AND version = ? AND content_hash = ?`,
    ).bind(indexedAt, id, version, contentHash),
  ];
  if (chunks && chunks.length > 0) {
    confirm.push(
      env.DB.prepare(
        `UPDATE chunks SET embedding_model = ?
          WHERE document_id = ? AND EXISTS (SELECT 1 FROM documents WHERE id = ? AND version = ? AND content_hash = ?)`,
      ).bind(EMBEDDING_MODEL, id, id, version, contentHash),
    );
  }
  await env.DB.batch(confirm);

  return json(
    {
      id,
      url,
      title,
      version,
      content_hash: contentHash,
      chunk_count: chunks?.length ?? null,
      vector_count: units.length,
      embedding_model: embeddingModel,
      index_state: "indexed",
      updated_at: now,
    },
    200,
  );
}

/** GET /v1/documents/:id */
async function getDocument(id: string, env: Env): Promise<Response> {
  const row = await env.DB.prepare(
    `SELECT id, url, title, content, language, metadata, version, content_hash, duplicate_of, chunk_count, embedding_model, index_state, indexed_at, created_at, updated_at
       FROM documents WHERE id = ?`,
  )
    .bind(id)
    .first<DocumentRow>();
  if (!row) {
    return json({ error: "documento no encontrado" }, 404);
  }
  return json(toDocument(row));
}

/**
 * POST /v1/index/reindex: completa los vectores pendientes y recalcula los que son de otro modelo.
 * Lee el contenido de D1 (no hace falta reenviar nada desde Atlas). Un documento con otro modelo
 * se vectoriza entero; uno solo pendiente vuelve a vectorizar únicamente los fragmentos sin vector confirmado.
 * Se llama repetidamente hasta que `remaining` sea 0. Body opcional: {limit?} (1 a 100, por defecto 50).
 */
async function reindex(req: Request, env: Env): Promise<Response> {
  const raw = await req.text();
  const body = raw.trim() === "" ? {} : await readJSON(new Request(req.url, { method: "POST", body: raw }));
  const limit = optionalInt(body.limit, "limit", 50, 1, MAX_REINDEX_BATCH);

  const { results } = await env.DB.prepare(
    `SELECT id, embedding_model FROM documents d
      WHERE embedding_model <> ? OR index_state <> 'indexed'
         OR EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id AND c.embedding_model <> ?)
      ORDER BY updated_at LIMIT ?`,
  )
    .bind(EMBEDDING_MODEL, EMBEDDING_MODEL, limit)
    .all<{ id: string; embedding_model: string }>();

  let processed = 0;
  for (const d of results) {
    await indexStored(env, d.id, d.embedding_model !== EMBEDDING_MODEL);
    processed++;
  }

  const remaining = await env.DB.prepare(
    `SELECT COUNT(*) AS n FROM documents d
      WHERE embedding_model <> ? OR index_state <> 'indexed'
         OR EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id AND c.embedding_model <> ?)`,
  )
    .bind(EMBEDDING_MODEL, EMBEDDING_MODEL)
    .first<{ n: number }>();
  return json({ model: EMBEDDING_MODEL, dimensions: EMBEDDING_DIMENSIONS, processed, remaining: remaining?.n ?? 0 });
}

/**
 * Vectoriza un documento ya guardado en D1 y marca sus fragmentos y su documento como indexados.
 * force: vuelve a vectorizar todo (cambio de modelo); si no, solo lo que no tiene vector confirmado.
 */
async function indexStored(env: Env, docId: string, force: boolean): Promise<void> {
  const doc = await env.DB.prepare(`SELECT id, url, title, content, language, content_hash FROM documents WHERE id = ?`)
    .bind(docId)
    .first<{ id: string; url: string; title: string; content: string; language: string; content_hash: string }>();
  if (!doc) return;

  const { results: stored } = await env.DB.prepare(
    `SELECT id, ordinal, heading, text, hash, embedding_model FROM chunks WHERE document_id = ? ORDER BY ordinal`,
  )
    .bind(docId)
    .all<StoredChunk>();
  const chunkLevel = stored.length > 0;
  const units = vectorUnits(doc, chunkLevel ? stored : null);
  const reusable = new Set(force ? [] : stored.filter((c) => c.embedding_model === EMBEDDING_MODEL).map((c) => c.id));
  const toEmbed = units.filter((u) => !reusable.has(u.vectorId));

  const vectors = await embedUnits(env, toEmbed);
  await upsertVectors(env, doc.id, doc.url, doc.language, toEmbed, vectors);
  if (chunkLevel) {
    await deleteVectors(env, [doc.id]);
  }

  const now = new Date().toISOString();
  const statements: D1PreparedStatement[] = [
    env.DB.prepare(
      `UPDATE documents SET embedding_model = ?, index_state = 'indexed', indexed_at = ?
        WHERE id = ? AND content_hash = ?`,
    ).bind(EMBEDDING_MODEL, now, doc.id, doc.content_hash),
  ];
  if (chunkLevel) {
    statements.push(
      env.DB.prepare(
        `UPDATE chunks SET embedding_model = ?
          WHERE document_id = ? AND EXISTS (SELECT 1 FROM documents WHERE id = ? AND content_hash = ?)`,
      ).bind(EMBEDDING_MODEL, doc.id, doc.id, doc.content_hash),
    );
  }
  await env.DB.batch(statements);
}

/**
 * GET /v1/index/pending?limit=N: documentos cuyo vector no está confirmado en Vectorize.
 * Un reintento de PUT los vuelve a indexar; `reindex` también los completa desde D1.
 */
async function listPending(url: URL, env: Env): Promise<Response> {
  const limit = optionalInt(
    url.searchParams.get("limit") === null ? undefined : Number(url.searchParams.get("limit")),
    "limit",
    DEFAULT_PENDING_LIMIT,
    1,
    MAX_PENDING_LIMIT,
  );
  const { results } = await env.DB.prepare(
    `SELECT id, url, version, content_hash, updated_at FROM documents
      WHERE index_state = 'pending' ORDER BY updated_at LIMIT ?`,
  )
    .bind(limit)
    .all<{ id: string; url: string; version: number; content_hash: string; updated_at: string }>();
  return json({ documents: results });
}

/** GET /v1/documents/:id/chunks: fragmentos en orden de aparición. */
async function getChunks(id: string, env: Env): Promise<Response> {
  const exists = await env.DB.prepare(`SELECT 1 FROM documents WHERE id = ?`).bind(id).first();
  if (!exists) {
    return json({ error: "documento no encontrado" }, 404);
  }
  const { results } = await env.DB.prepare(
    `SELECT id, ordinal, heading, text, hash FROM chunks WHERE document_id = ? ORDER BY ordinal`,
  )
    .bind(id)
    .all<ChunkRow>();
  return json({ document_id: id, chunks: results });
}

/** DELETE /v1/documents/:id: borra el documento, sus fragmentos (y su índice FTS) y todos sus vectores. */
async function deleteDocument(id: string, env: Env): Promise<Response> {
  const exists = await env.DB.prepare(`SELECT 1 FROM documents WHERE id = ?`).bind(id).first();
  if (!exists) {
    return json({ error: "documento no encontrado" }, 404);
  }
  const { results: chunkIds } = await env.DB.prepare(`SELECT id FROM chunks WHERE document_id = ?`)
    .bind(id)
    .all<{ id: string }>();
  await env.DB.batch([
    env.DB.prepare(`DELETE FROM chunks WHERE document_id = ?`).bind(id),
    env.DB.prepare(`DELETE FROM documents WHERE id = ?`).bind(id),
  ]);
  // Si esta llamada falla después de borrar en D1, los vectores huérfanos no se devuelven: su fila ya no existe.
  await deleteVectors(env, [id, ...chunkIds.map((c) => c.id)]);
  return new Response(null, { status: 204 });
}

const MAX_LEXICAL_QUERY = 500;
const MAX_LEXICAL_OFFSET = 10_000;
const SNIPPET_TOKENS = 16;

// Filtros de la búsqueda léxica, en el orden de ?1 a ?4: consulta FTS, source, prefijo de URL e idioma.
const LEXICAL_WHERE = `chunks_fts MATCH ?1
       AND (?2 IS NULL OR json_extract(d.metadata, '$.source') = ?2)
       AND (?3 IS NULL OR d.url LIKE ?3 ESCAPE '\\')
       AND (?4 IS NULL OR d.language = ?4)`;

interface LexicalRow {
  chunk_id: string;
  document_id: string;
  ordinal: number;
  heading: string;
  url: string;
  title: string;
  language: string;
  snippet: string;
  rank: number;
}

/**
 * POST /v1/search/lexical: búsqueda de texto con FTS5 y ranking BM25 sobre los fragmentos.
 *
 * Body: {query, limit?, offset?, source?, url_prefix?, language?}
 * - query: palabras (todas deben aparecer) y frases entre comillas ("caché del navegador").
 *   Los caracteres de sintaxis de FTS5 se tratan como texto, así que una consulta nunca falla por sintaxis.
 * - source: "html" o "markdown", según el documento. url_prefix: solo documentos cuya URL empieza así.
 * - language: código de idioma ("es", "en-US" → "en"); solo documentos en ese idioma.
 * - Los fragmentos destacados llevan <mark>…</mark>; el texto no viene escapado, escápalo antes de mostrarlo como HTML.
 */
async function searchLexical(req: Request, env: Env): Promise<Response> {
  const body = await readJSON(req);
  const raw = requireString(body.query, "query", MAX_LEXICAL_QUERY);
  const match = toFTSQuery(raw);
  const limit = optionalInt(body.limit, "limit", DEFAULT_SEARCH_LIMIT, 1, MAX_SEARCH_LIMIT);
  const offset = optionalInt(body.offset, "offset", 0, 0, MAX_LEXICAL_OFFSET);
  const source = body.source === undefined || body.source === null ? null : optionalSource(body.source);
  const prefix = body.url_prefix === undefined || body.url_prefix === null ? null : optionalURLPrefix(body.url_prefix);
  const likePattern = prefix === null ? null : `${prefix.replace(/[\\%_]/g, (c) => "\\" + c)}%`;
  const language = body.language === undefined || body.language === null ? null : optionalLanguage(body.language);
  const filters: LexicalFilters = [match, source, likePattern, language || null];

  const total = await env.DB.prepare(
    `SELECT COUNT(*) AS n FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
       JOIN documents d ON d.id = c.document_id WHERE ${LEXICAL_WHERE}`,
  )
    .bind(...filters)
    .first<{ n: number }>();

  const rows = await lexicalRows(env, filters, limit, offset);
  return json({
    results: rows.map(({ rank, ...hit }) => ({ ...hit, score: -rank })), // bm25 es negativo: más alto, mejor
    total: total?.n ?? 0,
    limit,
    offset,
  });
}

type LexicalFilters = [string, string | null, string | null, string | null];

async function lexicalRows(env: Env, filters: LexicalFilters, limit: number, offset: number): Promise<LexicalRow[]> {
  const { results } = await env.DB.prepare(
    `SELECT c.id AS chunk_id, c.document_id, c.ordinal, c.heading, d.url, d.title, d.language,
            snippet(chunks_fts, 1, '<mark>', '</mark>', '…', ${SNIPPET_TOKENS}) AS snippet,
            bm25(chunks_fts) AS rank
       FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
       JOIN documents d ON d.id = c.document_id
      WHERE ${LEXICAL_WHERE}
      ORDER BY rank, c.document_id, c.ordinal
      LIMIT ?5 OFFSET ?6`,
  )
    .bind(...filters, limit, offset)
    .all<LexicalRow>();
  return results;
}

/**
 * Convierte la consulta del usuario en una expresión FTS5 segura: cada palabra y cada frase entre
 * comillas se citan, y las comillas internas se quitan. Las palabras se combinan con AND.
 */
export function toFTSQuery(raw: string): string {
  const terms: string[] = [];
  for (const m of raw.matchAll(/"([^"]*)"|(\S+)/g)) {
    const text = (m[1] ?? m[2] ?? "").replace(/"/g, " ").trim();
    if (text !== "") terms.push(`"${text}"`);
  }
  if (terms.length === 0) {
    throw new HttpError(400, "query no puede estar vacía");
  }
  return terms.join(" ");
}

function optionalSource(v: unknown): string {
  if (v !== "html" && v !== "markdown") {
    throw new HttpError(400, `source debe ser "html" o "markdown"`);
  }
  return v;
}

/** Normaliza un idioma a su subetiqueta principal en minúsculas. Vacío o ausente devuelve "". */
function optionalLanguage(v: unknown): string {
  if (v === undefined || v === null || v === "") return "";
  if (typeof v !== "string") {
    throw new HttpError(400, "language must be a language code such as \"es\" or \"en-US\"");
  }
  const primary = v.trim().split(/[-_]/)[0].toLowerCase();
  if (!LANGUAGE_PATTERN.test(primary)) {
    throw new HttpError(400, "language must be a language code such as \"es\" or \"en-US\"");
  }
  return primary;
}

function optionalURLPrefix(v: unknown): string {
  if (typeof v !== "string" || v.length > MAX_URL_LENGTH || !/^https?:\/\//.test(v)) {
    throw new HttpError(400, "url_prefix debe ser una URL http o https");
  }
  return v;
}

/** Un resultado de búsqueda a nivel de fragmento. Si el vector es del documento completo, chunk_id es "". */
interface Hit {
  key: string; // identidad para fusionar: el id del fragmento, o el del documento
  document_id: string;
  chunk_id: string;
  ordinal: number;
  heading: string;
  url: string;
  title: string;
  language: string;
  snippet: string;
}

const RERANK_MODEL = "@cf/baai/bge-reranker-base";
const MAX_RERANK_PASSAGES = 50;
const MAX_RERANK_TEXT = 4_000;

/**
 * POST /v1/rerank: puntúa textos contra una consulta con un modelo reranker (cross-encoder).
 * Body: {query, passages: [{id, text}]}. Devuelve {scores: [{id, score}]} con score en (0, 1), de mayor a menor.
 * El modelo devuelve logits; se pasan por sigmoid para que los umbrales de quien llama no dependan del modelo.
 */
async function rerank(req: Request, env: Env): Promise<Response> {
  const body = await readJSON(req);
  const query = requireString(body.query, "query", 1_000).trim();
  if (!Array.isArray(body.passages) || body.passages.length === 0) {
    throw new HttpError(400, "passages es obligatorio");
  }
  if (body.passages.length > MAX_RERANK_PASSAGES) {
    throw new HttpError(400, `passages supera ${MAX_RERANK_PASSAGES} elementos`);
  }
  const passages = body.passages.map((p: unknown, i: number) => {
    if (typeof p !== "object" || p === null) throw new HttpError(400, `passages[${i}] debe ser un objeto`);
    const { id, text } = p as Record<string, unknown>;
    return {
      id: requireString(id, `passages[${i}].id`, 200),
      text: requireString(text, `passages[${i}].text`, MAX_RERANK_TEXT),
    };
  });

  // The generated Ai types predate this model, so the model name is checked here instead of by the compiler.
  const ai = env.AI as unknown as { run(model: string, input: unknown): Promise<unknown> };
  const out = (await ai.run(RERANK_MODEL, {
    query,
    contexts: passages.map((p) => ({ text: p.text })),
  })) as { response?: { id: number; score: number }[] };
  const ranked = out.response;
  if (!ranked || ranked.length !== passages.length) {
    throw new Error("Workers AI no devolvió una puntuación por texto");
  }
  const scores = ranked.map((r) => {
    const passage = passages[r.id];
    if (!passage) throw new Error("Workers AI devolvió un índice fuera de rango");
    return { id: passage.id, score: 1 / (1 + Math.exp(-r.score)) };
  });
  scores.sort((a, b) => b.score - a.score);
  return json({ scores });
}

/**
 * POST /v1/search: búsqueda semántica. Body: {query, limit?, language?}. La consulta se vectoriza con el mismo modelo.
 * Devuelve fragmentos (o documentos sin fragmentos) en orden de similitud. Con language, solo de ese idioma;
 * puede devolver menos de limit si hay pocos.
 */
async function search(req: Request, env: Env): Promise<Response> {
  const body = await readJSON(req);
  const query = requireString(body.query, "query", 1_000).trim();
  if (query === "") {
    throw new HttpError(400, "query no puede estar vacía");
  }
  const limit = optionalInt(body.limit, "limit", DEFAULT_SEARCH_LIMIT, 1, MAX_SEARCH_LIMIT);
  const language = optionalLanguage(body.language);
  const [vector] = await embedMany(env, [query]);

  const hits = await semanticHits(env, vector, language ? LANGUAGE_FILTER_TOP_K : limit, language);
  return json({ results: hits.slice(0, limit).map(toResult) });
}

/**
 * POST /v1/search/hybrid: combina la búsqueda léxica (BM25) y la semántica (vectores) con
 * Reciprocal Rank Fusion: cada resultado suma 1 / (RRF_K + posición) en cada lista donde aparece.
 *
 * Body: {query, limit?, language?}.
 * - score: la suma normalizada entre 0 y 1; 1 solo si es primero en ambas listas.
 * - Desempate: mejor posición léxica, luego mejor posición semántica, luego id del fragmento (orden fijo).
 * - snippet: el destacado léxico si el fragmento salió en la búsqueda léxica; si no, el texto del fragmento.
 * - sources: "lexical", "semantic" o ambas, según en qué listas apareció.
 */
async function searchHybrid(req: Request, env: Env): Promise<Response> {
  const body = await readJSON(req);
  const raw = requireString(body.query, "query", MAX_LEXICAL_QUERY);
  const match = toFTSQuery(raw);
  const limit = optionalInt(body.limit, "limit", DEFAULT_SEARCH_LIMIT, 1, MAX_SEARCH_LIMIT);
  const language = optionalLanguage(body.language);
  const plain = raw.replace(/"/g, " ").trim();
  if (plain === "") {
    throw new HttpError(400, "query no puede estar vacía");
  }

  const [vector] = await embedMany(env, [plain]);
  const [lexRows, semantic] = await Promise.all([
    lexicalRows(env, [match, null, null, language || null], HYBRID_CANDIDATES, 0),
    semanticHits(env, vector, HYBRID_CANDIDATES, language),
  ]);
  const lexical = lexRows.map((r) => ({
    key: r.chunk_id,
    document_id: r.document_id,
    chunk_id: r.chunk_id,
    ordinal: r.ordinal,
    heading: r.heading,
    url: r.url,
    title: r.title,
    language: r.language,
    snippet: r.snippet,
  }));
  return json({ results: fuseHits(lexical, semantic).slice(0, limit) });
}

/** Fusiona dos listas ordenadas con Reciprocal Rank Fusion y devuelve los resultados con score normalizado. */
export function fuseHits(
  lexical: Hit[],
  semantic: Hit[],
): (ReturnType<typeof toResult> & { sources: string[] })[] {
  const entries = new Map<string, { hit: Hit; score: number; lex: number; sem: number }>();
  const add = (list: Hit[], source: "lexical" | "semantic") => {
    list.forEach((hit, position) => {
      const e = entries.get(hit.key) ?? { hit, score: 0, lex: Infinity, sem: Infinity };
      e.score += 1 / (RRF_K + position + 1);
      if (source === "lexical") {
        e.lex = position;
        e.hit = hit; // el registro léxico trae el destacado
      } else {
        e.sem = position;
        if (e.lex === Infinity) e.hit = hit;
      }
      entries.set(hit.key, e);
    });
  };
  add(lexical, "lexical");
  add(semantic, "semantic");

  const maxScore = 2 / (RRF_K + 1); // primero en las dos listas
  return [...entries.values()]
    .sort(
      (a, b) =>
        b.score - a.score ||
        a.lex - b.lex ||
        a.sem - b.sem ||
        (a.hit.key < b.hit.key ? -1 : a.hit.key > b.hit.key ? 1 : 0),
    )
    .map((e) => ({
      ...toResult({ ...e.hit, score: e.score / maxScore }),
      sources: [e.lex !== Infinity ? "lexical" : "", e.sem !== Infinity ? "semantic" : ""].filter((s) => s !== ""),
    }));
}

function toResult(h: Hit & { score: number }) {
  return {
    id: h.document_id,
    chunk_id: h.chunk_id,
    ordinal: h.ordinal,
    heading: h.heading,
    url: h.url,
    title: h.title,
    language: h.language,
    snippet: h.snippet,
    score: h.score,
  };
}

/**
 * Consulta Vectorize y resuelve cada vector a su fila en D1 en el mismo orden. Un vector cuya fila ya
 * no existe se descarta. Con language, solo devuelve resultados de ese idioma.
 */
async function semanticHits(env: Env, vector: number[], topK: number, language: string): Promise<(Hit & { score: number })[]> {
  const matches = await env.VECTORS.query(vector, { topK });
  if (matches.matches.length === 0) return [];

  const ids = matches.matches.map((m) => m.id);
  const placeholders = ids.map(() => "?").join(", ");
  const { results: chunkRows } = await env.DB.prepare(
    `SELECT c.id AS chunk_id, c.document_id, c.ordinal, c.heading, d.url, d.title, d.language,
            substr(c.text, 1, ${SNIPPET_CHARS}) AS snippet
       FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id IN (${placeholders})`,
  )
    .bind(...ids)
    .all<Omit<Hit, "key">>();
  const { results: docRows } = await env.DB.prepare(
    `SELECT id AS document_id, url, title, language, substr(content, 1, ${SNIPPET_CHARS}) AS snippet
       FROM documents WHERE id IN (${placeholders})`,
  )
    .bind(...ids)
    .all<{ document_id: string; url: string; title: string; language: string; snippet: string }>();

  const byChunk = new Map(chunkRows.map((r) => [r.chunk_id, r]));
  const byDoc = new Map(docRows.map((r) => [r.document_id, r]));
  return matches.matches.flatMap((m) => {
    const c = byChunk.get(m.id);
    const d = c ? undefined : byDoc.get(m.id);
    const row = c ?? (d ? { ...d, chunk_id: "", ordinal: -1, heading: "" } : undefined);
    if (!row || (language && row.language !== language)) return [];
    return [{ ...row, key: row.chunk_id || row.document_id, score: m.score }];
  });
}

// ---------- Vectores ----------

interface StoredChunk extends ChunkRow {
  embedding_model: string;
}

/** Algo que se vectoriza: un fragmento, o el documento completo si no tiene fragmentos. */
interface VectorUnit {
  vectorId: string; // id en Vectorize
  chunkId: string; // "" si el vector es del documento completo
  ordinal: number;
  text: string; // lo que se vectoriza: título y fragmento, o título y contenido
}

/**
 * Unidades a vectorizar. Con fragmentos, cada fragmento tiene su vector (con el título como contexto).
 * Sin fragmentos, el documento completo tiene un vector cuyo id es el del documento.
 */
function vectorUnits(
  doc: { id: string; title: string; content: string },
  chunks: ChunkRow[] | null,
): VectorUnit[] {
  if (chunks && chunks.length > 0) {
    return chunks.map((c) => ({
      vectorId: c.id,
      chunkId: c.id,
      ordinal: c.ordinal,
      text: [doc.title, c.heading, c.text].filter((s) => s !== "").join("\n"),
    }));
  }
  return [{ vectorId: doc.id, chunkId: "", ordinal: -1, text: `${doc.title}\n${doc.content}` }];
}

async function storedChunksMap(env: Env, docId: string): Promise<Map<string, StoredChunk>> {
  const { results } = await env.DB.prepare(
    `SELECT id, ordinal, heading, text, hash, embedding_model FROM chunks WHERE document_id = ?`,
  )
    .bind(docId)
    .all<StoredChunk>();
  return new Map(results.map((c) => [c.id, c]));
}

/** Vectores de las unidades indicadas, en lotes de EMBED_BATCH. Indexados por id de vector. */
async function embedUnits(env: Env, units: VectorUnit[]): Promise<Map<string, number[]>> {
  const out = new Map<string, number[]>();
  for (let i = 0; i < units.length; i += EMBED_BATCH) {
    const group = units.slice(i, i + EMBED_BATCH);
    const vectors = await embedMany(
      env,
      group.map((u) => u.text),
    );
    group.forEach((u, j) => out.set(u.vectorId, vectors[j]));
  }
  return out;
}

async function upsertVectors(
  env: Env,
  docId: string,
  url: string,
  language: string,
  units: VectorUnit[],
  vectors: Map<string, number[]>,
): Promise<void> {
  const records = units.map((u) => ({
    id: u.vectorId,
    values: vectors.get(u.vectorId) as number[],
    metadata: { document_id: docId, chunk_id: u.chunkId, ordinal: u.ordinal, url, language, model: EMBEDDING_MODEL },
  }));
  for (let i = 0; i < records.length; i += VECTOR_BATCH) {
    await env.VECTORS.upsert(records.slice(i, i + VECTOR_BATCH));
  }
}

async function deleteVectors(env: Env, ids: string[]): Promise<void> {
  const unique = [...new Set(ids)];
  for (let i = 0; i < unique.length; i += VECTOR_DELETE_BATCH) {
    await env.VECTORS.deleteByIds(unique.slice(i, i + VECTOR_DELETE_BATCH));
  }
}

/** Vectores de varios textos con el modelo fijo. Cada vector debe tener EMBEDDING_DIMENSIONS valores. */
async function embedMany(env: Env, texts: string[]): Promise<number[][]> {
  const out = (await env.AI.run(EMBEDDING_MODEL, {
    text: texts.map((t) => t.slice(0, MAX_EMBED_CHARS)),
  })) as unknown as { data?: number[][] };
  const vectors = out.data;
  if (!vectors || vectors.length !== texts.length) {
    throw new Error("Workers AI no devolvió un vector por texto");
  }
  for (const v of vectors) {
    if (v.length !== EMBEDDING_DIMENSIONS) {
      throw new Error(`Workers AI devolvió ${v.length} dimensiones; el índice espera ${EMBEDDING_DIMENSIONS}`);
    }
  }
  return vectors;
}

// ---------- Autenticación ----------

function authorized(req: Request, env: Env): boolean {
  if (!env.STORAGE_TOKEN) return false; // sin token configurado, todo queda cerrado
  const header = req.headers.get("Authorization") ?? "";
  return safeEqual(header, `Bearer ${env.STORAGE_TOKEN}`);
}

/** Comparación en tiempo constante para tokens de longitud conocida. */
function safeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

// ---------- Utilidades ----------

interface DocumentRow {
  id: string;
  url: string;
  title: string;
  content: string;
  language: string;
  metadata: string;
  version: number;
  content_hash: string;
  duplicate_of: string;
  chunk_count: number;
  embedding_model: string;
  index_state: string;
  indexed_at: string | null;
  created_at: string;
  updated_at: string;
}

interface ChunkRow {
  id: string;
  ordinal: number;
  heading: string;
  text: string;
  hash: string;
}

type ChunkInput = ChunkRow;

function toDocument(row: DocumentRow) {
  return {
    id: row.id,
    url: row.url,
    title: row.title,
    content: row.content,
    language: row.language,
    metadata: JSON.parse(row.metadata) as Record<string, unknown>,
    version: row.version,
    content_hash: row.content_hash,
    duplicate_of: row.duplicate_of,
    chunk_count: row.chunk_count,
    embedding_model: row.embedding_model,
    index_state: row.index_state,
    indexed_at: row.indexed_at,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

/** Valida los fragmentos. Deben venir en orden: ordinal 0, 1, 2… sin huecos ni repetidos. */
function parseChunks(v: unknown): ChunkInput[] {
  if (!Array.isArray(v)) {
    throw new HttpError(400, "chunks debe ser una lista");
  }
  if (v.length > MAX_CHUNKS) {
    throw new HttpError(400, `chunks supera ${MAX_CHUNKS} fragmentos`);
  }
  return v.map((raw, i) => {
    const field = (name: string) => `chunks[${i}].${name}`;
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
      throw new HttpError(400, `chunks[${i}] debe ser un objeto`);
    }
    const c = raw as Record<string, unknown>;
    if (typeof c.id !== "string" || !HASH_PATTERN.test(c.id)) {
      throw new HttpError(400, `${field("id")} debe ser un SHA-256 en hexadecimal`);
    }
    if (typeof c.hash !== "string" || !HASH_PATTERN.test(c.hash)) {
      throw new HttpError(400, `${field("hash")} debe ser un SHA-256 en hexadecimal`);
    }
    const ordinal = optionalInt(c.ordinal, field("ordinal"), -1, 0, MAX_CHUNKS - 1);
    if (ordinal !== i) {
      throw new HttpError(400, `${field("ordinal")} debe ser ${i}: los fragmentos van en orden sin huecos`);
    }
    return {
      id: c.id,
      ordinal,
      heading: optionalString(c.heading, field("heading"), MAX_HEADING_LENGTH),
      text: requireString(c.text, field("text"), MAX_CHUNK_TEXT),
      hash: c.hash,
    };
  });
}

async function readJSON(req: Request): Promise<Record<string, unknown>> {
  const text = await req.text();
  if (text.length > MAX_BODY_CHARS) {
    throw new HttpError(413, "cuerpo demasiado grande");
  }
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new HttpError(400, "JSON inválido");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new HttpError(400, "se esperaba un objeto JSON");
  }
  return value as Record<string, unknown>;
}

function requireString(v: unknown, field: string, max: number): string {
  if (typeof v !== "string" || v === "") {
    throw new HttpError(400, `${field} es obligatorio`);
  }
  if (v.length > max) {
    throw new HttpError(400, `${field} supera ${max} caracteres`);
  }
  return v;
}

function optionalString(v: unknown, field: string, max: number): string {
  if (v === undefined || v === null) return "";
  if (typeof v !== "string") {
    throw new HttpError(400, `${field} debe ser texto`);
  }
  if (v.length > max) {
    throw new HttpError(400, `${field} supera ${max} caracteres`);
  }
  return v;
}

function optionalHash(v: unknown, field: string): string | undefined {
  if (v === undefined || v === null || v === "") return undefined;
  if (typeof v !== "string" || !HASH_PATTERN.test(v)) {
    throw new HttpError(400, `${field} debe ser un SHA-256 en hexadecimal`);
  }
  return v;
}

function optionalObject(v: unknown, field: string): Record<string, unknown> {
  if (v === undefined || v === null) return {};
  if (typeof v !== "object" || Array.isArray(v)) {
    throw new HttpError(400, `${field} debe ser un objeto`);
  }
  return v as Record<string, unknown>;
}

function optionalInt(v: unknown, field: string, fallback: number, min: number, max: number): number {
  if (v === undefined || v === null) {
    if (fallback < min) throw new HttpError(400, `${field} es obligatorio`);
    return fallback;
  }
  if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) {
    throw new HttpError(400, `${field} debe ser un entero entre ${min} y ${max}`);
  }
  return v;
}

function requireURL(v: unknown): string {
  const raw = requireString(v, "url", MAX_URL_LENGTH);
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    throw new HttpError(400, "url no es válida");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new HttpError(400, "url debe ser http o https");
  }
  return raw;
}

async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}
