import { env } from "cloudflare:test";
import { describe, expect, it, beforeEach } from "vitest";
import worker, { fuseHits } from "../src/index";

const TOKEN = "token-de-prueba";
const HASH = (c: string) => c.repeat(64).slice(0, 64); // 64 caracteres hexadecimales válidos

// Doble de Vectorize: registra lo que se le pide y devuelve resultados fijos en las búsquedas.
const vectorCalls: { upsert: any[]; deleted: string[][]; queries: { vector: number[]; topK: number }[] } = {
  upsert: [],
  deleted: [],
  queries: [],
};
let proximos: { id: string; score: number }[] = [];
let vectorizeCae = false; // simula un fallo de Vectorize después de escribir en D1
const fakeVectors = {
  upsert: async (v: any[]) => {
    if (vectorizeCae) throw new Error("Vectorize no disponible");
    vectorCalls.upsert.push(v);
    return { count: v.length };
  },
  deleteByIds: async (ids: string[]) => {
    vectorCalls.deleted.push(ids);
    return { count: ids.length };
  },
  query: async (vector: number[], opts: { topK: number }) => {
    vectorCalls.queries.push({ vector, topK: opts.topK });
    return { matches: proximos };
  },
} as unknown as VectorizeIndex;

// Doble de Workers AI: vector determinista de 1024 dimensiones por texto. Registra las llamadas.
const aiCalls: string[][] = [];
let dimensionesAI = 1024;
const fakeAI = {
  run: async (_model: string, input: { text: string[] }) => {
    aiCalls.push(input.text);
    return {
      data: input.text.map((t) => Array.from({ length: dimensionesAI }, (_, i) => ((i + t.length) % 7) / 7)),
    };
  },
} as unknown as Ai;

const testEnv = () => ({ ...env, AI: fakeAI, VECTORS: fakeVectors, STORAGE_TOKEN: TOKEN });

const MODELO = "@cf/baai/bge-m3";

async function call(method: string, path: string, body?: unknown, token = TOKEN): Promise<Response> {
  const headers: Record<string, string> = { Authorization: `Bearer ${token}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  return worker.fetch(
    new Request(`https://storage.test${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
    testEnv(),
  );
}

/** Fragmentos como los produce Atlas: ordinal consecutivo y id derivado del documento y la posición. */
function fragmentos(textos: string[], heading = "", docKey = ""): { id: string; ordinal: number; heading: string; text: string; hash: string }[] {
  return textos.map((text, ordinal) => ({
    id: sha(`${docKey}|${text}#${ordinal}`),
    ordinal,
    heading,
    text,
    hash: sha(text),
  }));
}

/** SHA-256 hexadecimal de la URL, igual que el identificador de documento del Worker. */
async function urlId(url: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(url));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function sha(s: string): string {
  // Solo para pruebas: un hash estable de 64 caracteres hexadecimales.
  let h = 0x811c9dc5;
  let out = "";
  for (let round = 0; round < 8; round++) {
    for (const ch of s + round) {
      h ^= ch.charCodeAt(0);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    out += h.toString(16).padStart(8, "0");
  }
  return out;
}

const docBase = {
  url: "https://docs.example.com/guia",
  title: "Guía",
  content: "Texto completo de la guía.",
  metadata: { source: "html" },
  content_hash: HASH("a"),
};

beforeEach(async () => {
  vectorCalls.upsert.length = 0;
  vectorCalls.deleted.length = 0;
  vectorCalls.queries.length = 0;
  proximos = [];
  vectorizeCae = false;
  aiCalls.length = 0;
  dimensionesAI = 1024;
  await env.DB.exec("DELETE FROM chunks; DELETE FROM documents;");
});

describe("autenticación y rutas", () => {
  it("rechaza peticiones sin token válido", async () => {
    const res = await call("GET", "/v1/documents/" + HASH("b"), undefined, "otro");
    expect(res.status).toBe(401);
  });

  it("health no requiere token", async () => {
    const res = await worker.fetch(new Request("https://storage.test/health"), testEnv());
    expect(res.status).toBe(200);
  });
});

describe("documentos y fragmentos", () => {
  it("guarda el documento con su versión, hash y fragmentos en orden", async () => {
    const chunks = fragmentos(["Primer párrafo.", "Segundo párrafo."], "Intro");
    const put = await call("PUT", "/v1/documents", { ...docBase, version: 1, chunks });
    expect(put.status).toBe(200);
    const body = (await put.json()) as { id: string; version: number; chunk_count: number };
    expect(body.version).toBe(1);
    expect(body.chunk_count).toBe(2);

    const doc = (await (await call("GET", `/v1/documents/${body.id}`)).json()) as Record<string, unknown>;
    expect(doc).toMatchObject({ version: 1, content_hash: HASH("a"), duplicate_of: "", chunk_count: 2 });

    const list = (await (await call("GET", `/v1/documents/${body.id}/chunks`)).json()) as {
      chunks: { ordinal: number; text: string }[];
    };
    expect(list.chunks.map((c) => c.text)).toEqual(["Primer párrafo.", "Segundo párrafo."]);
    expect(vectorCalls.upsert).toHaveLength(1);
  });

  it("reenviar el mismo documento es idempotente", async () => {
    const payload = { ...docBase, chunks: fragmentos(["uno", "dos", "tres"]) };
    const first = (await (await call("PUT", "/v1/documents", payload)).json()) as { id: string };
    await call("PUT", "/v1/documents", payload);
    await call("PUT", "/v1/documents", payload);

    const count = await env.DB.prepare("SELECT COUNT(*) AS n FROM chunks WHERE document_id = ?").bind(first.id).first<{ n: number }>();
    const docs = await env.DB.prepare("SELECT COUNT(*) AS n FROM documents").first<{ n: number }>();
    expect(count?.n).toBe(3);
    expect(docs?.n).toBe(1);
  });

  it("una versión nueva reemplaza los fragmentos y el índice FTS", async () => {
    const v1 = { ...docBase, version: 1, chunks: fragmentos(["archivo antiguo con manzanas", "otra cosa"]) };
    const id = ((await (await call("PUT", "/v1/documents", v1)).json()) as { id: string }).id;

    const v2 = { ...docBase, version: 2, content_hash: HASH("b"), chunks: fragmentos(["contenido nuevo con peras"]) };
    const res = await call("PUT", "/v1/documents", v2);
    expect(res.status).toBe(200);

    const chunks = (await (await call("GET", `/v1/documents/${id}/chunks`)).json()) as { chunks: { text: string }[] };
    expect(chunks.chunks.map((c) => c.text)).toEqual(["contenido nuevo con peras"]);

    const viejo = await env.DB.prepare(`SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?`).bind("manzanas").all();
    const nuevo = await env.DB.prepare(`SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?`).bind("peras").all();
    expect(viejo.results).toHaveLength(0);
    expect(nuevo.results).toHaveLength(1);
  });

  it("rechaza una versión anterior a la guardada con 409", async () => {
    await call("PUT", "/v1/documents", { ...docBase, version: 3, chunks: fragmentos(["nuevo"]) });
    const res = await call("PUT", "/v1/documents", { ...docBase, version: 2, content_hash: HASH("c"), chunks: fragmentos(["viejo"]) });
    expect(res.status).toBe(409);
  });

  it("sin el campo chunks conserva los fragmentos existentes", async () => {
    const id = ((await (await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["uno", "dos"]) })).json()) as { id: string }).id;
    await call("PUT", "/v1/documents", { ...docBase, title: "Nuevo título", version: 2 });

    const chunks = (await (await call("GET", `/v1/documents/${id}/chunks`)).json()) as { chunks: unknown[] };
    expect(chunks.chunks).toHaveLength(2);
    const doc = (await (await call("GET", `/v1/documents/${id}`)).json()) as { title: string; chunk_count: number };
    expect(doc.title).toBe("Nuevo título");
    expect(doc.chunk_count).toBe(2);
  });

  it("valida los fragmentos: orden, hashes y tamaño", async () => {
    const saltado = fragmentos(["a", "b"]);
    saltado[1].ordinal = 5;
    expect((await call("PUT", "/v1/documents", { ...docBase, chunks: saltado })).status).toBe(400);

    const idMalo = fragmentos(["a"]);
    idMalo[0].id = "no-es-hash";
    expect((await call("PUT", "/v1/documents", { ...docBase, chunks: idMalo })).status).toBe(400);

    const vacio = fragmentos([""]);
    expect((await call("PUT", "/v1/documents", { ...docBase, chunks: vacio })).status).toBe(400);
  });

  it("borra el documento, sus fragmentos, su índice FTS y su vector", async () => {
    const id = ((await (await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["borrable palabra"]) })).json()) as { id: string }).id;

    const borrado = await call("DELETE", `/v1/documents/${id}`);
    expect(borrado.status).toBe(204);
    expect((await call("GET", `/v1/documents/${id}`)).status).toBe(404);
    expect((await call("GET", `/v1/documents/${id}/chunks`)).status).toBe(404);
    expect(vectorCalls.deleted.at(-1)).toEqual([id, fragmentos(["borrable palabra"])[0].id]);

    const fts = await env.DB.prepare(`SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?`).bind("borrable").all();
    expect(fts.results).toHaveLength(0);

    expect((await call("DELETE", `/v1/documents/${id}`)).status).toBe(404);
  });
});

describe("índice FTS5", () => {
  it("encuentra palabras sin importar acentos", async () => {
    await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["La caché del navegador"]) });
    const res = await env.DB.prepare(`SELECT text FROM chunks WHERE rowid IN (SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?)`)
      .bind("cache")
      .all<{ text: string }>();
    expect(res.results.map((r) => r.text)).toEqual(["La caché del navegador"]);
  });
});

describe("embeddings generados por el servicio", () => {
  it("guarda el modelo que generó el vector y lo usa en Vectorize", async () => {
    const put = await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["uno"]) });
    const body = (await put.json()) as { id: string; embedding_model: string };
    expect(body.embedding_model).toBe(MODELO);
    const doc = (await (await call("GET", `/v1/documents/${body.id}`)).json()) as { embedding_model: string };
    expect(doc.embedding_model).toBe(MODELO);
    expect(vectorCalls.upsert[0][0].values).toHaveLength(1024);
    const fragmento = fragmentos(["uno"])[0].id;
    expect(vectorCalls.upsert[0][0].id).toBe(fragmento);
    expect(vectorCalls.upsert[0][0].metadata).toEqual({
      document_id: body.id,
      chunk_id: fragmento,
      ordinal: 0,
      url: docBase.url,
      language: "",
      model: MODELO,
    });
  });

  it("cada fragmento se vectoriza con el título y su encabezado como contexto", async () => {
    await call("PUT", "/v1/documents", { ...docBase, title: "Título", content: "Cuerpo", chunks: fragmentos(["x"], "Sección") });
    expect(aiCalls[0]).toEqual(["Título\nSección\nx"]);
  });

  it("sin fragmentos, el documento completo tiene un solo vector con su título y contenido", async () => {
    await call("PUT", "/v1/documents", { ...docBase, title: "Título", content: "Cuerpo" });
    expect(aiCalls[0]).toEqual(["Título\nCuerpo"]);
    expect(vectorCalls.upsert[0][0].id).toBe(await urlId(docBase.url));
  });

  it("si el modelo devuelve otra dimensión, no se escribe nada", async () => {
    dimensionesAI = 768;
    const res = await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["x"]) });
    expect(res.status).toBe(500);
    const count = await env.DB.prepare("SELECT COUNT(*) AS n FROM documents").first<{ n: number }>();
    expect(count?.n).toBe(0);
  });

  it("la búsqueda vectoriza la consulta y devuelve documentos en orden de relevancia", async () => {
    const a = (await (await call("PUT", "/v1/documents", { ...docBase, url: "https://a.org/1", chunks: fragmentos(["a"]) })).json()) as { id: string };
    const b = (await (await call("PUT", "/v1/documents", { ...docBase, url: "https://b.org/2", chunks: fragmentos(["b"]) })).json()) as { id: string };
    proximos = [
      { id: b.id, score: 0.9 },
      { id: a.id, score: 0.5 },
    ];

    const res = await call("POST", "/v1/search", { query: "consulta de prueba", limit: 5 });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { results: { url: string; score: number }[] };
    expect(body.results.map((r) => r.url)).toEqual(["https://b.org/2", "https://a.org/1"]);
    expect(vectorCalls.queries[0].topK).toBe(5);
    expect(vectorCalls.queries[0].vector).toHaveLength(1024);
    expect(aiCalls.at(-1)).toEqual(["consulta de prueba"]);
  });

  it("la búsqueda valida la consulta", async () => {
    expect((await call("POST", "/v1/search", { query: "   " })).status).toBe(400);
    expect((await call("POST", "/v1/search", { limit: 3 })).status).toBe(400);
  });

  it("reindex vuelve a calcular los documentos con otro modelo y los marca indexados", async () => {
    await call("PUT", "/v1/documents", { ...docBase, url: "https://r.org/1", chunks: fragmentos(["uno"]) });
    await call("PUT", "/v1/documents", { ...docBase, url: "https://r.org/2", chunks: fragmentos(["dos"]) });
    await env.DB.exec("UPDATE documents SET embedding_model = 'bge-base-en-v1.5'");
    vectorCalls.upsert.length = 0;

    const primera = await call("POST", "/v1/index/reindex", { limit: 1 });
    expect(primera.status).toBe(200);
    expect(await primera.json()).toMatchObject({ model: MODELO, dimensions: 1024, processed: 1, remaining: 1 });

    const segunda = (await (await call("POST", "/v1/index/reindex", {})).json()) as { processed: number; remaining: number };
    expect(segunda).toMatchObject({ processed: 1, remaining: 0 });

    const sin = await env.DB.prepare("SELECT COUNT(*) AS n FROM documents WHERE embedding_model <> ?").bind(MODELO).first<{ n: number }>();
    expect(sin?.n).toBe(0);
    const pendientes = await env.DB.prepare("SELECT COUNT(*) AS n FROM documents WHERE index_state <> 'indexed'").first<{ n: number }>();
    expect(pendientes?.n).toBe(0);
    expect(vectorCalls.upsert.flat()).toHaveLength(2);
  });

  it("reindex sin cuerpo usa el tamaño de lote por defecto", async () => {
    await call("PUT", "/v1/documents", { ...docBase, chunks: fragmentos(["uno"]) });
    await env.DB.exec("UPDATE documents SET embedding_model = 'viejo'");
    const res = await worker.fetch(
      new Request("https://storage.test/v1/index/reindex", { method: "POST", headers: { Authorization: `Bearer ${TOKEN}` } }),
      testEnv(),
    );
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({ processed: 1, remaining: 0 });
  });
});

// ---------- Búsqueda léxica (fase 5) ----------

async function guardar(url: string, textos: string[], metadata: Record<string, unknown> = { source: "html" }, title = ""): Promise<string> {
  const res = await call("PUT", "/v1/documents", {
    ...docBase,
    url,
    title,
    content: textos.join("\n\n"),
    metadata,
    chunks: fragmentos(textos, "", url),
  });
  expect(res.status).toBe(200);
  return ((await res.json()) as { id: string }).id;
}

async function buscar(body: Record<string, unknown>) {
  const res = await call("POST", "/v1/search/lexical", body);
  expect(res.status, JSON.stringify(body)).toBe(200);
  return (await res.json()) as {
    results: { url: string; snippet: string; score: number; heading: string }[];
    total: number;
    limit: number;
    offset: number;
  };
}

describe("búsqueda léxica", () => {
  it("encuentra palabras y devuelve el fragmento destacado", async () => {
    await guardar("https://lex.org/cache", ["La caché del navegador guarda recursos."], { source: "html" }, "Caché");
    const r = await buscar({ query: "navegador" });
    expect(r.total).toBe(1);
    expect(r.results[0].url).toBe("https://lex.org/cache");
    expect(r.results[0].snippet).toContain("<mark>navegador</mark>");
  });

  it("las palabras sin acento encuentran las que llevan acento", async () => {
    await guardar("https://lex.org/acentos", ["Diseño de la arquitectura"]);
    expect((await buscar({ query: "diseno" })).total).toBe(1);
  });

  it("las frases entre comillas exigen la secuencia exacta", async () => {
    await guardar("https://lex.org/frase", ["el navegador guarda la caché del sitio"]);
    await guardar("https://lex.org/separadas", ["la caché es lenta y el navegador la omite"]);
    const r = await buscar({ query: '"caché del sitio"' });
    expect(r.results.map((x) => x.url)).toEqual(["https://lex.org/frase"]);
    expect((await buscar({ query: "caché navegador" })).total).toBe(2); // sin comillas: las dos palabras, en cualquier orden
  });

  it("BM25: el fragmento con más apariciones y menos texto sube en el ranking", async () => {
    await guardar("https://lex.org/poco", ["un texto largo sobre muchas cosas distintas, donde aparece el término rareza una vez y todo lo demás rellena el fragmento"]);
    await guardar("https://lex.org/mucho", ["rareza, rareza y más rareza: este fragmento trata solo de rareza"]);
    const r = await buscar({ query: "rareza" });
    expect(r.results[0].url).toBe("https://lex.org/mucho");
    expect(r.results[0].score).toBeGreaterThan(r.results[1].score);
  });

  it("los caracteres de sintaxis de FTS5 se tratan como texto y no fallan", async () => {
    await guardar("https://lex.org/sintaxis", ["consulta con comillas y OR NOT *"]);
    for (const q of ['"sin cerrar', "OR", "NOT ( ) * ^", 'a"b', "NEAR(x y)"]) {
      const r = await buscar({ query: q });
      expect(r.total).toBeGreaterThanOrEqual(0);
    }
  });

  it("filtra por source y por prefijo de URL", async () => {
    await guardar("https://filtro.org/a", ["palabra comun"], { source: "html" });
    await guardar("https://filtro.org/b", ["palabra comun"], { source: "markdown" });
    await guardar("https://otro.net/c", ["palabra comun"], { source: "html" });
    expect((await buscar({ query: "comun", source: "markdown" })).results.map((x) => x.url)).toEqual(["https://filtro.org/b"]);
    const porHost = (await buscar({ query: "comun", url_prefix: "https://filtro.org/" })).results.map((x) => x.url).sort();
    expect(porHost).toEqual(["https://filtro.org/a", "https://filtro.org/b"]);
    expect((await buscar({ query: "comun", url_prefix: "https://filtro.org/%" })).total).toBe(0); // % es literal
  });

  it("pagina con limit, offset y total", async () => {
    for (let i = 0; i < 5; i++) {
      await guardar(`https://pag.org/${i}`, [`coincidencia ${"x".repeat(i)}`]);
    }
    const todas = await buscar({ query: "coincidencia", limit: 50 });
    expect(todas.total).toBe(5);
    const pagina = await buscar({ query: "coincidencia", limit: 2, offset: 2 });
    expect(pagina.total).toBe(5);
    expect(pagina.results).toHaveLength(2);
    expect(pagina.results.map((x) => x.url)).toEqual(todas.results.slice(2, 4).map((x) => x.url));
  });

  it("valida la entrada", async () => {
    expect((await call("POST", "/v1/search/lexical", { query: "   " })).status).toBe(400);
    expect((await call("POST", "/v1/search/lexical", { query: '""' })).status).toBe(400);
    expect((await call("POST", "/v1/search/lexical", { query: "x", limit: 0 })).status).toBe(400);
    expect((await call("POST", "/v1/search/lexical", { query: "x", source: "pdf" })).status).toBe(400);
    expect((await call("POST", "/v1/search/lexical", { query: "x", url_prefix: "ftp://a" })).status).toBe(400);
    expect((await call("POST", "/v1/search/lexical", { query: "x", offset: -1 })).status).toBe(400);
  });

  it("los documentos borrados dejan de aparecer", async () => {
    const id = await guardar("https://lex.org/borrame", ["termino unico para borrar"]);
    expect((await buscar({ query: "unico" })).total).toBe(1);
    await call("DELETE", `/v1/documents/${id}`);
    expect((await buscar({ query: "unico" })).total).toBe(0);
  });
});

describe("evaluación de relevancia léxica", () => {
  // Conjunto pequeño y fijo: cada consulta tiene un documento relevante. Se mide MRR (rango recíproco medio).
  const corpus: [string, string[]][] = [
    ["https://ev.org/git", ["Cómo crear una rama con git checkout -b y subirla con git push."]],
    ["https://ev.org/nats", ["NATS JetStream guarda los mensajes en streams y consumidores durables."]],
    ["https://ev.org/postgres", ["PostgreSQL usa VACUUM para recuperar espacio de filas muertas."]],
    ["https://ev.org/cloudflare", ["D1 es la base SQL de Cloudflare; Vectorize guarda vectores para búsqueda."]],
    ["https://ev.org/cache", ["La caché HTTP usa ETag y Last-Modified para validar respuestas."]],
    ["https://ev.org/go", ["Go compila binarios estáticos y su módulo se declara en go.mod."]],
  ];
  const consultas: { q: string; relevante: string }[] = [
    { q: "rama git push", relevante: "https://ev.org/git" },
    { q: "JetStream consumidores", relevante: "https://ev.org/nats" },
    { q: "VACUUM filas", relevante: "https://ev.org/postgres" },
    { q: "Vectorize vectores", relevante: "https://ev.org/cloudflare" },
    { q: "ETag validar", relevante: "https://ev.org/cache" },
    { q: "binarios estáticos", relevante: "https://ev.org/go" },
    { q: '"base SQL"', relevante: "https://ev.org/cloudflare" },
  ];

  it("cada consulta encuentra su documento relevante; MRR = 1", async () => {
    for (const [url, textos] of corpus) await guardar(url, textos);
    let suma = 0;
    for (const { q, relevante } of consultas) {
      const r = await buscar({ query: q, limit: 10 });
      const rango = r.results.findIndex((x) => x.url === relevante) + 1;
      expect(rango, `"${q}" debe encontrar ${relevante}`).toBeGreaterThan(0);
      suma += 1 / rango;
    }
    const mrr = suma / consultas.length;
    expect(mrr).toBe(1);
  });
});

// ---------- Idioma del documento ----------

describe("idioma del documento", () => {
  it("guarda la subetiqueta principal en minúsculas", async () => {
    const res = await call("PUT", "/v1/documents", { ...docBase, url: "https://lang.org/mx", language: "es-MX", chunks: fragmentos(["hola"]) });
    expect(res.status).toBe(200);
    const { id } = (await res.json()) as { id: string };
    const doc = (await (await call("GET", `/v1/documents/${id}`)).json()) as { language: string };
    expect(doc.language).toBe("es");
  });

  it("sin el campo language usa metadata.language, formato anterior de Atlas", async () => {
    const id = await guardar("https://lang.org/meta", ["texto antiguo"], { source: "html", language: "EN_us" });
    const doc = (await (await call("GET", `/v1/documents/${id}`)).json()) as { language: string };
    expect(doc.language).toBe("en");
  });

  it("sin idioma queda vacío y no filtra", async () => {
    const id = await guardar("https://lang.org/none", ["sin idioma"]);
    const doc = (await (await call("GET", `/v1/documents/${id}`)).json()) as { language: string };
    expect(doc.language).toBe("");
  });

  it("rechaza códigos de idioma que no son BCP 47 básicos", async () => {
    for (const language of ["español", "e", "1234", 42]) {
      const res = await call("PUT", "/v1/documents", { ...docBase, url: "https://lang.org/bad", language, chunks: fragmentos(["x"]) });
      expect(res.status, String(language)).toBe(400);
    }
  });

  it("la búsqueda léxica filtra por idioma y lo devuelve en cada resultado", async () => {
    await guardar("https://idioma.org/es", ["la caché del navegador"], { source: "html", language: "es" });
    await guardar("https://idioma.org/en", ["the browser cache"], { source: "html", language: "en-GB" });
    await guardar("https://idioma.org/sin", ["cache sin idioma"]);

    const enIngles = await buscar({ query: "cache", language: "en" });
    expect(enIngles.results.map((r) => r.url)).toEqual(["https://idioma.org/en"]);
    const enEspanol = await buscar({ query: "cache", language: "ES-mx" });
    expect(enEspanol.results.map((r) => r.url)).toEqual(["https://idioma.org/es"]);
    expect((await buscar({ query: "cache" })).total).toBe(3); // sin filtro, todos
  });

  it("la búsqueda semántica filtra por idioma y respeta limit", async () => {
    const es = (await (await call("PUT", "/v1/documents", { ...docBase, url: "https://sem.org/es", language: "es", chunks: fragmentos(["a"]) })).json()) as { id: string };
    const en = (await (await call("PUT", "/v1/documents", { ...docBase, url: "https://sem.org/en", language: "en", chunks: fragmentos(["b"]) })).json()) as { id: string };
    const es2 = (await (await call("PUT", "/v1/documents", { ...docBase, url: "https://sem.org/es2", language: "es", chunks: fragmentos(["c"]) })).json()) as { id: string };
    proximos = [
      { id: en.id, score: 0.9 },
      { id: es.id, score: 0.8 },
      { id: es2.id, score: 0.7 },
    ];

    const res = await call("POST", "/v1/search", { query: "consulta", limit: 1, language: "es" });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { results: { url: string }[] };
    expect(body.results.map((r) => r.url)).toEqual(["https://sem.org/es"]);
    expect(vectorCalls.queries.at(-1)?.topK).toBe(50);
  });

  it("la búsqueda semántica sin idioma conserva el topK del límite", async () => {
    proximos = [];
    await call("POST", "/v1/search", { query: "consulta", limit: 3 });
    expect(vectorCalls.queries.at(-1)?.topK).toBe(3);
  });
});

// ---------- Vectores por fragmento y búsqueda híbrida (fase 6) ----------

/** Fragmentos con id por posición, como los calcula Atlas: el mismo lugar conserva el id aunque cambie el texto. */
function porPosicion(textos: string[]): { id: string; ordinal: number; heading: string; text: string; hash: string }[] {
  return textos.map((text, ordinal) => ({ id: sha(`pos|${ordinal}`), ordinal, heading: "", text, hash: sha(text) }));
}

describe("vectores por fragmento (fase 6)", () => {
  it("solo vectoriza los fragmentos nuevos o cambiados", async () => {
    await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["a", "b", "c"]) });
    expect(aiCalls.at(-1)).toEqual(["Guía\na", "Guía\nb", "Guía\nc"]);

    const res = await call("PUT", "/v1/documents", { ...docBase, version: 2, content_hash: HASH("b"), chunks: porPosicion(["a", "B", "c"]) });
    expect(res.status).toBe(200);
    expect(aiCalls.at(-1)).toEqual(["Guía\nB"]);
    expect(vectorCalls.upsert.at(-1)?.map((v: { id: string }) => v.id)).toEqual([sha("pos|1")]);
  });

  it("al quitar fragmentos borra sus vectores; los que quedan se conservan", async () => {
    await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["a", "b", "c"]) });
    vectorCalls.deleted.length = 0;
    await call("PUT", "/v1/documents", { ...docBase, version: 2, content_hash: HASH("b"), chunks: porPosicion(["a"]) });
    const borrados = vectorCalls.deleted.flat();
    expect(borrados).toEqual(expect.arrayContaining([sha("pos|1"), sha("pos|2")]));
    expect(borrados).not.toContain(sha("pos|0"));
  });

  it("si Vectorize falla, el documento queda pendiente y reindex lo completa", async () => {
    vectorizeCae = true;
    const res = await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["a", "b"]) });
    expect(res.status).toBe(500);

    const pendientes = (await (await call("GET", "/v1/index/pending")).json()) as { documents: { url: string }[] };
    expect(pendientes.documents.map((d) => d.url)).toEqual([docBase.url]);

    vectorizeCae = false;
    aiCalls.length = 0;
    const re = (await (await call("POST", "/v1/index/reindex", {})).json()) as { processed: number; remaining: number };
    expect(re).toMatchObject({ processed: 1, remaining: 0 });
    expect(aiCalls.flat()).toHaveLength(2);
    const sinConfirmar = await env.DB.prepare(`SELECT COUNT(*) AS n FROM chunks WHERE embedding_model <> ?`).bind(MODELO).first<{ n: number }>();
    expect(sinConfirmar?.n).toBe(0);
  });

  it("reindex del mismo modelo solo vectoriza los fragmentos sin vector confirmado", async () => {
    const put = (await (await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["a", "b"]) })).json()) as { id: string };
    await env.DB.exec(`UPDATE chunks SET embedding_model = '' WHERE ordinal = 1; UPDATE documents SET index_state = 'pending' WHERE id = '${put.id}'`);
    aiCalls.length = 0;
    await call("POST", "/v1/index/reindex", {});
    expect(aiCalls).toEqual([["Guía\nb"]]);
  });

  it("reindex encuentra fragmentos sin vector aunque el documento esté indexado", async () => {
    await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["a", "b"]) });
    await env.DB.exec(`UPDATE chunks SET embedding_model = '' WHERE ordinal = 0`);
    aiCalls.length = 0;
    const res = (await (await call("POST", "/v1/index/reindex", {})).json()) as { processed: number; remaining: number };
    expect(res).toMatchObject({ processed: 1, remaining: 0 });
    expect(aiCalls).toEqual([["Guía\na"]]);
  });

  it("la búsqueda semántica devuelve el fragmento que coincide con su id", async () => {
    const id = ((await (await call("PUT", "/v1/documents", { ...docBase, chunks: porPosicion(["uno", "dos"]) })).json()) as { id: string }).id;
    proximos = [{ id: sha("pos|1"), score: 0.8 }];
    const res = (await (await call("POST", "/v1/search", { query: "dos", limit: 3 })).json()) as { results: { id: string; chunk_id: string; ordinal: number }[] };
    expect(res.results).toEqual([expect.objectContaining({ id, chunk_id: sha("pos|1"), ordinal: 1 })]);
  });

  it("la búsqueda híbrida combina léxico y semántico; el resultado en ambas listas gana", async () => {
    const u1 = "https://h.org/1";
    const u2 = "https://h.org/2";
    await guardar(u1, ["manzana roja"]);
    await guardar(u2, ["pera verde"]);
    proximos = [
      { id: fragmentos(["pera verde"], "", u2)[0].id, score: 0.9 },
      { id: fragmentos(["manzana roja"], "", u1)[0].id, score: 0.5 },
    ];
    const res = await call("POST", "/v1/search/hybrid", { query: "manzana", limit: 5 });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { results: { url: string; score: number; sources: string[] }[] };
    expect(body.results.map((r) => r.url)).toEqual([u1, u2]);
    expect(body.results[0].sources).toEqual(["lexical", "semantic"]);
    // 1/61 + 1/62 sobre el máximo 2/61: primero en léxico y segundo en semántico.
    expect(body.results[0].score).toBeCloseTo((1 / 61 + 1 / 62) / (2 / 61), 6);
    expect(body.results[1].sources).toEqual(["semantic"]);
    expect(body.results[1].score).toBeLessThan(1);
  });

  it("la búsqueda híbrida valida la consulta", async () => {
    expect((await call("POST", "/v1/search/hybrid", { query: "   " })).status).toBe(400);
    expect((await call("POST", "/v1/search/hybrid", { query: "x", language: "??" })).status).toBe(400);
  });

  it("fusión: empates en el mismo puntaje se desempatan por posición léxica, luego semántica, luego id", () => {
    const h = (key: string) => ({ key, document_id: key, chunk_id: key, ordinal: 0, heading: "", url: "", title: "", language: "", snippet: "" });
    // "a" solo en léxico (posición 0) y "b" solo en semántico (posición 0): mismo puntaje, gana "a".
    const mezcla = fuseHits([h("a")], [h("b")]);
    expect(mezcla.map((r) => r.chunk_id)).toEqual(["a", "b"]);
    expect(mezcla[0].sources).toEqual(["lexical"]);
    // Sin listas que se solapen, el orden es determinista por id.
    expect(fuseHits([], [h("z"), h("m")]).map((r) => r.chunk_id)).toEqual(["z", "m"]);
    expect(fuseHits([h("x")], [h("x")])[0].score).toBe(1);
  });
});

describe("rerank", () => {
  // Doble del reranker: devuelve logits, en el orden de los textos recibidos, como el modelo real.
  const rerankCalls: { query: string; contexts: { text: string }[] }[] = [];
  const logitsAI = {
    run: async (model: string, input: { query: string; contexts: { text: string }[] }) => {
      expect(model).toBe("@cf/baai/bge-reranker-base");
      rerankCalls.push(input);
      return { response: input.contexts.map((c, i) => ({ id: i, score: c.text.length > 5 ? 2 : -2 })) };
    },
  } as unknown as Ai;
  const rerankEnv = () => ({ ...env, AI: logitsAI, STORAGE_TOKEN: TOKEN });
  const rerankReq = (body: unknown, token = TOKEN) =>
    worker.fetch(
      new Request("https://storage.test/v1/rerank", {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
      rerankEnv(),
    );

  it("devuelve un score de 0 a 1 por id, de mayor a menor", async () => {
    const res = await rerankReq({
      query: "cache headers",
      passages: [
        { id: "c1", text: "hi" },
        { id: "c2", text: "Cache-Control sets max-age for responses" },
      ],
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { scores: { id: string; score: number }[] };
    expect(body.scores.map((s) => s.id)).toEqual(["c2", "c1"]);
    expect(body.scores[0].score).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    expect(body.scores[1].score).toBeCloseTo(1 / (1 + Math.exp(2)), 6);
    expect(rerankCalls.at(-1)?.query).toBe("cache headers");
  });

  it("rechaza lotes demasiado grandes, textos vacíos y peticiones sin token", async () => {
    const many = Array.from({ length: 51 }, (_, i) => ({ id: `c${i}`, text: "x" }));
    expect((await rerankReq({ query: "q", passages: many })).status).toBe(400);
    expect((await rerankReq({ query: "q", passages: [{ id: "c1", text: "" }] })).status).toBe(400);
    expect((await rerankReq({ query: "q", passages: [{ id: "c1", text: "x" }] }, "otro")).status).toBe(401);
  });
});
