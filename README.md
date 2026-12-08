# atlas-storage-cloudflare

Implementación de almacenamiento de [Atlas](../atlas) sobre Cloudflare Workers (D1 + Vectorize). El servicio desplegado se llama `atlas-storage`; el nombre del Worker no cambia para no alterar su URL.

- **D1** guarda cada documento rastreado (URL, título, contenido, metadatos, versión y hash), sus fragmentos (`chunks`) y un índice FTS5 para búsqueda léxica.
- **Workers AI** (`@cf/baai/bge-m3`, multilingüe) genera el vector de cada documento y de cada consulta. Es el único modelo del sistema.
- **Vectorize** (índice `atlas-documents-m3`, 1024 dimensiones, coseno) guarda los vectores y responde a las búsquedas semánticas.

Atlas solo envía texto. Cada documento guarda el nombre del modelo que produjo su vector (`embedding_model`).

Atlas se comunica con él por HTTP con un token Bearer.

## Desarrollo

```bash
npm install
npm run typecheck
npm run db:migrate:local   # aplica las migraciones en la base local
npm test                   # pruebas de integración: Worker + D1 local (migraciones reales)
npm run dev                # wrangler dev en http://localhost:8787
```

Las pruebas usan una D1 local con las migraciones de `migrations/`. Workers AI y Vectorize se sustituyen por dobles de prueba, así que no consumen cuota ni tocan el índice desplegado. Al terminar, Wrangler puede mostrar un aviso de sesión remota y tardar unos segundos en cerrar; no afecta al resultado.

## Despliegue

```bash
npx wrangler login
npx wrangler d1 create atlas-storage              # una sola vez; pon el database_id en wrangler.jsonc
npx wrangler vectorize create atlas-documents-m3 --dimensions=1024 --metric=cosine   # una sola vez
npm run db:migrate
printf '%s' "$(openssl rand -hex 32)" | npx wrangler secret put STORAGE_TOKEN    # guarda el mismo valor en Atlas
npm run deploy
```

## API

Todas las rutas `/v1/*` exigen `Authorization: Bearer <STORAGE_TOKEN>`. `GET /health` no requiere token.

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del servicio. |
| `PUT` | `/v1/documents` | Crea o actualiza un documento. Body: `{"url", "title"?, "content", "language"?, "metadata"?, "version"?, "content_hash"?, "duplicate_of"?, "chunks"?}`. La identidad es la URL. El vector lo genera el servicio. `language` es un código de idioma (`es`, `en-US`); se guarda la subetiqueta principal en minúsculas. Si falta, se usa `metadata.language`. |
| `GET` | `/v1/documents/{id}` | Devuelve el documento completo, con `version`, `content_hash`, `duplicate_of` y `chunk_count`. `id` es el SHA-256 de la URL. |
| `GET` | `/v1/documents/{id}/chunks` | Devuelve los fragmentos en orden: `{"document_id", "chunks": [{id, ordinal, heading, text, hash}]}`. |
| `DELETE` | `/v1/documents/{id}` | Borra el documento, sus fragmentos, su índice FTS y su vector. 404 si no existe. |
| `GET` | `/v1/index/pending?limit=N` | Documentos cuyo vector no está confirmado en Vectorize (`index_state` = `pending`). `limit` de 1 a 500, por defecto 100. |
| `POST` | `/v1/search/lexical` | Búsqueda de texto con FTS5 y ranking BM25. Body: `{"query", "limit"?, "offset"?, "source"?, "url_prefix"?, "language"?}`. Devuelve `{results, total, limit, offset}`; cada resultado tiene `chunk_id`, `document_id`, `url`, `title`, `heading`, `ordinal`, `snippet` (con `<mark>`) y `score` (mayor es mejor). |
| `POST` | `/v1/search` | Búsqueda semántica. Body: `{"query", "limit"?, "language"?}` (1 a 50, por defecto 10). La consulta se vectoriza con el mismo modelo que los fragmentos. Cada resultado tiene `id` (documento), `chunk_id` (vacío si el vector es del documento completo), `ordinal`, `heading`, `snippet`, `score` (similitud coseno). |
| `POST` | `/v1/search/hybrid` | Búsqueda híbrida: combina la léxica y la semántica con Reciprocal Rank Fusion (k = 60). Body: `{"query", "limit"?, "language"?}`. `score` va de 0 a 1 (1 solo si es primero en ambas listas). Empates: mejor posición léxica, luego semántica, luego `chunk_id`. `sources` indica en qué listas apareció (`lexical`, `semantic`). El `snippet` es el destacado léxico si lo hay. |
| `POST` | `/v1/index/reindex` | Completa los vectores pendientes y recalcula los de otro modelo, leyendo D1. Un documento con otro modelo se vectoriza entero; uno solo pendiente, solo sus fragmentos sin vector confirmado. Body opcional `{"limit"?}` (1 a 100, por defecto 50). Devuelve `{model, dimensions, processed, remaining}`; repetirlo hasta `remaining: 0`. |

Ejemplo:

```bash
curl -X PUT https://atlas-storage.<tu-subdominio>.workers.dev/v1/documents \
  -H "Authorization: Bearer $STORAGE_TOKEN" -H "Content-Type: application/json" \
  -d '{"url":"https://docs.example.com/cache","title":"Caché","content":"..."}'
```

Reglas de escritura:

- `chunks` distingue tres casos: si viene, reemplaza los fragmentos del documento (una lista vacía los borra); si falta o es `null`, los fragmentos anteriores se conservan. Cada fragmento debe tener `ordinal` igual a su posición (0, 1, 2…), y `id` y `hash` en SHA-256 hexadecimal.
- El vector se genera con `@cf/baai/bge-m3`. Si el modelo devolviera una dimensión distinta de 1024, la escritura falla antes de tocar D1.
- `version` es la versión que asigna Atlas. Una versión menor que la guardada devuelve **409**, para que un reintento viejo no pise un contenido más nuevo. Reenviar la misma versión es válido.
- `content_hash` se calcula en el servicio si no se envía. `duplicate_of` marca un documento cuyo contenido ya existe bajo otra URL.

## Esquema

| Migración | Contenido |
|---|---|
| `0001_documentos.sql` | Tabla `documents`. |
| `0003_modelo_embedding.sql` | Columna `embedding_model` en `documents`. |
| `0004_estado_indexacion.sql` | Columnas `index_state` (`pending` o `indexed`) e `indexed_at`. Los documentos que ya existían quedan `indexed`. |
| `0005_idioma.sql` | Columna `language` y su índice. Rellena los documentos existentes desde `metadata.language`. |
| `0006_vectores_por_fragmento.sql` | Columna `chunks.embedding_model`: el modelo cuyo vector de fragmento está confirmado en Vectorize (vacío = falta vectorizarlo). Tras aplicarla, `reindex` vectoriza los fragmentos existentes. |
| `0002_fragmentos_fts.sql` | Columnas `version`, `content_hash`, `duplicate_of`, `chunk_count`; tabla `chunks` (índice `chunks_document`, único por documento y posición); tabla virtual FTS5 `chunks_fts` (contenido externo sobre `chunks`, tokenizador `unicode61 remove_diacritics 2`) y los triggers que la mantienen sincronizada. |

## Notas

- Vectorize es eventualmente consistente: un vector nuevo puede tardar hasta un minuto en aparecer en las búsquedas semánticas. El documento sí está disponible en `GET` de inmediato, y la búsqueda léxica lo encuentra en cuanto se escribe.
- Cambiar de modelo: crear un índice nuevo con las dimensiones del modelo, cambiar `index_name` en `wrangler.jsonc`, desplegar y llamar a `/v1/index/reindex` hasta `remaining: 0`. Mientras tanto, la búsqueda semántica solo ve los documentos ya re-embebidos.
- Orden de escritura del `PUT`: se valida la versión y se genera el vector con Workers AI; D1 aplica en un solo lote el documento (en estado `pending`) y sus fragmentos; después se guarda el vector en Vectorize y, si Vectorize confirma, el documento pasa a `indexed`. Si Vectorize falla, la respuesta es 500 y el documento queda `pending`: aparece en `GET /v1/index/pending` y un reintento del `PUT` lo indexa. Repetir el `PUT` siempre completa el estado, porque las escrituras son idempotentes.
- El paso a `indexed` solo afecta a la versión y el hash que se acaban de escribir; si otra escritura llegó antes, el documento queda `pending` para la siguiente pasada.
- Hay un vector por documento. Los vectores por fragmento llegan en la fase 6.
- La búsqueda léxica tokeniza con `unicode61` (sin acentos) y ordena por BM25. Las palabras se combinan con AND; las frases van entre comillas. La consulta se construye citando cada término, así que los operadores de FTS5 (`OR`, `NEAR`, `*`, comillas sin cerrar) se buscan como texto y nunca fallan.
- `source` filtra por el formato del documento (`html` o `markdown`) y `url_prefix` por el inicio de la URL.
- `language` filtra por idioma en la búsqueda léxica (filtro SQL) y en la semántica. La semántica consulta 50 vecinos y filtra después, así que puede devolver menos resultados que `limit`. Vectorize no filtra por metadatos sin un índice de metadatos, que no está creado.

## Vectores

- Cada fragmento tiene su vector, con id = id del fragmento (estable por posición, lo calcula Atlas). Se vectoriza con el título y el encabezado como contexto.
- Un documento sin fragmentos tiene un solo vector, con id = id del documento.
- Un `PUT` solo vectoriza los fragmentos nuevos o cambiados; los que siguen igual conservan su vector. Los vectores de fragmentos que ya no existen se borran.
- Los vectores llevan en metadatos `document_id`, `chunk_id`, `ordinal`, `url`, `language` y `model`.
- D1 es la fuente de verdad: un vector cuya fila no existe en D1 nunca se devuelve. Borrar un documento borra todos sus vectores.
- Si Vectorize falla después de escribir en D1, el documento queda `pending`. Un nuevo `PUT` o `reindex` lo completa; los ids son deterministas, así que reintentar no duplica nada.

