-- Fase 4: estado del índice, fragmentos (chunks) y búsqueda léxica con FTS5.

-- Estado que envía Atlas con cada documento: versión, hash del contenido y duplicados.
ALTER TABLE documents ADD COLUMN version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE documents ADD COLUMN content_hash TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN duplicate_of TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS documents_content_hash ON documents (content_hash);

-- Fragmentos de un documento. El id es el que calcula Atlas (SHA-256 de documento y posición),
-- así que reenviar el mismo documento produce las mismas filas.
CREATE TABLE IF NOT EXISTS chunks (
  id          TEXT PRIMARY KEY,
  document_id TEXT NOT NULL,
  ordinal     INTEGER NOT NULL,
  heading     TEXT NOT NULL DEFAULT '',
  text        TEXT NOT NULL,
  hash        TEXT NOT NULL,
  UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);

-- FTS5 con contenido externo: el índice apunta a la tabla chunks y los triggers lo mantienen igual.
-- unicode61 con remove_diacritics: "cafe" encuentra "café".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  heading,
  text,
  content = 'chunks',
  content_rowid = 'rowid',
  tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts (rowid, heading, text) VALUES (new.rowid, new.heading, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts (chunks_fts, rowid, heading, text) VALUES ('delete', old.rowid, old.heading, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts (chunks_fts, rowid, heading, text) VALUES ('delete', old.rowid, old.heading, old.text);
  INSERT INTO chunks_fts (rowid, heading, text) VALUES (new.rowid, new.heading, new.text);
END;
