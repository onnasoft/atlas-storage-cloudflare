-- Documentos rastreados. El id es el SHA-256 de la URL, así la misma URL siempre
-- corresponde al mismo documento y las escrituras repetidas son upserts.
CREATE TABLE IF NOT EXISTS documents (
  id         TEXT PRIMARY KEY,
  url        TEXT NOT NULL UNIQUE,
  title      TEXT NOT NULL DEFAULT '',
  content    TEXT NOT NULL,
  metadata   TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
