-- Fase 4 (embeddings en Atlas): cada documento guarda el nombre del modelo que produjo su vector.
-- Así un vector de otro modelo se puede detectar en vez de mezclarse en la búsqueda.
ALTER TABLE documents ADD COLUMN embedding_model TEXT NOT NULL DEFAULT '';
