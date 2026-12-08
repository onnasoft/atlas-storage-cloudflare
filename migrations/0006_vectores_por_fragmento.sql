-- Fase 6: un vector por fragmento. Cada fragmento guarda el modelo cuyo vector está confirmado en Vectorize;
-- vacío significa que falta vectorizarlo (documento nuevo, cambiado o pendiente). `reindex` completa los vacíos.
ALTER TABLE chunks ADD COLUMN embedding_model TEXT NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS chunks_embedding_model ON chunks (embedding_model);
