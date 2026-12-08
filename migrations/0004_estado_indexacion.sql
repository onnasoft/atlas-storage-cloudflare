-- Fase 4: estado de indexación. Un documento está `pending` desde que se escribe en D1 hasta que
-- Vectorize confirma su vector; entonces pasa a `indexed`. Así un fallo entre D1 y Vectorize deja rastro.
ALTER TABLE documents ADD COLUMN index_state TEXT NOT NULL DEFAULT 'pending';
ALTER TABLE documents ADD COLUMN indexed_at TEXT;

-- Los documentos que ya existían tienen vector desde antes: están indexados.
UPDATE documents SET index_state = 'indexed', indexed_at = updated_at;

CREATE INDEX IF NOT EXISTS documents_index_state ON documents (index_state, updated_at);
