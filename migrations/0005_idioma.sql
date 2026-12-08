-- Idioma del documento: subetiqueta principal en minúsculas ("es" para "es-MX"), o vacío si se desconoce.
ALTER TABLE documents ADD COLUMN language TEXT NOT NULL DEFAULT '';

-- Relleno de los documentos guardados antes de esta columna: Atlas los enviaba en metadata.language.
UPDATE documents
   SET language = lower(CASE
         WHEN instr(json_extract(metadata, '$.language'), '-') > 0
           THEN substr(json_extract(metadata, '$.language'), 1, instr(json_extract(metadata, '$.language'), '-') - 1)
         ELSE json_extract(metadata, '$.language')
       END)
 WHERE json_extract(metadata, '$.language') IS NOT NULL;

CREATE INDEX documents_language ON documents (language);
