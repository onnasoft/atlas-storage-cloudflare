import { applyD1Migrations, env } from "cloudflare:test";

// Aplica las migraciones antes de cada archivo de pruebas. Son idempotentes.
await applyD1Migrations(env.DB, env.TEST_MIGRATIONS);
