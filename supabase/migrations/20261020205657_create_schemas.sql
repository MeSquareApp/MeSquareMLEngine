-- The following file was generated with the assistance of Claude (version Fable 5, Anthropic, 2026).
-- Migration: create the nhanes and ml schemas.

-- Schema only. Applied once by the Supabase CLI.
-- Raw nhanes tables are created by the ingest pipeline from the XPT files.
-- ml tables are rebuilt from sql/derived on every load.

CREATE SCHEMA IF NOT EXISTS nhanes;
CREATE SCHEMA IF NOT EXISTS ml;
