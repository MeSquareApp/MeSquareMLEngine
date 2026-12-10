# The following file was generated with the assistance of Claude (version Fable 5, Anthropic, 2026).
# CLI entry point: reload NHANES cycle L files into Postgres.

"""Reload NHANES cycle L into Postgres."""

from src.pipeline.ingest_pipeline import load_nhanes


def main() -> None:
    """Replace NHANES tables and print each loaded row count."""
    for result in load_nhanes():
        print(
            f"{result.filename} -> nhanes.{result.table_name}: {result.row_count} rows"
        )


if __name__ == "__main__":
    main()
