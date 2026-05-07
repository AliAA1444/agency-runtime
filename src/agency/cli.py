"""agency-runtime CLI.

Subcommands:
  rotate-transcripts   Expire old transcript bodies and delete aged metadata.

Usage:
  agency rotate-transcripts
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from agency.config import Settings
from agency.pods.pod_a.transcripts import PostgresTranscriptStore as PodAStore
from agency.pods.pod_b.transcripts import PostgresTranscriptStore as PodBStore


async def _rotate_transcripts(settings: Settings) -> dict[str, object]:
    store_a = PodAStore(settings.postgres_url)
    store_b = PodBStore(settings.postgres_url)

    a_expired = await store_a.expire_full_bodies(settings.transcript_retention_days_full)
    a_deleted = await store_a.delete_metadata(settings.transcript_retention_days_metadata)

    b_expired = await store_b.expire_full_bodies(settings.transcript_retention_days_full)
    b_deleted = await store_b.delete_metadata(settings.transcript_retention_days_metadata)

    return {
        "pod_a": {"bodies_expired": a_expired, "metadata_deleted": a_deleted},
        "pod_b": {"bodies_expired": b_expired, "metadata_deleted": b_deleted},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agency", description="agency-runtime operator CLI")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("rotate-transcripts", help="Expire old transcripts and delete aged metadata")

    args = parser.parse_args(argv)
    if args.command == "rotate-transcripts":
        settings = Settings()
        summary = asyncio.run(_rotate_transcripts(settings))
        print(json.dumps(summary))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
