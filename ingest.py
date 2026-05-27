#!/usr/bin/env python3
"""CLI script to ingest markdown files into ChromaDB."""

from rag import RAGPipeline
import config
import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description="Ingest course markdown into ChromaDB")
    parser.add_argument(
        "--dir",
        type=Path,
        default=config.DATA_DIR,
        help="Directory with .md files")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing collection before ingesting")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.reset:
        pipeline.client.delete_collection("course_content")
        pipeline.collection = pipeline.client.get_or_create_collection(
            name="course_content",
            metadata={"hnsw:space": "cosine"},
        )
        print("🗑️  Collection reset")

    if not args.dir.exists():
        print(f"❌ Directory not found: {args.dir}")
        sys.exit(1)

    md_files = list(args.dir.glob("*.md"))
    if not md_files:
        print(f"⚠️  No .md files found in {args.dir}")
        sys.exit(0)

    print(f"📚 Ingesting {len(md_files)} files from {args.dir}...")
    total = pipeline.ingest_directory(args.dir)
    print(
        f"✅ Done! {total} chunks indexed (collection has {
            pipeline.chunk_count} total)")


if __name__ == "__main__":
    main()
