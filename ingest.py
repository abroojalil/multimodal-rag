"""Build the index from a folder: python ingest.py [folder]"""
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from rag.embedder import GemmaEmbedder
from rag.index import Index
from rag.loaders import load_folder

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "index"


def main(folder: str = str(ROOT / "data")) -> None:
    load_dotenv()
    items = load_folder(folder)
    if not items:
        sys.exit(f"No supported files in {folder}")
    print("Items per file:", dict(Counter(i.source for i in items)))
    Index.build(items, GemmaEmbedder()).save(INDEX_DIR)
    print(f"Indexed {len(items)} items into {INDEX_DIR}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
