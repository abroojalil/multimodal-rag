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
    if not Path(folder).is_dir():
        raise ValueError(f"Folder not found: {folder}")
    items = load_folder(folder)
    if not items:
        raise ValueError(f"No supported files in {folder}")
    print("Items per file:", dict(Counter(i.source for i in items)))
    Index.build(items, GemmaEmbedder()).save(INDEX_DIR)
    print(f"Indexed {len(items)} items into {INDEX_DIR}")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:2])
    except ValueError as err:
        sys.exit(str(err))
