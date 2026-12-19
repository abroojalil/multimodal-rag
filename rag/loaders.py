"""Turn every supported file in a folder into searchable items."""
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from PIL import Image
from pypdf import PdfReader

from rag.chunker import chunk_text

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Item:
    source: str   # file name shown to the user
    kind: str     # "text" or "image"
    content: str  # chunk text, or the image path


def _docx(p: Path) -> str:
    return "\n".join(par.text for par in Document(p).paragraphs if par.text.strip())


def _pdf(p: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(p).pages)


def _json(p: Path) -> str:
    return json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=1)


def _csv(p: Path) -> str:
    with p.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        return "\n".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows)


def _plain(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


TEXT_LOADERS = {
    ".docx": _docx, ".pdf": _pdf, ".json": _json, ".csv": _csv,
    ".sql": _plain, ".txt": _plain, ".md": _plain,
}


def load_folder(folder: Path | str) -> list[Item]:
    items: list[Item] = []
    for path in sorted(Path(folder).iterdir()):
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            try:
                with Image.open(path) as img:
                    img.verify()  # cheap integrity check, no full decode
            except Exception as err:
                print(f"Skipped {path.name}: {type(err).__name__}: {err}", file=sys.stderr)
                continue
            items.append(Item(path.name, "image", str(path.resolve())))
        elif ext in TEXT_LOADERS:
            try:
                text = TEXT_LOADERS[ext](path)
            except Exception as err:  # corrupt, locked or mis-named file: skip, keep going
                print(f"Skipped {path.name}: {type(err).__name__}: {err}", file=sys.stderr)
                continue
            items += [Item(path.name, "text", c) for c in chunk_text(text)]
    return items
