from pathlib import Path

import pytest

import make_samples
from rag.loaders import load_folder


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    make_samples.DATA = folder
    make_samples.main()
    (folder / "notes.xyz").write_text("unsupported")
    return load_folder(folder)


def text_of(items, name):
    return " ".join(i.content for i in items if i.source == name and i.kind == "text")


def test_every_supported_file_loaded(items):
    sources = {i.source for i in items}
    assert sources == {"handbook.docx", "q3_report.pdf", "products.json",
                       "store_layout.png", "schema.sql", "sales.csv", "supplier_note.txt"}


def test_docx_text(items):
    assert "25% discount" in text_of(items, "handbook.docx")


def test_pdf_text(items):
    assert "$412,000" in text_of(items, "q3_report.pdf")


def test_json_text(items):
    assert "Oat Latte" in text_of(items, "products.json")


def test_sql_text(items):
    assert "Priya Haddad" in text_of(items, "schema.sql")


def test_csv_rows_keep_column_names(items):
    assert "store=Riverside" in text_of(items, "sales.csv")


def test_image_is_image_item_with_path(items):
    imgs = [i for i in items if i.kind == "image"]
    assert len(imgs) == 1
    assert Path(imgs[0].content).name == "store_layout.png"


def test_corrupt_file_is_skipped_and_others_still_load(tmp_path, capsys):
    (tmp_path / "broken.pdf").write_bytes(b"not really a pdf")
    (tmp_path / "broken.docx").write_bytes(b"not really a docx")
    (tmp_path / "broken.png").write_bytes(b"not really a png")
    (tmp_path / "ok.txt").write_text("fine text")
    items = load_folder(tmp_path)
    assert [i.source for i in items] == ["ok.txt"]
    assert "broken.pdf" in capsys.readouterr().err
