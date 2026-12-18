from rag.chunker import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ", size=100, overlap=10) == []


def test_long_text_splits_with_overlap_and_keeps_all_words():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_text(" ".join(words), size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # every word appears somewhere
    joined = " ".join(chunks).split()
    assert set(words) <= set(joined)
    # consecutive chunks share some text
    assert set(chunks[0].split()) & set(chunks[1].split())
