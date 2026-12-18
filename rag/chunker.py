"""Split text into overlapping chunks on word boundaries."""


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end, length = start, 0
        while end < len(words) and length + len(words[end]) + (1 if end > start else 0) <= size:
            length += len(words[end]) + (1 if end > start else 0)
            end += 1
        end = max(end, start + 1)  # a single over-long word still makes progress
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # step back so the next chunk repeats roughly `overlap` characters
        back, back_len = end, 0
        while back > start + 1 and back_len + len(words[back - 1]) + 1 <= overlap:
            back -= 1
            back_len += len(words[back]) + 1
        start = back
    return chunks
