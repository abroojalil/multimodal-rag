"""EmbeddingGemma 2: text and images in one 768-dim space (runs locally)."""
import numpy as np
import torch
from PIL import Image

MODEL_ID = "google/embeddinggemma-2"


class GemmaEmbedder:
    def __init__(self, model_id: str = MODEL_ID):
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # CPU: float32 (bfloat16 is slow on most CPUs). GPU: bfloat16 if supported
        # (RTX 30xx and newer), else float16 for older cards.
        if device == "cpu":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = SentenceTransformer(model_id, device=device, model_kwargs={"dtype": dtype})

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, prompt_name="document", normalize_embeddings=True)

    def embed_images(self, paths: list[str]) -> np.ndarray:
        images = [Image.open(p).convert("RGB") for p in paths]
        return self.model.encode(images, normalize_embeddings=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([text], prompt_name="query", normalize_embeddings=True)[0]
