import os
from sentence_transformers import SentenceTransformer

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        print(f"Loading embedding model: {model_name} ...")
        _model = SentenceTransformer(model_name)
        print("Embedding model loaded.")
    return _model


def embed_texts(texts: list) -> list:
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()


def embed_query(query: str) -> list:
    model = get_model()
    return model.encode([query]).tolist()[0]