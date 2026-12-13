"""Local embeddings: intfloat/multilingual-e5-small as ONNX via fastembed (CPU, no torch).

e5 models REQUIRE the "query: " / "passage: " prefixes; fastembed does not add
them for custom models, so they are added here and nowhere else.
"""
import threading

import numpy as np

from . import config

_lock = threading.Lock()
_model = None
_reranker = None


def model():
    global _model
    with _lock:
        if _model is None:
            from fastembed import TextEmbedding
            from fastembed.common.model_description import ModelSource, PoolingType

            try:  # pooling/normalisation per the model card (mean pooling, cosine)
                TextEmbedding.add_custom_model(
                    model=config.EMBEDDING_MODEL,
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf=config.EMBEDDING_MODEL),
                    dim=config.EMBEDDING_DIM,
                    model_file="onnx/model.onnx",
                    license="mit",
                )
            except ValueError:
                pass  # already registered in this process
            _model = TextEmbedding(config.EMBEDDING_MODEL, cache_dir=str(config.MODEL_CACHE))
    return _model


def passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
    return np.array(list(model().embed(["passage: " + t for t in texts], batch_size=batch_size)), dtype=np.float32)


def query(text: str) -> np.ndarray:
    return np.array(next(iter(model().embed(["query: " + text]))), dtype=np.float32)


def count_tokens(text: str) -> int:
    """Tokens the embedder sees for a passage (saturates at the 512 truncation limit)."""
    return len(model().model.tokenizer.encode("passage: " + text).ids)


def rerank(question: str, texts: list[str]) -> list[float]:
    global _reranker
    with _lock:
        if _reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _reranker = TextCrossEncoder(config.RERANK_MODEL, cache_dir=str(config.MODEL_CACHE))
    return [float(s) for s in _reranker.rerank(question, texts)]
