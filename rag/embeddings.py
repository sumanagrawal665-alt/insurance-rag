import os
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from config import DEFAULT_EMBEDDING_MODEL

_embedding_instances = {}

def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Returns a cached HuggingFaceEmbeddings instance for the specified model_name.
    Default model: BAAI/bge-small-en-v1.5
    """
    global _embedding_instances
    if model_name not in _embedding_instances:
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {'normalize_embeddings': True}
        _embedding_instances[model_name] = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
    return _embedding_instances[model_name]
