"""Embedding / generation helper tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from clinical_rag.embeddings import embed_texts, get_embedding_model, unload_embedding_model
from clinical_rag.generation import get_generator, unload_generator


def test_embed_texts_are_normalized_and_finite():
    unload_embedding_model()
    vectors = embed_texts(
        ["Ko-Testung ab 35 Jahren"],
        kind="passage",
        batch_size=1,
        normalize=True,
        local_files_only=True,
    )
    assert vectors.shape == (1, 768)
    assert np.isfinite(vectors).all()
    assert abs(float(np.linalg.norm(vectors[0])) - 1.0) < 1e-3
    unload_embedding_model()


def test_get_embedding_model_passes_local_files_only():
    unload_embedding_model()
    with patch("clinical_rag.embeddings.SentenceTransformer") as mock_cls:
        mock_cls.return_value = MagicMock()
        get_embedding_model("intfloat/multilingual-e5-base", device="cpu", local_files_only=True)
        kwargs = mock_cls.call_args.kwargs
        assert kwargs.get("local_files_only") is True
    unload_embedding_model()


def test_get_generator_passes_local_files_only():
    unload_generator()
    with (
        patch("clinical_rag.generation.AutoTokenizer") as mock_tok,
        patch("clinical_rag.generation.AutoModelForCausalLM") as mock_model,
    ):
        tok = MagicMock()
        model = MagicMock()
        mock_tok.from_pretrained.return_value = tok
        mock_model.from_pretrained.return_value = model
        get_generator("Qwen/Qwen2.5-3B-Instruct", device="cpu", local_files_only=True)
        assert mock_tok.from_pretrained.call_args.kwargs.get("local_files_only") is True
        assert mock_model.from_pretrained.call_args.kwargs.get("local_files_only") is True
    unload_generator()
