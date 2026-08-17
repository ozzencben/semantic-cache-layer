import logging
import numpy as np
from fastembed import TextEmbedding
from app.core.config import get_settings
from app.core.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._model: TextEmbedding | None = None

    def _load_model(self) -> TextEmbedding:
        if self._model is None:
            logger.info("Initializing FastEmbed model: %s", self.model_name)
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        try:
            model = self._load_model()
            embeddings = list(model.embed([text]))
            return np.array(embeddings[0], dtype=np.float32)
        except Exception as err:
            logger.error("Failed to generate embedding: %s", err)
            raise EmbeddingGenerationError(f"Text vectorization error: {err}") from err
