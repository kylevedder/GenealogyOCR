from abc import ABC, abstractmethod
from pathlib import Path


class OCRBackend(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model being used."""
        pass

    @abstractmethod
    def process_image(self, image_path: Path, prompt: str) -> str | None:
        """
        Process an image with the given prompt and return the text response.
        Returns None if processing fails.
        """
        pass
