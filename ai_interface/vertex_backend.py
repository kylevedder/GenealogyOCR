import json
import re
import threading
import time
from pathlib import Path

import vertexai
from vertexai.generative_models import (
    GenerativeModel,
    Part,
    HarmCategory,
    HarmBlockThreshold,
)
from google.api_core import exceptions
from google.oauth2 import service_account
from tqdm import tqdm

from .base import OCRBackend


class VertexBackend(OCRBackend):
    def __init__(
        self,
        sa_key_file: Path,
        project_id: str,
        max_retries: int,
        base_delay: int,
        request_delay: float,
        rate_limit_lock: threading.Lock,
        MODEL_NAME="gemini-flash-latest",
    ):
        self._model_name = MODEL_NAME
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.request_delay = request_delay
        self.rate_limit_lock = rate_limit_lock

        # Initialize Vertex AI
        if not sa_key_file.exists():
            raise FileNotFoundError(f"Service account key file {sa_key_file} not found")

        credentials = service_account.Credentials.from_service_account_file(sa_key_file)
        vertexai.init(
            project=project_id, location="us-central1", credentials=credentials
        )

        self.model = GenerativeModel(self._model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def process_image(self, image_path: Path, prompt: str) -> str | None:
        # Vertex AI requires reading image bytes
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        image_part = Part.from_data(data=image_bytes, mime_type="image/jpeg")

        generation_config = {
            "max_output_tokens": 8192,
            "temperature": 0.1,
            "top_p": 0.95,
        }

        # Disable safety filters
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        }

        for attempt in range(self.max_retries):
            try:
                with self.rate_limit_lock:
                    time.sleep(self.request_delay)

                response = self.model.generate_content(
                    [image_part, prompt],
                    generation_config=generation_config,
                    safety_settings=safety_settings,
                )
                return response.text
            except exceptions.ResourceExhausted as e:
                # Handle rate limits (429)
                wait_time = self.base_delay * (2**attempt)
                match = re.search(r"retry in (\d+(\.\d+)?)s", str(e))
                if match:
                    wait_time = float(match.group(1)) + 2
                tqdm.write(f"Rate limit error: {e}")
                tqdm.write(
                    f"Rate limit hit for {image_path.name}. Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
            except Exception as e:
                tqdm.write(f"Error on {image_path}: {e}")
                return None

        tqdm.write(
            f"Failed to process {image_path.absolute()} after {self.max_retries} attempts."
        )
        return None
