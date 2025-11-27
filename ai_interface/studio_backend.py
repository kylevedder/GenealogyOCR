import re
import threading
import time
from pathlib import Path

import google.generativeai as genai
import PIL.Image
from google.api_core import exceptions
from tqdm import tqdm

from .base import OCRBackend


class StudioBackend(OCRBackend):
    def __init__(
        self,
        api_key_file: Path,
        max_retries: int,
        base_delay: int,
        request_delay: float,
        rate_limit_lock: threading.Lock,
        MODEL_NAME="gemini-2.5-flash",
    ):
        self._model_name = MODEL_NAME
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.request_delay = request_delay
        self.rate_limit_lock = rate_limit_lock

        if not api_key_file.exists():
            raise FileNotFoundError(f"API key file {api_key_file} not found")

        api_key = api_key_file.read_text().strip()
        genai.configure(api_key=api_key)

        self.model = genai.GenerativeModel(self._model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def process_image(self, image_path: Path, prompt: str) -> str | None:
        img = PIL.Image.open(image_path)

        for attempt in range(self.max_retries):
            try:
                with self.rate_limit_lock:
                    time.sleep(self.request_delay)

                response = self.model.generate_content([prompt, img])
                return response.text
            except exceptions.ResourceExhausted as e:
                # Handle rate limits (429)
                tqdm.write(f"Rate limit error: {e}")
                wait_time = self.base_delay * (2**attempt)
                match = re.search(r"retry in (\d+(\.\d+)?)s", str(e))
                if match:
                    wait_time = float(match.group(1)) + 2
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
