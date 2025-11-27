import base64
import re
import threading
import time
from pathlib import Path

from openai import OpenAI, RateLimitError
from tqdm import tqdm

from .base import OCRBackend


class OpenAIBackend(OCRBackend):
    def __init__(
        self,
        api_key_file: Path,
        max_retries: int,
        base_delay: int,
        request_delay: float,
        rate_limit_lock: threading.Lock,
        max_completion_tokens: int = 8192,
        MODEL_NAME="gpt-5-mini",
    ):
        self._model_name = MODEL_NAME
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.request_delay = request_delay
        self.rate_limit_lock = rate_limit_lock
        self.max_completion_tokens = max_completion_tokens

        if not api_key_file.exists():
            raise FileNotFoundError(f"OpenAI API key file {api_key_file} not found")

        api_key = api_key_file.read_text().strip()
        self.client = OpenAI(api_key=api_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode_image(self, image_path: Path) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def process_image(self, image_path: Path, prompt: str) -> str | None:
        base64_image = self.encode_image(image_path)

        for attempt in range(self.max_retries):
            try:
                with self.rate_limit_lock:
                    time.sleep(self.request_delay)
                response = self.client.chat.completions.create(
                    model=self._model_name,
                    messages=[
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    },
                                }
                            ],
                        },
                    ],
                    max_completion_tokens=self.max_completion_tokens,
                )
                return response.choices[0].message.content
            except RateLimitError as e:
                # Handle rate limits (429)
                tqdm.write(f"Rate limit error: {e}")
                wait_time = self.base_delay * (2**attempt)
                match = re.search(r"retry after (\d+) seconds", str(e))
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
