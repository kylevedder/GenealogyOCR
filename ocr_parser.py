import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import asdict

# Import the shared dataclasses
from genealogy_models import Page

from ai_interface import OCRBackend, StudioBackend, OpenAIBackend

from tqdm import tqdm

# --- CONFIGURATION ---
DEFAULT_STUDIO_API_KEY_FILE = Path("studio_api_key.txt")
DEFAULT_VERTEX_API_KEY_FILE = Path("gen-lang-client.json")
DEFAULT_OPENAI_API_KEY_FILE = Path("openai_api_key.txt")

DEFAULT_IMAGE_FOLDER = Path("VedderFamilyinAmerica1657-1985")
DEFAULT_OUTPUT_FOLDER = Path("ocr_results_v4")

DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_DELAY = 2
DEFAULT_REQUEST_DELAY = 0.25
DEFAULT_MAX_WORKERS = 16
DEFAULT_BACKEND = "openai"

# --- THE V4 SUPER-PROMPT ---
# Designed for high-reasoning models to filter noise and structure genealogy data.
PROMPT = """
You are an expert genealogy archivist and data extraction engine. 
Your task is to transcribe this specific page of a family history book into structured JSON.
**Ignore the facing page.** Focus ONLY on the page with the main text block. If the page is blank, return empty content.

### CRITICAL RULES:
1. **DETECT INDEX PAGES:** If this page contains a list of names followed by page numbers (e.g., "Abbott... 12, 14" or "Ziele... 30"), it is an INDEX. 
   - Return: `{"page_metadata": {"is_index": true}, "content": {}}`. 
   - DO NOT extract people from the index.

2. **FIND THE PAGE NUMBER:** Look at the bottom center or corners for the printed page number. Return it as an integer.
   - If no page number is visible on the page itself, do not guess.

3. **STRUCTURE STRATEGY (Head/Body/Tail):**
   - **"head_fragment"**: Text at the very top that belongs to a previous entry (e.g., a list of children with no parent header, or a sentence starting in the middle).
   - **"complete_entries"**: Full parent entries that start on this page.
   - **"tail_fragment"**: Text at the very bottom that cuts off mid-sentence or mid-list.

4. **DATA EXTRACTION RULES:**
   - **IDs:** Capture IDs EXACTLY as printed. 
     - Valid: "2-1", "1-1", "D-70", "5-102".
     - Invalid: "Page 5", "Chapter II".
   - **Children:** Extract children found under "ISSUE" or "Children" headers.
     - **Asterisks:** If a child has an asterisk (e.g., "*3-5"), set `"has_asterisk": true`, and remove it from the id itself (e.g. "3-5").
   - **Dates:** Do not expand dates. Keep "b. 5/10/1671" as is in the text.

### JSON OUTPUT FORMAT:
Return ONLY raw JSON matching this schema:

{
  "page_metadata": {
    "page_number_printed": 15,
    "is_index": false,
    "scan_filename": "placeholder"
  },
  "content": {
    "head_fragment": "String of text from the top that links to previous page...",
    "complete_entries": [
      {
        "id": "2-1",
        "name": "ALBERT",
        "text": "Full biographical text of Albert...",
        "children": [
          {"id": "3-1", "name": "Anna", "has_asterisk": true},
          {"id": "3-2", "name": "Johannes", "has_asterisk": true}
        ]
      }
    ],
    "tail_fragment": "String of text at the bottom that cuts off..."
  }
}
"""


def setup_backend(args, rate_limit_lock):
    """Factory to create the appropriate backend."""
    if args.backend == "openai":
        return OpenAIBackend(
            api_key_file=args.api_key_file,
            rate_limit_lock=rate_limit_lock,
            request_delay=DEFAULT_REQUEST_DELAY,  # Added missing arg
            base_delay=DEFAULT_BASE_DELAY,  # Added missing arg
            max_retries=DEFAULT_MAX_RETRIES,
        )
    elif args.backend == "studio":
        return StudioBackend(
            api_key_file=args.api_key_file,
            rate_limit_lock=rate_limit_lock,
            request_delay=DEFAULT_REQUEST_DELAY,  # Added missing arg
            base_delay=DEFAULT_BASE_DELAY,  # Added missing arg
            max_retries=DEFAULT_MAX_RETRIES,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")


def clean_json_text(text: str) -> str:
    """Removes markdown code block indicators."""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def process_single_image(
    image_file: Path,
    output_folder: Path,
    args: argparse.Namespace,
    backend: OCRBackend,
    progress_bar: tqdm,
) -> None:
    """Processes a single image file."""
    output_file = output_folder / f"{image_file.stem}.json"

    # Skip if already done
    if output_file.exists():
        progress_bar.update(1)
        tqdm.write(f"Skipping {image_file} because it already exists")
        return

    json_str = backend.process_image(image_file, PROMPT)

    if json_str:
        cleaned_json = clean_json_text(json_str)
        try:
            json_data = json.loads(cleaned_json)

            # Inject metadata
            if "page_metadata" in json_data:
                json_data["page_metadata"]["scan_filename"] = str(image_file)

            # VALIDATION STEP: Marshall into dataclasses
            try:
                page_obj = Page.from_dict(json_data)
                # If successful, serialize back to dict for saving
                # This ensures we save clean, validated structure
                final_data = asdict(page_obj)
            except Exception as val_err:
                tqdm.write(f"Validation failed for {image_file.name}: {val_err}")
                # Save the raw invalid JSON for debugging
                error_file = (
                    args.output_folder / f"{image_file.stem}_validation_error.json"
                )
                with open(error_file, "w", encoding="utf-8") as f:
                    json.dump(json_data, f, indent=2)
                return

            # Save validated data
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(final_data, f, indent=2)

        except json.JSONDecodeError as e:
            tqdm.write(f"Failed to parse JSON for {image_file.name}: {e}")
            error_file = args.output_folder / f"{image_file.stem}_error.txt"
            with open(error_file, "w", encoding="utf-8") as f:
                f.write(json_str)

    progress_bar.update(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract genealogy data v4")
    parser.add_argument("--image-folder", type=Path, default=DEFAULT_IMAGE_FOLDER)
    parser.add_argument("--output-folder", type=Path, default=DEFAULT_OUTPUT_FOLDER)
    parser.add_argument(
        "--backend",
        type=str,
        default=DEFAULT_BACKEND,
        choices=["studio", "openai"],
    )
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument(
        "--api-key-file", type=Path, default=DEFAULT_OPENAI_API_KEY_FILE
    )

    return parser.parse_args()


def validate_image_folder(image_folder: Path) -> Path:
    if not image_folder.exists():
        raise FileNotFoundError(f"Directory {image_folder} not found")
    return image_folder


def get_image_files(image_folder: Path) -> list[Path]:
    return sorted(
        [
            f
            for f in image_folder.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]
    )


def main():
    args = parse_args()

    try:
        args.image_folder = validate_image_folder(args.image_folder)
        output_folder = (
            args.output_folder.parent / f"{args.output_folder.name}_{args.backend}"
        )
        output_folder.mkdir(parents=True, exist_ok=True)

        image_files = get_image_files(args.image_folder)

        rate_limit_lock = threading.Lock()

        # Initialize backend
        # Note: You need to make sure your ai_interface.py is compatible with this call structure
        backend = setup_backend(args, rate_limit_lock)

        print(f"Starting OCR v4 with backend: {args.backend}")
        print(f"Output directory: {output_folder}")

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            with tqdm(total=len(image_files), desc="Processing Images") as pbar:
                futures = []
                for img in image_files:
                    future = executor.submit(
                        process_single_image, img, output_folder, args, backend, pbar
                    )
                    futures.append(future)

                # Wait for completion
                for future in futures:
                    try:
                        future.result()
                    except Exception as e:
                        tqdm.write(f"Worker failed: {e}")

    except Exception as e:
        print(f"Fatal Error: {e}")


if __name__ == "__main__":
    main()
