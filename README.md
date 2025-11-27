# GenealogyOCR

A tool for extracting structured genealogy data from scanned family history books using OCR and LLMs (OpenAI, Google Vertex AI, or Google AI Studio).

## Setup on a Brand New Machine

### Prerequisites

1.  **Python 3.12+**: Ensure Python is installed.
2.  **Git**: Ensure Git is installed.
3.  **uv** (Optional but recommended): This project uses `uv` for dependency management, but standard `pip` works too.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone git@github.com:kylevedder/GenealogyOCR.git
    cd GenealogyOCR
    ```

2.  **Install Dependencies:**

    **Using `uv` (Recommended):**
    ```bash
    uv sync
    ```

    **Using standard `pip`:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r pyproject.toml  # Or manually install dependencies listed below
    pip install google-cloud-aiplatform google-generativeai graphviz openai pillow tqdm
    ```

### Configuration

1.  **API Keys**:
    You will need API keys for the backend you intend to use. Create the following files in the root directory as needed:

    *   `openai_api_key.txt`: Paste your OpenAI API key here.
    *   `studio_api_key.txt`: Paste your Google AI Studio key here.
    *   `gen-lang-client.json`: Place your Google Cloud Service Account JSON here (for Vertex AI).

    *Note: These files are ignored by git to prevent accidental commits.*

2.  **Input Data**:
    Place your scanned book images in a folder (default is `VedderFamilyinAmerica1657-1985`).

### Usage

#### OCR Extraction

Run the parser to extract data from images into JSON files.

```bash
# Using OpenAI (Default)
uv run python ocr_parser.py
```

Arguments:
*   `--backend`: `openai`, `studio`, or `vertex`.
*   `--image-folder`: Path to the directory containing images.
*   `--output-folder`: Path to save the resulting JSON files.
*   `--max-workers`: Number of parallel threads (default: 24).

#### Knitting & Visualization

(Instructions for `knit_clean.py` and `vis.py` if applicable)

To aggregate the JSON pages into a single family tree structure:

```bash
uv run python knit_clean.py
```

To visualize the tree (requires Graphviz):

```bash
uv run python vis.py
```

## Project Structure

*   `ocr_parser.py`: Main script for processing images with LLMs.
*   `genealogy_models.py`: Dataclass definitions for structured data and validation.
*   `knit_clean.py`: Script to combine JSON pages into a coherent tree.
*   `ai_interface/`: Backend wrappers for different AI providers.

