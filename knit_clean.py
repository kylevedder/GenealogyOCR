import json
from pathlib import Path

from genealogy_models import Page

# --- CONFIGURATION ---
INPUT_FOLDER = Path("ocr_results_v3_openai")
OUTPUT_FILE = Path("family_tree_v3_openai.json")


def load_and_sort_pages(folder: Path) -> list[Page]:
    """Loads JSON files, skips Index pages, and sorts by page number."""
    pages = []
    print(f"Scanning {folder}...")

    if not folder.exists():
        raise ValueError(f"Folder {folder} does not exist")

    for file_path in folder.glob("*.json"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Use the marshaling logic
            page = Page.from_dict(data)

            # CRITICAL: Skip pages marked as Index
            if page.metadata.is_index:
                continue

            # Skip pages without a valid page number
            if page.metadata.page_number_printed is None:
                print(f"Skipping {file_path.name}: Missing page number")
                continue

            # Ensure filename is set from the file path if missing in metadata
            if (
                not page.metadata.scan_filename
                or page.metadata.scan_filename == "placeholder"
            ):
                raise ValueError(f"Missing scan filename for {file_path.name}")

            pages.append(page)

        except Exception as e:
            print(f"Skipping {file_path}: {e}")

    # Sort strictly by the integer page number
    sorted_pages = sorted(pages, key=lambda x: x.page_num)
    print(f"Loaded {len(sorted_pages)} valid pages (excluded indices).")
    return sorted_pages


def main():
    if not INPUT_FOLDER.exists():
        print(f"Error: {INPUT_FOLDER} does not exist.")
        return

    sorted_pages = load_and_sort_pages(INPUT_FOLDER)
    # print("Loaded Pages (Page Num):", [p.page_num for p in sorted_pages])
    id_lst = []
    for page in sorted_pages:
        for entry in page.content.complete_entries:
            id_lst.append(entry.id)
    print(f"Found {len(id_lst)} IDs")
    print(id_lst)
    exit(0)


if __name__ == "__main__":
    main()
