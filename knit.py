import json
import re
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass


# --- CONFIGURATION ---
INPUT_FOLDER = Path("ocr_results_v3_openai")
OUTPUT_FILE = Path("family_tree_v3_openai.json")

# Explicitly ignore these IDs (OCR artifacts/Headers)
BLACKLIST_IDS = {
    "ABBREVIATIONS",
    "BIBLIOGRAPHY",
    "ISSUE",
    "CHILDREN",
    "CONTENTS",
    "PREFACE",
    "INDEX",
    "INTRODUCTION",
    "CHAPTER",
    "APPENDIX",
    "NOTES",
}


def clean_id(pid):
    """Normalizes ID. Allows alphanumeric, hyphens, and dots."""
    if not pid:
        return None
    # Remove asterisks and spaces
    pid = pid.replace("*", "").strip()

    # Keep alphanumeric, hyphens, and dots (for IDs like 5-140.1)
    clean = "".join(c for c in pid if c.isalnum() or c in "-.")

    # Final sanity check: ID must have at least one digit
    if not any(c.isdigit() for c in clean):
        return None

    return clean if clean else None


def is_valid_person(entry):
    """Heuristic to decide if an entry is a person or noise."""
    pid = entry.get("id")
    name = entry.get("name", "")

    # 1. Clean and Validate ID
    cleaned_id = clean_id(pid)
    if not cleaned_id:
        return False

    # 2. Check Blacklist
    if cleaned_id.upper() in BLACKLIST_IDS:
        return False

    # 3. ID Structure Check
    # Real IDs in this book usually have a hyphen (e.g., "1-1", "5-10")
    # or represent specific known formats.
    # We filter out pure numbers like "12" if they appear to be page numbers,
    # but we must be careful not to filter out root ancestors if they lack hyphens.
    # (Assuming most valid IDs in this specific book have hyphens or are Root)
    if "-" not in cleaned_id and cleaned_id != "ROOT" and not cleaned_id[0].isalpha():
        # This catches "12" (Generation header) vs "12-1" (Person)
        # But allows "A-1" or "B-5"
        return False

    # 4. Name shouldn't look like a book title or location
    name_lower = name.lower()
    if "history of" in name_lower or "settlers of" in name_lower:
        return False

    return True


@dataclass
class Page:
    page_num: int
    filename: str
    content: Dict


def load_and_sort_pages(folder: Path) -> List[Page]:
    """Loads JSON files, skips Index pages, and sorts by page number."""
    pages = []
    print(f"Scanning {folder}...")

    if not folder.exists():
        raise ValueError(f"Folder {folder} does not exist")

    for file_path in folder.glob("*.json"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            meta = data.get("page_metadata", {})

            # CRITICAL: Skip pages marked as Index
            if meta.get("is_index"):
                continue

            p_num = meta.get("page_number_printed")
            if p_num is None:
                continue

            scan_filename = meta.get("scan_filename")
            if not scan_filename:
                continue

            content = data.get("content", {})

            pages.append(
                Page(
                    page_num=int(p_num),
                    filename=scan_filename,
                    content=content,
                )
            )
        except Exception as e:
            print(f"Skipping {file_path}: {e}")

    # Sort strictly by the integer page number
    sorted_pages = sorted(pages, key=lambda x: x.page_num)
    print(f"Loaded {len(sorted_pages)} valid pages (excluded indices).")
    return sorted_pages


def validate_and_merge_text(tail: str, head: str) -> str:
    """Merges text fragments while handling hyphens and headers."""
    if not tail:
        return head
    if not head:
        return tail

    clean_tail = tail.strip()
    clean_head = head.strip()

    # Block headers (Short & ALL CAPS or "CHAPTER")
    if len(clean_head) < 30 and (
        clean_head.isupper() or "CHAPTER" in clean_head.upper()
    ):
        return clean_tail

    # Merge hyphens (e.g. "Ved-" + "der" -> "Vedder")
    if clean_tail.endswith("-"):
        return clean_tail[:-1] + clean_head

    # Add space for sentences
    if clean_tail[-1] in ".!?" and clean_head[0].isupper():
        return clean_tail + " " + clean_head

    # Default: Add space
    return clean_tail + " " + clean_head


def extract_children_from_text(text: str) -> List[Dict]:
    """Regex to extract children from raw text (stitching result)."""
    children = []
    if not text:
        return children

    # Matches IDs like "2-1", "D-70", "5-102", "6-338.1"
    # Added \.? to regex to capture dots in IDs
    pattern = re.compile(
        r"(\*?)\s*\b([A-Z0-9]{1,3})-([A-Z0-9]{1,5}\.?[0-9]?)\s+([^,;\n]+?)(?=[,;]|\s\*\d|\s\d+-\d|\n|$)"
    )

    matches = pattern.findall(text)

    # Stop words to cut off metadata bleeding into names
    stop_markers = [
        " b.",
        " d.",
        " m.",
        " bp.",
        " born",
        " died",
        " married",
        " bap.",
        " rec.",
    ]

    for is_asterisk, left_id, right_id, raw_name in matches:
        full_id = f"{left_id}-{right_id}"
        clean_name = raw_name.strip()

        # Safety check: IDs usually aren't "1900-1905" (dates confused as IDs)
        if left_id.isdigit() and int(left_id) > 20:
            continue

        # Aggressive Name Cleaning
        for marker in stop_markers:
            idx = clean_name.lower().find(marker)
            if idx != -1:
                clean_name = clean_name[:idx].strip()
                break

        if not clean_name or (clean_name and clean_name[0].isdigit()):
            continue

        cleaned_id = clean_id(full_id)
        if not cleaned_id:
            continue

        children.append(
            {"id": cleaned_id, "name": clean_name, "has_asterisk": bool(is_asterisk)}
        )
    return children


def is_new_person_entry(text: str) -> Tuple[bool, Dict]:
    """Detects if a new parent entry started in the middle of a text fragment."""
    # Matches "5-101 JOHANNES" or "A-1 AARON"
    pattern = re.compile(
        r"^([A-Z0-9]+-[A-Z0-9\.]+)\s+([A-Z\s\(\)\.]+(?:, Jr\.|, Sr\.|, MD|)?)(?:,)"
    )
    match = pattern.search(text.strip())
    if match:
        raw_id = match.group(1)
        cleaned_id = clean_id(raw_id)

        if not cleaned_id or "-" not in cleaned_id:
            return False, None

        return True, {
            "id": cleaned_id,
            "name": match.group(2).strip(),
            "text": text,
            "children": [],
            "source": "reconstructed_from_text",
        }
    return False, None


def upsert_entry(entry_map: Dict, new_entry: Dict):
    """
    The core logic: Merges a new entry into the existing map.
    Handles duplicate IDs by merging text and combining unique children.
    """
    uid = clean_id(new_entry.get("id"))
    if not uid:
        return

    # Ensure children have clean IDs before processing
    cleaned_new_children = []
    for child in new_entry.get("children", []):
        cid = clean_id(child.get("id"))
        if cid:
            child["id"] = cid
            cleaned_new_children.append(child)
    new_entry["children"] = cleaned_new_children

    if uid not in entry_map:
        # First time seeing this person
        new_entry["id"] = uid
        entry_map[uid] = new_entry
    else:
        # COLLISION: Merge Data
        existing = entry_map[uid]

        # 1. Merge Text
        # (If new text is significantly longer/better, append or replace)
        new_text = new_entry.get("text", "").strip()
        existing_text = existing.get("text", "").strip()

        if new_text:
            if len(new_text) > len(existing_text) + 20:
                # If new text is much longer, it might be the full bio overwriting a fragment
                # But often we want to append if they are different segments
                if existing_text not in new_text:
                    existing["text"] = existing_text + " " + new_text
                else:
                    existing["text"] = new_text
            elif new_text not in existing_text:
                existing["text"] += " " + new_text

        # 2. Merge Children (Deduplicate by ID)
        existing_children_map = {c["id"]: c for c in existing.get("children", [])}

        for child in new_entry.get("children", []):
            if child["id"] not in existing_children_map:
                existing["children"].append(child)
                existing_children_map[child["id"]] = child
            else:
                # If child exists, update asterisk status if true
                if child.get("has_asterisk"):
                    existing_children_map[child["id"]]["has_asterisk"] = True

        # 3. Merge Name (Keep the longer one usually)
        if len(new_entry.get("name", "")) > len(existing.get("name", "")):
            existing["name"] = new_entry.get("name")


def knit_data(sorted_pages: List[Page]) -> List[Dict]:
    # Master dictionary for O(1) lookups and merging
    final_entries_map = {}

    # Dummy root to catch orphans
    root_orphan_catcher = {
        "id": "ROOT",
        "name": "Orphaned Entries",
        "text": "",
        "children": [],
    }
    final_entries_map["ROOT"] = root_orphan_catcher

    current_active_id = "ROOT"
    pending_tail_buffer = ""

    for page in sorted_pages:
        content = page.content
        head_text = content.get("head_fragment", "")
        body_entries = content.get("complete_entries", [])
        tail_text = content.get("tail_fragment", "")

        # --- PHASE 1: STITCHING ---
        stitched_text = validate_and_merge_text(pending_tail_buffer, head_text)

        # --- PHASE 2: ANALYZE STITCH ---
        if stitched_text:
            # 1. Check for children in the stitch
            found_children = extract_children_from_text(stitched_text)
            if found_children:
                active_person = final_entries_map.get(current_active_id)
                if active_person:
                    # Upsert children
                    existing_kids = {c["id"] for c in active_person.get("children", [])}
                    if "children" not in active_person:
                        active_person["children"] = []

                    for child in found_children:
                        if child["id"] not in existing_kids:
                            active_person["children"].append(child)

            # 2. Check if stitch creates a NEW person
            is_new, new_person = is_new_person_entry(stitched_text)
            if is_new and is_valid_person(new_person):
                upsert_entry(final_entries_map, new_person)
                current_active_id = clean_id(new_person["id"])
            else:
                # 3. Append text to current person
                active_person = final_entries_map.get(current_active_id)
                if active_person:
                    if "text" not in active_person:
                        active_person["text"] = ""
                    if stitched_text not in active_person["text"]:
                        active_person["text"] += " " + stitched_text

        # --- PHASE 3: BODY ENTRIES ---
        for entry in body_entries:
            # Ensure keys exist
            if "children" not in entry:
                entry["children"] = []
            if "text" not in entry:
                entry["text"] = ""

            if is_valid_person(entry):
                upsert_entry(final_entries_map, entry)

                # Update pointer to this person so subsequent text appends here
                cid = clean_id(entry.get("id"))
                if cid:
                    current_active_id = cid

        # --- PHASE 4: BUFFER TAIL ---
        pending_tail_buffer = tail_text

    return list(final_entries_map.values())


def main():
    if not INPUT_FOLDER.exists():
        print(f"Error: {INPUT_FOLDER} does not exist.")
        return

    sorted_pages = load_and_sort_pages(INPUT_FOLDER)
    print([p.page_num for p in sorted_pages])
    print([p.filename for p in sorted_pages])
    exit(0)
    full_tree_list = knit_data(sorted_pages)

    print(f"Knitted {len(full_tree_list)} unique merged entries.")

    # Sort for readability (Generation-ID)
    # We rely on length first (1-1 before 10-1) then alphanumeric
    full_tree_list.sort(key=lambda x: (len(x.get("id", "")), x.get("id", "")))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(full_tree_list, f, indent=2)
    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
