from dataclasses import dataclass, field
from typing import Any


@dataclass
class PageMetadata:
    page_number_printed: int | None
    is_index: bool
    scan_filename: str

    def __post_init__(self):
        # Validation / Correction
        if self.is_index is None:
            self.is_index = False

        # Ensure page_number_printed is int if possible
        if self.page_number_printed is not None:
            try:
                self.page_number_printed = int(self.page_number_printed)
            except (ValueError, TypeError):
                print(
                    f"Warning: Invalid page number '{self.page_number_printed}' in metadata."
                )
                self.page_number_printed = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageMetadata":
        return cls(
            page_number_printed=data.get("page_number_printed"),
            is_index=data.get("is_index", False),
            scan_filename=data.get("scan_filename", "unknown_filename"),
        )


@dataclass
class Child:
    id: str | None
    name: str
    has_asterisk: bool = False

    def __post_init__(self):
        if self.has_asterisk is None:
            self.has_asterisk = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Child":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            has_asterisk=data.get("has_asterisk", False),
        )


@dataclass
class PersonEntry:
    id: str | None
    name: str
    text: str
    children: list[Child] = field(default_factory=list)

    def __post_init__(self):
        # Ensure children are properly typed (if passed as dicts in init somehow, though from_dict handles this)
        if self.children and isinstance(self.children[0], dict):
            self.children = [Child.from_dict(c) for c in self.children]  # type: ignore

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonEntry":
        children_data = data.get("children", [])
        children_objs = [Child.from_dict(c) for c in children_data]
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            text=data.get("text", ""),
            children=children_objs,
        )


@dataclass
class PageContent:
    head_fragment: str = ""
    complete_entries: list[PersonEntry] = field(default_factory=list)
    tail_fragment: str = ""

    def __post_init__(self):
        if self.head_fragment is None:
            self.head_fragment = ""
        if self.tail_fragment is None:
            self.tail_fragment = ""

        # Double check entries type
        if self.complete_entries and isinstance(self.complete_entries[0], dict):
            self.complete_entries = [
                PersonEntry.from_dict(e) for e in self.complete_entries
            ]  # type: ignore

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageContent":
        entries_data = data.get("complete_entries", [])
        # Handle case where LLM might return null instead of empty list
        if entries_data is None:
            entries_data = []

        entries_objs = [PersonEntry.from_dict(e) for e in entries_data]
        return cls(
            head_fragment=data.get("head_fragment", ""),
            complete_entries=entries_objs,
            tail_fragment=data.get("tail_fragment", ""),
        )


@dataclass
class Page:
    metadata: PageMetadata
    content: PageContent

    @property
    def page_num(self) -> int:
        return (
            self.metadata.page_number_printed
            if self.metadata.page_number_printed is not None
            else -1
        )

    @property
    def filename(self) -> str:
        return self.metadata.scan_filename

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Page":
        meta = PageMetadata.from_dict(data.get("page_metadata", {}))
        content = PageContent.from_dict(data.get("content", {}))
        return cls(metadata=meta, content=content)
