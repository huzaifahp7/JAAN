"""Storage backend for memory: persisting, querying, and retrieving records."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Set

from jaan.brain.schemas import MemoryNote, MemorySource, utc_now_iso

_WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> Set[str]:
    """Lowercase word set, punctuation dropped, so 'mode?' still matches 'mode'."""
    return set(_WORD_RE.findall(text.lower()))


class MemoryStore:
    def __init__(self, path: str | Path = "data/memory/memories.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add_note(
        self,
        text: str,
        tags: List[str] | None = None,
        source: MemorySource = MemorySource.USER_EXPLICIT,
        confidence: float = 1.0,
    ) -> MemoryNote:
        note = MemoryNote(
            text=text.strip(),
            tags=tags or [],
            source=source,
            confidence=confidence,
        )

        with self.path.open("a", encoding="utf-8") as f:
            f.write(note.model_dump_json() + "\n")

        return note

    def list_notes(self) -> List[MemoryNote]:
        if not self.path.exists():
            return []

        notes: List[MemoryNote] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    notes.append(MemoryNote.model_validate_json(line))

        return notes

    def search(self, query: str, top_k: int = 5) -> List[MemoryNote]:
        """
        Simple keyword overlap search.
        Later: replace with embeddings + vector DB.
        """
        notes = self.list_notes()
        if not notes:
            return []

        query_terms = tokenize(query)

        scored = []
        for note in notes:
            text_terms = tokenize(note.text)
            tag_terms = set(tag.lower() for tag in note.tags)

            score = len(query_terms & text_terms) + 2 * len(query_terms & tag_terms)
            scored.append((score, note))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [note for score, note in scored[:top_k] if score > 0]

    def update_note(self, note_id: str, new_text: str) -> MemoryNote | None:
        notes = self.list_notes()
        updated: MemoryNote | None = None

        for note in notes:
            if note.id == note_id:
                note.text = new_text.strip()
                note.updated_at = utc_now_iso()
                updated = note
                break

        if updated is None:
            return None

        self._rewrite(notes)
        return updated

    def _rewrite(self, notes: List[MemoryNote]) -> None:
        with self.path.open("w", encoding="utf-8") as f:
            for note in notes:
                f.write(note.model_dump_json() + "\n")