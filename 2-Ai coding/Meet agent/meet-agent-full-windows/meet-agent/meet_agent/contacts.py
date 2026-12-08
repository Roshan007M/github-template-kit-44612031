"""A tiny local address book (contacts.json) so you only give someone's email once."""
from __future__ import annotations

import json
import re
from pathlib import Path

_TITLES = r"^(?:dr|prof|mr|mrs|ms)\.?\s+"


def _key(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


class Contacts:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, list[str]] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text() or "{}")
                for k, v in raw.items():
                    emails = [v] if isinstance(v, str) else list(v)
                    self.data[_key(k)] = [e.strip().lower() for e in emails if e]
            except (json.JSONDecodeError, AttributeError):
                print(f"(couldn't read {self.path}, ignoring it)")

    def lookup(self, name: str | None) -> list[str] | None:
        if not name:
            return None
        k = _key(name)
        if k in self.data:
            return list(self.data[k])
        bare = re.sub(_TITLES, "", k)
        for key, emails in self.data.items():
            if re.sub(_TITLES, "", key) == bare:
                return list(emails)
        # unique first-name match: "John" -> "john smith"
        if " " not in bare:
            hits = [v for key, v in self.data.items() if re.sub(_TITLES, "", key).split(" ")[0] == bare]
            if len(hits) == 1:
                return list(hits[0])
        return None

    def remember(self, name: str | None, emails: list[str]) -> bool:
        if not name or not emails:
            return False
        k = _key(name)
        if self.data.get(k) == emails:
            return False
        self.data[k] = list(emails)
        self.path.write_text(json.dumps(
            {key: (v[0] if len(v) == 1 else v) for key, v in sorted(self.data.items())}, indent=2) + "\n")
        return True
