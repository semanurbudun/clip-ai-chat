# Semanur Büdün - 2026-09-27

import json
import os
from datetime import datetime
from typing import Any, Dict, List


class RecordManager:
    def __init__(self, path: str = "records.json") -> None:
        self.path = path
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    def _load(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def save(self, record: Dict[str, Any]) -> None:
        data = self._load()
        record["zaman"] = datetime.now().isoformat(timespec="seconds")
        data.append(record)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def all_records(self) -> List[Dict[str, Any]]:
        return self._load()