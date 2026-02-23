"""Persistent tracker for common mistakes and successful approaches per scenario.

Stores entries in a JSON file alongside the API source. Each scenario (task type)
accumulates mistake entries and successful approach entries over time, so the
LLM can query past experience before attempting a task.
"""

import json
import os
import uuid
from datetime import datetime
from typing import Any


class CommonMistakeTracker:
    """Tracks common mistakes and successful approaches per scenario in a JSON file.

    JSON structure::

        {
            "scenarios": {
                "<scenario_name>": {
                    "description": "...",
                    "mistakes": [ ... ],
                    "successful_approaches": [ ... ]
                }
            }
        }
    """

    def __init__(self, file_path: str | None = None) -> None:
        if file_path is None:
            file_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "common_mistakes.json",
            )
        self.file_path = file_path
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not os.path.exists(self.file_path):
            self._write({"scenarios": {}})

    def _read(self) -> dict:
        with open(self.file_path) as f:
            return json.load(f)

    def _write(self, data: dict) -> None:
        with open(self.file_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def _ensure_scenario(self, data: dict, scenario: str, description: str = "") -> dict:
        if scenario not in data["scenarios"]:
            data["scenarios"][scenario] = {
                "description": description,
                "mistakes": [],
                "successful_approaches": [],
            }
        elif description and not data["scenarios"][scenario].get("description"):
            data["scenarios"][scenario]["description"] = description
        return data

    def record_mistake(
        self,
        scenario: str,
        description: str,
        *,
        category: str = "general",
        error_message: str = "",
        code_snippet: str = "",
        resolution: str = "",
        severity: str = "medium",
        context: dict[str, Any] | None = None,
        scenario_description: str = "",
    ) -> str:
        data = self._read()
        data = self._ensure_scenario(data, scenario, scenario_description)

        for existing in data["scenarios"][scenario]["mistakes"]:
            if (
                existing["category"] == category
                and existing["description"] == description
            ):
                existing["frequency"] = existing.get("frequency", 1) + 1
                existing["last_seen"] = datetime.now().isoformat()
                if resolution and not existing.get("resolution"):
                    existing["resolution"] = resolution
                self._write(data)
                return existing["id"]

        entry_id = uuid.uuid4().hex[:12]
        entry = {
            "id": entry_id,
            "timestamp": datetime.now().isoformat(),
            "last_seen": datetime.now().isoformat(),
            "description": description,
            "category": category,
            "error_message": error_message,
            "code_snippet": code_snippet,
            "resolution": resolution,
            "severity": severity,
            "frequency": 1,
            "context": context or {},
        }
        data["scenarios"][scenario]["mistakes"].append(entry)
        self._write(data)
        return entry_id

    def resolve_mistake(self, scenario: str, mistake_id: str, resolution: str) -> bool:
        data = self._read()
        if scenario not in data["scenarios"]:
            return False
        for entry in data["scenarios"][scenario]["mistakes"]:
            if entry["id"] == mistake_id:
                entry["resolution"] = resolution
                self._write(data)
                return True
        return False

    def record_success(
        self,
        scenario: str,
        code: str,
        *,
        description: str = "",
        reward: float = 1.0,
        task_completed: bool = True,
        context: dict[str, Any] | None = None,
        scenario_description: str = "",
    ) -> str:
        data = self._read()
        data = self._ensure_scenario(data, scenario, scenario_description)

        entry_id = uuid.uuid4().hex[:12]
        entry = {
            "id": entry_id,
            "timestamp": datetime.now().isoformat(),
            "description": description,
            "code": code,
            "reward": reward,
            "task_completed": task_completed,
            "context": context or {},
        }
        data["scenarios"][scenario]["successful_approaches"].append(entry)
        self._write(data)
        return entry_id

    def get_mistakes_for_scenario(
        self,
        scenario: str,
        *,
        category: str | None = None,
        min_frequency: int = 1,
        severity: str | None = None,
    ) -> list[dict]:
        data = self._read()
        if scenario not in data["scenarios"]:
            return []
        mistakes = data["scenarios"][scenario]["mistakes"]
        if category:
            mistakes = [m for m in mistakes if m["category"] == category]
        if min_frequency > 1:
            mistakes = [m for m in mistakes if m.get("frequency", 1) >= min_frequency]
        if severity:
            mistakes = [m for m in mistakes if m.get("severity") == severity]
        return sorted(mistakes, key=lambda m: m.get("frequency", 1), reverse=True)

    def get_successes_for_scenario(self, scenario: str) -> list[dict]:
        data = self._read()
        if scenario not in data["scenarios"]:
            return []
        successes = data["scenarios"][scenario]["successful_approaches"]
        return sorted(successes, key=lambda s: s.get("reward", 0), reverse=True)

    def get_scenario_summary(self, scenario: str) -> str:
        data = self._read()
        if scenario not in data["scenarios"]:
            return f"No history recorded for scenario '{scenario}'."

        sc = data["scenarios"][scenario]
        lines = [f"=== Scenario: {scenario} ==="]
        if sc.get("description"):
            lines.append(f"Description: {sc['description']}")

        mistakes = sorted(
            sc.get("mistakes", []),
            key=lambda m: m.get("frequency", 1),
            reverse=True,
        )
        if mistakes:
            lines.append(f"\n--- Common Mistakes ({len(mistakes)} total) ---")
            for m in mistakes[:10]:
                freq = m.get("frequency", 1)
                lines.append(
                    f"  [{m['category']}] (x{freq}, {m['severity']}) {m['description']}"
                )
                if m.get("resolution"):
                    lines.append(f"    Resolution: {m['resolution']}")
        else:
            lines.append("\nNo mistakes recorded.")

        successes = sorted(
            sc.get("successful_approaches", []),
            key=lambda s: s.get("reward", 0),
            reverse=True,
        )
        if successes:
            lines.append(f"\n--- Successful Approaches ({len(successes)} total) ---")
            for s in successes[:5]:
                lines.append(
                    f"  [reward={s.get('reward', '?')}] {s.get('description', '(no description)')}"
                )
                code_preview = s.get("code", "")
                if code_preview:
                    preview_lines = code_preview.strip().splitlines()
                    preview = "\n    ".join(preview_lines[:8])
                    if len(preview_lines) > 8:
                        preview += "\n    ... (truncated)"
                    lines.append(f"    Code:\n    {preview}")
        else:
            lines.append("\nNo successful approaches recorded.")

        return "\n".join(lines)

    def list_scenarios(self) -> list[dict]:
        data = self._read()
        result = []
        for name, sc in data["scenarios"].items():
            result.append({
                "name": name,
                "description": sc.get("description", ""),
                "mistake_count": len(sc.get("mistakes", [])),
                "success_count": len(sc.get("successful_approaches", [])),
            })
        return result

    def get_all_common_mistakes(self, *, min_frequency: int = 2) -> str:
        data = self._read()
        all_mistakes: list[tuple[str, dict]] = []
        for scenario_name, sc in data["scenarios"].items():
            for m in sc.get("mistakes", []):
                if m.get("frequency", 1) >= min_frequency:
                    all_mistakes.append((scenario_name, m))

        if not all_mistakes:
            return "No frequently recurring mistakes found across scenarios."

        all_mistakes.sort(key=lambda x: x[1].get("frequency", 1), reverse=True)
        lines = ["=== Most Common Mistakes Across All Scenarios ==="]
        for scenario_name, m in all_mistakes[:20]:
            freq = m.get("frequency", 1)
            lines.append(
                f"  [{scenario_name}] [{m['category']}] (x{freq}) {m['description']}"
            )
            if m.get("resolution"):
                lines.append(f"    Fix: {m['resolution']}")
        return "\n".join(lines)

    def search_mistakes(self, query: str) -> list[tuple[str, dict]]:
        data = self._read()
        query_lower = query.lower()
        results = []
        for scenario_name, sc in data["scenarios"].items():
            for m in sc.get("mistakes", []):
                searchable = " ".join([
                    m.get("description", ""),
                    m.get("category", ""),
                    m.get("error_message", ""),
                    m.get("resolution", ""),
                ]).lower()
                if query_lower in searchable:
                    results.append((scenario_name, m))
        return results
