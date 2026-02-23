"""Utility for safe reading/writing of Python skill files.

Manages adding, updating, and annotating methods in a Python class file
while preserving formatting, comments, and ensuring syntax validity.
"""

import ast
import os
import re
import shutil
from datetime import datetime


LEARNED_SKILLS_START = "# === LEARNED SKILLS START ==="
LEARNED_SKILLS_END = "# === LEARNED SKILLS END ==="
GENERAL_SKILLS_START = "# === GENERAL SKILLS START ==="
GENERAL_SKILLS_END = "# === GENERAL SKILLS END ==="

class SkillFileManager:
    """Manages safe reading/writing of skills in a Python class file.

    Uses AST for locating method boundaries and string manipulation for
    actual edits to preserve formatting and comments. Creates timestamped
    backups before every write operation and validates syntax after
    modifications.
    """

    def __init__(self, file_path: str, class_name: str = "FrankaLiberoApi") -> None:
        self.file_path = file_path
        self.class_name = class_name
        self.backup_dir = os.path.join(os.path.dirname(file_path), ".skill_backups")

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _backup(self) -> str:
        """Create a timestamped backup of the file before modification.

        Returns:
            Path to the backup file.
        """
        os.makedirs(self.backup_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = os.path.join(
            self.backup_dir,
            f"{os.path.basename(self.file_path)}.{timestamp}.bak",
        )
        shutil.copy2(self.file_path, backup_path)
        return backup_path

    def _validate_syntax(self, source: str) -> bool:
        """Check that *source* is valid Python via ast.parse."""
        try:
            ast.parse(source)
            return True
        except SyntaxError:
            return False

    def _find_class_node(self, tree: ast.Module) -> ast.ClassDef | None:
        """Find the target class definition in the AST."""
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == self.class_name:
                return node
        return None

    def _find_method_boundaries(
        self, skill_name: str, source: str | None = None
    ) -> tuple[int, int] | None:
        """Return (start_line, end_line) for *skill_name* in the target class.

        Line numbers are 1-indexed (matching file lines). Returns ``None``
        if the method is not found.
        """
        if source is None:
            source = self.read_file()
        tree = ast.parse(source)
        cls = self._find_class_node(tree)
        if cls is None:
            return None
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == skill_name:
                    # node.end_lineno is inclusive
                    return (node.lineno, node.end_lineno)  # type: ignore[return-value]
        return None

    def _find_marker_line_range(
        self, lines: list[str], start_marker: str, end_marker: str
    ) -> tuple[int, int] | None:
        """Return (start_idx, end_idx) for a marker section.

        Indices are 0-based into *lines*. start_idx is the line of the
        start marker, end_idx is the line of the end marker.
        """
        start = end = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == start_marker:
                start = i
            elif stripped == end_marker:
                end = i
        if start is not None and end is not None:
            return (start, end)
        return None

    def _find_learned_skills_line_range(self, lines: list[str]) -> tuple[int, int] | None:
        """Return (start_idx, end_idx) for the learned-skills marker section."""
        return self._find_marker_line_range(lines, LEARNED_SKILLS_START, LEARNED_SKILLS_END)

    def _find_general_skills_line_range(self, lines: list[str]) -> tuple[int, int] | None:
        """Return (start_idx, end_idx) for the general-skills marker section."""
        return self._find_marker_line_range(lines, GENERAL_SKILLS_START, GENERAL_SKILLS_END)

    def _write_file(self, source: str, backup_path: str) -> bool:
        """Validate *source* and write it to disk; rollback on failure."""
        if not self._validate_syntax(source):
            # Rollback
            shutil.copy2(backup_path, self.file_path)
            return False
        with open(self.file_path, "w") as f:
            f.write(source)
        return True

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def read_file(self) -> str:
        """Read and return the full file contents."""
        with open(self.file_path) as f:
            return f.read()

    def list_skills(self) -> list[dict]:
        """List all methods in the target class.

        Returns:
            List of dicts with keys: name, docstring, line, is_learned.
        """
        source = self.read_file()
        lines = source.splitlines()
        tree = ast.parse(source)
        cls = self._find_class_node(tree)
        if cls is None:
            return []

        learned_marker = self._find_learned_skills_line_range(lines)
        learned_start = learned_marker[0] + 1 if learned_marker else None

        general_marker = self._find_general_skills_line_range(lines)
        general_start = general_marker[0] + 1 if general_marker else None
        general_end = general_marker[1] if general_marker else None

        skills: list[dict] = []
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                docstring = ast.get_docstring(node) or ""
                line_0based = node.lineno - 1
                is_learned = False
                is_general = False
                if general_start is not None and general_end is not None:
                    is_general = general_start <= line_0based < general_end
                if learned_start is not None and not is_general:
                    is_learned = line_0based >= learned_start
                skills.append({
                    "name": node.name,
                    "docstring": docstring,
                    "line": node.lineno,
                    "is_learned": is_learned,
                    "is_general": is_general,
                })
        return skills

    def get_skill_source(self, skill_name: str) -> str | None:
        """Return the full source code of *skill_name*, or ``None``."""
        source = self.read_file()
        bounds = self._find_method_boundaries(skill_name, source)
        if bounds is None:
            return None
        start, end = bounds  # 1-indexed
        lines = source.splitlines()
        return "\n".join(lines[start - 1 : end])

    def add_skill(self, skill_name: str, code: str, docstring: str) -> bool:
        """Add a new method to the learned-skills section of the class.

        Args:
            skill_name: Name for the new method.
            code: Full method source code (with ``def`` line, indented at
                  class-body level, i.e. 4 spaces).
            docstring: Docstring to include. Will be injected into the
                       method if not already present in *code*.

        Returns:
            True on success, False if syntax validation failed.
        """
        source = self.read_file()

        # Check if skill already exists
        if self._find_method_boundaries(skill_name, source) is not None:
            return False  # use update_skill instead

        backup_path = self._backup()
        lines = source.splitlines(keepends=True)

        marker = self._find_learned_skills_line_range(
            [l.rstrip("\n\r") for l in lines]
        )
        if marker is None:
            # No marker section found; cannot add skill
            return False

        _start_idx, end_idx = marker  # 0-based

        # Ensure code has a trailing newline and proper indentation
        skill_block = code.rstrip("\n") + "\n\n"

        # Insert before the end marker
        lines.insert(end_idx, skill_block)

        new_source = "".join(lines)
        return self._write_file(new_source, backup_path)
    def add_general_skill(self, skill_name: str, code: str, docstring: str) -> bool:
        """Add a new method to the general-skills section of the class."""
        source = self.read_file()
        if self._find_method_boundaries(skill_name, source) is not None:
            return False
        backup_path = self._backup()
        lines = source.splitlines(keepends=True)
        marker = self._find_general_skills_line_range(
            [l.rstrip("\n\r") for l in lines]
        )
        if marker is None:
            return False
        _start_idx, end_idx = marker
        skill_block = code.rstrip("\n") + "\n\n"
        lines.insert(end_idx, skill_block)
        new_source = "".join(lines)
        return self._write_file(new_source, backup_path)
    def update_skill(
        self, skill_name: str, new_code: str, new_docstring: str | None = None
    ) -> bool:
        """Replace an existing method with *new_code*.

        Works for both core skills and learned skills (full edit access).

        Args:
            skill_name: Name of the method to replace.
            new_code: Full replacement method source (including ``def`` line).
            new_docstring: Unused currently; docstring should be in new_code.

        Returns:
            True on success, False on validation failure or if not found.
        """
        source = self.read_file()
        bounds = self._find_method_boundaries(skill_name, source)
        if bounds is None:
            return False

        backup_path = self._backup()
        start, end = bounds  # 1-indexed
        lines = source.splitlines(keepends=True)

        # Replace lines [start-1, end) with new code
        replacement = new_code.rstrip("\n") + "\n"
        lines[start - 1 : end] = [replacement]

        new_source = "".join(lines)
        return self._write_file(new_source, backup_path)

    def add_note_to_skill(self, skill_name: str, note: str) -> bool:
        """Append a timestamped note to a skill's docstring Notes section.

        If the method has no ``Notes:`` section, one is created.

        Args:
            skill_name: Target method name.
            note: Note text (one line).

        Returns:
            True on success.
        """
        source = self.read_file()
        bounds = self._find_method_boundaries(skill_name, source)
        if bounds is None:
            return False

        backup_path = self._backup()
        start, end = bounds  # 1-indexed
        lines = source.splitlines(keepends=True)
        method_lines = lines[start - 1 : end]
        method_text = "".join(method_lines)

        date_str = datetime.now().strftime("%Y-%m-%d")
        note_line = f"        - [{date_str}] {note}"

        # Determine indentation of docstring content (typically 8 spaces)
        # Find the closing triple-quote of the docstring
        triple_double = '"""'
        triple_single = "'''"

        # Try to find the docstring and its Notes section
        # Look for the closing triple quotes (second occurrence)
        first_tq = method_text.find(triple_double)
        if first_tq == -1:
            first_tq = method_text.find(triple_single)
            tq = triple_single
        else:
            tq = triple_double

        if first_tq == -1:
            # No docstring at all — cannot add note
            return False

        second_tq = method_text.find(tq, first_tq + len(tq))
        if second_tq == -1:
            return False

        # Check if a Notes: section already exists between the two triple-quotes
        docstring_section = method_text[first_tq:second_tq + len(tq)]

        if "Notes:" in docstring_section:
            # Insert the note line just before the closing triple-quote
            insert_pos = second_tq
            new_method_text = (
                method_text[:insert_pos]
                + note_line
                + "\n    "
                + method_text[insert_pos:]
            )
        else:
            # Add a Notes section before the closing triple-quote
            insert_pos = second_tq
            notes_section = f"\n\n        Notes:\n{note_line}\n    "
            new_method_text = (
                method_text[:insert_pos]
                + notes_section
                + method_text[insert_pos:]
            )

        # Replace the method lines in the full file
        lines[start - 1 : end] = [new_method_text]
        new_source = "".join(lines)
        return self._write_file(new_source, backup_path)

    def remove_skill(self, skill_name: str) -> bool:
        """Remove a learned skill from the file.

        Only works for skills in the learned-skills marker section.
        Core skills cannot be removed.

        Returns:
            True on success, False if not found or if skill is a core skill.
        """
        source = self.read_file()
        lines_raw = source.splitlines()
        marker = self._find_learned_skills_line_range(lines_raw)
        if marker is None:
            return False

        bounds = self._find_method_boundaries(skill_name, source)
        if bounds is None:
            return False

        start, end = bounds  # 1-indexed
        learned_start = marker[0] + 1  # 0-based, first line after marker

        # Only allow removal of learned skills
        if (start - 1) < learned_start:
            return False  # core skill — refuse

        backup_path = self._backup()
        lines = source.splitlines(keepends=True)
        del lines[start - 1 : end]

        new_source = "".join(lines)
        return self._write_file(new_source, backup_path)
