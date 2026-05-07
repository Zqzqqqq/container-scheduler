from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FOUNDATION_FORBIDDEN = {"ch3", "ch4", "ch5"}
CHAPTERS = {"ch3", "ch4", "ch5"}


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def test_foundation_does_not_import_chapter_packages():
    for path in (REPO_ROOT / "foundation").rglob("*.py"):
        imports = _top_level_imports(path)
        assert not (imports & FOUNDATION_FORBIDDEN), f"{path} imports chapter code: {imports & FOUNDATION_FORBIDDEN}"


def test_chapters_do_not_import_each_other():
    for chapter in CHAPTERS:
        siblings = CHAPTERS - {chapter}
        for path in (REPO_ROOT / chapter).rglob("*.py"):
            imports = _top_level_imports(path)
            assert not (imports & siblings), f"{path} imports sibling chapter code: {imports & siblings}"
