"""
Automated static pattern, file-extension, and JSON-schema hygiene checks.

Scope note (Finding 11):
  These static checks verify that tracked text/JSON files and filenames in the
  working tree contain no internal CMS analysis-note or PAS/CWR identifiers,
  no CERNBox links, no PDF/ROOT binary attachments, no NaN/Inf JSON tokens, and
  no unexpected experimental data keys. Static pattern matching cannot by itself
  certify the scientific provenance of numerical constants or past Git history;
  all physical input constants in src/ppb_rho_anisotropy/ must carry explicit
  peer-reviewed journal citations in code and README.md.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = [
    re.compile(r"\bAN[-_ ]?\d{4}[/_-]\d{3}\b", re.IGNORECASE),
    re.compile(r"\b(?:HIN|EXO|SMP|TOP|B2G|HIG|BPH|FSQ|MUO|EGM|JME|TRK)[-_]\d{2}[-_]\d{3}\b", re.IGNORECASE),
    re.compile(r"cernbox\.cern\.ch", re.IGNORECASE),
    re.compile(r"\bCMS\s+(?:Preliminary|Internal|Unpublished)\b", re.IGNORECASE),
    re.compile(r"\bAN\s+v\d+\b"),
    re.compile(r"\bPaper\s+v\d+\b"),
]

TEXT_EXTENSIONS = {".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml"}
FORBIDDEN_EXTENSIONS = {".pdf", ".root"}


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part.startswith(".git") or part in ("__pycache__", ".pytest_cache", ".venv") for part in rel_parts):
            continue
        if any(part.endswith(".egg-info") for part in rel_parts):
            continue
        files.append(p)
    return files


def _assert_all_finite(obj: Any, location: str) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj} at {location}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{location}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{location}[{i}]")


def test_no_forbidden_binary_documents() -> None:
    for path in iter_repo_files():
        assert path.suffix.lower() not in FORBIDDEN_EXTENSIONS, f"Forbidden document file in repo: {path}"


def test_no_internal_cms_identifiers_in_text_files() -> None:
    for path in iter_repo_files():
        if path.suffix.lower() not in TEXT_EXTENSIONS or path.name == ".gitignore":
            continue
        content = path.read_text(encoding="utf-8")
        for pat in FORBIDDEN_PATTERNS:
            match = pat.search(content)
            assert match is None, f"Forbidden internal identifier '{match.group(0)}' found in {path}"


def test_results_json_are_finite_and_free_of_internal_data_keys() -> None:
    results_dir = REPO_ROOT / "results"
    if not results_dir.exists():
        return
    for jpath in results_dir.glob("*.json"):
        payload_str = jpath.read_text(encoding="utf-8")
        data = json.loads(payload_str)
        assert isinstance(data, dict)
        _assert_all_finite(data, jpath.name)
        lowered = payload_str.lower()
        assert "cms_data" not in lowered, f"Unpublished CMS data key found in {jpath}"
        assert "an_starlight" not in lowered, f"Internal AN histogram key found in {jpath}"
        assert "an_pythia" not in lowered, f"Internal AN histogram key found in {jpath}"
