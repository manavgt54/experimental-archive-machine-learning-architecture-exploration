from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple, Optional

DEFAULT_PATH = os.path.join("data", "question_wave.json")


def ensure_dir(path: str) -> None:
	dirname = os.path.dirname(path)
	if dirname and not os.path.exists(dirname):
		os.makedirs(dirname, exist_ok=True)


def _resolve_path(path: Optional[str]) -> str:
	return path if path else DEFAULT_PATH


def save_question_wave(question: str, wave: List[str], path: Optional[str] = None) -> None:
	resolved = _resolve_path(path)
	ensure_dir(resolved)
	with open(resolved, "w", encoding="utf-8") as f:
		json.dump({"question": question, "wave": wave}, f, ensure_ascii=False, indent=2)


def load_question_wave(path: Optional[str] = None) -> Tuple[str, List[str]]:
	resolved = _resolve_path(path)
	with open(resolved, "r", encoding="utf-8") as f:
		obj = json.load(f)
	return obj.get("question", ""), obj.get("wave", [])
