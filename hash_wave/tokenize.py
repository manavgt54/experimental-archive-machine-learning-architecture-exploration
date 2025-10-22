from __future__ import annotations

import re
from typing import Dict, List

WORD_RE = re.compile(r"[a-zA-Z0-9_\-]+")


def tokenize(text: str) -> List[str]:
	return [t.lower() for t in WORD_RE.findall(text)]


def question_to_wave(question: str, hash_dataset: Dict[str, str], placeholder_prefix: str = "~") -> List[str]:
	from .hashing import word_to_hash
	tokens = tokenize(question)
	wave: List[str] = []
	for tok in tokens:
		# Single-hash so question and dataset are aligned
		wave.append(word_to_hash(tok, length=16))
	return wave
