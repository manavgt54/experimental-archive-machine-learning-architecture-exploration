from __future__ import annotations

import hashlib
from typing import Dict

HEX_TO_SYMBOL = {
	"0": "!", "1": "@", "2": "#", "3": "$", "4": "%", "5": "^", "6": "&", "7": "*",
	"8": "(", "9": ")", "a": "-", "b": "_", "c": "+", "d": "=", "e": "[", "f": "]",
}


def word_to_hash(word: str, length: int = 16) -> str:
	w = word.strip().lower()
	digest = hashlib.sha1(w.encode("utf-8")).hexdigest()
	mapped = "".join(HEX_TO_SYMBOL[h] for h in digest)
	return mapped[:length]


def build_hash_dataset(words: list[str], length: int = 16) -> Dict[str, str]:
	return {w: word_to_hash(w, length=length) for w in words}

























