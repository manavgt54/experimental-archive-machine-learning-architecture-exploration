from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Dict, List, Tuple


def string_similarity(a: str, b: str) -> float:
	return SequenceMatcher(None, a, b).ratio()


def match_question(question_wave: List[str], question_tokens: List[str],
				  hash_dataset: Dict[str, str]) -> List[Tuple[str, float]]:
	scores: Dict[str, float] = defaultdict(float)
	reverse: Dict[str, str] = {v: k for k, v in hash_dataset.items()}

	# Note: with double-hashed question wave, exact matches are unlikely.
	# Keep the logic in case future modes align hashes.
	for h in question_wave:
		w = reverse.get(h)
		if w:
			scores[w] += 1.0

	# Fuzzy lexical matching for ALL question tokens (double-hash mode)
	for qtok in question_tokens:
		for w in hash_dataset.keys():
			sim = string_similarity(qtok, w)
			if qtok in w or w in qtok:
				sim = max(sim, 0.66)
			if sim > 0.5:
				scores[w] += sim * 0.6

	# Optional: compare double-hash wave to dataset hashes via shared prefix (weak signal)
	for h in question_wave:
		for w, wh in hash_dataset.items():
			shared_prefix = 0
			for ca, cb in zip(h, wh):
				if ca == cb:
					shared_prefix += 1
				else:
					break
			if shared_prefix >= 4:
				scores[w] += 0.3 + 0.05 * (shared_prefix - 4)

	return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
