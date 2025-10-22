from __future__ import annotations

from typing import Dict, List, Tuple, Iterable

FINE_TUNE: Dict[tuple[str, str], float] = {
	("neural", "network"): 0.9,
	("learning", "model"): 0.7,
	("transformer", "attention"): 0.85,
	("reinforcement", "policy"): 0.75,
	("privacy", "security"): 0.6,
	("inference", "latency"): 0.5,
	("dataset", "augmentation"): 0.55,
	("alignment", "safety"): 0.65,
}

# Contextual triggers: if any of these appear in question tokens, boost linked terms
CONTEXT_TRIGGERS: Dict[str, List[tuple[str, float]]] = {
	"what": [("ai", 0.5), ("definition", 0.4)],
	"how": [("application", 0.5), ("deployment", 0.4)],
	"used": [("application", 0.5), ("serving", 0.4)],
	"ai": [("mlops", 0.3), ("learning", 0.3)],
}


def apply_fine_tuning(ranked: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
	if not ranked:
		return ranked
	# Boost only the top-scoring source if it has a mapping
	top_word, top_score = ranked[0]
	target_boosts = [(tgt, inc) for (src, tgt), inc in FINE_TUNE.items() if src == top_word]
	if not target_boosts:
		return ranked
	score_map = dict(ranked)
	for tgt, inc in target_boosts:
		score_map[tgt] = score_map.get(tgt, 0.0) + inc * (0.5 + 0.5 * min(1.0, top_score))
	return sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)


def apply_context_boosts(ranked: List[Tuple[str, float]], question_tokens: Iterable[str]) -> List[Tuple[str, float]]:
	if not ranked:
		return ranked
	score_map = dict(ranked)
	for tok in question_tokens:
		for tgt, inc in CONTEXT_TRIGGERS.get(tok, []):
			score_map[tgt] = score_map.get(tgt, 0.0) + inc
	return sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
