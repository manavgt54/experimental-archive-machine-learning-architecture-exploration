from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

BigramGraph = Dict[str, Dict[str, int]]


def build_bigram(tokens: List[str]) -> BigramGraph:
	graph: BigramGraph = defaultdict(lambda: defaultdict(int))
	for a, b in zip(tokens, tokens[1:]):
		graph[a][b] += 1
	return graph


def next_by_bigram(prev: str, graph: BigramGraph) -> str | None:
	cands = graph.get(prev)
	if not cands:
		return None
	total = sum(cands.values())
	# weighted random choice for variety
	r = random.random() * total
	acc = 0.0
	for w, c in cands.items():
		acc += c
		if acc >= r:
			return w
	# fallback deterministic
	return max(cands.items(), key=lambda kv: kv[1])[0]


def sequence_stream(seed_words: List[str], graph: BigramGraph, limit: int) -> List[str]:
	if not seed_words:
		return []
	sequence: List[str] = []
	prev = seed_words[0]
	sequence.append(prev)
	while len(sequence) < limit:
		nxt = next_by_bigram(prev, graph)
		if not nxt:
			# fall back to cycling through seeds
			seed_idx = (len(sequence) - 1) % max(1, len(seed_words))
			nxt = seed_words[seed_idx]
		sequence.append(nxt)
		prev = nxt
	return sequence
















