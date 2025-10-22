from __future__ import annotations

from typing import Dict, List, Tuple
from collections import Counter


def hash_similarity(hash1: str, hash2: str) -> float:
	"""Calculate similarity between two hashes based on shared symbols."""
	if not hash1 or not hash2:
		return 0.0
	
	# Count shared symbols
	shared = 0
	min_len = min(len(hash1), len(hash2))
	for i in range(min_len):
		if hash1[i] == hash2[i]:
			shared += 1
	
	# Normalize by length
	return shared / max(len(hash1), len(hash2))


def symbol_overlap(hash1: str, hash2: str) -> float:
	"""Calculate symbol overlap between two hashes."""
	if not hash1 or not hash2:
		return 0.0
	
	counter1 = Counter(hash1)
	counter2 = Counter(hash2)
	
	# Calculate Jaccard similarity
	intersection = sum((counter1 & counter2).values())
	union = sum((counter1 | counter2).values())
	
	return intersection / union if union > 0 else 0.0


def compare_question_answer(question_hashes: List[str], answer_hashes: List[str]) -> Dict[str, float]:
	"""Compare question hashes with answer hashes and return similarity metrics."""
	if not question_hashes or not answer_hashes:
		return {"similarity": 0.0, "overlap": 0.0, "coherence": 0.0}
	
	# Calculate pairwise similarities
	similarities = []
	overlaps = []
	
	for q_hash in question_hashes:
		for a_hash in answer_hashes:
			sim = hash_similarity(q_hash, a_hash)
			overlap = symbol_overlap(q_hash, a_hash)
			similarities.append(sim)
			overlaps.append(overlap)
	
	# Calculate coherence (how well answer hashes relate to each other)
	answer_coherence = 0.0
	if len(answer_hashes) > 1:
		coherence_pairs = 0
		total_coherence = 0.0
		for i in range(len(answer_hashes)):
			for j in range(i + 1, len(answer_hashes)):
				coherence = hash_similarity(answer_hashes[i], answer_hashes[j])
				total_coherence += coherence
				coherence_pairs += 1
		answer_coherence = total_coherence / coherence_pairs if coherence_pairs > 0 else 0.0
	
	return {
		"similarity": max(similarities) if similarities else 0.0,
		"overlap": max(overlaps) if overlaps else 0.0,
		"coherence": answer_coherence,
		"avg_similarity": sum(similarities) / len(similarities) if similarities else 0.0,
		"avg_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0
	}


def find_best_matches(question_hashes: List[str], answer_hashes: List[str]) -> List[Tuple[str, str, float]]:
	"""Find the best matching pairs between question and answer hashes."""
	matches = []
	
	for q_hash in question_hashes:
		best_match = None
		best_score = 0.0
		
		for a_hash in answer_hashes:
			score = hash_similarity(q_hash, a_hash)
			if score > best_score:
				best_score = score
				best_match = a_hash
		
		if best_match:
			matches.append((q_hash, best_match, best_score))
	
	# Sort by similarity score
	return sorted(matches, key=lambda x: x[2], reverse=True)

























