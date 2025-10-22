from __future__ import annotations

from typing import Dict, List, Tuple, Generator
from collections import defaultdict

from .comparison import hash_similarity, symbol_overlap


class SequentialTokenProcessor:
	"""Processes tokens sequentially with awareness of previous and next context."""
	
	def __init__(self, hash_dataset: Dict[str, str]):
		self.hash_dataset = hash_dataset
		self.reverse_hash = {v: k for k, v in hash_dataset.items()}
	
	def compare_sequential_tokens(self, question_tokens: List[str], 
								answer_tokens: List[str]) -> List[Dict]:
		"""Compare each question token with previous and next context."""
		comparisons = []
		
		for i, q_token in enumerate(question_tokens):
			q_hash = self.hash_dataset.get(q_token, "")
			if not q_hash:
				continue
			
			# Get previous and next question tokens for context
			prev_q = question_tokens[i-1] if i > 0 else ""
			next_q = question_tokens[i+1] if i < len(question_tokens)-1 else ""
			
			# Find best matches in answer tokens
			best_matches = []
			for j, a_token in enumerate(answer_tokens):
				a_hash = self.hash_dataset.get(a_token, "")
				if not a_hash:
					continue
				
				# Get previous and next answer tokens for context
				prev_a = answer_tokens[j-1] if j > 0 else ""
				next_a = answer_tokens[j+1] if j < len(answer_tokens)-1 else ""
				
				# Calculate similarity
				similarity = hash_similarity(q_hash, a_hash)
				
				# Calculate context awareness
				context_score = self._calculate_context_awareness(
					prev_q, next_q, prev_a, next_a, q_token, a_token
				)
				
				# Combined score
				combined_score = similarity * 0.7 + context_score * 0.3
				
				best_matches.append({
					"answer_token": a_token,
					"answer_index": j,
					"similarity": similarity,
					"context_score": context_score,
					"combined_score": combined_score,
					"prev_context": prev_a,
					"next_context": next_a
				})
			
			# Sort by combined score
			best_matches.sort(key=lambda x: x["combined_score"], reverse=True)
			
			comparisons.append({
				"question_token": q_token,
				"question_index": i,
				"prev_context": prev_q,
				"next_context": next_q,
				"best_matches": best_matches[:3]  # Top 3 matches
			})
		
		return comparisons
	
	def _calculate_context_awareness(self, prev_q: str, next_q: str, 
								   prev_a: str, next_a: str, 
								   q_token: str, a_token: str) -> float:
		"""Calculate how well the context matches between question and answer."""
		context_score = 0.0
		
		# Check if previous tokens are similar
		if prev_q and prev_a:
			prev_q_hash = self.hash_dataset.get(prev_q, "")
			prev_a_hash = self.hash_dataset.get(prev_a, "")
			if prev_q_hash and prev_a_hash:
				prev_sim = hash_similarity(prev_q_hash, prev_a_hash)
				context_score += prev_sim * 0.4
		
		# Check if next tokens are similar
		if next_q and next_a:
			next_q_hash = self.hash_dataset.get(next_q, "")
			next_a_hash = self.hash_dataset.get(next_a, "")
			if next_q_hash and next_a_hash:
				next_sim = hash_similarity(next_q_hash, next_a_hash)
				context_score += next_sim * 0.4
		
		# Check if token types match (grammar awareness)
		grammar_match = self._check_grammar_consistency(q_token, a_token)
		context_score += grammar_match * 0.2
		
		return context_score
	
	def _check_grammar_consistency(self, q_token: str, a_token: str) -> float:
		"""Check if tokens have consistent grammatical roles."""
		# Simple grammar type checking
		question_words = {"what", "how", "why", "when", "where", "which", "who"}
		verbs = {"is", "are", "was", "were", "be", "have", "has", "do", "does", "can", "will"}
		nouns = {"neural", "network", "learning", "machine", "data", "model", "algorithm"}
		
		if q_token in question_words and a_token in verbs:
			return 0.8
		elif q_token in verbs and a_token in nouns:
			return 0.7
		elif q_token in nouns and a_token in nouns:
			return 0.6
		else:
			return 0.3
	
	def get_awareness_score(self, question_tokens: List[str], 
						   answer_tokens: List[str]) -> Dict[str, float]:
		"""Get overall awareness score for the question-answer pair."""
		comparisons = self.compare_sequential_tokens(question_tokens, answer_tokens)
		
		if not comparisons:
			return {"awareness": 0.0, "context_awareness": 0.0, "grammar_awareness": 0.0}
		
		total_similarity = 0.0
		total_context = 0.0
		total_grammar = 0.0
		
		for comp in comparisons:
			if comp["best_matches"]:
				best = comp["best_matches"][0]
				total_similarity += best["similarity"]
				total_context += best["context_score"]
				total_grammar += self._check_grammar_consistency(
					comp["question_token"], best["answer_token"]
				)
		
		count = len(comparisons)
		return {
			"awareness": total_similarity / count,
			"context_awareness": total_context / count,
			"grammar_awareness": total_grammar / count,
			"overall_awareness": (total_similarity + total_context + total_grammar) / (count * 3)
		}






