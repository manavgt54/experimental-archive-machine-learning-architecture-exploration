from __future__ import annotations

from typing import Generator, List, Dict, Tuple
import time
import random

from .sequential import SequentialTokenProcessor
from .grammar import GrammarSupport
from .pattern_matching import PatternMatcher


class NeuralTokenStreamer:
	"""Streams tokens word by word with neural-like processing."""
	
	def __init__(self, hash_dataset: Dict[str, str], essay_tokens: List[str]):
		self.hash_dataset = hash_dataset
		self.essay_tokens = essay_tokens
		self.sequential_processor = SequentialTokenProcessor(hash_dataset)
		self.grammar_support = GrammarSupport(hash_dataset)
		self.pattern_matcher = PatternMatcher(essay_tokens)
	
	def stream_neural_tokens(self, question: str, words: List[str], 
						   memory, stream_delay: float = 0.1) -> Generator[Dict, None, None]:
		"""Stream tokens word by word with neural processing information."""
		# Get question tokens
		question_tokens = [t.lower() for t in question.split()]
		question_wave = [self.hash_dataset.get(t, "") for t in question_tokens]
		
		# Get relevant tokens using pattern matching
		relevant_tokens = self.pattern_matcher.get_relevant_essay_tokens(question_tokens, top_n=20)
		
		# Generate base answer
		base_answer = self._generate_base_answer(question, words, relevant_tokens)
		answer_tokens = base_answer.split()
		
		# Process each token with awareness
		comparisons = self.sequential_processor.compare_sequential_tokens(question_tokens, answer_tokens)
		
		# Stream tokens with processing information
		for i, token in enumerate(answer_tokens):
			# Get token processing info
			token_info = self._get_token_processing_info(token, i, answer_tokens, comparisons)
			
			# Simulate neural processing delay
			time.sleep(stream_delay)
			
			yield {
				"token": token,
				"index": i,
				"processing_info": token_info,
				"timestamp": time.time()
			}
	
	def _generate_base_answer(self, question: str, words: List[str], 
							relevant_tokens: List[str]) -> str:
		"""Generate base answer using relevant tokens."""
		if not relevant_tokens:
			return "neural networks are important for machine learning"
		
		# Use relevant tokens as seed
		seed_tokens = relevant_tokens[:8]
		
		# Add grammar structure
		enhanced_tokens = self.grammar_support.enhance_answer_structure(
			seed_tokens, question.split()
		)
		
		return " ".join(enhanced_tokens)
	
	def _get_token_processing_info(self, token: str, index: int, 
								 answer_tokens: List[str], comparisons: List[Dict]) -> Dict:
		"""Get processing information for a token."""
		token_hash = self.hash_dataset.get(token, "")
		
		# Find related comparisons
		related_comparisons = []
		for comp in comparisons:
			for match in comp["best_matches"]:
				if match["answer_token"] == token:
					related_comparisons.append({
						"question_token": comp["question_token"],
						"similarity": match["similarity"],
						"context_score": match["context_score"]
					})
		
		# Calculate token confidence
		confidence = 0.5  # Base confidence
		if related_comparisons:
			avg_similarity = sum(c["similarity"] for c in related_comparisons) / len(related_comparisons)
			avg_context = sum(c["context_score"] for c in related_comparisons) / len(related_comparisons)
			confidence = (avg_similarity + avg_context) / 2
		
		# Determine token role
		role = self._determine_token_role(token, index, answer_tokens)
		
		return {
			"hash": token_hash,
			"confidence": confidence,
			"role": role,
			"related_questions": related_comparisons,
			"context_position": index / len(answer_tokens)
		}
	
	def _determine_token_role(self, token: str, index: int, answer_tokens: List[str]) -> str:
		"""Determine the role of a token in the answer."""
		# Grammar role detection
		grammar_roles = {
			"determiner": ["the", "a", "an"],
			"verb": ["is", "are", "was", "were", "be", "have", "has"],
			"preposition": ["in", "on", "at", "for", "with", "by", "of", "to"],
			"conjunction": ["and", "or", "but", "because", "therefore"],
			"adjective": ["important", "useful", "good", "bad", "big", "small"],
			"noun": ["neural", "network", "learning", "machine", "data", "model"]
		}
		
		for role, words in grammar_roles.items():
			if token in words:
				return role
		
		# Position-based role
		if index == 0:
			return "subject"
		elif index < 3:
			return "predicate"
		else:
			return "object"
	
	def stream_with_awareness(self, question: str, words: List[str], 
							memory, show_processing: bool = True) -> str:
		"""Stream tokens with awareness and return final answer."""
		tokens = []
		processing_log = []
		
		for token_data in self.stream_neural_tokens(question, words, memory):
			tokens.append(token_data["token"])
			
			if show_processing:
				processing_log.append({
					"token": token_data["token"],
					"confidence": token_data["processing_info"]["confidence"],
					"role": token_data["processing_info"]["role"]
				})
		
		# Store in memory
		question_wave = [self.hash_dataset.get(t, "") for t in question.split()]
		answer_hashes = [self.hash_dataset.get(t, "") for t in tokens]
		answer_hashes = [h for h in answer_hashes if h]
		
		# Calculate awareness metrics
		awareness_scores = self.sequential_processor.get_awareness_score(
			question.split(), tokens
		)
		
		# Store enhanced memory
		memory.add_memory(
			question, question_wave, " ".join(tokens), answer_hashes, awareness_scores
		)
		
		return " ".join(tokens)






