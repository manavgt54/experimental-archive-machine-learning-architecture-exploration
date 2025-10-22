from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from .comparison import hash_similarity, symbol_overlap


class HashMemory:
	"""Stores and retrieves question-answer hash pairs for semantic matching."""
	
	def __init__(self, memory_path: str = "data/hash_memory.json"):
		self.memory_path = memory_path
		self.memories: List[Dict] = []
		self.load_memories()
	
	def ensure_dir(self, path: str) -> None:
		dirname = os.path.dirname(path)
		if dirname and not os.path.exists(dirname):
			os.makedirs(dirname, exist_ok=True)
	
	def load_memories(self) -> None:
		"""Load existing memories from file."""
		if os.path.exists(self.memory_path):
			with open(self.memory_path, "r", encoding="utf-8") as f:
				self.memories = json.load(f)
		else:
			self.memories = []
	
	def save_memories(self) -> None:
		"""Save memories to file."""
		self.ensure_dir(self.memory_path)
		with open(self.memory_path, "w", encoding="utf-8") as f:
			json.dump(self.memories, f, ensure_ascii=False, indent=2)
	
	def add_memory(self, question: str, question_hashes: List[str], 
				   answer_text: str, answer_hashes: List[str], 
				   similarity_metrics: Dict[str, float]) -> None:
		"""Add a new question-answer memory."""
		memory = {
			"question": question,
			"question_hashes": question_hashes,
			"answer_text": answer_text,
			"answer_hashes": answer_hashes,
			"similarity_metrics": similarity_metrics,
			"timestamp": len(self.memories)  # Simple counter as timestamp
		}
		self.memories.append(memory)
		self.save_memories()
	
	def search_relevant_memories(self, question_hashes: List[str], 
								similarity_threshold: float = 0.3) -> List[Dict]:
		"""Search for memories with similar question hashes."""
		relevant_memories = []
		
		for memory in self.memories:
			# Calculate similarity between current question and stored question
			max_similarity = 0.0
			perfect_matches = 0
			structural_matches = 0
			
			for q_hash in question_hashes:
				for stored_q_hash in memory["question_hashes"]:
					sim = hash_similarity(q_hash, stored_q_hash)
					max_similarity = max(max_similarity, sim)
					
					# Count perfect matches (100% similarity)
					if sim >= 0.9:
						perfect_matches += 1
					
					# Count structural matches (symbol overlap)
					overlap = symbol_overlap(q_hash, stored_q_hash)
					if overlap >= 0.5:
						structural_matches += 1
			
			# Enhanced scoring with match factors
			match_factor = 1.0
			if perfect_matches > 0:
				match_factor = 1.0 + (perfect_matches * 0.1)  # Boost for perfect matches
			
			# Apply structural diversity bonus
			if structural_matches > 0 and max_similarity < 0.9:
				match_factor += (structural_matches * 0.05)  # Small boost for structural matches
			
			adjusted_similarity = max_similarity * match_factor
			
			if adjusted_similarity >= similarity_threshold:
				relevant_memories.append({
					"memory": memory,
					"similarity": adjusted_similarity,
					"original_similarity": max_similarity,
					"perfect_matches": perfect_matches,
					"structural_matches": structural_matches,
					"match_factor": match_factor
				})
		
		# Sort by adjusted similarity
		return sorted(relevant_memories, key=lambda x: x["similarity"], reverse=True)
	
	def get_answer_hashes_from_memories(self, question_hashes: List[str], 
									   similarity_threshold: float = 0.3) -> List[str]:
		"""Get answer hashes from relevant memories."""
		relevant_memories = self.search_relevant_memories(question_hashes, similarity_threshold)
		answer_hashes = []
		
		for rel_mem in relevant_memories:
			answer_hashes.extend(rel_mem["memory"]["answer_hashes"])
		
		return answer_hashes
	
	def get_enhanced_answer_hashes(self, question_hashes: List[str], 
								  original_answer_hashes: List[str],
								  similarity_threshold: float = 0.3) -> List[str]:
		"""Combine original answer hashes with relevant memory hashes."""
		relevant_memories = self.search_relevant_memories(question_hashes, similarity_threshold)
		
		# Enhanced selection based on match quality
		enhanced_hashes = []
		
		# Add original hashes first
		enhanced_hashes.extend(original_answer_hashes)
		
		# Add hashes from high-quality matches
		for rel_mem in relevant_memories:
			memory = rel_mem["memory"]
			similarity = rel_mem["similarity"]
			perfect_matches = rel_mem.get("perfect_matches", 0)
			structural_matches = rel_mem.get("structural_matches", 0)
			
			# Weight by match quality
			if similarity >= 0.9 or perfect_matches > 0:
				# High confidence: add all answer hashes
				enhanced_hashes.extend(memory["answer_hashes"])
			elif similarity >= 0.7 or structural_matches > 0:
				# Medium confidence: add half the answer hashes
				enhanced_hashes.extend(memory["answer_hashes"][:len(memory["answer_hashes"])//2])
			else:
				# Low confidence: add a few answer hashes
				enhanced_hashes.extend(memory["answer_hashes"][:3])
		
		# Deduplicate while preserving order
		seen = set()
		unique_hashes = []
		for h in enhanced_hashes:
			if h not in seen:
				unique_hashes.append(h)
				seen.add(h)
		
		return unique_hashes
	
	def get_memory_stats(self) -> Dict[str, int]:
		"""Get statistics about stored memories."""
		return {
			"total_memories": len(self.memories),
			"total_question_hashes": sum(len(m["question_hashes"]) for m in self.memories),
			"total_answer_hashes": sum(len(m["answer_hashes"]) for m in self.memories)
		}
	
	def list_memories(self, limit: int = 10) -> List[Dict]:
		"""List recent memories."""
		return self.memories[-limit:] if self.memories else []
