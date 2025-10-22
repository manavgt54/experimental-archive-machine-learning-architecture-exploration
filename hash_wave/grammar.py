from __future__ import annotations

from typing import Dict, List, Tuple, Set
from collections import defaultdict

# Grammar words with their roles and supporting hash patterns
GRAMMAR_WORDS = {
	# Articles and determiners
	"the": {"role": "determiner", "priority": 0.9, "context": "definite"},
	"a": {"role": "determiner", "priority": 0.8, "context": "indefinite"},
	"an": {"role": "determiner", "priority": 0.8, "context": "indefinite"},
	
	# Pronouns
	"it": {"role": "pronoun", "priority": 0.7, "context": "subject"},
	"they": {"role": "pronoun", "priority": 0.7, "context": "subject"},
	"we": {"role": "pronoun", "priority": 0.7, "context": "subject"},
	"you": {"role": "pronoun", "priority": 0.7, "context": "subject"},
	
	# Prepositions
	"in": {"role": "preposition", "priority": 0.8, "context": "location"},
	"on": {"role": "preposition", "priority": 0.8, "context": "location"},
	"at": {"role": "preposition", "priority": 0.8, "context": "location"},
	"for": {"role": "preposition", "priority": 0.8, "context": "purpose"},
	"with": {"role": "preposition", "priority": 0.8, "context": "accompaniment"},
	"by": {"role": "preposition", "priority": 0.8, "context": "agent"},
	"of": {"role": "preposition", "priority": 0.9, "context": "possession"},
	"to": {"role": "preposition", "priority": 0.8, "context": "direction"},
	"from": {"role": "preposition", "priority": 0.8, "context": "source"},
	
	# Conjunctions
	"and": {"role": "conjunction", "priority": 0.9, "context": "addition"},
	"or": {"role": "conjunction", "priority": 0.8, "context": "alternative"},
	"but": {"role": "conjunction", "priority": 0.8, "context": "contrast"},
	"because": {"role": "conjunction", "priority": 0.8, "context": "cause"},
	"therefore": {"role": "conjunction", "priority": 0.7, "context": "result"},
	"however": {"role": "conjunction", "priority": 0.7, "context": "contrast"},
	
	# Verbs
	"is": {"role": "verb", "priority": 0.9, "context": "being"},
	"are": {"role": "verb", "priority": 0.9, "context": "being"},
	"was": {"role": "verb", "priority": 0.8, "context": "being_past"},
	"were": {"role": "verb", "priority": 0.8, "context": "being_past"},
	"be": {"role": "verb", "priority": 0.8, "context": "being"},
	"have": {"role": "verb", "priority": 0.8, "context": "possession"},
	"has": {"role": "verb", "priority": 0.8, "context": "possession"},
	"do": {"role": "verb", "priority": 0.8, "context": "action"},
	"does": {"role": "verb", "priority": 0.8, "context": "action"},
	"can": {"role": "verb", "priority": 0.8, "context": "ability"},
	"will": {"role": "verb", "priority": 0.8, "context": "future"},
	"would": {"role": "verb", "priority": 0.7, "context": "conditional"},
	
	# Adjectives
	"good": {"role": "adjective", "priority": 0.7, "context": "quality"},
	"bad": {"role": "adjective", "priority": 0.7, "context": "quality"},
	"big": {"role": "adjective", "priority": 0.7, "context": "size"},
	"small": {"role": "adjective", "priority": 0.7, "context": "size"},
	"new": {"role": "adjective", "priority": 0.7, "context": "time"},
	"old": {"role": "adjective", "priority": 0.7, "context": "time"},
	"important": {"role": "adjective", "priority": 0.8, "context": "significance"},
	"useful": {"role": "adjective", "priority": 0.8, "context": "utility"},
	
	# Adverbs
	"very": {"role": "adverb", "priority": 0.8, "context": "intensity"},
	"really": {"role": "adverb", "priority": 0.7, "context": "intensity"},
	"also": {"role": "adverb", "priority": 0.8, "context": "addition"},
	"only": {"role": "adverb", "priority": 0.7, "context": "limitation"},
	"just": {"role": "adverb", "priority": 0.7, "context": "time"},
	"now": {"role": "adverb", "priority": 0.8, "context": "time"},
	"then": {"role": "adverb", "priority": 0.8, "context": "time"},
	"here": {"role": "adverb", "priority": 0.7, "context": "location"},
	"there": {"role": "adverb", "priority": 0.7, "context": "location"},
}


class GrammarSupport:
	"""Manages grammar words as supporting hashes for coherent answer generation."""
	
	def __init__(self, hash_dataset: Dict[str, str]):
		self.hash_dataset = hash_dataset
		self.grammar_hashes = self._build_grammar_hashes()
		self.role_patterns = self._build_role_patterns()
	
	def _build_grammar_hashes(self) -> Dict[str, Dict]:
		"""Build grammar word hash mappings."""
		grammar_hashes = {}
		for word, info in GRAMMAR_WORDS.items():
			if word in self.hash_dataset:
				grammar_hashes[word] = {
					"hash": self.hash_dataset[word],
					"role": info["role"],
					"priority": info["priority"],
					"context": info["context"]
				}
		return grammar_hashes
	
	def _build_role_patterns(self) -> Dict[str, List[str]]:
		"""Build patterns for different grammatical roles."""
		patterns = defaultdict(list)
		for word, info in self.grammar_hashes.items():
			patterns[info["role"]].append(word)
		return dict(patterns)
	
	def get_supporting_hashes(self, question_tokens: List[str], 
							answer_tokens: List[str]) -> List[str]:
		"""Get grammar supporting hashes based on question and answer context."""
		supporting_hashes = []
		
		# Add determiners based on question type
		if any(token in ["what", "which"] for token in question_tokens):
			if "the" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["the"]["hash"])
		
		# Add verbs based on question structure
		if any(token in ["how", "why", "when", "where"] for token in question_tokens):
			if "is" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["is"]["hash"])
			if "are" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["are"]["hash"])
		
		# Add prepositions for technical explanations
		if any(token in ["neural", "machine", "deep", "computer"] for token in answer_tokens):
			if "in" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["in"]["hash"])
			if "of" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["of"]["hash"])
			if "for" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["for"]["hash"])
		
		# Add conjunctions for complex explanations
		if len(answer_tokens) > 5:
			if "and" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["and"]["hash"])
			if "or" in self.grammar_hashes:
				supporting_hashes.append(self.grammar_hashes["or"]["hash"])
		
		# Add adjectives for quality descriptions
		if "important" in self.grammar_hashes:
			supporting_hashes.append(self.grammar_hashes["important"]["hash"])
		if "useful" in self.grammar_hashes:
			supporting_hashes.append(self.grammar_hashes["useful"]["hash"])
		
		return supporting_hashes
	
	def enhance_answer_structure(self, answer_tokens: List[str], 
							   question_tokens: List[str]) -> List[str]:
		"""Enhance answer with proper grammar structure."""
		enhanced = []
		
		# Start with appropriate determiner
		if answer_tokens and answer_tokens[0] not in ["the", "a", "an"]:
			if any(token in ["what", "which"] for token in question_tokens):
				enhanced.append("the")
			else:
				enhanced.append("a")
		
		# Add main content
		enhanced.extend(answer_tokens[:3])  # First few content words
		
		# Add connecting verb
		if "is" not in enhanced and "are" not in enhanced:
			enhanced.append("is")
		
		# Add more content with prepositions
		enhanced.extend(answer_tokens[3:6])
		enhanced.append("in")
		enhanced.extend(answer_tokens[6:9])
		
		# Add conjunction for additional info
		if len(answer_tokens) > 9:
			enhanced.append("and")
			enhanced.extend(answer_tokens[9:12])
		
		return enhanced[:15]  # Limit length
