from __future__ import annotations

from typing import Dict, List, Tuple, Set
from collections import defaultdict

# Topic patterns for matching questions to essay sections
TOPIC_PATTERNS = {
	"neural_networks": {
		"keywords": ["neural", "network", "deep", "learning", "brain", "neuron"],
		"essay_sections": ["deep learning", "neural networks", "artificial neural networks"],
		"priority": 0.9
	},
	"machine_learning": {
		"keywords": ["machine", "learning", "algorithm", "model", "training", "data"],
		"essay_sections": ["machine learning", "supervised learning", "algorithms"],
		"priority": 0.9
	},
	"computer_vision": {
		"keywords": ["vision", "image", "object", "detection", "recognition", "camera"],
		"essay_sections": ["computer vision", "image recognition", "object detection"],
		"priority": 0.8
	},
	"natural_language": {
		"keywords": ["language", "text", "nlp", "translation", "speech", "word"],
		"essay_sections": ["natural language processing", "language models", "text processing"],
		"priority": 0.8
	},
	"reinforcement": {
		"keywords": ["reinforcement", "reward", "agent", "environment", "policy"],
		"essay_sections": ["reinforcement learning", "agents", "environments"],
		"priority": 0.8
	},
	"transformer": {
		"keywords": ["transformer", "attention", "gpt", "bert", "language model"],
		"essay_sections": ["transformer architecture", "attention mechanisms", "language models"],
		"priority": 0.9
	},
	"applications": {
		"keywords": ["application", "use", "used", "practical", "real", "world"],
		"essay_sections": ["applications", "healthcare", "finance", "manufacturing"],
		"priority": 0.7
	},
	"ethics": {
		"keywords": ["ethics", "bias", "fairness", "privacy", "safety", "responsible"],
		"essay_sections": ["ethical considerations", "bias", "privacy", "safety"],
		"priority": 0.7
	}
}


class PatternMatcher:
	"""Matches question topics to relevant essay sections for coherent answers."""
	
	def __init__(self, essay_tokens: List[str]):
		self.essay_tokens = essay_tokens
		self.topic_scores = self._calculate_topic_scores()
	
	def _calculate_topic_scores(self) -> Dict[str, float]:
		"""Calculate how well each topic is represented in the essay."""
		scores = {}
		essay_text = " ".join(self.essay_tokens).lower()
		
		for topic, info in TOPIC_PATTERNS.items():
			score = 0.0
			for keyword in info["keywords"]:
				if keyword in essay_text:
					score += 1.0
			for section in info["essay_sections"]:
				if section in essay_text:
					score += 2.0  # Higher weight for section matches
			scores[topic] = score * info["priority"]
		
		return scores
	
	def match_question_to_topics(self, question_tokens: List[str]) -> List[Tuple[str, float]]:
		"""Match question tokens to relevant topics."""
		question_text = " ".join(question_tokens).lower()
		topic_matches = []
		
		for topic, info in TOPIC_PATTERNS.items():
			match_score = 0.0
			for keyword in info["keywords"]:
				if keyword in question_text:
					match_score += 1.0
			
			if match_score > 0:
				# Combine with essay representation score
				combined_score = match_score * self.topic_scores.get(topic, 0.1)
				topic_matches.append((topic, combined_score))
		
		return sorted(topic_matches, key=lambda x: x[1], reverse=True)
	
	def get_relevant_essay_tokens(self, question_tokens: List[str], 
								top_n: int = 20) -> List[str]:
		"""Get most relevant essay tokens based on topic matching."""
		topic_matches = self.match_question_to_topics(question_tokens)
		
		if not topic_matches:
			# Fallback to general AI terms
			return self.essay_tokens[:top_n]
		
		# Get tokens from top matching topics
		relevant_tokens = []
		question_text = " ".join(question_tokens).lower()
		
		for topic, score in topic_matches[:3]:  # Top 3 topics
			topic_info = TOPIC_PATTERNS[topic]
			
			# Find essay tokens related to this topic
			for i, token in enumerate(self.essay_tokens):
				token_lower = token.lower()
				
				# Check if token matches topic keywords or sections
				if any(keyword in token_lower for keyword in topic_info["keywords"]):
					relevant_tokens.append(token)
				elif any(section in token_lower for section in topic_info["essay_sections"]):
					relevant_tokens.append(token)
				elif token_lower in topic_info["keywords"]:
					relevant_tokens.append(token)
		
		# Remove duplicates while preserving order
		seen = set()
		unique_tokens = []
		for token in relevant_tokens:
			if token not in seen:
				unique_tokens.append(token)
				seen.add(token)
		
		return unique_tokens[:top_n]
	
	def get_contextual_boost(self, question_tokens: List[str]) -> Dict[str, float]:
		"""Get contextual boost factors for different word types."""
		question_text = " ".join(question_tokens).lower()
		boosts = {}
		
		# Boost technical terms if question is technical
		if any(word in question_text for word in ["what", "how", "why"]):
			boosts["technical"] = 1.5
		
		# Boost application terms if question asks about uses
		if any(word in question_text for word in ["use", "used", "application"]):
			boosts["application"] = 1.3
		
		# Boost definition terms if question asks for definition
		if any(word in question_text for word in ["what", "define", "definition"]):
			boosts["definition"] = 1.4
		
		return boosts






