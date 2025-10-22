#!/usr/bin/env python3
"""
INTEGRATED GRAMMAR-TRANSFORMER SYSTEM
Combines syntax layer, expanded cause-effect dataset, and improved transformer-like processing
to generate grammatically correct answers with proper causal reasoning.
"""

import json
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import math
import random
from syntax_layer_implementation import SyntaxLayer
from text_mining_cause_effect_extractor import CauseEffectExtractor

class IntegratedGrammarTransformerSystem:
    def __init__(self):
        """Initialize the integrated system with all components."""
        print("🚀 INITIALIZING INTEGRATED GRAMMAR-TRANSFORMER SYSTEM")
        print("=" * 60)
        
        # Load existing datasets
        self.structured_dataset = self._load_structured_dataset()
        self.semantic_vectors = self._load_semantic_vectors()
        self.cause_effect_attention = self._load_cause_effect_attention()
        
        # Initialize components
        self.syntax_layer = SyntaxLayer()
        self.extractor = CauseEffectExtractor()
        
        # Build expanded dataset
        self.expanded_dataset = self._build_expanded_dataset()
        
        print(f"✅ Loaded {len(self.structured_dataset)} structured words")
        print(f"✅ Loaded {len(self.semantic_vectors)} semantic vectors")
        print(f"✅ Loaded {len(self.cause_effect_attention)} cause-effect relationships")
        print(f"✅ Built {len(self.expanded_dataset)} expanded cause-effect pairs")
    
    def _load_structured_dataset(self) -> Dict:
        """Load the structured manual dataset."""
        try:
            with open('structured_manual_dataset.json', 'r') as f:
                data = json.load(f)
                return data.get('word_connections', {})
        except FileNotFoundError:
            print("⚠️  structured_manual_dataset.json not found")
            return {}
    
    def _load_semantic_vectors(self) -> Dict[str, List[float]]:
        """Load semantic vectors."""
        try:
            with open('ai_semantic_vectors.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print("⚠️  ai_semantic_vectors.json not found")
            return {}
    
    def _load_cause_effect_attention(self) -> Dict[str, Dict[str, float]]:
        """Load cause-effect attention weights."""
        try:
            with open('structured_manual_dataset.json', 'r') as f:
                data = json.load(f)
                attention = {}
                for word, info in data.get('word_connections', {}).items():
                    if 'connections' in info and 'causes' in info['connections']:
                        attention[word] = {
                            cause: details['strength'] 
                            for cause, details in info['connections']['causes'].items()
                        }
                return attention
        except FileNotFoundError:
            print("⚠️  Cause-effect attention not found")
            return {}
    
    def _build_expanded_dataset(self) -> List[Dict]:
        """Build expanded dataset using text mining."""
        try:
            with open('extracted_cause_effect_dataset.json', 'r') as f:
                data = json.load(f)
                return data.get('cause_effect_pairs', [])
        except FileNotFoundError:
            print("⚠️  extracted_cause_effect_dataset.json not found, building new dataset")
            return self.extractor.build_initial_dataset(target_size=100)
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def _calculate_causal_probability(self, cause: str, effect: str) -> float:
        """Calculate causal probability P(effect | cause) from dataset frequency."""
        # Count occurrences in expanded dataset
        cause_count = 0
        cause_effect_count = 0
        
        for pair in self.expanded_dataset:
            if cause.lower() in pair['cause'].lower():
                cause_count += 1
                if effect.lower() in pair['effect'].lower():
                    cause_effect_count += 1
        
        if cause_count == 0:
            return 0.0
        
        return cause_effect_count / cause_count
    
    def _multi_head_attention(self, query_words: List[str], max_heads: int = 4) -> Dict[str, float]:
        """Multi-head attention with causal probability weighting."""
        attention_scores = {}
        
        for word in query_words:
            clean_word = word.rstrip('?.,!').lower()
            
            # Head 1: Semantic similarity
            semantic_score = 0.0
            if clean_word in self.semantic_vectors:
                word_vec = self.semantic_vectors[clean_word]
                for other_word, other_vec in self.semantic_vectors.items():
                    if other_word != clean_word:
                        similarity = self._cosine_similarity(word_vec, other_vec)
                        semantic_score += similarity
                semantic_score /= len(self.semantic_vectors) - 1
            
            # Head 2: Cause-effect attention
            causal_score = 0.0
            if clean_word in self.cause_effect_attention:
                causal_score = sum(self.cause_effect_attention[clean_word].values())
                causal_score /= len(self.cause_effect_attention[clean_word])
            
            # Head 3: Causal probability
            probability_score = 0.0
            for pair in self.expanded_dataset:
                if clean_word in pair['cause'].lower():
                    probability_score += pair['strength']
            if len(self.expanded_dataset) > 0:
                probability_score /= len(self.expanded_dataset)
            
            # Head 4: Combined score
            combined_score = (semantic_score * 0.3 + 
                            causal_score * 0.4 + 
                            probability_score * 0.3)
            
            attention_scores[word] = combined_score
        
        return attention_scores
    
    def _generate_causal_chain(self, question_words: List[str]) -> List[str]:
        """Generate causal chain based on question words."""
        chain = []
        processed_words = set()
        
        for word in question_words:
            clean_word = word.rstrip('?.,!').lower()
            if clean_word in processed_words:
                continue
            
            processed_words.add(clean_word)
            
            # Find related concepts through cause-effect relationships
            related_concepts = []
            
            # From structured dataset
            if clean_word in self.cause_effect_attention:
                for effect, strength in self.cause_effect_attention[clean_word].items():
                    if strength > 0.5:
                        related_concepts.append((effect, strength))
            
            # From expanded dataset - look for both cause and effect matches
            for pair in self.expanded_dataset:
                cause_words = pair['cause'].lower().split()
                effect_words = pair['effect'].lower().split()
                
                # If current word is in cause, add effect words
                if clean_word in cause_words and pair['strength'] > 0.5:
                    for effect_word in effect_words:
                        if len(effect_word) > 3 and effect_word not in processed_words:
                            related_concepts.append((effect_word, pair['strength']))
                
                # If current word is in effect, add cause words
                elif clean_word in effect_words and pair['strength'] > 0.5:
                    for cause_word in cause_words:
                        if len(cause_word) > 3 and cause_word not in processed_words:
                            related_concepts.append((cause_word, pair['strength']))
            
            # Sort by strength and add to chain
            related_concepts.sort(key=lambda x: x[1], reverse=True)
            for concept, strength in related_concepts[:5]:  # Top 5 related concepts
                if concept not in processed_words:
                    chain.append(concept)
                    processed_words.add(concept)
        
        return chain
    
    def _apply_softmax_selection(self, words_with_scores: Dict[str, float]) -> List[str]:
        """Apply softmax to select most relevant words."""
        if not words_with_scores:
            return []
        
        # Convert to list and apply softmax
        words = list(words_with_scores.keys())
        scores = list(words_with_scores.values())
        
        # Apply softmax
        exp_scores = [math.exp(score) for score in scores]
        sum_exp = sum(exp_scores)
        probabilities = [exp_score / sum_exp for exp_score in exp_scores]
        
        # Select top words based on probability
        word_prob_pairs = list(zip(words, probabilities))
        word_prob_pairs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top words (excluding question indicators)
        question_indicators = {
            'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but',
            'question', 'inquiry', 'query', 'ask', 'asking', 'asked', 'questions',
            'who', 'when', 'where', 'why', 'which', 'whose', 'whom'
        }
        selected_words = []
        
        for word, prob in word_prob_pairs:
            clean_word = word.rstrip('?.,!').lower()
            if clean_word not in question_indicators and prob > 0.05:  # Lower threshold
                selected_words.append(word)
        
        # If still no words, take top 3 regardless of probability
        if not selected_words and word_prob_pairs:
            for word, prob in word_prob_pairs[:3]:
                clean_word = word.rstrip('?.,!').lower()
                if clean_word not in question_indicators:
                    selected_words.append(word)
        
        return selected_words[:5]  # Return top 5 words
    
    def generate_answer(self, question: str) -> str:
        """Generate a grammatically correct answer using integrated system."""
        print(f"\n🧠 PROCESSING QUESTION: {question}")
        print("-" * 50)
        
        # Step 1: Extract question words
        question_words = question.lower().split()
        
        # Step 2: Calculate multi-head attention
        attention_scores = self._multi_head_attention(question_words)
        
        # Step 3: Generate causal chain
        causal_chain = self._generate_causal_chain(question_words)
        
        # Step 4: Combine attention scores with causal chain
        all_words = list(attention_scores.keys()) + causal_chain
        combined_scores = {}
        
        for word in all_words:
            clean_word = word.rstrip('?.,!').lower()
            score = attention_scores.get(word, 0.0)
            
            # Boost score if word is in causal chain
            if word in causal_chain:
                score += 0.5
            
            combined_scores[word] = score
        
        # Step 5: Apply softmax selection
        selected_words = self._apply_softmax_selection(combined_scores)
        
        # Step 6: Generate grammatical sentence
        if selected_words:
            answer = self.syntax_layer.generate_grammatical_sentence(selected_words, question)
        else:
            answer = "I need more information to provide a comprehensive answer."
        
        print(f"📝 Selected words: {selected_words}")
        print(f"🎯 Generated answer: {answer}")
        
        return answer

def test_integrated_system():
    """Test the integrated grammar-transformer system."""
    print("🚀 TESTING INTEGRATED GRAMMAR-TRANSFORMER SYSTEM")
    print("=" * 70)
    
    system = IntegratedGrammarTransformerSystem()
    
    # Test questions
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What is the relationship between neural networks and deep learning?",
        "How do algorithms process data?",
        "What causes bias in AI systems?",
        "How does training data affect model performance?",
        "What is the connection between privacy and machine learning?",
        "How do neural networks learn patterns?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions:")
    print("=" * 70)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📋 QUESTION {i}: {question}")
        answer = system.generate_answer(question)
        print(f"✅ ANSWER: {answer}")
        print("-" * 50)

if __name__ == "__main__":
    test_integrated_system()
