#!/usr/bin/env python3
"""
Test the integrated system with comprehensive combinatorial vectors
"""

import json
import math
from typing import Dict, List, Tuple, Any, Optional
from integrated_grammar_transformer_system import IntegratedGrammarTransformerSystem

class ComprehensiveVectorSystem(IntegratedGrammarTransformerSystem):
    def __init__(self):
        """Initialize with comprehensive combinatorial vectors."""
        print("🚀 INITIALIZING COMPREHENSIVE VECTOR SYSTEM")
        print("=" * 60)
        
        # Load existing datasets
        self.structured_dataset = self._load_structured_dataset()
        self.cause_effect_attention = self._load_cause_effect_attention()
        self.expanded_dataset = self._build_expanded_dataset()
        
        # Load comprehensive vectors
        self.comprehensive_vectors = self._load_comprehensive_vectors()
        self.coherence_scores = self._load_coherence_scores()
        
        # Initialize components
        from syntax_layer_implementation import SyntaxLayer
        self.syntax_layer = SyntaxLayer()
        
        print(f"✅ Loaded {len(self.structured_dataset)} structured words")
        print(f"✅ Loaded {len(self.cause_effect_attention)} cause-effect relationships")
        print(f"✅ Loaded {len(self.expanded_dataset)} expanded cause-effect pairs")
        print(f"✅ Loaded {len(self.comprehensive_vectors)} comprehensive vectors")
        print(f"✅ Average coherence: {sum(self.coherence_scores.values()) / len(self.coherence_scores):.4f}")
    
    def _load_comprehensive_vectors(self) -> Dict[str, List[float]]:
        """Load comprehensive combinatorial vectors."""
        try:
            with open('comprehensive_combinatorial_vectors.json', 'r') as f:
                data = json.load(f)
                return data.get('vectors', {})
        except FileNotFoundError:
            print("⚠️  comprehensive_combinatorial_vectors.json not found")
            return {}
    
    def _load_coherence_scores(self) -> Dict[str, float]:
        """Load coherence scores."""
        try:
            with open('comprehensive_combinatorial_vectors.json', 'r') as f:
                data = json.load(f)
                return data.get('coherence_scores', {})
        except FileNotFoundError:
            print("⚠️  coherence_scores not found")
            return {}
    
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
    
    def _multi_head_attention(self, query_words: List[str], max_heads: int = 4) -> Dict[str, float]:
        """Enhanced multi-head attention using comprehensive vectors."""
        attention_scores = {}
        
        for word in query_words:
            clean_word = word.rstrip('?.,!').lower()
            
            # Head 1: Comprehensive vector similarity
            comprehensive_score = 0.0
            if clean_word in self.comprehensive_vectors:
                word_vec = self.comprehensive_vectors[clean_word]
                for other_word, other_vec in self.comprehensive_vectors.items():
                    if other_word != clean_word:
                        similarity = self._cosine_similarity(word_vec, other_vec)
                        comprehensive_score += similarity
                comprehensive_score /= len(self.comprehensive_vectors) - 1
            
            # Head 2: Coherence score
            coherence_score = self.coherence_scores.get(clean_word, 0.0)
            
            # Head 3: Cause-effect attention
            causal_score = 0.0
            if clean_word in self.cause_effect_attention:
                causal_score = sum(self.cause_effect_attention[clean_word].values())
                causal_score /= len(self.cause_effect_attention[clean_word])
            
            # Head 4: Expanded dataset relevance
            dataset_score = 0.0
            for pair in self.expanded_dataset:
                if clean_word in pair['cause'].lower() or clean_word in pair['effect'].lower():
                    dataset_score += pair['strength']
            if len(self.expanded_dataset) > 0:
                dataset_score /= len(self.expanded_dataset)
            
            # Combined score with weights
            combined_score = (comprehensive_score * 0.4 + 
                            coherence_score * 0.3 + 
                            causal_score * 0.2 + 
                            dataset_score * 0.1)
            
            attention_scores[word] = combined_score
        
        return attention_scores
    
    def _generate_causal_chain(self, question_words: List[str]) -> List[str]:
        """Generate causal chain using comprehensive vectors."""
        chain = []
        processed_words = set()
        
        for word in question_words:
            clean_word = word.rstrip('?.,!').lower()
            if clean_word in processed_words:
                continue
            
            processed_words.add(clean_word)
            
            # Find related concepts using comprehensive vectors
            related_concepts = []
            
            if clean_word in self.comprehensive_vectors:
                word_vec = self.comprehensive_vectors[clean_word]
                
                # Find most similar words
                similarities = []
                for other_word, other_vec in self.comprehensive_vectors.items():
                    if other_word != clean_word:
                        similarity = self._cosine_similarity(word_vec, other_vec)
                        similarities.append((other_word, similarity))
                
                # Sort by similarity and take top related concepts
                similarities.sort(key=lambda x: x[1], reverse=True)
                for related_word, similarity in similarities[:5]:
                    if similarity > 0.3 and related_word not in processed_words:
                        related_concepts.append((related_word, similarity))
            
            # Also check cause-effect relationships
            if clean_word in self.cause_effect_attention:
                for effect, strength in self.cause_effect_attention[clean_word].items():
                    if strength > 0.5 and effect not in processed_words:
                        related_concepts.append((effect, strength))
            
            # Sort by strength and add to chain
            related_concepts.sort(key=lambda x: x[1], reverse=True)
            for concept, strength in related_concepts[:5]:
                if concept not in processed_words:
                    chain.append(concept)
                    processed_words.add(concept)
        
        return chain

def test_comprehensive_system():
    """Test the comprehensive vector system."""
    print("🚀 TESTING COMPREHENSIVE VECTOR SYSTEM")
    print("=" * 70)
    
    system = ComprehensiveVectorSystem()
    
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
    
    print(f"\n🧪 Testing {len(test_questions)} questions with comprehensive vectors:")
    print("=" * 70)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📋 QUESTION {i}: {question}")
        answer = system.generate_answer(question)
        print(f"✅ ANSWER: {answer}")
        print("-" * 50)

if __name__ == "__main__":
    test_comprehensive_system()





