#!/usr/bin/env python3
"""
Test Math + Grammar Only - No vectors or relations
Uses only mathematical processing and pure grammar token predictor
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
from pure_grammar_token_predictor import PureGrammarTokenPredictor

class MathGrammarOnlySystem:
    """System using only mathematical processing and grammar token predictor"""
    
    def __init__(self):
        print("🧠 INITIALIZING MATH + GRAMMAR ONLY SYSTEM")
        print("=" * 60)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = {w: w for w in words}
        
        print("🔢 Loading mathematical processor...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        # Initialize pure grammar token predictor
        print("📝 Initializing pure grammar token predictor...")
        self.grammar_predictor = PureGrammarTokenPredictor()
        
        print("✅ Math + Grammar Only System initialized!")
    
    def generate_answer(self, question: str) -> str:
        """Generate answer using only mathematical processing and grammar"""
        print(f"\n🎯 GENERATING ANSWER FOR: '{question}'")
        print("=" * 60)
        
        # Step 1: Get mathematical keywords ONLY
        print("🔢 Step 1: Mathematical keyword extraction...")
        equation = self.processor.question_to_equation(question)
        similarities = self.processor.calculate_similarity_scores(equation)
        math_keywords = [word for word, score in similarities[:10]]
        print(f"   Mathematical keywords: {math_keywords[:5]}")
        
        # Step 2: Use mathematical keyword chaining
        print("🔗 Step 2: Mathematical keyword chaining...")
        try:
            chained_answer = self.processor.generate_mathematical_answer(question)
            print(f"   Chained answer preview: {chained_answer[:100]}...")
        except Exception as e:
            print(f"   Error in keyword chaining: {e}")
            chained_answer = ""
        
        # Step 3: Combine mathematical insights
        print("🌟 Step 3: Combining mathematical insights...")
        candidate_words = set()
        
        # Add mathematical keywords
        candidate_words.update(math_keywords[:8])
        
        # Filter to meaningful words
        meaningful_words = [w for w in candidate_words if len(w) > 2 and w.isalpha()]
        print(f"   Candidate words: {len(meaningful_words)}")
        
        # Step 4: Use pure grammar token predictor for sentence construction
        print("📝 Step 4: Grammar-based sentence construction...")
        
        # Choose best starting word based on question type
        start_word = self._choose_start_word(question, meaningful_words)
        print(f"   Starting with: {start_word}")
        
        # Generate sentence using grammar predictor
        sentence = self.grammar_predictor.generate_sentence(start_word, max_length=12)
        print(f"   Generated sentence: {sentence}")
        
        # Step 5: Enhance with meaningful words if needed
        print("✨ Step 5: Enhancing with meaningful words...")
        enhanced_answer = self._enhance_with_meaningful_words(sentence, meaningful_words)
        
        return enhanced_answer
    
    def _choose_start_word(self, question: str, meaningful_words: List[str]) -> str:
        """Choose the best starting word based on question type"""
        question_lower = question.lower()
        
        # Priority words for different question types
        if 'what' in question_lower:
            priority_words = ['artificial', 'intelligence', 'machine', 'neural', 'deep']
        elif 'how' in question_lower:
            priority_words = ['neural', 'networks', 'work', 'process', 'learn']
        elif 'why' in question_lower:
            priority_words = ['important', 'useful', 'beneficial', 'advantage']
        elif 'when' in question_lower:
            priority_words = ['history', 'development', 'evolution', 'timeline']
        elif 'where' in question_lower:
            priority_words = ['application', 'industry', 'field', 'domain']
        else:
            priority_words = ['artificial', 'intelligence', 'machine', 'learning']
        
        # Find the best match in meaningful words
        for priority_word in priority_words:
            for candidate in meaningful_words:
                if priority_word in candidate.lower() or candidate.lower() in priority_word:
                    return candidate
        
        # Fallback to first meaningful word or default
        return meaningful_words[0] if meaningful_words else 'artificial'
    
    def _enhance_with_meaningful_words(self, sentence: str, meaningful_words: List[str]) -> str:
        """Enhance sentence with meaningful words if it's too short"""
        words = sentence.split()
        
        # If sentence is too short, add meaningful words
        if len(words) < 8:
            # Add meaningful words that aren't already in the sentence
            used_words = set(word.lower() for word in words)
            available_words = [w for w in meaningful_words if w.lower() not in used_words]
            
            if available_words:
                # Add 2-3 meaningful words
                additional_words = available_words[:3]
                enhanced_words = words + additional_words
                sentence = " ".join(enhanced_words)
        
        return sentence
    
    def test_math_grammar_system(self):
        """Test the math + grammar only system"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING MATH + GRAMMAR ONLY SYSTEM")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer = self.generate_answer(question)
            
            print(f"\n🎯 FINAL ANSWER: {answer}")
            
            # Evaluate answer quality
            word_count = len(answer.split())
            meaningful_words = len([w for w in answer.split() if len(w) > 3])
            technical_terms = len([w for w in answer.split() if w.lower() in 
                                 ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai', 'deep', 'algorithm', 'data', 'model', 'system']])
            
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {word_count}")
            print(f"  - Meaningful words: {meaningful_words}")
            print(f"  - Technical terms: {technical_terms}")
            print(f"  - Coherence: {'Excellent' if word_count > 8 and meaningful_words > 5 and technical_terms > 2 else 'Good' if word_count > 5 and meaningful_words > 3 else 'Needs improvement'}")

def main():
    """Main function to test the math + grammar only system"""
    system = MathGrammarOnlySystem()
    system.test_math_grammar_system()

if __name__ == "__main__":
    main()








