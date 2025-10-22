#!/usr/bin/env python3
"""
Complete Hybrid System - Uses all components properly
1. Mathematical processing for keywords
2. Vector embeddings for relationships  
3. Relation chains for insights
4. Pure grammar token predictor for sentence construction
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
from pure_grammar_token_predictor import PureGrammarTokenPredictor

class CompleteHybridSystem:
    """Complete hybrid system using all components properly"""
    
    def __init__(self):
        print("🧠 INITIALIZING COMPLETE HYBRID SYSTEM")
        print("=" * 70)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = {w: w for w in words}
        
        print("📂 Loading vector embeddings and relationships...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        # Load relation chains
        print("🔗 Loading relation chains...")
        try:
            with open("relation_chains.json", 'r') as f:
                chains_data = json.load(f)
            self.relation_chains = chains_data.get('chains', {})
            print(f"✅ Loaded relation chains for {len(self.relation_chains)} words")
        except Exception as e:
            print(f"❌ Error loading relation chains: {e}")
            self.relation_chains = {}
        
        # Initialize pure grammar token predictor
        print("📝 Initializing pure grammar token predictor...")
        self.grammar_predictor = PureGrammarTokenPredictor()
        
        print("✅ Complete Hybrid System initialized!")
    
    def generate_answer(self, question: str) -> str:
        """Generate answer using all components properly"""
        print(f"\n🎯 GENERATING ANSWER FOR: '{question}'")
        print("=" * 70)
        
        # Step 1: Get mathematical keywords
        print("🔢 Step 1: Mathematical keyword extraction...")
        equation = self.processor.question_to_equation(question)
        similarities = self.processor.calculate_similarity_scores(equation)
        math_keywords = [word for word, score in similarities[:10]]
        print(f"   Mathematical keywords: {math_keywords[:5]}")
        
        # Step 2: Get vector-based related words
        print("🧮 Step 2: Vector-based word relationships...")
        question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
        vector_insights = {}
        
        for word in question_words[:3]:
            if word in self.processor.word_embeddings:
                related = self.processor.find_most_related_words(word, top_k=5)
                if related:
                    vector_insights[word] = [w for w, _ in related]
        
        print(f"   Vector insights: {vector_insights}")
        
        # Step 3: Get relation chain insights
        print("🔗 Step 3: Relation chain analysis...")
        chain_insights = {}
        for word in question_words[:3]:
            if word in self.relation_chains:
                chains = self.relation_chains[word][:2]
                if chains:
                    chain_words = []
                    for chain in chains:
                        chain_words.extend(chain['path'][1:3])  # Take next 2 words from each chain
                    chain_insights[word] = chain_words
        
        print(f"   Chain insights: {chain_insights}")
        
        # Step 4: Combine all insights into candidate words
        print("🌟 Step 4: Combining all insights...")
        candidate_words = set()
        
        # Add mathematical keywords
        candidate_words.update(math_keywords[:8])
        
        # Add vector insights
        for word, related in vector_insights.items():
            candidate_words.update(related[:3])
        
        # Add chain insights
        for word, chain_words in chain_insights.items():
            candidate_words.update(chain_words[:3])
        
        # Filter to meaningful words
        meaningful_words = [w for w in candidate_words if len(w) > 2 and w.isalpha()]
        print(f"   Candidate words: {len(meaningful_words)}")
        
        # Step 5: Use pure grammar token predictor for sentence construction
        print("📝 Step 5: Grammar-based sentence construction...")
        
        # Choose best starting word based on question type
        start_word = self._choose_start_word(question, meaningful_words)
        print(f"   Starting with: {start_word}")
        
        # Generate sentence using grammar predictor
        sentence = self.grammar_predictor.generate_sentence(start_word, max_length=12)
        print(f"   Generated sentence: {sentence}")
        
        # Step 6: Enhance with meaningful words if needed
        print("✨ Step 6: Enhancing with meaningful words...")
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
    
    def test_hybrid_system(self):
        """Test the complete hybrid system"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING COMPLETE HYBRID SYSTEM")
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
    """Main function to test the complete hybrid system"""
    system = CompleteHybridSystem()
    system.test_hybrid_system()

if __name__ == "__main__":
    main()








