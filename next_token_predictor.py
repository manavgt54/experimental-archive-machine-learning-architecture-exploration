#!/usr/bin/env python3
"""
Next Token Predictor - Probability-based answer generation
Uses dataset in token-vector form to predict next tokens for coherent answers
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

class NextTokenPredictor:
    """Predicts next tokens using probability analysis of dataset"""
    
    def __init__(self):
        print("🧠 INITIALIZING NEXT TOKEN PREDICTOR")
        print("=" * 60)
        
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
        
        # Build token transition probabilities from dataset
        print("📊 Building token transition probabilities...")
        self.token_transitions = self._build_token_transitions(words)
        self.token_probabilities = self._calculate_token_probabilities()
        
        print("✅ Next Token Predictor initialized!")
    
    def _build_token_transitions(self, words: List[str]) -> Dict[str, Dict[str, int]]:
        """Build token transition matrix from dataset"""
        transitions = defaultdict(lambda: defaultdict(int))
        
        # Process each word as a sequence of tokens
        for word in words:
            # Split word into character-level tokens (can be modified for word-level)
            tokens = list(word.lower())
            
            # Build transitions between consecutive tokens
            for i in range(len(tokens) - 1):
                current_token = tokens[i]
                next_token = tokens[i + 1]
                transitions[current_token][next_token] += 1
        
        # Also build word-level transitions from the dataset text
        # This is a simplified approach - in practice, you'd parse the full text
        word_transitions = defaultdict(lambda: defaultdict(int))
        
        # Create word sequences from the dataset
        for i in range(len(words) - 1):
            current_word = words[i].lower()
            next_word = words[i + 1].lower()
            word_transitions[current_word][next_word] += 1
        
        return {
            'char_transitions': dict(transitions),
            'word_transitions': dict(word_transitions)
        }
    
    def _calculate_token_probabilities(self) -> Dict[str, Dict[str, float]]:
        """Calculate probability distributions for token transitions"""
        probabilities = {}
        
        for transition_type, transitions in self.token_transitions.items():
            probabilities[transition_type] = {}
            
            for current_token, next_tokens in transitions.items():
                total_count = sum(next_tokens.values())
                probabilities[transition_type][current_token] = {
                    next_token: count / total_count 
                    for next_token, count in next_tokens.items()
                }
        
        return probabilities
    
    def predict_next_token(self, current_tokens: List[str], transition_type: str = 'word_transitions') -> Tuple[str, float]:
        """Predict the next token given current tokens"""
        if not current_tokens:
            return random.choice(list(self.token_transitions[transition_type].keys())), 0.0
        
        current_token = current_tokens[-1].lower()
        
        if current_token in self.token_probabilities[transition_type]:
            # Get probability distribution for next tokens
            next_token_probs = self.token_probabilities[transition_type][current_token]
            
            # Select next token based on probability
            tokens = list(next_token_probs.keys())
            probabilities = list(next_token_probs.values())
            
            # Use weighted random selection
            next_token = np.random.choice(tokens, p=probabilities)
            confidence = next_token_probs[next_token]
            
            return next_token, confidence
        else:
            # Fallback: return random token
            all_tokens = list(self.token_transitions[transition_type].keys())
            return random.choice(all_tokens), 0.0
    
    def generate_coherent_answer(self, question: str, max_tokens: int = 20) -> str:
        """Generate coherent answer using next token prediction"""
        print(f"\n🎯 GENERATING COHERENT ANSWER FOR: '{question}'")
        print("=" * 60)
        
        # Step 1: Get mathematical keywords from question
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
        
        # Step 5: Generate coherent sequence using next token prediction
        print("🎲 Step 5: Next token prediction...")
        answer_tokens = []
        
        # Start with a relevant word
        if meaningful_words:
            start_word = random.choice(meaningful_words[:5])
            answer_tokens.append(start_word)
            print(f"   Starting with: {start_word}")
        
        # Generate next tokens
        for i in range(max_tokens - 1):
            if not answer_tokens:
                break
                
            next_token, confidence = self.predict_next_token(answer_tokens, 'word_transitions')
            
            # Only add if confidence is reasonable and token is meaningful
            if confidence > 0.01 and len(next_token) > 2:
                answer_tokens.append(next_token)
                print(f"   Token {i+2}: {next_token} (confidence: {confidence:.3f})")
            else:
                # Try to find a better token from our meaningful words
                if meaningful_words:
                    better_token = random.choice(meaningful_words)
                    if better_token not in answer_tokens:
                        answer_tokens.append(better_token)
                        print(f"   Token {i+2}: {better_token} (from meaningful words)")
        
        # Step 6: Post-process for coherence
        print("✨ Step 6: Post-processing for coherence...")
        final_answer = self._post_process_answer(answer_tokens, question)
        
        return final_answer
    
    def _post_process_answer(self, tokens: List[str], question: str) -> str:
        """Post-process tokens to create coherent answer"""
        if not tokens:
            return "Unable to generate answer."
        
        # Basic grammar rules
        answer = " ".join(tokens)
        
        # Capitalize first letter
        answer = answer.capitalize()
        
        # Add period if not ending with punctuation
        if not answer.endswith(('.', '!', '?')):
            answer += "."
        
        # Try to make it more coherent by adding connecting words
        if len(tokens) > 3:
            # Insert connecting words at strategic positions
            words = answer.split()
            if len(words) > 4:
                # Add "is" or "are" after first word if it makes sense
                if words[0].lower() in ['artificial', 'machine', 'neural', 'deep']:
                    words.insert(1, 'is')
                elif words[0].lower() in ['networks', 'algorithms', 'systems']:
                    words.insert(1, 'are')
            
            answer = " ".join(words)
        
        return answer
    
    def test_coherent_generation(self):
        """Test coherent answer generation"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING COHERENT ANSWER GENERATION")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer = self.generate_coherent_answer(question, max_tokens=15)
            
            print(f"\n🎯 FINAL ANSWER: {answer}")
            
            # Evaluate answer quality
            word_count = len(answer.split())
            meaningful_words = len([w for w in answer.split() if len(w) > 3])
            technical_terms = len([w for w in answer.split() if w.lower() in 
                                 ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai']])
            
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {word_count}")
            print(f"  - Meaningful words: {meaningful_words}")
            print(f"  - Technical terms: {technical_terms}")
            print(f"  - Coherence: {'Good' if word_count > 5 and meaningful_words > 3 else 'Needs improvement'}")

def main():
    """Main function to test the next token predictor"""
    predictor = NextTokenPredictor()
    predictor.test_coherent_generation()

if __name__ == "__main__":
    main()
