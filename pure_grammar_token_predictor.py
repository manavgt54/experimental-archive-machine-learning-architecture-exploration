#!/usr/bin/env python3
"""
Pure Grammar Token Predictor - ONLY for grammar sequencing and sentence construction
Uses dataset grammar patterns to predict next tokens for coherent sentences
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset, build_essay_tokens

class PureGrammarTokenPredictor:
    """Pure grammar token predictor - ONLY for sentence sequencing"""
    
    def __init__(self):
        print("📝 INITIALIZING PURE GRAMMAR TOKEN PREDICTOR")
        print("=" * 60)
        
        # Load dataset for grammar patterns
        words = build_ai_dataset(size=500)
        essay_tokens = build_essay_tokens()
        
        print("📊 Building grammar sequence patterns from dataset...")
        self.grammar_sequences = self._build_grammar_sequences(words, essay_tokens)
        self.token_transitions = self._build_token_transitions(words, essay_tokens)
        self.sentence_patterns = self._build_sentence_patterns(essay_tokens)
        
        print(f"✅ Loaded {len(self.grammar_sequences)} grammar sequences")
        print(f"✅ Loaded {len(self.token_transitions)} token transitions")
        print(f"✅ Loaded {len(self.sentence_patterns)} sentence patterns")
        print("✅ Pure Grammar Token Predictor initialized!")
    
    def _build_grammar_sequences(self, words: List[str], essay_tokens: List[str]) -> Dict[str, List[str]]:
        """Build grammar sequence patterns from dataset"""
        sequences = defaultdict(list)
        
        # Create word sequences from the dataset
        for i in range(len(words) - 2):
            seq = words[i:i+3]
            if len(seq) == 3:
                sequences[seq[0]].append(seq)
        
        # Create sequences from essay tokens
        for i in range(len(essay_tokens) - 2):
            seq = essay_tokens[i:i+3]
            if len(seq) == 3:
                sequences[seq[0]].append(seq)
        
        return dict(sequences)
    
    def _build_token_transitions(self, words: List[str], essay_tokens: List[str]) -> Dict[str, Dict[str, int]]:
        """Build token transition probabilities from dataset"""
        transitions = defaultdict(lambda: defaultdict(int))
        
        # Process words
        for word in words:
            tokens = list(word.lower())
            for i in range(len(tokens) - 1):
                current_token = tokens[i]
                next_token = tokens[i + 1]
                transitions[current_token][next_token] += 1
        
        # Process essay tokens
        for i in range(len(essay_tokens) - 1):
            current_word = essay_tokens[i].lower()
            next_word = essay_tokens[i + 1].lower()
            transitions[current_word][next_word] += 1
        
        return dict(transitions)
    
    def _build_sentence_patterns(self, essay_tokens: List[str]) -> Dict[str, List[str]]:
        """Build sentence patterns from essay tokens"""
        patterns = defaultdict(list)
        
        # Look for common sentence starters
        sentence_starters = ['the', 'a', 'an', 'artificial', 'machine', 'neural', 'deep', 'learning', 'intelligence']
        
        for starter in sentence_starters:
            for i, token in enumerate(essay_tokens):
                if token.lower() == starter and i < len(essay_tokens) - 5:
                    # Take next 5 tokens as pattern
                    pattern = essay_tokens[i:i+6]
                    patterns[starter].append(pattern)
        
        return dict(patterns)
    
    def predict_next_token(self, current_tokens: List[str], max_candidates: int = 5) -> Tuple[str, float]:
        """Predict next token based on grammar sequences"""
        if not current_tokens:
            return self._get_random_start_token(), 0.0
        
        current_word = current_tokens[-1].lower()
        
        # Method 1: Use grammar sequences
        if current_word in self.grammar_sequences:
            sequences = self.grammar_sequences[current_word]
            if sequences:
                # Get most common next word from sequences
                next_words = [seq[1] for seq in sequences if len(seq) > 1]
                if next_words:
                    # Count frequency
                    word_counts = Counter(next_words)
                    most_common = word_counts.most_common(1)[0]
                    return most_common[0], most_common[1] / len(next_words)
        
        # Method 2: Use token transitions
        if current_word in self.token_transitions:
            transitions = self.token_transitions[current_word]
            if transitions:
                # Get most common transition
                most_common = max(transitions.items(), key=lambda x: x[1])
                return most_common[0], most_common[1] / sum(transitions.values())
        
        # Method 3: Use sentence patterns
        if len(current_tokens) == 1:  # First word
            if current_word in self.sentence_patterns:
                patterns = self.sentence_patterns[current_word]
                if patterns:
                    # Get most common second word
                    second_words = [pattern[1] for pattern in patterns if len(pattern) > 1]
                    if second_words:
                        word_counts = Counter(second_words)
                        most_common = word_counts.most_common(1)[0]
                        return most_common[0], most_common[1] / len(second_words)
        
        # Fallback: random token
        return self._get_random_token(), 0.0
    
    def _get_random_start_token(self) -> str:
        """Get random starting token"""
        start_tokens = ['artificial', 'machine', 'neural', 'deep', 'learning', 'intelligence', 'the', 'a']
        return random.choice(start_tokens)
    
    def _get_random_token(self) -> str:
        """Get random token from transitions"""
        all_tokens = list(self.token_transitions.keys())
        return random.choice(all_tokens) if all_tokens else 'artificial'
    
    def generate_sentence(self, start_word: str = None, max_length: int = 15) -> str:
        """Generate a sentence using grammar token prediction"""
        if not start_word:
            start_word = self._get_random_start_token()
        
        tokens = [start_word]
        
        for i in range(max_length - 1):
            next_token, confidence = self.predict_next_token(tokens)
            
            # Only add if confidence is reasonable
            if confidence > 0.1 or len(tokens) < 3:
                tokens.append(next_token)
            else:
                break
        
        # Post-process for grammar
        sentence = self._post_process_sentence(tokens)
        return sentence
    
    def _post_process_sentence(self, tokens: List[str]) -> str:
        """Post-process tokens into a proper sentence"""
        if not tokens:
            return "Unable to generate sentence."
        
        # Join tokens
        sentence = " ".join(tokens)
        
        # Capitalize first letter
        sentence = sentence.capitalize()
        
        # Add period if not ending with punctuation
        if not sentence.endswith(('.', '!', '?')):
            sentence += "."
        
        return sentence
    
    def test_grammar_prediction(self):
        """Test grammar token prediction"""
        print("🧪 TESTING PURE GRAMMAR TOKEN PREDICTION")
        print("=" * 60)
        
        # Test 1: Predict next tokens
        print("\n📝 Test 1: Next Token Prediction")
        test_sequences = [
            ['artificial'],
            ['machine'],
            ['neural'],
            ['deep'],
            ['learning']
        ]
        
        for seq in test_sequences:
            next_token, confidence = self.predict_next_token(seq)
            print(f"   '{' '.join(seq)}' -> '{next_token}' (confidence: {confidence:.3f})")
        
        # Test 2: Generate sentences
        print("\n📝 Test 2: Sentence Generation")
        start_words = ['artificial', 'machine', 'neural', 'deep', 'learning']
        
        for start_word in start_words:
            sentence = self.generate_sentence(start_word, max_length=10)
            print(f"   Starting with '{start_word}': {sentence}")
        
        # Test 3: Grammar sequence analysis
        print("\n📝 Test 3: Grammar Sequence Analysis")
        for word in ['artificial', 'machine', 'neural']:
            if word in self.grammar_sequences:
                sequences = self.grammar_sequences[word][:3]  # Show first 3
                print(f"   '{word}' sequences: {sequences}")

def main():
    """Main function to test the pure grammar token predictor"""
    predictor = PureGrammarTokenPredictor()
    predictor.test_grammar_prediction()

if __name__ == "__main__":
    main()








