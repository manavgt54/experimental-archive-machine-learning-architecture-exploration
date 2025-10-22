#!/usr/bin/env python3
"""
Simple raw test using only cause-effect dataset and vectors
"""

import json
import math
from typing import Dict, List

def load_data():
    """Load the cause-effect dataset and vectors."""
    print("📊 Loading data...")
    
    # Load cause-effect pairs
    with open('extracted_cause_effect_dataset.json', 'r') as f:
        cause_effect_data = json.load(f)
        cause_effect_pairs = cause_effect_data['cause_effect_pairs']
    
    # Load comprehensive vectors
    with open('comprehensive_combinatorial_vectors.json', 'r') as f:
        vector_data = json.load(f)
        vectors = vector_data['vectors']
    
    print(f"✅ Loaded {len(cause_effect_pairs)} cause-effect pairs")
    print(f"✅ Loaded {len(vectors)} vectors")
    
    return cause_effect_pairs, vectors

def find_related_words(question_word: str, cause_effect_pairs: List[Dict], vectors: Dict[str, List[float]]) -> List[str]:
    """Find words related to the question word."""
    related_words = []
    question_word_clean = question_word.lower().rstrip('?')
    
    # Find cause-effect relationships
    for pair in cause_effect_pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        
        # If question word is in cause, add effect words
        if question_word_clean in cause_words:
            for effect_word in effect_words:
                if effect_word != question_word_clean and effect_word in vectors:
                    related_words.append(effect_word)
        
        # If question word is in effect, add cause words
        elif question_word_clean in effect_words:
            for cause_word in cause_words:
                if cause_word != question_word_clean and cause_word in vectors:
                    related_words.append(cause_word)
    
    return list(set(related_words))  # Remove duplicates

def calculate_similarity(word1: str, word2: str, vectors: Dict[str, List[float]]) -> float:
    """Calculate cosine similarity between two words."""
    if word1 not in vectors or word2 not in vectors:
        return 0.0
    
    vec1 = vectors[word1]
    vec2 = vectors[word2]
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(a * a for a in vec2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)

def simple_test():
    """Simple test with raw output."""
    print("🧪 SIMPLE RAW TEST")
    print("=" * 40)
    
    # Load data
    cause_effect_pairs, vectors = load_data()
    
    # Simple questions
    questions = [
        "What is artificial?",
        "What is intelligence?", 
        "What is learning?",
        "What is machine?",
        "What is neural?"
    ]
    
    for question in questions:
        print(f"\n📋 QUESTION: {question}")
        print("-" * 30)
        
        # Extract the main word from question
        question_word = question.split()[-1].rstrip('?')
        print(f"🔍 Question word: {question_word}")
        
        # Find related words from cause-effect pairs
        related_words = find_related_words(question_word, cause_effect_pairs, vectors)
        print(f"🔗 Related words from cause-effect: {related_words[:10]}")
        
        # Calculate similarities with vectors
        if question_word in vectors:
            similarities = []
            for other_word in vectors:
                if other_word != question_word:
                    similarity = calculate_similarity(question_word, other_word, vectors)
                    similarities.append((other_word, similarity))
            
            # Sort by similarity
            similarities.sort(key=lambda x: x[1], reverse=True)
            print(f"🎯 Top similar words: {similarities[:5]}")
            
            # Combine related words and similar words
            all_candidates = related_words + [word for word, _ in similarities[:5]]
            unique_candidates = list(set(all_candidates))[:8]
            print(f"✅ Final candidates: {unique_candidates}")
        else:
            print(f"❌ Word '{question_word}' not found in vectors")

if __name__ == "__main__":
    simple_test()





