#!/usr/bin/env python3
"""
Simple answer generator using raw cause-effect and vector data
"""

import json
import math
from typing import Dict, List

def load_data():
    """Load the cause-effect dataset and vectors."""
    with open('extracted_cause_effect_dataset.json', 'r') as f:
        cause_effect_data = json.load(f)
        cause_effect_pairs = cause_effect_data['cause_effect_pairs']
    
    with open('comprehensive_combinatorial_vectors.json', 'r') as f:
        vector_data = json.load(f)
        vectors = vector_data['vectors']
    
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
    
    return list(set(related_words))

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

def generate_simple_answer(question: str, cause_effect_pairs: List[Dict], vectors: Dict[str, List[float]]) -> str:
    """Generate a simple answer using raw data."""
    # Extract the main word from question
    question_word = question.split()[-1].rstrip('?')
    
    if question_word not in vectors:
        return f"I don't have information about '{question_word}'."
    
    # Find related words from cause-effect pairs
    related_words = find_related_words(question_word, cause_effect_pairs, vectors)
    
    # Calculate similarities with vectors
    similarities = []
    for other_word in vectors:
        if other_word != question_word:
            similarity = calculate_similarity(question_word, other_word, vectors)
            similarities.append((other_word, similarity))
    
    # Sort by similarity and get top words
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_similar = [word for word, _ in similarities[:3]]
    
    # Combine related words and similar words
    all_candidates = related_words + top_similar
    unique_candidates = list(set(all_candidates))[:5]
    
    # Generate simple answer
    if unique_candidates:
        answer = f"{question_word.capitalize()} is related to {', '.join(unique_candidates[:3])}."
    else:
        answer = f"{question_word.capitalize()} is a concept in this domain."
    
    return answer

def test_simple_answers():
    """Test simple answer generation."""
    print("🧪 SIMPLE ANSWER GENERATOR TEST")
    print("=" * 50)
    
    # Load data
    cause_effect_pairs, vectors = load_data()
    print(f"✅ Loaded {len(cause_effect_pairs)} cause-effect pairs and {len(vectors)} vectors")
    
    # Test questions
    questions = [
        "What is artificial?",
        "What is intelligence?", 
        "What is learning?",
        "What is machine?",
        "What is neural?",
        "What is network?",
        "What is data?",
        "What is algorithm?"
    ]
    
    for question in questions:
        print(f"\n📋 QUESTION: {question}")
        answer = generate_simple_answer(question, cause_effect_pairs, vectors)
        print(f"✅ ANSWER: {answer}")

if __name__ == "__main__":
    test_simple_answers()





