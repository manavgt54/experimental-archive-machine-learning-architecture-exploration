#!/usr/bin/env python3
"""
Pure vector and chain test - no noise, just vectors and cause-effect chains
Process ALL question words and form a sentence
"""

import json
import math
from typing import Dict, List

def load_data():
    """Load only vectors and cause-effect chains."""
    # Load vectors
    with open('comprehensive_combinatorial_vectors.json', 'r') as f:
        vector_data = json.load(f)
        vectors = vector_data['vectors']
    
    # Load cause-effect pairs
    with open('extracted_cause_effect_dataset.json', 'r') as f:
        cause_effect_data = json.load(f)
        cause_effect_pairs = cause_effect_data['cause_effect_pairs']
    
    return vectors, cause_effect_pairs

def calculate_similarity(word1: str, word2: str, vectors: Dict[str, List[float]]) -> float:
    """Calculate cosine similarity."""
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

def find_chain_connections(words: List[str], cause_effect_pairs: List[Dict]) -> List[str]:
    """Find words connected through cause-effect chains."""
    connected_words = []
    
    for word in words:
        word_clean = word.lower().rstrip('?')
        
        # Find all connections for this word
        for pair in cause_effect_pairs:
            cause_words = pair['cause'].lower().split()
            effect_words = pair['effect'].lower().split()
            
            # If word is in cause, add effects
            if word_clean in cause_words:
                connected_words.extend(effect_words)
            
            # If word is in effect, add causes  
            elif word_clean in effect_words:
                connected_words.extend(cause_words)
    
    return list(set(connected_words))

def process_full_question(question: str, vectors: Dict[str, List[float]], cause_effect_pairs: List[Dict]) -> str:
    """Process the FULL question as one unit, not individual words."""
    # Clean question and treat as full unit
    question_clean = question.lower().rstrip('?')
    question_words = question_clean.split()
    
    # Filter out question indicators but keep the full context
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but'}
    content_phrase = ' '.join([word for word in question_words if word not in question_indicators])
    
    if not content_phrase:
        return "No content found in question."
    
    print(f"🔍 Processing full question: '{content_phrase}'")
    
    # Find ALL cause-effect pairs that contain ANY word from the question
    relevant_pairs = []
    for pair in cause_effect_pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        
        # Check if ANY word from question appears in this pair
        question_content_words = content_phrase.split()
        for q_word in question_content_words:
            if q_word in cause_words or q_word in effect_words:
                relevant_pairs.append(pair)
                break
    
    print(f"🔗 Found {len(relevant_pairs)} relevant cause-effect pairs")
    
    # Extract ALL words from relevant pairs
    all_related_words = []
    for pair in relevant_pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        all_related_words.extend(cause_words)
        all_related_words.extend(effect_words)
    
    # Remove duplicates and question words
    unique_related = list(set(all_related_words))
    filtered_related = [word for word in unique_related if word not in question_indicators]
    
    print(f"📝 Related words from chains: {filtered_related[:10]}")
    
    # Now find vector similarities for the FULL question context
    # Create a combined vector representation of the question
    question_vector = None
    question_words_in_vectors = [word for word in question_words if word in vectors]
    
    if question_words_in_vectors:
        # Average the vectors of question words to create question representation
        question_vectors = [vectors[word] for word in question_words_in_vectors]
        question_vector = [sum(dim) / len(question_vectors) for dim in zip(*question_vectors)]
        print(f"🧠 Created question vector from {len(question_words_in_vectors)} words")
    
    # Find most similar words to the question vector
    similar_words = []
    if question_vector:
        for word, word_vector in vectors.items():
            if word not in question_words:  # Don't include question words themselves
                similarity = calculate_similarity_vectors(question_vector, word_vector)
                similar_words.append((word, similarity))
        
        # Sort by similarity
        similar_words.sort(key=lambda x: x[1], reverse=True)
        top_similar = [word for word, _ in similar_words[:5]]
        print(f"🎯 Top similar words to question: {top_similar}")
    
    # Combine all findings
    final_words = filtered_related + top_similar
    unique_final = list(set(final_words))[:6]  # Take 6 unique words
    
    print(f"✅ Final word selection: {unique_final}")
    
    # Form sentence from the full question context
    if len(unique_final) >= 3:
        sentence = f"{unique_final[0].capitalize()} {unique_final[1]} {unique_final[2]}."
    elif len(unique_final) == 2:
        sentence = f"{unique_final[0].capitalize()} {unique_final[1]}."
    else:
        sentence = f"{unique_final[0].capitalize()} is a concept."
    
    return sentence

def calculate_similarity_vectors(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(a * a for a in vec2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)

def test_pure_vectors_chains():
    """Test with pure vectors and chains only."""
    print("🧪 PURE VECTOR + CHAIN TEST")
    print("=" * 40)
    
    # Load data
    vectors, cause_effect_pairs = load_data()
    print(f"✅ Loaded {len(vectors)} vectors and {len(cause_effect_pairs)} cause-effect pairs")
    
    # Test questions
    questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What is neural network?",
        "How do algorithms process data?",
        "What causes bias in AI?"
    ]
    
    for question in questions:
        print(f"\n📋 QUESTION: {question}")
        answer = process_full_question(question, vectors, cause_effect_pairs)
        print(f"✅ ANSWER: {answer}")
        print("-" * 40)

if __name__ == "__main__":
    test_pure_vectors_chains()
