#!/usr/bin/env python3
"""
Test the massive dataset performance
"""

import json
import math
from typing import Dict, List

def load_massive_data():
    """Load the massive dataset."""
    with open('massive_dataset.json', 'r') as f:
        data = json.load(f)
    return data

def calculate_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(a * a for a in vec2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)

def find_relevant_pairs(question: str, pairs: List[Dict]) -> List[Dict]:
    """Find relevant cause-effect pairs."""
    question_words = question.lower().split()
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but', 'in'}
    content_words = [word for word in question_words if word not in question_indicators]
    
    relevant_pairs = []
    for pair in pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        
        for content_word in content_words:
            if content_word in cause_words or content_word in effect_words:
                relevant_pairs.append(pair)
                break
    
    return relevant_pairs

def generate_answer_with_massive_data(question: str, dataset: Dict) -> str:
    """Generate answer using massive dataset."""
    pairs = dataset['cause_effect_pairs']
    vectors = dataset['word_vectors']
    sentences = dataset['sentence_examples']
    qa_pairs = dataset['question_answer_pairs']
    
    print(f"\n🧠 PROCESSING: {question}")
    print("-" * 40)
    
    # Find relevant pairs
    relevant_pairs = find_relevant_pairs(question, pairs)
    print(f"🔍 Found {len(relevant_pairs)} relevant pairs")
    
    if not relevant_pairs:
        return "No relevant information found."
    
    # Sort by strength
    sorted_pairs = sorted(relevant_pairs, key=lambda x: x['strength'], reverse=True)
    
    # Use top pairs to generate answer
    top_pairs = sorted_pairs[:3]
    answer_words = []
    
    for pair in top_pairs:
        answer_words.append(pair['cause'])
        answer_words.append(pair['effect'])
    
    # Remove duplicates and create answer
    unique_words = list(dict.fromkeys(answer_words))[:4]
    
    if len(unique_words) >= 3:
        answer = f"{unique_words[0].capitalize()} {unique_words[1]} {unique_words[2]}."
    elif len(unique_words) == 2:
        answer = f"{unique_words[0].capitalize()} {unique_words[1]}."
    else:
        answer = f"{unique_words[0].capitalize()} is a concept."
    
    return answer

def test_massive_dataset():
    """Test the massive dataset."""
    print("🚀 TESTING MASSIVE DATASET")
    print("=" * 50)
    
    # Load data
    dataset = load_massive_data()
    print(f"✅ Loaded massive dataset:")
    print(f"   📊 {dataset['metadata']['total_cause_effect_pairs']} cause-effect pairs")
    print(f"   📝 {dataset['metadata']['total_sentences']} sentences")
    print(f"   ❓ {dataset['metadata']['total_qa_pairs']} Q&A pairs")
    print(f"   🧠 {dataset['metadata']['total_words']} words")
    
    # Test questions
    questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What is neural network?",
        "What causes bias in AI?",
        "How do algorithms process data?"
    ]
    
    print(f"\n🧪 Testing {len(questions)} questions:")
    print("=" * 50)
    
    for question in questions:
        answer = generate_answer_with_massive_data(question, dataset)
        print(f"✅ ANSWER: {answer}")
        print("-" * 30)

if __name__ == "__main__":
    test_massive_dataset()