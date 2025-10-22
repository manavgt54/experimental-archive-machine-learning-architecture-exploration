#!/usr/bin/env python3
"""
Pure Intelligence Evaluation - No templates, just raw intelligence
1. List ALL relevant cause-effect pairs
2. Use vectors to predict next word like transformer
3. Show raw intelligence through cause-effect relations and vector predictions
"""

import json
import math
from typing import Dict, List, Tuple

def load_data():
    """Load vectors and cause-effect pairs."""
    with open('comprehensive_combinatorial_vectors.json', 'r') as f:
        vector_data = json.load(f)
        vectors = vector_data['vectors']
    
    with open('extracted_cause_effect_dataset.json', 'r') as f:
        cause_effect_data = json.load(f)
        cause_effect_pairs = cause_effect_data['cause_effect_pairs']
    
    return vectors, cause_effect_pairs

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

def find_all_relevant_pairs(question: str, cause_effect_pairs: List[Dict]) -> List[Dict]:
    """Find ALL cause-effect pairs relevant to the question."""
    question_clean = question.lower().rstrip('?')
    question_words = question_clean.split()
    
    # Filter out question indicators
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but', 'in'}
    content_words = [word for word in question_words if word not in question_indicators]
    
    relevant_pairs = []
    for pair in cause_effect_pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        
        # Check if ANY content word appears in this pair
        for content_word in content_words:
            if content_word in cause_words or content_word in effect_words:
                relevant_pairs.append(pair)
                break
    
    return relevant_pairs

def create_question_vector(question: str, vectors: Dict[str, List[float]]) -> List[float]:
    """Create combined vector representation of the full question."""
    question_clean = question.lower().rstrip('?')
    question_words = question_clean.split()
    
    # Filter out question indicators
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but', 'in'}
    content_words = [word for word in question_words if word in vectors and word not in question_indicators]
    
    if not content_words:
        return None
    
    # Average vectors of all content words
    question_vectors = [vectors[word] for word in content_words]
    question_vector = [sum(dim) / len(question_vectors) for dim in zip(*question_vectors)]
    
    return question_vector

def predict_next_words(question_vector: List[float], vectors: Dict[str, List[float]], question: str, max_predictions: int = 10) -> List[Tuple[str, float]]:
    """Predict next words using vector similarity like transformer."""
    question_words = question.lower().rstrip('?').split()
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but', 'in'}
    question_content_words = [word for word in question_words if word not in question_indicators]
    
    predictions = []
    for word, word_vector in vectors.items():
        # Don't predict words already in question
        if word not in question_content_words:
            similarity = calculate_similarity(question_vector, word_vector)
            predictions.append((word, similarity))
    
    # Sort by similarity (highest first)
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:max_predictions]

def evaluate_pure_intelligence(question: str, vectors: Dict[str, List[float]], cause_effect_pairs: List[Dict]):
    """Evaluate pure intelligence - no templates, just raw intelligence."""
    print(f"\n🧠 PURE INTELLIGENCE EVALUATION")
    print(f"📋 QUESTION: {question}")
    print("=" * 60)
    
    # STEP 1: Find ALL relevant cause-effect pairs
    print("🔍 STEP 1: FINDING ALL RELEVANT CAUSE-EFFECT PAIRS")
    print("-" * 50)
    relevant_pairs = find_all_relevant_pairs(question, cause_effect_pairs)
    print(f"Found {len(relevant_pairs)} relevant pairs:")
    
    for i, pair in enumerate(relevant_pairs, 1):
        print(f"{i:2d}. {pair['cause']} → {pair['effect']} (strength: {pair['strength']})")
    
    # STEP 2: Create question vector and predict next words
    print(f"\n🎯 STEP 2: VECTOR-BASED NEXT WORD PREDICTION")
    print("-" * 50)
    question_vector = create_question_vector(question, vectors)
    
    if question_vector:
        print("✅ Created question vector representation")
        predictions = predict_next_words(question_vector, vectors, question)
        print(f"🔮 Top {len(predictions)} predicted next words:")
        
        for i, (word, similarity) in enumerate(predictions, 1):
            print(f"{i:2d}. {word}: {similarity:.4f}")
    else:
        print("❌ Could not create question vector")
        return
    
    # STEP 3: Show raw intelligence through relations
    print(f"\n🧠 STEP 3: RAW INTELLIGENCE ANALYSIS")
    print("-" * 50)
    
    # Extract all words from relevant pairs
    all_related_words = set()
    for pair in relevant_pairs:
        cause_words = pair['cause'].lower().split()
        effect_words = pair['effect'].lower().split()
        all_related_words.update(cause_words)
        all_related_words.update(effect_words)
    
    # Filter out question indicators
    question_indicators = {'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but', 'in'}
    filtered_related = [word for word in all_related_words if word not in question_indicators]
    
    print(f"🔗 Words connected through cause-effect relations: {filtered_related}")
    
    # Show intersection between cause-effect relations and vector predictions
    predicted_words = [word for word, _ in predictions]
    intersection = [word for word in predicted_words if word in filtered_related]
    
    print(f"🎯 Intelligence intersection (cause-effect + vector predictions): {intersection}")
    
    # STEP 4: Structure answer using ALL pairs and probabilities
    print(f"\n💡 STEP 4: STRUCTURED ANSWER USING ALL PAIRS AND PROBABILITIES")
    print("-" * 50)
    
    # Use ALL relevant pairs to structure answer based on their probabilities
    if relevant_pairs:
        # Sort pairs by strength (probability)
        sorted_pairs = sorted(relevant_pairs, key=lambda x: x['strength'], reverse=True)
        
        # Extract words from top pairs based on probability
        structured_words = []
        for pair in sorted_pairs[:5]:  # Use top 5 pairs
            cause_words = pair['cause'].lower().split()
            effect_words = pair['effect'].lower().split()
            
            # Add words based on their probability in the pair
            for word in cause_words + effect_words:
                if word not in question_indicators and word not in structured_words:
                    structured_words.append(word)
        
        # Also include intersection words if any
        if intersection:
            for word in intersection:
                if word not in structured_words:
                    structured_words.append(word)
        
        # Structure answer using probability-based word selection
        if len(structured_words) >= 3:
            # Use probability to determine sentence structure
            if len(structured_words) >= 4:
                answer = f"{structured_words[0].capitalize()} {structured_words[1]} {structured_words[2]} {structured_words[3]}."
            else:
                answer = f"{structured_words[0].capitalize()} {structured_words[1]} {structured_words[2]}."
        elif len(structured_words) == 2:
            answer = f"{structured_words[0].capitalize()} {structured_words[1]}."
        else:
            answer = f"{structured_words[0].capitalize()} is a concept."
        
        print(f"🧠 Using {len(sorted_pairs)} pairs with probabilities")
        top_probabilities = [f'{p["strength"]:.2f}' for p in sorted_pairs[:3]]
        print(f"📊 Top pair probabilities: {top_probabilities}")
        print(f"📝 Structured answer: {answer}")
        
    else:
        # Fallback to vector predictions
        print("🧠 No relevant pairs found, using vector predictions")
        print(f"📝 Raw answer: {' '.join(predicted_words[:3])}")

def test_pure_intelligence():
    """Test pure intelligence evaluation."""
    print("🚀 PURE INTELLIGENCE EVALUATION TEST")
    print("=" * 70)
    
    # Load data
    vectors, cause_effect_pairs = load_data()
    print(f"✅ Loaded {len(vectors)} vectors and {len(cause_effect_pairs)} cause-effect pairs")
    
    # Test questions
    questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What is neural network?",
        "What causes bias in AI?",
        "How do algorithms process data?"
    ]
    
    for question in questions:
        evaluate_pure_intelligence(question, vectors, cause_effect_pairs)
        print("\n" + "=" * 70)

if __name__ == "__main__":
    test_pure_intelligence()
