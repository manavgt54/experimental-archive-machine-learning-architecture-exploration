#!/usr/bin/env python3
"""
Test the question filtering improvement
"""

from test_comprehensive_vectors_system import ComprehensiveVectorSystem

def test_question_filtering():
    """Test that question indicators are properly filtered out."""
    print("🧪 TESTING QUESTION FILTERING IMPROVEMENT")
    print("=" * 50)
    
    system = ComprehensiveVectorSystem()
    
    # Test specific questions that were problematic
    test_questions = [
        "What is artificial intelligence?",
        "What causes bias in AI systems?",
        "What is the connection between privacy and machine learning?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📋 TEST {i}: {question}")
        print("-" * 40)
        
        # Process the question
        question_words = question.lower().split()
        attention_scores = system._multi_head_attention(question_words)
        causal_chain = system._generate_causal_chain(question_words)
        
        # Combine scores
        all_words = list(attention_scores.keys()) + causal_chain
        combined_scores = {}
        
        for word in all_words:
            clean_word = word.rstrip('?.,!').lower()
            score = attention_scores.get(word, 0.0)
            if word in causal_chain:
                score += 0.5
            combined_scores[word] = score
        
        # Apply softmax selection
        selected_words = system._apply_softmax_selection(combined_scores)
        
        print(f"🔍 All words with scores: {dict(list(combined_scores.items())[:10])}")
        print(f"✅ Selected words: {selected_words}")
        
        # Generate answer
        answer = system.generate_answer(question)
        print(f"📝 Final answer: {answer}")

if __name__ == "__main__":
    test_question_filtering()





