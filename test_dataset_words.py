#!/usr/bin/env python3
"""
Test with questions about words that are actually in our dataset
"""

from test_comprehensive_vectors_system import ComprehensiveVectorSystem

def test_dataset_words():
    """Test with questions about words in our dataset."""
    print("🧪 TESTING WITH DATASET WORDS")
    print("=" * 50)
    
    system = ComprehensiveVectorSystem()
    
    # Questions about words that are definitely in our dataset
    dataset_questions = [
        "What is artificial?",
        "What is intelligence?", 
        "What is learning?",
        "What is machine?",
        "What is neural?",
        "What is network?",
        "What is data?",
        "What is algorithm?",
        "What is processing?",
        "What is bias?",
        "What is fairness?",
        "What is privacy?",
        "What is security?",
        "What is accuracy?",
        "What is efficiency?"
    ]
    
    print(f"Testing {len(dataset_questions)} questions about dataset words:")
    print("=" * 50)
    
    for i, question in enumerate(dataset_questions, 1):
        print(f"\n📋 QUESTION {i}: {question}")
        print("-" * 30)
        
        # Generate answer
        answer = system.generate_answer(question)
        print(f"✅ ANSWER: {answer}")
        
        # Show what words were selected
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
        print(f"🔍 Selected words: {selected_words}")

if __name__ == "__main__":
    test_dataset_words()





