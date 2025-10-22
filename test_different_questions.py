#!/usr/bin/env python3
"""
Test different questions to check if mathematical answers are coherent and correct
"""

from hash_wave.answer import build_system, mathematical_enhanced_answer


def test_different_questions():
    """Test various questions to check answer quality."""
    print("🧮 TESTING DIFFERENT QUESTIONS")
    print("="*70)
    
    # Initialize system
    words, hash_dataset = build_system(3000)
    print(f"✓ System initialized with {len(words)} words")
    print("="*70)
    
    # Test different types of questions
    test_questions = [
        "What is machine learning?",
        "How does deep learning work?",
        "What are neural networks?",
        "Explain artificial intelligence",
        "What is computer vision?",
        "How do transformers work?",
        "What is natural language processing?",
        "What are AI applications?",
        "How does reinforcement learning work?",
        "What is the history of AI?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"QUESTION {i}: {question}")
        print('='*70)
        
        try:
            # Get mathematical answer
            mathematical_answer, analysis = mathematical_enhanced_answer(question, words, hash_dataset)
            
            print(f"\n🧮 MATHEMATICAL ANSWER:")
            print(f"{mathematical_answer}")
            
            print(f"\n🔢 EQUATION: {analysis['mathematical_properties']['equation_string']}")
            print(f"📊 Sum: {analysis['mathematical_properties']['sum']}")
            print(f"📈 Average: {analysis['mathematical_properties']['average']:.2f}")
            
            print(f"\n🎯 TOP 5 SIMILAR WORDS:")
            for j, (word, score) in enumerate(analysis['top_similarities'][:5], 1):
                print(f"  {j}. {word} (score: {score:.4f})")
            
            # Check if answer is coherent
            answer_words = mathematical_answer.split()
            print(f"\n💡 ANSWER ANALYSIS:")
            print(f"• Word count: {len(answer_words)}")
            print(f"• Contains relevant terms: {'Yes' if any(word in mathematical_answer.lower() for word in question.lower().split()) else 'No'}")
            print(f"• Has structure: {'Yes' if '.' in mathematical_answer else 'No'}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n🎉 TESTING COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    test_different_questions()


