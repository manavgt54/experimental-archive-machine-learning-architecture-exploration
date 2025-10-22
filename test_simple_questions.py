#!/usr/bin/env python3
"""
Test the system with simple questions that match our dataset
"""

from test_comprehensive_vectors_system import ComprehensiveVectorSystem

def test_simple_questions():
    """Test with simple questions that match our dataset."""
    print("🧪 TESTING WITH SIMPLE QUESTIONS")
    print("=" * 50)
    
    system = ComprehensiveVectorSystem()
    
    # Simple questions that match our dataset
    simple_questions = [
        "What is artificial?",
        "What is intelligence?", 
        "What is machine?",
        "What is learning?",
        "What is neural?",
        "What is network?",
        "What is data?",
        "What is algorithm?",
        "What is processing?",
        "What is bias?"
    ]
    
    print(f"Testing {len(simple_questions)} simple questions:")
    print("=" * 50)
    
    for i, question in enumerate(simple_questions, 1):
        print(f"\n📋 QUESTION {i}: {question}")
        print("-" * 30)
        
        # Generate answer
        answer = system.generate_answer(question)
        print(f"✅ ANSWER: {answer}")

if __name__ == "__main__":
    test_simple_questions()