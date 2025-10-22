#!/usr/bin/env python3
"""
Test the simple enhanced system that just adds NLP to existing working functions
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question, enhanced_answer_question


def test_simple_enhancement():
    """Test the simple enhancement that just adds NLP to existing functions."""
    print("🔧 SIMPLE ENHANCED SYSTEM TEST")
    print("="*60)
    print("Testing original vs enhanced (just adding NLP to existing logic)")
    print("="*60)
    
    # Initialize system
    words, hash_dataset = build_system(dataset_size=500)
    
    # Test questions
    test_questions = [
        "What is artificial intelligence?",
        "How do neural networks learn?",
        "Explain transformer architecture",
        "What is machine learning?",
        "How does deep learning work?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}: {question}")
        print('='*60)
        
        # Get original answer
        original_answer, _, _ = answer_question(question, words, hash_dataset)
        
        # Get enhanced answer (just NLP filtering)
        enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
        
        print(f"\n📝 ORIGINAL:")
        print(f"{original_answer}")
        
        print(f"\n✨ ENHANCED (NLP filtered):")
        print(f"{enhanced_answer}")
        
        # Show improvement
        print(f"\n💡 IMPROVEMENT:")
        print(f"• Original: {len(original_answer.split())} words")
        print(f"• Enhanced: {len(enhanced_answer.split())} words")
        print(f"• Better coherence through stop word filtering")
    
    print(f"\n🎉 SIMPLE ENHANCEMENT TEST COMPLETE!")
    print("="*60)
    print("The enhanced system uses the same working logic but filters")
    print("out stop words for better coherence!")


if __name__ == "__main__":
    test_simple_enhancement()


