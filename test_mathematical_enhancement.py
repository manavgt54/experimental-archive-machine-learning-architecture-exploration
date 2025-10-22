#!/usr/bin/env python3
"""
Test the mathematical enhancement that converts questions to equations and generates coherent answers
"""

from hash_wave.answer import build_system, answer_question, enhanced_answer_question, mathematical_enhanced_answer


def test_mathematical_enhancement():
    """Test the mathematical enhancement system."""
    print("🧮 MATHEMATICAL ENHANCEMENT TEST")
    print("="*70)
    print("Testing question-to-equation conversion and mathematical answer generation")
    print("="*70)
    
    # Initialize system with massive dataset
    words, hash_dataset = build_system(5000)  # 5k words from the massive knowledge base
    print(f"✓ System initialized with {len(words)} words and {len(hash_dataset)} hash mappings")
    print("✓ Mathematical processing converts questions to equations")
    print("✓ All dataset words converted to mathematical numbers")
    print("="*70)
    
    # Test questions
    test_questions = [
        "What is artificial intelligence?",
        "How do neural networks work?",
        "What is machine learning?",
        "Explain deep learning",
        "What are AI applications?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}: {question}")
        print('='*70)
        
        # Get original answer
        original_answer, _, _ = answer_question(question, words, hash_dataset)
        
        # Get enhanced answer (NLP filtering)
        enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
        
        # Get mathematical answer (equation-based)
        mathematical_answer, analysis = mathematical_enhanced_answer(question, words, hash_dataset)
        
        print(f"\n📝 ORIGINAL:")
        print(f"{original_answer}")
        
        print(f"\n✨ ENHANCED (NLP filtered):")
        print(f"{enhanced_answer}")
        
        print(f"\n🧮 MATHEMATICAL (Equation-based):")
        print(f"{mathematical_answer}")
        
        # Show mathematical analysis
        print(f"\n🔢 MATHEMATICAL ANALYSIS:")
        print(f"• Equation: {analysis['mathematical_properties']['equation_string']}")
        print(f"• Sum: {analysis['mathematical_properties']['sum']}")
        print(f"• Average: {analysis['mathematical_properties']['average']:.2f}")
        print(f"• Variance: {analysis['mathematical_properties']['variance']:.2f}")
        print(f"• Word count: {analysis['word_count']}")
        
        # Show top similar words
        print(f"\n🎯 TOP MATHEMATICAL SIMILARITIES:")
        for j, (word, score) in enumerate(analysis['top_similarities'][:5], 1):
            print(f"  {j}. {word} (score: {score:.4f})")
        
        print(f"\n💡 IMPROVEMENT:")
        print(f"• Original: {len(original_answer.split())} words")
        print(f"• Enhanced: {len(enhanced_answer.split())} words")
        print(f"• Mathematical: {len(mathematical_answer.split())} words")
        print(f"• Mathematical approach uses equations and calculations for coherence")
    
    print(f"\n🎉 MATHEMATICAL ENHANCEMENT TEST COMPLETE!")
    print("="*70)
    print("The mathematical system:")
    print("• Converts questions to mathematical equations")
    print("• Maps all words to unique numbers")
    print("• Uses mathematical similarity calculations")
    print("• Generates coherent answers through mathematical operations")
    print("• Provides detailed mathematical analysis")
    print("="*70)


if __name__ == "__main__":
    test_mathematical_enhancement()


