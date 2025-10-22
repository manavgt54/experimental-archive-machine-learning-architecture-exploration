#!/usr/bin/env python3
"""
Test script to demonstrate enhanced answers with advanced NLP libraries
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question
from hash_wave.enhanced_transformer_traits import (
    enhanced_transformer_answer,
    compare_enhanced_vs_original
)


def test_enhanced_answers():
    """Test the enhanced system with better answers."""
    print("ENHANCED HASH-WAVE NEURAL INTELLIGENCE SYSTEM")
    print("="*60)
    print("Testing with advanced NLP libraries installed:")
    print("✓ NLTK: Advanced text processing")
    print("✓ spaCy: Named entity recognition") 
    print("✓ Scikit-learn: Machine learning")
    print("="*60)
    
    # Initialize system
    words, hash_dataset = build_system(dataset_size=500)
    
    # Test questions
    test_questions = [
        "What is artificial intelligence?",
        "How do neural networks learn?",
        "Explain transformer architecture",
        "What are the applications of machine learning?",
        "How does deep learning work?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}: {question}")
        print('='*60)
        
        # Get comparison
        comparison = compare_enhanced_vs_original(question, words, hash_dataset)
        
        print(f"\nORIGINAL SYSTEM:")
        print(f"{comparison['original_answer']}")
        
        print(f"\nENHANCED SYSTEM:")
        print(f"{comparison['enhanced_answer']}")
        
        # Show improvements
        metrics = comparison['comparison_metrics']
        quality = comparison['quality_metrics']
        
        print(f"\nIMPROVEMENTS:")
        print(f"• Coherence: {quality['coherence_score']:.3f}")
        print(f"• NLP Features: {quality['nlp_features_used']}/4")
        print(f"• Semantic Richness: {quality['semantic_richness']}")
        
        # Show processing details
        processing = comparison['enhanced_processing']
        print(f"\nPROCESSING:")
        print(f"• Entities: {len(processing['entities'])}")
        print(f"• NLP Analysis: {len(processing['question_analysis'])} tokens")
        print(f"• Top Words: {[w for w, _ in processing['final_ranked'][:3]]}")


if __name__ == "__main__":
    test_enhanced_answers()




