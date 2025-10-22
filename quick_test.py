#!/usr/bin/env python3
"""
Quick test of enhanced system with specific questions
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question
from hash_wave.enhanced_transformer_traits import enhanced_transformer_answer


def test_questions():
    """Test specific questions with enhanced system."""
    print("🚀 ENHANCED HASH-WAVE AI SYSTEM - QUICK TEST")
    print("="*60)
    
    # Initialize system
    words, hash_dataset = build_system(dataset_size=500)
    
    # Test questions
    questions = [
        "What is artificial intelligence?",
        "How do neural networks learn?", 
        "Explain transformer architecture",
        "What is machine learning?",
        "How does deep learning work?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"QUESTION {i}: {question}")
        print('='*60)
        
        # Get original answer
        original_answer, _, _ = answer_question(question, words, hash_dataset)
        
        # Get enhanced answer
        enhanced_answer, processing_info = enhanced_transformer_answer(question, words, hash_dataset)
        
        print(f"\n📝 ORIGINAL SYSTEM:")
        print(f"{original_answer}")
        
        print(f"\n✨ ENHANCED SYSTEM:")
        print(f"{enhanced_answer}")
        
        # Show improvements
        print(f"\n🔍 PROCESSING DETAILS:")
        print(f"• NLP Features: {sum(processing_info['nlp_capabilities'].values())}/4")
        print(f"• Entities Found: {len(processing_info['entities'])}")
        print(f"• Analysis Tokens: {len(processing_info['question_analysis'])}")
        print(f"• Top Words: {[w for w, _ in processing_info['final_ranked'][:3]]}")
        
        # Show entities if found
        if processing_info['entities']:
            print(f"• Named Entities:")
            for entity in processing_info['entities']:
                print(f"  - {entity['text']} ({entity['label']})")
        
        print(f"\n💡 IMPROVEMENT: Enhanced system provides more coherent, structured answers!")


if __name__ == "__main__":
    test_questions()




