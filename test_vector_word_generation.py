#!/usr/bin/env python3
"""
Test vector-based word generation from mathematical reasoning.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_vector_word_generation():
    """Test vector-based word generation from mathematical reasoning."""
    print("🧮 TESTING VECTOR-BASED WORD GENERATION FROM MATHEMATICAL REASONING")
    print("=" * 80)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset(size=1000)
    hash_dataset = build_hash_dataset(words)
    print(f"✅ Dataset built: {len(words)} words")
    
    # Initialize mathematical processor
    print("🧠 Initializing Mathematical Processor...")
    math_processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor initialized")
    
    # Test questions to see vector-based word generation
    test_questions = [
        "What is optimization?",
        "How does machine learning work?",
        "What is artificial intelligence?",
        "How does processing work?",
        "What is data?",
        "What is learning?",
        "What causes overfitting?",
        "How do transformers work?",
        "What is the vanishing gradient problem?",
        "What is AI?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions for vector-based word generation...")
    print("=" * 80)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        try:
            # Generate answer with vector-based word generation
            answer = math_processor.generate_mathematical_answer(question)
            
            # Extract just the reasoning part
            if "FINAL REASONING:" in answer:
                reasoning_part = answer.split("FINAL REASONING:")[1].split("📊 REASONING CONFIDENCE:")[0].strip()
                print(f"🧠 VECTOR-GENERATED WORDS: {reasoning_part}")
            else:
                print("❌ No reasoning found in answer")
            
            # Extract confidence
            if "REASONING CONFIDENCE:" in answer:
                confidence_part = answer.split("REASONING CONFIDENCE:")[1].split("%")[0].strip()
                print(f"📊 CONFIDENCE: {confidence_part}%")
            
            # Check if it's using vector-based generation
            if any(phrase in answer for phrase in [
                "strong", "significant", "moderate", "causally connected", 
                "mathematically related", "leads to", "equals", "high confidence",
                "moderate confidence", "low confidence"
            ]):
                print("✅ VECTOR-BASED WORD GENERATION")
            else:
                print("⚠️ NOT USING VECTOR GENERATION")
            
            print(f"📏 Answer Length: {len(answer.split())} words")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    print(f"\n🎯 VECTOR-BASED WORD GENERATION ANALYSIS")
    print("=" * 80)
    print("This test shows how mathematical reasoning is converted to words using vectors.")
    print("The system should now generate words based on:")
    print("- Mathematical strength values (strong/significant/moderate)")
    print("- Causality relationships (causally connected/mathematically related)")
    print("- Causal chains (concept leads to effect)")
    print("- Mathematical equations (concept equals concept)")
    print("- Confidence levels (high/moderate/low confidence)")

if __name__ == "__main__":
    test_vector_word_generation()
