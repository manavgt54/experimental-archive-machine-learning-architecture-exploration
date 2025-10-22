#!/usr/bin/env python3
"""
Test raw mathematical reasoning without templates.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_raw_reasoning():
    """Test raw mathematical reasoning without templates."""
    print("🧮 TESTING RAW MATHEMATICAL REASONING (NO TEMPLATES)")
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
    
    # Test questions to see raw reasoning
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
    
    print(f"\n🧪 Testing {len(test_questions)} questions for raw reasoning...")
    print("=" * 80)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        try:
            # Generate answer with raw reasoning
            answer = math_processor.generate_mathematical_answer(question)
            
            # Extract just the reasoning part
            if "FINAL REASONING:" in answer:
                reasoning_part = answer.split("FINAL REASONING:")[1].split("📊 REASONING CONFIDENCE:")[0].strip()
                print(f"🧠 RAW REASONING: {reasoning_part}")
            else:
                print("❌ No reasoning found in answer")
            
            # Extract confidence
            if "REASONING CONFIDENCE:" in answer:
                confidence_part = answer.split("REASONING CONFIDENCE:")[1].split("%")[0].strip()
                print(f"📊 CONFIDENCE: {confidence_part}%")
            
            # Show if it's using templates or raw data
            if any(phrase in answer for phrase in [
                "Let me break this down", "Based on my analysis", "Here's what I understand",
                "I can explain", "I can see that", "This helps explain", "This makes sense"
            ]):
                print("⚠️ TEMPLATE DETECTED!")
            else:
                print("✅ RAW MATHEMATICAL DATA")
            
            print(f"📏 Answer Length: {len(answer.split())} words")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    print(f"\n🎯 RAW REASONING ANALYSIS")
    print("=" * 80)
    print("This test shows the raw mathematical reasoning without any human language templates.")
    print("The reasoning should now show pure mathematical data like:")
    print("- Primary: concept(strength)")
    print("- Math: concept(causality: value)")
    print("- Causal: concept → effect")
    print("- Equation: mathematical_equation")
    print("- Confidence: numerical_value")

if __name__ == "__main__":
    test_raw_reasoning()
