#!/usr/bin/env python3
"""
Test the mathematical reasoning system with cause-effect chains and reasoning vectors.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_mathematical_reasoning():
    """Test the mathematical reasoning system."""
    print("🧮 TESTING MATHEMATICAL REASONING SYSTEM")
    print("=" * 80)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset(size=1000)
    hash_dataset = build_hash_dataset(words)
    print(f"✅ Dataset built: {len(words)} words")
    
    # Initialize mathematical processor with reasoning
    print("🧠 Initializing Mathematical Processor with Reasoning...")
    math_processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor with Reasoning initialized")
    
    # Test questions that should trigger mathematical reasoning
    test_questions = [
        # Questions requiring cause-effect reasoning
        "Why did the AI winter happen?",
        "What causes overfitting in neural networks?",
        "How does backpropagation enable learning?",
        
        # Questions requiring mathematical relationships
        "What makes deep learning different from machine learning?",
        "Why are transformers better than RNNs?",
        "How does regularization prevent overfitting?",
        
        # Questions requiring synthesis
        "What is the relationship between data and AI performance?",
        "How does computational power affect AI capabilities?",
        "Why do AI systems need large datasets?",
        
        # Questions requiring inference
        "What are the limitations of current AI?",
        "How might AI impact society?",
        "What are the risks of AI bias?",
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions with mathematical reasoning...")
    print("=" * 80)
    
    results = {
        'reasoning_answers': 0,
        'basic_answers': 0,
        'error_answers': 0,
        'total_questions': len(test_questions)
    }
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        try:
            # Generate answer with mathematical reasoning
            answer = math_processor.generate_mathematical_answer(question)
            
            # Analyze the answer for reasoning content
            has_reasoning = analyze_reasoning_content(answer)
            
            if has_reasoning['has_mathematical_reasoning']:
                results['reasoning_answers'] += 1
                print(f"🧮 REASONING ANSWER: {answer}")
                print(f"📊 Reasoning Quality: {has_reasoning['reasoning_quality']}/10")
                print(f"🔗 Mathematical Elements: {has_reasoning['mathematical_elements']}")
            else:
                results['basic_answers'] += 1
                print(f"📚 BASIC ANSWER: {answer}")
                print(f"📊 Basic Quality: {has_reasoning['basic_quality']}/10")
            
            print(f"📏 Length: {len(answer.split())} words")
            
        except Exception as e:
            results['error_answers'] += 1
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Summary statistics
    print(f"\n📈 MATHEMATICAL REASONING RESULTS")
    print("=" * 80)
    
    print(f"📊 Total Questions: {results['total_questions']}")
    print(f"🧮 Reasoning Answers: {results['reasoning_answers']} ({results['reasoning_answers']/results['total_questions']*100:.1f}%)")
    print(f"📚 Basic Answers: {results['basic_answers']} ({results['basic_answers']/results['total_questions']*100:.1f}%)")
    print(f"❌ Error Answers: {results['error_answers']} ({results['error_answers']/results['total_questions']*100:.1f}%)")
    
    # Analysis
    print(f"\n🔍 REASONING ANALYSIS")
    print("=" * 80)
    
    if results['reasoning_answers'] > results['basic_answers']:
        print("🧮 MATHEMATICAL REASONING WORKING")
        print("   - System successfully creates reasoning chains")
        print("   - Mathematical relationships are being used")
        print("   - Cause-effect chains are being analyzed")
        print("   - Reasoning confidence is being calculated")
    elif results['basic_answers'] > results['reasoning_answers']:
        print("📚 BASIC RETRIEVAL STILL DOMINANT")
        print("   - Mathematical reasoning needs improvement")
        print("   - System falling back to basic retrieval")
        print("   - Reasoning chains may not be strong enough")
    else:
        print("⚖️ MIXED RESULTS")
        print("   - Some reasoning demonstrated")
        print("   - Some basic retrieval responses")
        print("   - System shows partial reasoning capability")
    
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    reasoning_ratio = results['reasoning_answers'] / (results['reasoning_answers'] + results['basic_answers']) if (results['reasoning_answers'] + results['basic_answers']) > 0 else 0
    
    if reasoning_ratio >= 0.7:
        print("🏆 STRONG MATHEMATICAL REASONING")
        print("   - System demonstrates good reasoning capabilities")
        print("   - Mathematical relationships are well utilized")
        print("   - Cause-effect chains are effectively analyzed")
    elif reasoning_ratio >= 0.4:
        print("✅ MODERATE MATHEMATICAL REASONING")
        print("   - System shows some reasoning capabilities")
        print("   - Mathematical relationships are partially used")
        print("   - Room for improvement in reasoning strength")
    else:
        print("⚠️ WEAK MATHEMATICAL REASONING")
        print("   - System primarily uses basic retrieval")
        print("   - Mathematical reasoning needs significant improvement")
        print("   - Cause-effect chains may not be working properly")
    
    return results

def analyze_reasoning_content(answer: str) -> dict:
    """Analyze if an answer contains mathematical reasoning content."""
    analysis = {
        'has_mathematical_reasoning': False,
        'reasoning_quality': 0,
        'basic_quality': 0,
        'mathematical_elements': 0
    }
    
    answer_lower = answer.lower()
    
    # Check for mathematical reasoning indicators
    reasoning_indicators = [
        'mathematical analysis', 'reasoning shows', 'mathematical relationship',
        'causality strength', 'equality strength', 'complexity score',
        'reasoning chain', 'mathematical equation', 'confidence level',
        'based on mathematical', 'mathematical reasoning', 'reasoning confidence'
    ]
    
    reasoning_count = sum(1 for indicator in reasoning_indicators if indicator in answer_lower)
    analysis['mathematical_elements'] = reasoning_count
    
    # Check for mathematical concepts
    math_concepts = [
        'equation', 'vector', 'dimension', 'strength', 'coherence',
        'causality', 'equality', 'complexity', 'confidence', 'reasoning'
    ]
    
    math_concept_count = sum(1 for concept in math_concepts if concept in answer_lower)
    
    # Check for cause-effect language
    cause_effect_language = [
        'because', 'therefore', 'thus', 'leads to', 'causes',
        'results in', 'enables', 'facilitates', 'triggers', 'produces'
    ]
    
    cause_effect_count = sum(1 for phrase in cause_effect_language if phrase in answer_lower)
    
    # Calculate reasoning quality
    reasoning_quality = (
        reasoning_count * 2 +  # Mathematical reasoning indicators
        math_concept_count * 1 +  # Mathematical concepts
        cause_effect_count * 1.5  # Cause-effect language
    )
    
    analysis['reasoning_quality'] = min(10, reasoning_quality)
    
    # Determine if answer has mathematical reasoning
    analysis['has_mathematical_reasoning'] = (
        reasoning_count >= 2 or
        (math_concept_count >= 3 and cause_effect_count >= 2) or
        reasoning_quality >= 6
    )
    
    # Calculate basic quality for non-reasoning answers
    if not analysis['has_mathematical_reasoning']:
        basic_indicators = [
            'is a', 'are', 'refers to', 'defined as', 'means',
            'consists of', 'includes', 'contains', 'comprises'
        ]
        
        basic_count = sum(1 for indicator in basic_indicators if indicator in answer_lower)
        analysis['basic_quality'] = min(10, basic_count * 2)
    
    return analysis

if __name__ == "__main__":
    test_mathematical_reasoning()
