#!/usr/bin/env python3
"""
Test mathematical reasoning with questions that are present in the AI understanding file.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_present_questions():
    """Test with questions that should be present in AI understanding."""
    print("🧮 TESTING MATHEMATICAL REASONING WITH PRESENT QUESTIONS")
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
    
    # Questions that should be present in AI understanding
    test_questions = [
        # Questions with concepts that should be in AI understanding
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How does deep learning work?",
        "What is backpropagation?",
        "How does learning work?",
        "What is data?",
        "How does intelligence work?",
        "What are algorithms?",
        "How does training work?",
        "What is optimization?",
        "How does computation work?",
        "What is processing?",
        "How does analysis work?",
        "What is classification?",
        "How does detection work?",
        "What is recognition?",
        "How does prediction work?",
        "What is modeling?",
        "How does reasoning work?",
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions that should be present...")
    print("=" * 80)
    
    results = {
        'full_reasoning': 0,
        'partial_reasoning': 0,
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
            
            # Analyze the reasoning quality
            reasoning_quality = analyze_reasoning_quality(answer)
            
            if reasoning_quality['has_full_reasoning']:
                results['full_reasoning'] += 1
                print(f"🧮 FULL REASONING: {answer}")
                print(f"📊 Reasoning Score: {reasoning_quality['reasoning_score']}/10")
                print(f"🔗 Mathematical Elements: {reasoning_quality['math_elements']}")
                print(f"⚡ Cause-Effect Chains: {reasoning_quality['cause_effect_chains']}")
            elif reasoning_quality['has_partial_reasoning']:
                results['partial_reasoning'] += 1
                print(f"🔗 PARTIAL REASONING: {answer}")
                print(f"📊 Partial Score: {reasoning_quality['reasoning_score']}/10")
                print(f"🔗 Mathematical Elements: {reasoning_quality['math_elements']}")
            else:
                results['basic_answers'] += 1
                print(f"📚 BASIC ANSWER: {answer}")
                print(f"📊 Basic Score: {reasoning_quality['basic_score']}/10")
            
            print(f"📏 Length: {len(answer.split())} words")
            
        except Exception as e:
            results['error_answers'] += 1
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Summary statistics
    print(f"\n📈 PRESENT QUESTIONS RESULTS")
    print("=" * 80)
    
    print(f"📊 Total Questions: {results['total_questions']}")
    print(f"🧮 Full Reasoning: {results['full_reasoning']} ({results['full_reasoning']/results['total_questions']*100:.1f}%)")
    print(f"🔗 Partial Reasoning: {results['partial_reasoning']} ({results['partial_reasoning']/results['total_questions']*100:.1f}%)")
    print(f"📚 Basic Answers: {results['basic_answers']} ({results['basic_answers']/results['total_questions']*100:.1f}%)")
    print(f"❌ Error Answers: {results['error_answers']} ({results['error_answers']/results['total_questions']*100:.1f}%)")
    
    # Analysis
    print(f"\n🔍 REASONING ANALYSIS")
    print("=" * 80)
    
    total_reasoning = results['full_reasoning'] + results['partial_reasoning']
    reasoning_ratio = total_reasoning / results['total_questions']
    
    if reasoning_ratio >= 0.7:
        print("🏆 EXCELLENT MATHEMATICAL REASONING")
        print("   - System successfully creates reasoning chains for present concepts")
        print("   - Mathematical relationships are well utilized")
        print("   - Cause-effect chains are effectively analyzed")
        print("   - AI understanding is being properly leveraged")
    elif reasoning_ratio >= 0.4:
        print("✅ GOOD MATHEMATICAL REASONING")
        print("   - System shows good reasoning capabilities for present concepts")
        print("   - Mathematical relationships are partially utilized")
        print("   - Some cause-effect chains are working")
        print("   - Room for improvement in reasoning strength")
    else:
        print("⚠️ WEAK MATHEMATICAL REASONING")
        print("   - System struggles even with present concepts")
        print("   - Mathematical reasoning needs significant improvement")
        print("   - Cause-effect chains may not be working properly")
        print("   - AI understanding may not be properly integrated")
    
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    if results['full_reasoning'] > results['basic_answers']:
        print("🧮 MATHEMATICAL REASONING IS WORKING")
        print("   - System demonstrates strong reasoning for known concepts")
        print("   - Mathematical analysis is effective")
        print("   - Cause-effect relationships are being found")
        print("   - AI understanding is properly integrated")
    elif results['partial_reasoning'] > results['basic_answers']:
        print("🔗 PARTIAL MATHEMATICAL REASONING")
        print("   - System shows some reasoning capabilities")
        print("   - Mathematical analysis is partially effective")
        print("   - Some cause-effect relationships are found")
        print("   - AI understanding integration needs improvement")
    else:
        print("📚 BASIC RETRIEVAL STILL DOMINANT")
        print("   - Mathematical reasoning is not working effectively")
        print("   - System falls back to basic retrieval")
        print("   - AI understanding integration needs significant work")
        print("   - Cause-effect chains may not be properly implemented")
    
    return results

def analyze_reasoning_quality(answer: str) -> dict:
    """Analyze the quality of mathematical reasoning in the answer."""
    analysis = {
        'has_full_reasoning': False,
        'has_partial_reasoning': False,
        'reasoning_score': 0,
        'basic_score': 0,
        'math_elements': 0,
        'cause_effect_chains': 0
    }
    
    answer_lower = answer.lower()
    
    # Check for mathematical reasoning indicators
    reasoning_indicators = [
        'mathematical analysis', 'reasoning shows', 'mathematical relationship',
        'causality strength', 'equality strength', 'complexity score',
        'reasoning chain', 'mathematical equation', 'confidence level',
        'based on mathematical', 'mathematical reasoning', 'reasoning confidence',
        'mathematical space', 'reasoning vectors', 'mathematical signature'
    ]
    
    reasoning_count = sum(1 for indicator in reasoning_indicators if indicator in answer_lower)
    analysis['math_elements'] = reasoning_count
    
    # Check for cause-effect language
    cause_effect_indicators = [
        'causal relationship', 'cause-effect', 'enables', 'facilitates',
        'leads to', 'results in', 'triggers', 'produces', 'causes',
        'because', 'therefore', 'thus', 'hence', 'as a result'
    ]
    
    cause_effect_count = sum(1 for indicator in cause_effect_indicators if indicator in answer_lower)
    analysis['cause_effect_chains'] = cause_effect_count
    
    # Check for mathematical concepts
    math_concepts = [
        'equation', 'vector', 'dimension', 'strength', 'coherence',
        'causality', 'equality', 'complexity', 'confidence', 'reasoning',
        'mathematical', 'analysis', 'relationship', 'signature'
    ]
    
    math_concept_count = sum(1 for concept in math_concepts if concept in answer_lower)
    
    # Calculate reasoning score
    reasoning_score = (
        reasoning_count * 2 +  # Mathematical reasoning indicators
        math_concept_count * 1 +  # Mathematical concepts
        cause_effect_count * 1.5  # Cause-effect language
    )
    
    analysis['reasoning_score'] = min(10, reasoning_score)
    
    # Determine reasoning level
    if reasoning_count >= 3 and cause_effect_count >= 2 and math_concept_count >= 4:
        analysis['has_full_reasoning'] = True
    elif reasoning_count >= 1 or cause_effect_count >= 1 or math_concept_count >= 2:
        analysis['has_partial_reasoning'] = True
    
    # Calculate basic score for non-reasoning answers
    if not analysis['has_full_reasoning'] and not analysis['has_partial_reasoning']:
        basic_indicators = [
            'is a', 'are', 'refers to', 'defined as', 'means',
            'consists of', 'includes', 'contains', 'comprises'
        ]
        
        basic_count = sum(1 for indicator in basic_indicators if indicator in answer_lower)
        analysis['basic_score'] = min(10, basic_count * 2)
    
    return analysis

if __name__ == "__main__":
    test_present_questions()
