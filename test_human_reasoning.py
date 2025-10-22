#!/usr/bin/env python3
"""
Test the improved mathematical reasoning with human language conversion and better confidence.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_human_reasoning():
    """Test the improved mathematical reasoning with human language."""
    print("🧮 TESTING IMPROVED MATHEMATICAL REASONING WITH HUMAN LANGUAGE")
    print("=" * 80)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset(size=1000)
    hash_dataset = build_hash_dataset(words)
    print(f"✅ Dataset built: {len(words)} words")
    
    # Initialize mathematical processor with reasoning
    print("🧠 Initializing Mathematical Processor with Human Language Reasoning...")
    math_processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor with Human Language Reasoning initialized")
    
    # Test questions that should trigger good reasoning
    test_questions = [
        "What is optimization?",
        "How does processing work?",
        "What is classification?",
        "How does detection work?",
        "What is recognition?",
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How does backpropagation work?",
        "What is data?",
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions with human language reasoning...")
    print("=" * 80)
    
    results = {
        'high_confidence': 0,
        'medium_confidence': 0,
        'low_confidence': 0,
        'human_language': 0,
        'technical_language': 0,
        'total_questions': len(test_questions)
    }
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        try:
            # Generate answer with improved mathematical reasoning
            answer = math_processor.generate_mathematical_answer(question)
            
            # Analyze the answer for human language and confidence
            analysis = analyze_human_reasoning_quality(answer)
            
            # Categorize by confidence
            if analysis['confidence_level'] == 'high':
                results['high_confidence'] += 1
                print(f"🎯 HIGH CONFIDENCE: {answer}")
            elif analysis['confidence_level'] == 'medium':
                results['medium_confidence'] += 1
                print(f"🔗 MEDIUM CONFIDENCE: {answer}")
            else:
                results['low_confidence'] += 1
                print(f"⚠️ LOW CONFIDENCE: {answer}")
            
            # Categorize by language type
            if analysis['is_human_language']:
                results['human_language'] += 1
                print(f"👤 HUMAN LANGUAGE: {analysis['human_language_score']}/10")
            else:
                results['technical_language'] += 1
                print(f"🔧 TECHNICAL LANGUAGE: {analysis['technical_language_score']}/10")
            
            print(f"📊 Confidence: {analysis['confidence_description']}")
            print(f"📏 Length: {len(answer.split())} words")
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Summary statistics
    print(f"\n📈 HUMAN LANGUAGE REASONING RESULTS")
    print("=" * 80)
    
    print(f"📊 Total Questions: {results['total_questions']}")
    print(f"🎯 High Confidence: {results['high_confidence']} ({results['high_confidence']/results['total_questions']*100:.1f}%)")
    print(f"🔗 Medium Confidence: {results['medium_confidence']} ({results['medium_confidence']/results['total_questions']*100:.1f}%)")
    print(f"⚠️ Low Confidence: {results['low_confidence']} ({results['low_confidence']/results['total_questions']*100:.1f}%)")
    print(f"👤 Human Language: {results['human_language']} ({results['human_language']/results['total_questions']*100:.1f}%)")
    print(f"🔧 Technical Language: {results['technical_language']} ({results['technical_language']/results['total_questions']*100:.1f}%)")
    
    # Analysis
    print(f"\n🔍 HUMAN LANGUAGE ANALYSIS")
    print("=" * 80)
    
    human_ratio = results['human_language'] / results['total_questions']
    high_confidence_ratio = results['high_confidence'] / results['total_questions']
    
    if human_ratio >= 0.7 and high_confidence_ratio >= 0.5:
        print("🏆 EXCELLENT HUMAN LANGUAGE REASONING")
        print("   - System successfully converts technical reasoning to human language")
        print("   - High confidence levels achieved")
        print("   - Reasoning is accessible and understandable")
        print("   - Mathematical analysis is properly integrated")
    elif human_ratio >= 0.5 and high_confidence_ratio >= 0.3:
        print("✅ GOOD HUMAN LANGUAGE REASONING")
        print("   - System shows good human language conversion")
        print("   - Moderate to high confidence levels")
        print("   - Reasoning is mostly accessible")
        print("   - Some technical language still present")
    else:
        print("⚠️ NEEDS IMPROVEMENT")
        print("   - System still uses too much technical language")
        print("   - Confidence levels need improvement")
        print("   - Reasoning needs to be more human-friendly")
        print("   - Mathematical analysis needs better integration")
    
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    if results['high_confidence'] > results['low_confidence']:
        print("🧮 CONFIDENCE IMPROVEMENT SUCCESSFUL")
        print("   - System now provides meaningful confidence levels")
        print("   - Reasoning quality is properly assessed")
        print("   - Human language conversion is working")
    else:
        print("📚 CONFIDENCE STILL NEEDS WORK")
        print("   - System needs better confidence calculation")
        print("   - Reasoning quality assessment needs improvement")
        print("   - Human language conversion needs refinement")
    
    return results

def analyze_human_reasoning_quality(answer: str) -> dict:
    """Analyze the quality of human language reasoning in the answer."""
    analysis = {
        'is_human_language': False,
        'human_language_score': 0,
        'technical_language_score': 0,
        'confidence_level': 'low',
        'confidence_description': 'not very confident'
    }
    
    answer_lower = answer.lower()
    
    # Check for human language indicators
    human_indicators = [
        'i can explain', 'let me break this down', 'here\'s what i understand',
        'based on my analysis', 'i can see that', 'this makes sense',
        'i\'m confident', 'i\'m sure', 'i can identify', 'this helps explain',
        'very confident', 'quite confident', 'moderately confident', 'somewhat confident'
    ]
    
    human_count = sum(1 for indicator in human_indicators if indicator in answer_lower)
    analysis['human_language_score'] = min(10, human_count * 2)
    
    # Check for technical language indicators
    technical_indicators = [
        'mathematical analysis', 'reasoning shows', 'mathematical relationship',
        'causality strength', 'equality strength', 'complexity score',
        'reasoning chain', 'mathematical equation', 'confidence level',
        'mathematical space', 'reasoning vectors', 'mathematical signature'
    ]
    
    technical_count = sum(1 for indicator in technical_indicators if indicator in answer_lower)
    analysis['technical_language_score'] = min(10, technical_count * 2)
    
    # Determine language type
    analysis['is_human_language'] = human_count > technical_count
    
    # Determine confidence level
    if 'very confident' in answer_lower or 'quite confident' in answer_lower:
        analysis['confidence_level'] = 'high'
        analysis['confidence_description'] = 'very confident'
    elif 'moderately confident' in answer_lower:
        analysis['confidence_level'] = 'medium'
        analysis['confidence_description'] = 'moderately confident'
    elif 'somewhat confident' in answer_lower:
        analysis['confidence_level'] = 'medium'
        analysis['confidence_description'] = 'somewhat confident'
    else:
        analysis['confidence_level'] = 'low'
        analysis['confidence_description'] = 'not very confident'
    
    return analysis

if __name__ == "__main__":
    test_human_reasoning()
