#!/usr/bin/env python3
"""
Test how reasoning varies across different types of questions.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_reasoning_variation():
    """Test how reasoning varies across different question types."""
    print("🧮 TESTING REASONING VARIATION ACROSS QUESTION TYPES")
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
    
    # Different types of questions to test reasoning variation
    question_categories = {
        "Definition Questions": [
            "What is artificial intelligence?",
            "What is machine learning?",
            "What is optimization?",
            "What is data?",
            "What is processing?"
        ],
        "How Questions": [
            "How does machine learning work?",
            "How does backpropagation work?",
            "How does processing work?",
            "How does detection work?",
            "How does classification work?"
        ],
        "Why Questions": [
            "Why is artificial intelligence important?",
            "Why do we need machine learning?",
            "Why is optimization necessary?",
            "Why is data important?",
            "Why do we need processing?"
        ],
        "What Causes Questions": [
            "What causes overfitting in neural networks?",
            "What causes bias in AI systems?",
            "What causes the AI winter?",
            "What causes computational limitations?",
            "What causes the need for large datasets?"
        ],
        "Complex Technical Questions": [
            "How do transformers work better than RNNs?",
            "What is the vanishing gradient problem?",
            "How does regularization prevent overfitting?",
            "What are the computational limitations of deep learning?",
            "How does quantum computing improve AI algorithms?"
        ],
        "Simple Questions": [
            "What is AI?",
            "What is ML?",
            "What is data?",
            "What is learning?",
            "What is intelligence?"
        ]
    }
    
    print(f"\n🧪 Testing {sum(len(questions) for questions in question_categories.values())} questions across {len(question_categories)} categories...")
    print("=" * 80)
    
    category_results = {}
    
    for category, questions in question_categories.items():
        print(f"\n📂 CATEGORY: {category}")
        print("=" * 60)
        
        category_stats = {
            'total_questions': len(questions),
            'high_confidence': 0,
            'medium_confidence': 0,
            'low_confidence': 0,
            'human_language': 0,
            'technical_language': 0,
            'reasoning_scores': [],
            'confidence_scores': [],
            'human_language_scores': []
        }
        
        for i, question in enumerate(questions, 1):
            print(f"\n[{i}] ❓ {question}")
            print("-" * 40)
            
            try:
                # Generate answer with reasoning
                answer = math_processor.generate_mathematical_answer(question)
                
                # Analyze the reasoning quality
                analysis = analyze_reasoning_quality(answer)
                
                # Categorize by confidence
                if analysis['confidence_level'] == 'high':
                    category_stats['high_confidence'] += 1
                    print(f"🎯 HIGH CONFIDENCE")
                elif analysis['confidence_level'] == 'medium':
                    category_stats['medium_confidence'] += 1
                    print(f"🔗 MEDIUM CONFIDENCE")
                else:
                    category_stats['low_confidence'] += 1
                    print(f"⚠️ LOW CONFIDENCE")
                
                # Categorize by language type
                if analysis['is_human_language']:
                    category_stats['human_language'] += 1
                    print(f"👤 HUMAN LANGUAGE: {analysis['human_language_score']}/10")
                else:
                    category_stats['technical_language'] += 1
                    print(f"🔧 TECHNICAL LANGUAGE: {analysis['technical_language_score']}/10")
                
                # Store scores for analysis
                category_stats['reasoning_scores'].append(analysis['reasoning_score'])
                category_stats['confidence_scores'].append(analysis['confidence_score'])
                category_stats['human_language_scores'].append(analysis['human_language_score'])
                
                print(f"📊 Reasoning Score: {analysis['reasoning_score']}/10")
                print(f"📊 Confidence: {analysis['confidence_description']}")
                print(f"📏 Length: {len(answer.split())} words")
                
                # Show a snippet of the reasoning
                if "FINAL REASONING:" in answer:
                    reasoning_part = answer.split("FINAL REASONING:")[1].split("📊 REASONING CONFIDENCE:")[0].strip()
                    print(f"🧠 Reasoning: {reasoning_part[:100]}...")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                category_stats['reasoning_scores'].append(0)
                category_stats['confidence_scores'].append(0)
                category_stats['human_language_scores'].append(0)
        
        # Calculate averages for this category
        if category_stats['reasoning_scores']:
            category_stats['avg_reasoning_score'] = sum(category_stats['reasoning_scores']) / len(category_stats['reasoning_scores'])
            category_stats['avg_confidence_score'] = sum(category_stats['confidence_scores']) / len(category_stats['confidence_scores'])
            category_stats['avg_human_language_score'] = sum(category_stats['human_language_scores']) / len(category_stats['human_language_scores'])
        else:
            category_stats['avg_reasoning_score'] = 0
            category_stats['avg_confidence_score'] = 0
            category_stats['avg_human_language_score'] = 0
        
        category_results[category] = category_stats
        
        # Print category summary
        print(f"\n📈 {category} SUMMARY:")
        print(f"   High Confidence: {category_stats['high_confidence']}/{category_stats['total_questions']} ({category_stats['high_confidence']/category_stats['total_questions']*100:.1f}%)")
        print(f"   Human Language: {category_stats['human_language']}/{category_stats['total_questions']} ({category_stats['human_language']/category_stats['total_questions']*100:.1f}%)")
        print(f"   Avg Reasoning Score: {category_stats['avg_reasoning_score']:.1f}/10")
        print(f"   Avg Confidence Score: {category_stats['avg_confidence_score']:.1f}/10")
        print(f"   Avg Human Language Score: {category_stats['avg_human_language_score']:.1f}/10")
    
    # Overall analysis
    print(f"\n📊 OVERALL REASONING VARIATION ANALYSIS")
    print("=" * 80)
    
    # Sort categories by average reasoning score
    sorted_categories = sorted(category_results.items(), key=lambda x: x[1]['avg_reasoning_score'], reverse=True)
    
    print("🏆 REASONING QUALITY RANKING:")
    for i, (category, stats) in enumerate(sorted_categories, 1):
        print(f"   {i}. {category}: {stats['avg_reasoning_score']:.1f}/10 reasoning, {stats['avg_confidence_score']:.1f}/10 confidence")
    
    print(f"\n🔍 REASONING PATTERNS BY QUESTION TYPE:")
    for category, stats in category_results.items():
        high_conf_pct = stats['high_confidence'] / stats['total_questions'] * 100
        human_lang_pct = stats['human_language'] / stats['total_questions'] * 100
        
        print(f"   {category}:")
        print(f"     - High Confidence: {high_conf_pct:.1f}%")
        print(f"     - Human Language: {human_lang_pct:.1f}%")
        print(f"     - Avg Reasoning: {stats['avg_reasoning_score']:.1f}/10")
        print(f"     - Avg Confidence: {stats['avg_confidence_score']:.1f}/10")
    
    # Find best and worst performing categories
    best_category = max(category_results.items(), key=lambda x: x[1]['avg_reasoning_score'])
    worst_category = min(category_results.items(), key=lambda x: x[1]['avg_reasoning_score'])
    
    print(f"\n🎯 KEY INSIGHTS:")
    print(f"   Best Reasoning: {best_category[0]} ({best_category[1]['avg_reasoning_score']:.1f}/10)")
    print(f"   Worst Reasoning: {worst_category[0]} ({worst_category[1]['avg_reasoning_score']:.1f}/10)")
    
    # Calculate variation
    reasoning_scores = [stats['avg_reasoning_score'] for stats in category_results.values()]
    confidence_scores = [stats['avg_confidence_score'] for stats in category_results.values()]
    
    reasoning_variation = max(reasoning_scores) - min(reasoning_scores)
    confidence_variation = max(confidence_scores) - min(confidence_scores)
    
    print(f"   Reasoning Variation: {reasoning_variation:.1f} points")
    print(f"   Confidence Variation: {confidence_variation:.1f} points")
    
    if reasoning_variation > 3:
        print("   ⚠️ High variation in reasoning quality across question types")
    elif reasoning_variation > 1.5:
        print("   ✅ Moderate variation in reasoning quality across question types")
    else:
        print("   🎯 Consistent reasoning quality across question types")
    
    return category_results

def analyze_reasoning_quality(answer: str) -> dict:
    """Analyze the quality of reasoning in the answer."""
    analysis = {
        'is_human_language': False,
        'human_language_score': 0,
        'technical_language_score': 0,
        'reasoning_score': 0,
        'confidence_score': 0,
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
    
    # Check for reasoning indicators
    reasoning_indicators = [
        'because', 'therefore', 'thus', 'hence', 'as a result',
        'this means', 'this leads to', 'this enables', 'this allows',
        'the reason', 'due to', 'caused by', 'results in',
        'enables', 'facilitates', 'improves', 'enhances',
        'causal relationship', 'leads to', 'helps explain'
    ]
    
    reasoning_count = sum(1 for indicator in reasoning_indicators if indicator in answer_lower)
    analysis['reasoning_score'] = min(10, reasoning_count * 1.5 + human_count * 0.5)
    
    # Determine confidence level and score
    if 'very confident' in answer_lower or 'quite confident' in answer_lower:
        analysis['confidence_level'] = 'high'
        analysis['confidence_description'] = 'very confident'
        analysis['confidence_score'] = 9
    elif 'moderately confident' in answer_lower:
        analysis['confidence_level'] = 'medium'
        analysis['confidence_description'] = 'moderately confident'
        analysis['confidence_score'] = 6
    elif 'somewhat confident' in answer_lower:
        analysis['confidence_level'] = 'medium'
        analysis['confidence_description'] = 'somewhat confident'
        analysis['confidence_score'] = 4
    else:
        analysis['confidence_level'] = 'low'
        analysis['confidence_description'] = 'not very confident'
        analysis['confidence_score'] = 2
    
    return analysis

if __name__ == "__main__":
    test_reasoning_variation()
