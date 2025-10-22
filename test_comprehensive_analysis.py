#!/usr/bin/env python3
"""
Comprehensive analysis of the AI system to determine if it's using templates or raw intelligence.
Tests various question types and analyzes the system's behavior.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_comprehensive_analysis():
    """Comprehensive analysis of the AI system."""
    print("🔍 COMPREHENSIVE AI SYSTEM ANALYSIS")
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
    
    # Test different categories of questions
    test_categories = {
        "Basic AI Concepts": [
            "What is artificial intelligence?",
            "What is machine learning?",
            "What is deep learning?",
            "What is neural network?",
        ],
        "Technical Details": [
            "How does backpropagation work?",
            "What is gradient descent?",
            "What is overfitting?",
            "What is regularization?",
        ],
        "Specific Models": [
            "What is GPT-3?",
            "What is BERT?",
            "What is ResNet?",
            "What is YOLO?",
        ],
        "Applications": [
            "How is AI used in medicine?",
            "How is AI used in finance?",
            "How is AI used in transportation?",
            "How is AI used in education?",
        ],
        "Advanced Topics": [
            "What is transfer learning?",
            "What is federated learning?",
            "What is meta-learning?",
            "What is few-shot learning?",
        ],
        "Edge Cases": [
            "What is quantum computing?",
            "What is blockchain?",
            "What is cryptocurrency?",
            "What is climate change?",
        ],
        "Non-AI Topics": [
            "What is photosynthesis?",
            "What is gravity?",
            "What is democracy?",
            "What is music?",
        ]
    }
    
    print(f"\n🧪 Testing {sum(len(questions) for questions in test_categories.values())} questions across {len(test_categories)} categories...")
    print("=" * 80)
    
    all_results = {}
    
    for category, questions in test_categories.items():
        print(f"\n📂 CATEGORY: {category}")
        print("-" * 60)
        
        category_results = []
        
        for i, question in enumerate(questions, 1):
            print(f"\n[{i}] ❓ Question: {question}")
            
            try:
                # Generate answer
                answer = math_processor.generate_mathematical_answer(question)
                
                # Analyze answer characteristics
                analysis = analyze_answer_characteristics(question, answer)
                
                result = {
                    'question': question,
                    'answer': answer,
                    'analysis': analysis
                }
                category_results.append(result)
                
                print(f"🤖 Answer: {answer}")
                print(f"📊 Analysis: {analysis['summary']}")
                
                # Check if answer looks templated
                if analysis['is_templated']:
                    print("⚠️ TEMPLATED ANSWER DETECTED")
                else:
                    print("✅ RAW INTELLIGENCE DETECTED")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                category_results.append({
                    'question': question,
                    'answer': f"Error: {e}",
                    'analysis': {'summary': 'Error occurred', 'is_templated': False}
                })
        
        all_results[category] = category_results
    
    # Overall analysis
    print(f"\n📈 OVERALL SYSTEM ANALYSIS")
    print("=" * 80)
    
    total_questions = sum(len(results) for results in all_results.values())
    templated_answers = 0
    raw_intelligence_answers = 0
    error_answers = 0
    
    for category, results in all_results.items():
        for result in results:
            if 'Error:' in result['answer']:
                error_answers += 1
            elif result['analysis'].get('is_templated', False):
                templated_answers += 1
            else:
                raw_intelligence_answers += 1
    
    print(f"📊 Total Questions: {total_questions}")
    print(f"🔧 Templated Answers: {templated_answers} ({templated_answers/total_questions*100:.1f}%)")
    print(f"🧠 Raw Intelligence Answers: {raw_intelligence_answers} ({raw_intelligence_answers/total_questions*100:.1f}%)")
    print(f"❌ Error Answers: {error_answers} ({error_answers/total_questions*100:.1f}%)")
    
    # Category breakdown
    print(f"\n📂 CATEGORY BREAKDOWN")
    print("=" * 80)
    
    for category, results in all_results.items():
        category_templated = sum(1 for r in results if r['analysis'].get('is_templated', False))
        category_raw = sum(1 for r in results if not r['analysis'].get('is_templated', False) and 'Error:' not in r['answer'])
        category_errors = sum(1 for r in results if 'Error:' in r['answer'])
        
        print(f"{category}:")
        print(f"  🔧 Templated: {category_templated}/{len(results)} ({category_templated/len(results)*100:.1f}%)")
        print(f"  🧠 Raw Intelligence: {category_raw}/{len(results)} ({category_raw/len(results)*100:.1f}%)")
        print(f"  ❌ Errors: {category_errors}/{len(results)} ({category_errors/len(results)*100:.1f}%)")
    
    # Dataset size analysis
    print(f"\n📊 DATASET SIZE ANALYSIS")
    print("=" * 80)
    
    dataset_size = len(words)
    print(f"Dataset size: {dataset_size} words")
    
    if dataset_size < 1000:
        print("⚠️ Small dataset - limited knowledge coverage")
    elif dataset_size < 5000:
        print("✅ Medium dataset - reasonable knowledge coverage")
    else:
        print("✅ Large dataset - comprehensive knowledge coverage")
    
    # Template detection analysis
    print(f"\n🔍 TEMPLATE DETECTION ANALYSIS")
    print("=" * 80)
    
    template_patterns = [
        "is a comprehensive field",
        "is a sophisticated subset",
        "is a powerful subset",
        "is a complex and sophisticated topic",
        "involves sophisticated",
        "enables more efficient processing",
        "This process involves",
        "This is important because",
        "This involves sophisticated"
    ]
    
    template_usage = {}
    for pattern in template_patterns:
        count = 0
        for category, results in all_results.items():
            for result in results:
                if pattern.lower() in result['answer'].lower():
                    count += 1
        template_usage[pattern] = count
    
    print("Template pattern usage:")
    for pattern, count in template_usage.items():
        if count > 0:
            print(f"  '{pattern}': {count} times")
    
    # Conclusion
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    if templated_answers > raw_intelligence_answers:
        print("🔧 SYSTEM IS PRIMARILY USING TEMPLATES")
        print("   - Most answers follow predefined patterns")
        print("   - Limited raw intelligence demonstrated")
        print("   - System relies heavily on hardcoded responses")
    elif raw_intelligence_answers > templated_answers:
        print("🧠 SYSTEM IS PRIMARILY USING RAW INTELLIGENCE")
        print("   - Most answers are dynamically generated")
        print("   - Good demonstration of AI reasoning")
        print("   - System shows genuine intelligence")
    else:
        print("⚖️ SYSTEM USES MIXED APPROACH")
        print("   - Combination of templates and raw intelligence")
        print("   - Balanced approach to answer generation")
    
    if dataset_size < 2000:
        print(f"\n⚠️ DATASET LIMITATION WARNING")
        print(f"   - Dataset size ({dataset_size}) may be too small")
        print(f"   - Limited knowledge coverage affects answer quality")
        print(f"   - Consider expanding dataset for better performance")
    
    return all_results

def analyze_answer_characteristics(question: str, answer: str) -> dict:
    """Analyze answer characteristics to determine if it's templated or raw intelligence."""
    if not answer or answer.startswith("Error:"):
        return {'summary': 'Error occurred', 'is_templated': False}
    
    analysis = {
        'length': len(answer.split()),
        'has_technical_terms': False,
        'has_template_phrases': False,
        'is_coherent': False,
        'is_relevant': False,
        'is_templated': False
    }
    
    # Check for technical terms
    technical_terms = ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 
                       'algorithm', 'data', 'model', 'training', 'deep', 'computer', 'vision',
                       'natural', 'language', 'processing', 'transformer', 'attention', 'gpt',
                       'bert', 'reinforcement', 'supervised', 'unsupervised', 'classification',
                       'regression', 'clustering', 'optimization', 'gradient', 'backpropagation']
    
    answer_lower = answer.lower()
    found_technical_terms = [term for term in technical_terms if term in answer_lower]
    analysis['has_technical_terms'] = len(found_technical_terms) > 0
    analysis['technical_term_count'] = len(found_technical_terms)
    
    # Check for template phrases
    template_phrases = [
        "is a comprehensive field",
        "is a sophisticated subset", 
        "is a powerful subset",
        "is a complex and sophisticated topic",
        "involves sophisticated",
        "enables more efficient processing",
        "This process involves",
        "This is important because",
        "This involves sophisticated",
        "These systems can",
        "The technology provides",
        "This technology represents"
    ]
    
    found_template_phrases = [phrase for phrase in template_phrases if phrase.lower() in answer_lower]
    analysis['has_template_phrases'] = len(found_template_phrases) > 0
    analysis['template_phrase_count'] = len(found_template_phrases)
    
    # Check coherence
    analysis['is_coherent'] = (
        answer[0].isupper() and 
        (answer.endswith('.') or answer.endswith('!') or answer.endswith('?')) and
        len(answer.split()) >= 10
    )
    
    # Check relevance
    question_words = set(question.lower().split())
    answer_words = set(answer_lower.split())
    common_words = question_words.intersection(answer_words)
    analysis['is_relevant'] = len(common_words) > 0
    analysis['relevance_score'] = len(common_words)
    
    # Determine if templated
    analysis['is_templated'] = (
        analysis['has_template_phrases'] or
        analysis['template_phrase_count'] > 0 or
        (analysis['length'] > 30 and analysis['has_technical_terms'] and analysis['template_phrase_count'] > 0)
    )
    
    # Generate summary
    if analysis['is_templated']:
        analysis['summary'] = f"Templated ({analysis['template_phrase_count']} template phrases)"
    elif analysis['has_technical_terms'] and analysis['is_coherent']:
        analysis['summary'] = f"Raw intelligence ({analysis['technical_term_count']} technical terms)"
    elif analysis['is_coherent']:
        analysis['summary'] = "Coherent but generic"
    else:
        analysis['summary'] = "Incoherent or irrelevant"
    
    return analysis

if __name__ == "__main__":
    test_comprehensive_analysis()


