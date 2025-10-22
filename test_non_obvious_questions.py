#!/usr/bin/env python3
"""
Test the system with non-obvious questions that require reasoning and inference
from the dataset content, not just direct retrieval.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_non_obvious_questions():
    """Test the system with non-obvious questions that require reasoning."""
    print("🧠 TESTING NON-OBVIOUS QUESTIONS - REASONING & INFERENCE")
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
    
    # Non-obvious questions that require reasoning and inference
    test_questions = [
        # Questions requiring synthesis of multiple concepts
        "Why did the AI winter happen in the 1970s?",
        "What makes deep learning different from traditional machine learning?",
        "How do neural networks learn without being explicitly programmed?",
        "What are the limitations of current AI systems?",
        
        # Questions requiring understanding of relationships
        "How does backpropagation enable neural networks to learn?",
        "What role does data play in machine learning success?",
        "Why are transformers better than RNNs for long sequences?",
        "How does reinforcement learning differ from supervised learning?",
        
        # Questions requiring inference from historical context
        "What led to the deep learning revolution in the 2010s?",
        "Why did early AI systems fail to meet expectations?",
        "What breakthrough made neural networks practical again?",
        "How did the availability of big data change AI?",
        
        # Questions requiring understanding of applications
        "What makes AI suitable for medical diagnosis?",
        "Why is computer vision important for autonomous vehicles?",
        "How does natural language processing help with customer service?",
        "What advantages does AI provide in financial analysis?",
        
        # Questions requiring technical understanding
        "What happens when a neural network overfits?",
        "Why do we need regularization in machine learning?",
        "What is the vanishing gradient problem?",
        "How do convolutional layers detect features in images?",
        
        # Questions requiring ethical and societal understanding
        "What are the risks of AI bias in decision making?",
        "Why is explainable AI important for healthcare?",
        "How might AI impact employment in the future?",
        "What are the privacy concerns with federated learning?",
        
        # Questions requiring understanding of limitations
        "Why can't current AI systems truly understand language?",
        "What makes general artificial intelligence difficult to achieve?",
        "Why do AI systems need so much training data?",
        "What are the computational limitations of deep learning?",
        
        # Questions requiring synthesis across domains
        "How does AI combine with other technologies like IoT?",
        "What role does AI play in climate change solutions?",
        "How might quantum computing improve AI algorithms?",
        "What is the relationship between AI and human creativity?",
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} non-obvious questions...")
    print("=" * 80)
    
    results = {
        'intelligent_answers': 0,
        'basic_retrieval': 0,
        'empty_answers': 0,
        'error_answers': 0,
        'total_questions': len(test_questions)
    }
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        
        try:
            # Generate answer using pure dataset lookup
            answer = math_processor.generate_mathematical_answer(question)
            
            if answer and len(answer.strip()) > 0:
                # Analyze the quality of the answer
                quality = analyze_answer_intelligence(question, answer)
                
                if quality['is_intelligent']:
                    results['intelligent_answers'] += 1
                    print(f"🧠 Intelligent Answer: {answer}")
                    print(f"📊 Reasoning Quality: {quality['reasoning_score']}/10")
                    print(f"🔗 Concept Connections: {quality['concept_connections']}")
                else:
                    results['basic_retrieval'] += 1
                    print(f"📚 Basic Retrieval: {answer}")
                    print(f"📊 Retrieval Quality: {quality['retrieval_score']}/10")
                
                print(f"📏 Length: {len(answer.split())} words")
            else:
                results['empty_answers'] += 1
                print("❌ No Answer: System has no knowledge about this topic")
                
        except Exception as e:
            results['error_answers'] += 1
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Summary statistics
    print(f"\n📈 NON-OBVIOUS QUESTION RESULTS")
    print("=" * 80)
    
    print(f"📊 Total Questions: {results['total_questions']}")
    print(f"🧠 Intelligent Answers: {results['intelligent_answers']} ({results['intelligent_answers']/results['total_questions']*100:.1f}%)")
    print(f"📚 Basic Retrieval: {results['basic_retrieval']} ({results['basic_retrieval']/results['total_questions']*100:.1f}%)")
    print(f"❌ Empty Answers: {results['empty_answers']} ({results['empty_answers']/results['total_questions']*100:.1f}%)")
    print(f"💥 Error Answers: {results['error_answers']} ({results['error_answers']/results['total_questions']*100:.1f}%)")
    
    # Analysis
    print(f"\n🔍 INTELLIGENCE ANALYSIS")
    print("=" * 80)
    
    if results['intelligent_answers'] > results['basic_retrieval']:
        print("🧠 SYSTEM DEMONSTRATES TRUE INTELLIGENCE")
        print("   - Successfully synthesizes information from multiple sources")
        print("   - Makes connections between concepts")
        print("   - Provides reasoning and explanations")
        print("   - Shows understanding beyond simple retrieval")
    elif results['basic_retrieval'] > results['intelligent_answers']:
        print("📚 SYSTEM SHOWS BASIC RETRIEVAL CAPABILITIES")
        print("   - Can find relevant information in dataset")
        print("   - Limited reasoning and synthesis abilities")
        print("   - Answers are mostly direct content retrieval")
        print("   - Needs improvement in inference capabilities")
    else:
        print("⚖️ SYSTEM SHOWS MIXED CAPABILITIES")
        print("   - Some intelligent reasoning demonstrated")
        print("   - Some basic retrieval responses")
        print("   - Capabilities vary by question type")
    
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    intelligence_ratio = results['intelligent_answers'] / (results['intelligent_answers'] + results['basic_retrieval']) if (results['intelligent_answers'] + results['basic_retrieval']) > 0 else 0
    
    if intelligence_ratio >= 0.7:
        print("🏆 HIGH INTELLIGENCE DEMONSTRATED")
        print("   - System shows strong reasoning capabilities")
        print("   - Can synthesize information effectively")
        print("   - Demonstrates genuine understanding")
    elif intelligence_ratio >= 0.4:
        print("✅ MODERATE INTELLIGENCE DEMONSTRATED")
        print("   - System shows some reasoning capabilities")
        print("   - Can make some connections between concepts")
        print("   - Room for improvement in synthesis")
    else:
        print("⚠️ LIMITED INTELLIGENCE DEMONSTRATED")
        print("   - System primarily uses basic retrieval")
        print("   - Limited reasoning and synthesis abilities")
        print("   - Needs significant improvement")
    
    return results

def analyze_answer_intelligence(question: str, answer: str) -> dict:
    """Analyze whether an answer shows intelligence or just basic retrieval."""
    analysis = {
        'is_intelligent': False,
        'reasoning_score': 0,
        'retrieval_score': 0,
        'concept_connections': 0,
        'explanation_quality': 0
    }
    
    question_lower = question.lower()
    answer_lower = answer.lower()
    
    # Check for reasoning indicators
    reasoning_indicators = [
        'because', 'therefore', 'thus', 'hence', 'as a result',
        'this means', 'this leads to', 'this enables', 'this allows',
        'the reason', 'due to', 'caused by', 'results in',
        'enables', 'facilitates', 'improves', 'enhances'
    ]
    
    reasoning_count = sum(1 for indicator in reasoning_indicators if indicator in answer_lower)
    analysis['reasoning_score'] = min(10, reasoning_count * 2)
    
    # Check for concept connections
    concept_connectors = [
        'combines', 'integrates', 'relates to', 'connected to',
        'similar to', 'different from', 'compared to', 'versus',
        'along with', 'together with', 'in addition to'
    ]
    
    concept_connections = sum(1 for connector in concept_connectors if connector in answer_lower)
    analysis['concept_connections'] = concept_connections
    
    # Check for explanation quality
    explanation_indicators = [
        'process', 'method', 'approach', 'technique', 'strategy',
        'mechanism', 'how it works', 'step by step', 'gradually',
        'over time', 'through', 'by means of', 'using'
    ]
    
    explanation_count = sum(1 for indicator in explanation_indicators if indicator in answer_lower)
    analysis['explanation_quality'] = min(10, explanation_count * 1.5)
    
    # Check for synthesis indicators
    synthesis_indicators = [
        'combines', 'integrates', 'merges', 'blends', 'fuses',
        'synthesizes', 'unifies', 'consolidates', 'aggregates'
    ]
    
    synthesis_count = sum(1 for indicator in synthesis_indicators if indicator in answer_lower)
    
    # Check for causal relationships
    causal_indicators = [
        'causes', 'leads to', 'results in', 'produces', 'generates',
        'triggers', 'initiates', 'stimulates', 'promotes'
    ]
    
    causal_count = sum(1 for indicator in causal_indicators if indicator in answer_lower)
    
    # Calculate overall intelligence score
    intelligence_score = (
        analysis['reasoning_score'] * 0.3 +
        analysis['concept_connections'] * 2 +
        analysis['explanation_quality'] * 0.2 +
        synthesis_count * 3 +
        causal_count * 2
    )
    
    # Determine if answer shows intelligence
    analysis['is_intelligent'] = (
        intelligence_score >= 15 or
        (reasoning_count >= 2 and concept_connections >= 2) or
        (explanation_count >= 3 and synthesis_count >= 1) or
        (causal_count >= 2 and reasoning_count >= 1)
    )
    
    # Calculate retrieval score for non-intelligent answers
    if not analysis['is_intelligent']:
        # Check for direct content retrieval
        retrieval_indicators = [
            'is a', 'are', 'refers to', 'defined as', 'means',
            'consists of', 'includes', 'contains', 'comprises'
        ]
        
        retrieval_count = sum(1 for indicator in retrieval_indicators if indicator in answer_lower)
        analysis['retrieval_score'] = min(10, retrieval_count * 2)
    
    return analysis

if __name__ == "__main__":
    test_non_obvious_questions()
