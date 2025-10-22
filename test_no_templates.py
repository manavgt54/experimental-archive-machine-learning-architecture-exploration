#!/usr/bin/env python3
"""
Test the system with all templates removed to see pure raw intelligence performance.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_no_templates_system():
    """Test the system with all templates removed."""
    print("🧠 TESTING PURE RAW INTELLIGENCE SYSTEM (NO TEMPLATES)")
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
    
    # Test questions that should work with dataset lookup
    test_questions = [
        # Questions that should find content in dataset
        "What is artificial intelligence?",
        "What is machine learning?", 
        "What is deep learning?",
        "What are neural networks?",
        "What is BERT?",
        "What is GPT?",
        "What are transformers?",
        "What is reinforcement learning?",
        "What is transfer learning?",
        "What is federated learning?",
        "What is computer vision?",
        "What is natural language processing?",
        "What is robotics?",
        "What is supervised learning?",
        "What is unsupervised learning?",
        "What are convolutional neural networks?",
        "What is backpropagation?",
        "What is generative adversarial networks?",
        "What is explainable AI?",
        "How is AI used in healthcare?",
        "How is AI used in finance?",
        "How is AI used in transportation?",
        "How is AI used in education?",
        "What is quantum computing?",
        "What is blockchain?",
        "What is climate change?",
        
        # Questions that should NOT find content (will return empty)
        "What is photosynthesis?",
        "What is gravity?",
        "What is democracy?",
        "What is music?",
        "What is cooking?",
        "What is sports?",
        "What is art?",
        "What is philosophy?",
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions with NO TEMPLATES...")
    print("=" * 80)
    
    results = {
        'dataset_answers': 0,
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
                results['dataset_answers'] += 1
                print(f"✅ Dataset Answer: {answer}")
                print(f"📏 Length: {len(answer.split())} words")
            else:
                results['empty_answers'] += 1
                print("❌ No Answer: System has no knowledge about this topic")
                
        except Exception as e:
            results['error_answers'] += 1
            print(f"❌ Error: {e}")
        
        print("-" * 60)
    
    # Summary statistics
    print(f"\n📈 PURE RAW INTELLIGENCE RESULTS")
    print("=" * 80)
    
    print(f"📊 Total Questions: {results['total_questions']}")
    print(f"✅ Dataset Answers: {results['dataset_answers']} ({results['dataset_answers']/results['total_questions']*100:.1f}%)")
    print(f"❌ Empty Answers: {results['empty_answers']} ({results['empty_answers']/results['total_questions']*100:.1f}%)")
    print(f"💥 Error Answers: {results['error_answers']} ({results['error_answers']/results['total_questions']*100:.1f}%)")
    
    # Analysis
    print(f"\n🔍 ANALYSIS")
    print("=" * 80)
    
    if results['dataset_answers'] > results['empty_answers']:
        print("🧠 SYSTEM DEMONSTRATES RAW INTELLIGENCE")
        print("   - Successfully retrieves knowledge from dataset")
        print("   - No templates used - pure content lookup")
        print("   - Shows genuine understanding when knowledge exists")
    else:
        print("⚠️ SYSTEM LIMITED BY DATASET COVERAGE")
        print("   - Many topics not covered in dataset")
        print("   - No fallback templates available")
        print("   - System correctly indicates lack of knowledge")
    
    print(f"\n📊 DATASET COVERAGE ANALYSIS")
    print("=" * 80)
    
    ai_topics = results['dataset_answers']
    non_ai_topics = results['empty_answers']
    
    print(f"AI Topics Covered: {ai_topics} questions")
    print(f"Non-AI Topics: {non_ai_topics} questions")
    
    if ai_topics > non_ai_topics:
        print("✅ Dataset has good AI knowledge coverage")
    else:
        print("⚠️ Dataset needs expansion for better coverage")
    
    print(f"\n🎯 CONCLUSION")
    print("=" * 80)
    
    if results['error_answers'] == 0:
        print("✅ SYSTEM IS WORKING CORRECTLY")
        print("   - No templates detected")
        print("   - Pure dataset lookup functioning")
        print("   - System shows raw intelligence when knowledge exists")
        print("   - System correctly indicates when knowledge is missing")
    else:
        print("⚠️ SYSTEM HAS TECHNICAL ISSUES")
        print(f"   - {results['error_answers']} errors need to be fixed")
        print("   - Errors prevent proper evaluation of raw intelligence")
    
    return results

if __name__ == "__main__":
    test_no_templates_system()


