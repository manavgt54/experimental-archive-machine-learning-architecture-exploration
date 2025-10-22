#!/usr/bin/env python3
"""
Test that shows final answers across non-obvious questions and evaluates them
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

def test_final_answers_evaluation():
    """Test non-obvious questions and show final answers with evaluation."""
    
    print("🧠 FINAL ANSWERS EVALUATION TEST")
    print("=" * 80)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset()
    print(f"✅ Dataset built: {len(words)} words")
    
    # Create hash dataset
    hash_dataset = {word: str(hash(word)) for word in words}
    
    # Initialize processor
    print("🧠 Initializing Mathematical Processor...")
    processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor initialized")
    
    # Non-obvious questions that require reasoning
    test_questions = [
        "How does optimization relate to machine learning effectiveness?",
        "What happens when artificial intelligence processes large datasets?",
        "Why does learning require mathematical processing?",
        "How do neural networks enable better data analysis?",
        "What is the relationship between intelligence and optimization algorithms?",
        "How has machine learning evolved from simple algorithms to complex systems?",
        "Why do deep learning models need mathematical foundations?",
        "What causes neural networks to improve over time?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} non-obvious questions...")
    print("=" * 80)
    
    # Store results for evaluation
    results = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        # Generate answer
        answer = processor.generate_mathematical_answer(question)
        
        # Store result
        results.append({
            'question': question,
            'answer': answer,
            'length': len(answer.split())
        })
        
        print(f"📝 Answer: {answer}")
        print(f"📏 Length: {len(answer.split())} words")
        print("-" * 60)
    
    # Evaluation
    print(f"\n🎯 FINAL ANSWERS EVALUATION")
    print("=" * 80)
    
    # Analyze all answers
    total_words = sum(r['length'] for r in results)
    avg_length = total_words / len(results)
    
    # Check for mathematical reasoning in answers
    math_reasoning_count = 0
    causal_relationships_count = 0
    dataset_content_count = 0
    
    for result in results:
        answer_lower = result['answer'].lower()
        
        # Check for mathematical reasoning
        if any(x in answer_lower for x in [
            "mathematical strength", "causality strength", "leads to", 
            "mathematical equation", "confidence", "reasoning"
        ]):
            math_reasoning_count += 1
        
        # Check for causal relationships
        if any(x in answer_lower for x in [
            "leads to", "enables", "causes", "results in", "facilitates"
        ]):
            causal_relationships_count += 1
        
        # Check for dataset content
        if any(x in answer_lower for x in [
            "artificial intelligence", "machine learning", "neural networks", 
            "deep learning", "algorithms", "data", "training"
        ]):
            dataset_content_count += 1
    
    # Quality metrics
    coherence_score = 0
    reasoning_score = 0
    completeness_score = 0
    
    for result in results:
        answer = result['answer']
        
        # Coherence: Check if answer flows logically
        if len(answer.split()) >= 50 and '.' in answer:
            coherence_score += 1
        
        # Reasoning: Check if answer shows reasoning process
        if any(x in answer.lower() for x in [
            "analyzed", "discovered", "identified", "created", "mathematical"
        ]):
            reasoning_score += 1
        
        # Completeness: Check if answer addresses the question
        question_words = result['question'].lower().split()
        answer_lower = answer.lower()
        if any(word in answer_lower for word in question_words if len(word) > 3):
            completeness_score += 1
    
    # Convert to percentages
    coherence_pct = (coherence_score / len(results)) * 100
    reasoning_pct = (reasoning_score / len(results)) * 100
    completeness_pct = (completeness_score / len(results)) * 100
    
    # Overall evaluation
    overall_score = (coherence_pct + reasoning_pct + completeness_pct) / 3
    
    # Print evaluation results
    print(f"📊 STATISTICS:")
    print(f"   Total questions: {len(results)}")
    print(f"   Average answer length: {avg_length:.1f} words")
    print(f"   Total words generated: {total_words}")
    
    print(f"\n🧮 MATHEMATICAL REASONING:")
    print(f"   Questions with math reasoning: {math_reasoning_count}/{len(results)} ({math_reasoning_count/len(results)*100:.1f}%)")
    print(f"   Questions with causal relationships: {causal_relationships_count}/{len(results)} ({causal_relationships_count/len(results)*100:.1f}%)")
    print(f"   Questions with dataset content: {dataset_content_count}/{len(results)} ({dataset_content_count/len(results)*100:.1f}%)")
    
    print(f"\n🎯 QUALITY METRICS:")
    print(f"   Coherence Score: {coherence_pct:.1f}%")
    print(f"   Reasoning Score: {reasoning_pct:.1f}%")
    print(f"   Completeness Score: {completeness_pct:.1f}%")
    print(f"   Overall Score: {overall_score:.1f}%")
    
    # Grade the system
    if overall_score >= 90:
        grade = "A+ (EXCELLENT)"
    elif overall_score >= 80:
        grade = "A (VERY GOOD)"
    elif overall_score >= 70:
        grade = "B (GOOD)"
    elif overall_score >= 60:
        grade = "C (FAIR)"
    else:
        grade = "D (NEEDS IMPROVEMENT)"
    
    print(f"\n🏆 FINAL GRADE: {grade}")
    
    # Detailed answer analysis
    print(f"\n📋 DETAILED ANSWER ANALYSIS:")
    print("=" * 80)
    
    for i, result in enumerate(results, 1):
        print(f"\n[{i}] Question: {result['question']}")
        print(f"Answer Length: {result['length']} words")
        
        # Analyze answer components
        answer = result['answer']
        has_dataset = "Dataset content" if any(x in answer.lower() for x in [
            "artificial intelligence", "machine learning", "neural networks"
        ]) else "No dataset content"
        
        has_reasoning = "Mathematical reasoning" if any(x in answer.lower() for x in [
            "analyzed", "discovered", "mathematical strength"
        ]) else "No mathematical reasoning"
        
        has_causality = "Causal relationships" if any(x in answer.lower() for x in [
            "leads to", "enables", "causes"
        ]) else "No causal relationships"
        
        print(f"Components: {has_dataset}, {has_reasoning}, {has_causality}")
        print(f"Answer: {answer}")
        print("-" * 60)
    
    print(f"\n🎯 CONCLUSION:")
    print("=" * 80)
    print(f"The system generated {len(results)} answers with an average length of {avg_length:.1f} words.")
    print(f"Mathematical reasoning was present in {math_reasoning_count}/{len(results)} answers.")
    print(f"Causal relationships were identified in {causal_relationships_count}/{len(results)} answers.")
    print(f"Overall quality score: {overall_score:.1f}% ({grade})")
    
    if overall_score >= 80:
        print("✅ The system demonstrates strong reasoning capabilities.")
    elif overall_score >= 60:
        print("⚠️  The system shows moderate reasoning capabilities.")
    else:
        print("❌ The system needs improvement in reasoning capabilities.")

if __name__ == "__main__":
    test_final_answers_evaluation()














