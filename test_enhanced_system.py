#!/usr/bin/env python3
"""
Test the enhanced mathematical processing system with dataset lookup,
minimum 20 words length, and AI semantic vectors.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.dataset import build_ai_dataset
from hash_wave.hashing import build_hash_dataset

def test_enhanced_system():
    """Test the enhanced system with dataset lookup and minimum 20 words."""
    print("🚀 Testing Enhanced Mathematical Processing System")
    print("=" * 60)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset(size=1000)
    hash_dataset = build_hash_dataset(words)
    print(f"✅ Dataset built: {len(words)} words")
    
    # Initialize mathematical processor
    print("🧠 Initializing Mathematical Processor...")
    math_processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor initialized")
    
    # Test questions covering various topics
    test_questions = [
        # AI Fundamentals
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How does deep learning work?",
        
        # Specific AI Models
        "What is GPT?",
        "What is BERT?",
        "What are transformers?",
        "What is reinforcement learning?",
        
        # Applications
        "How is AI used in healthcare?",
        "What are the applications of computer vision?",
        "How does natural language processing work?",
        "What is robotics?",
        
        # Technical Concepts
        "What is supervised learning?",
        "What is unsupervised learning?",
        "What are convolutional neural networks?",
        "What is backpropagation?",
        
        # Advanced Topics
        "What is generative adversarial networks?",
        "What is transfer learning?",
        "What is federated learning?",
        "What is explainable AI?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions...")
    print("=" * 60)
    
    results = []
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        
        try:
            # Generate answer using enhanced system
            answer = math_processor.generate_mathematical_answer(question)
            
            # Evaluate answer quality
            quality_score = evaluate_answer_quality(question, answer)
            word_count = len(answer.split())
            
            result = {
                'question': question,
                'answer': answer,
                'quality_score': quality_score,
                'length': word_count,
                'meets_minimum': word_count >= 20
            }
            results.append(result)
            
            print(f"🤖 Answer: {answer}")
            print(f"📊 Quality Score: {quality_score:.2f}/10")
            print(f"📏 Length: {word_count} words")
            
            # Quality assessment
            if quality_score >= 8:
                print("✅ Excellent answer")
            elif quality_score >= 6:
                print("✅ Good answer")
            elif quality_score >= 4:
                print("⚠️ Fair answer")
            else:
                print("❌ Poor answer")
            
            # Length assessment
            if word_count >= 20:
                print("✅ Meets minimum length requirement")
            else:
                print("⚠️ Below minimum length requirement")
                
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                'question': question,
                'answer': f"Error: {e}",
                'quality_score': 0,
                'length': 0,
                'meets_minimum': False
            })
        
        print("-" * 60)
    
    # Summary statistics
    print("\n📈 SUMMARY STATISTICS")
    print("=" * 60)
    
    total_questions = len(results)
    successful_answers = len([r for r in results if r['quality_score'] > 0])
    avg_quality = sum(r['quality_score'] for r in results) / total_questions
    avg_length = sum(r['length'] for r in results) / total_questions
    meets_minimum = len([r for r in results if r['meets_minimum']])
    
    excellent_count = len([r for r in results if r['quality_score'] >= 8])
    good_count = len([r for r in results if 6 <= r['quality_score'] < 8])
    fair_count = len([r for r in results if 4 <= r['quality_score'] < 6])
    poor_count = len([r for r in results if r['quality_score'] < 4])
    
    print(f"📊 Total Questions: {total_questions}")
    print(f"✅ Successful Answers: {successful_answers}")
    print(f"📈 Average Quality Score: {avg_quality:.2f}/10")
    print(f"📏 Average Answer Length: {avg_length:.1f} words")
    print(f"📏 Meets Minimum Length (20+ words): {meets_minimum}/{total_questions} ({meets_minimum/total_questions*100:.1f}%)")
    print(f"🏆 Excellent Answers (8+): {excellent_count}")
    print(f"👍 Good Answers (6-8): {good_count}")
    print(f"⚠️ Fair Answers (4-6): {fair_count}")
    print(f"❌ Poor Answers (<4): {poor_count}")
    
    # Top performing answers
    print(f"\n🏆 TOP PERFORMING ANSWERS")
    print("=" * 60)
    top_results = sorted(results, key=lambda x: x['quality_score'], reverse=True)[:5]
    for i, result in enumerate(top_results, 1):
        print(f"{i}. Q: {result['question']}")
        print(f"   A: {result['answer']}")
        print(f"   Score: {result['quality_score']:.2f}/10, Length: {result['length']} words")
        print()
    
    # Length analysis
    print(f"\n📏 LENGTH ANALYSIS")
    print("=" * 60)
    long_answers = [r for r in results if r['length'] >= 20]
    short_answers = [r for r in results if r['length'] < 20]
    
    print(f"Long answers (20+ words): {len(long_answers)}")
    print(f"Short answers (<20 words): {len(short_answers)}")
    
    if long_answers:
        avg_long_quality = sum(r['quality_score'] for r in long_answers) / len(long_answers)
        print(f"Average quality of long answers: {avg_long_quality:.2f}/10")
    
    if short_answers:
        avg_short_quality = sum(r['quality_score'] for r in short_answers) / len(short_answers)
        print(f"Average quality of short answers: {avg_short_quality:.2f}/10")
    
    # Areas for improvement
    print(f"\n🔍 AREAS FOR IMPROVEMENT")
    print("=" * 60)
    poor_results = [r for r in results if r['quality_score'] < 4]
    if poor_results:
        print("Poor performing questions:")
        for result in poor_results[:3]:
            print(f"- {result['question']} (Score: {result['quality_score']:.2f})")
    else:
        print("✅ No poor performing questions found!")
    
    return results

def evaluate_answer_quality(question: str, answer: str) -> float:
    """Evaluate the quality of an answer on a scale of 0-10."""
    if not answer or answer.startswith("Error:"):
        return 0.0
    
    score = 0.0
    
    # Length check (2 points)
    word_count = len(answer.split())
    if word_count >= 20:
        score += 2.0
    elif word_count >= 10:
        score += 1.0
    
    # Coherence check (2 points)
    if answer.endswith('.') or answer.endswith('!') or answer.endswith('?'):
        score += 1.0
    if not answer.startswith("This is") and not answer.startswith("It is"):
        score += 1.0
    
    # Relevance check (3 points)
    question_words = set(question.lower().split())
    answer_words = set(answer.lower().split())
    common_words = question_words.intersection(answer_words)
    if len(common_words) > 0:
        score += min(3.0, len(common_words) * 0.5)
    
    # Technical accuracy check (2 points)
    technical_terms = ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 
                       'algorithm', 'data', 'model', 'training', 'deep', 'computer', 'vision',
                       'natural', 'language', 'processing', 'transformer', 'attention', 'gpt',
                       'bert', 'reinforcement', 'supervised', 'unsupervised', 'classification',
                       'regression', 'clustering', 'optimization', 'gradient', 'backpropagation']
    
    answer_technical_terms = [term for term in technical_terms if term in answer.lower()]
    if len(answer_technical_terms) > 0:
        score += min(2.0, len(answer_technical_terms) * 0.3)
    
    # Grammar check (1 point)
    if answer[0].isupper() and answer.count('.') <= 3:
        score += 1.0
    
    return min(10.0, score)

if __name__ == "__main__":
    test_enhanced_system()


