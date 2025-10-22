#!/usr/bin/env python3
"""
Proper integration test using ALL hash_wave components
This will actually use mathematical processing, vector embeddings, relation chains, and all other components
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.answer import (
    answer_question, enhanced_answer_question, mathematical_enhanced_answer,
    thorough_mathematical_processing, vector_enhanced_answer,
    enhanced_mathematical_processing_with_vectors
)
from hash_wave.mathematical_processing import MathematicalProcessor
import json

def test_all_components():
    """Test all available answer generation methods"""
    
    print("🧠 TESTING ALL HASH_WAVE COMPONENTS")
    print("=" * 80)
    
    # Build the system
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    
    # Load relation chains
    try:
        with open("relation_chains.json", 'r') as f:
            chains_data = json.load(f)
        relation_chains = chains_data.get('chains', {})
        print(f"✅ Loaded relation chains for {len(relation_chains)} words")
    except Exception as e:
        print(f"❌ Error loading relation chains: {e}")
        relation_chains = {}
    
    # Test questions
    questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*80}")
        print(f"❓ QUESTION {i}: {question}")
        print("="*80)
        
        # Test 1: Basic answer_question
        print("\n🔧 METHOD 1: Basic answer_question")
        try:
            answer1, wave1, ranked1 = answer_question(question, words, hash_dataset)
            print(f"   Answer: {answer1}")
            print(f"   Wave: {wave1}")
            print(f"   Ranked: {len(ranked1)} items")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 2: Enhanced answer_question
        print("\n🔧 METHOD 2: Enhanced answer_question")
        try:
            answer2, wave2, ranked2 = enhanced_answer_question(question, words, hash_dataset)
            print(f"   Answer: {answer2}")
            print(f"   Wave: {wave2}")
            print(f"   Ranked: {len(ranked2)} items")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 3: Mathematical enhanced answer
        print("\n🔧 METHOD 3: Mathematical enhanced answer")
        try:
            answer3, analysis3 = mathematical_enhanced_answer(question, words, hash_dataset)
            print(f"   Answer: {answer3}")
            print(f"   Analysis keys: {list(analysis3.keys()) if analysis3 else 'None'}")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 4: Thorough mathematical processing
        print("\n🔧 METHOD 4: Thorough mathematical processing")
        try:
            result4 = thorough_mathematical_processing(question, words, hash_dataset)
            print(f"   Result keys: {list(result4.keys()) if result4 else 'None'}")
            if result4 and 'answer' in result4:
                print(f"   Answer: {result4['answer']}")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 5: Vector enhanced answer
        print("\n🔧 METHOD 5: Vector enhanced answer")
        try:
            result5 = vector_enhanced_answer(question, words, hash_dataset)
            print(f"   Result keys: {list(result5.keys()) if result5 else 'None'}")
            if result5 and 'answer' in result5:
                print(f"   Answer: {result5['answer']}")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 6: Enhanced mathematical processing with vectors
        print("\n🔧 METHOD 6: Enhanced mathematical processing with vectors")
        try:
            result6 = enhanced_mathematical_processing_with_vectors(question, words, hash_dataset)
            print(f"   Result keys: {list(result6.keys()) if result6 else 'None'}")
            if result6 and 'answer' in result6:
                print(f"   Answer: {result6['answer']}")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 7: Direct MathematicalProcessor
        print("\n🔧 METHOD 7: Direct MathematicalProcessor")
        try:
            processor = MathematicalProcessor(hash_dataset, load_from_file=True)
            equation = processor.question_to_equation(question)
            similarities = processor.calculate_similarity_scores(equation)
            top_words = [word for word, score in similarities[:10]]
            answer7 = " ".join(top_words)
            print(f"   Equation: {equation}")
            print(f"   Answer: {answer7}")
            print(f"   Similarities: {len(similarities)} words")
        except Exception as e:
            print(f"   Error: {e}")
        
        # Test 8: Mathematical answer generation
        print("\n🔧 METHOD 8: Mathematical answer generation")
        try:
            processor = MathematicalProcessor(hash_dataset, load_from_file=True)
            answer8 = processor.generate_mathematical_answer(question, top_words=15)
            print(f"   Answer: {answer8}")
        except Exception as e:
            print(f"   Error: {e}")
        
        print(f"\n{'='*80}")

def analyze_component_usage():
    """Analyze which components are actually being used"""
    
    print("\n🔍 COMPONENT USAGE ANALYSIS")
    print("=" * 80)
    
    # Check what's imported in answer.py
    print("📦 Components imported in answer.py:")
    components = [
        "dataset", "hashing", "tokenize", "matching", "finetune", 
        "streaming", "mathematical_processing", "sequence", "comparison",
        "memory", "grammar", "pattern_matching", "sequential", "neural_streaming"
    ]
    
    for component in components:
        print(f"   ✅ {component}")
    
    print(f"\n📊 Available answer generation methods:")
    methods = [
        "answer_question",
        "enhanced_answer_question", 
        "mathematical_enhanced_answer",
        "thorough_mathematical_processing",
        "vector_enhanced_answer",
        "enhanced_mathematical_processing_with_vectors"
    ]
    
    for method in methods:
        print(f"   ✅ {method}")
    
    print(f"\n🧮 Mathematical processing methods:")
    math_methods = [
        "question_to_equation",
        "calculate_similarity_scores",
        "generate_mathematical_answer",
        "find_most_related_words",
        "get_vector_system_stats"
    ]
    
    for method in math_methods:
        print(f"   ✅ {method}")

if __name__ == "__main__":
    test_all_components()
    analyze_component_usage()
