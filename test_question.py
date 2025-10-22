#!/usr/bin/env python3
"""
Test the groundbreaking Chain-Based Deductive Intelligence system
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

def test_question():
    print("🧠 TESTING CHAIN-BASED DEDUCTIVE INTELLIGENCE")
    print("=" * 50)
    
    # Load the system
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
    
    # Test question
    question = "What is artificial intelligence?"
    print(f"❓ QUESTION: {question}")
    print()
    
    # Generate answer using the full system
    try:
        from hash_wave.answer import vector_enhanced_answer
        result = vector_enhanced_answer(question)
        
        print("🎯 ANSWER:")
        print(result.get('answer', 'No answer generated'))
        print()
        
        # Show the reasoning chain if available
        if 'vector_stats' in result:
            stats = result['vector_stats']
            print("📊 SYSTEM STATS:")
            print(f"  - Total words: {stats.get('total_words', 'N/A')}")
            print(f"  - Embedding dimension: {stats.get('embedding_dimension', 'N/A')}")
            print(f"  - Average relationship score: {stats.get('average_relationship_score', 'N/A'):.4f}")
        
        # Show some relation chains for key words
        print("\n🔗 SAMPLE RELATION CHAINS:")
        key_words = ['artificial', 'intelligence', 'learning', 'neural']
        for word in key_words:
            if word in processor.word_embeddings:
                chains = processor.relation_chains.get(word, [])[:2]
                if chains:
                    print(f"  {word}:")
                    for chain in chains:
                        path = ' → '.join(chain['path'])
                        score = chain['score']
                        print(f"    {path} (score: {score:.4f})")
                else:
                    print(f"  {word}: No chains found")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        # Fallback to basic answer
        equation = processor.question_to_equation(question)
        similarities = processor.calculate_similarity_scores(equation)
        top_words = [word for word, score in similarities[:5]]
        print(f"🎯 BASIC ANSWER: {' '.join(top_words)}")

if __name__ == "__main__":
    test_question()



