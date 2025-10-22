#!/usr/bin/env python3
"""
Simple test using only relation chains (no vector embeddings)
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
import json

def test_question_simple():
    print("🧠 TESTING WITH RELATION CHAINS ONLY")
    print("=" * 50)
    
    # Load the system without vector embeddings
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    
    # Create processor but don't load vector data
    processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=False)
    
    # Load relation chains manually
    try:
        with open("relation_chains.json", 'r') as f:
            chains_data = json.load(f)
        processor.relation_chains = chains_data.get('relation_chains', {})
        print(f"✅ Loaded relation chains for {len(processor.relation_chains)} words")
    except Exception as e:
        print(f"❌ Error loading relation chains: {e}")
        processor.relation_chains = {}
    
    # Test question
    question = "What is artificial intelligence?"
    print(f"❓ QUESTION: {question}")
    print()
    
    # Generate answer using mathematical processing
    try:
        equation = processor.question_to_equation(question)
        similarities = processor.calculate_similarity_scores(equation)
        top_words = [word for word, score in similarities[:10]]
        
        print("🎯 MATHEMATICAL ANSWER:")
        print(" ".join(top_words))
        print()
        
        # Show relation chains for key words
        print("🔗 RELATION CHAINS FOR KEY WORDS:")
        key_words = ['artificial', 'intelligence', 'learning', 'neural', 'system']
        for word in key_words:
            if word in processor.relation_chains:
                chains = processor.relation_chains[word][:2]  # Show first 2 chains
                print(f"\n  {word.upper()}:")
                for i, chain in enumerate(chains, 1):
                    path = ' → '.join(chain['path'])
                    score = chain['score']
                    print(f"    {i}. {path} (score: {score:.4f})")
            else:
                print(f"\n  {word.upper()}: No chains found")
        
        # Try to find related words using the chains
        print("\n🧠 DEDUCTIVE REASONING:")
        question_words = question.lower().split()
        reasoning_chains = []
        
        for word in question_words:
            if word in processor.relation_chains:
                for chain in processor.relation_chains[word][:1]:  # Take first chain
                    reasoning_chains.append({
                        'start': word,
                        'chain': chain['path'],
                        'score': chain['score']
                    })
        
        if reasoning_chains:
            print("  Found reasoning paths:")
            for i, chain_info in enumerate(reasoning_chains[:3], 1):
                path = ' → '.join(chain_info['chain'])
                print(f"    {i}. {chain_info['start']} → {path} (score: {chain_info['score']:.4f})")
        else:
            print("  No reasoning chains found for question words")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_question_simple()


