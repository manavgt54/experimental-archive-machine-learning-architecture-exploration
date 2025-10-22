#!/usr/bin/env python3
"""
Test the Chain-Based Deductive Intelligence using relation_chains.json
"""

import json

def test_with_chains():
    print("🧠 TESTING CHAIN-BASED DEDUCTIVE INTELLIGENCE")
    print("=" * 50)
    
    # Load relation chains
    try:
        with open("relation_chains.json", 'r') as f:
            data = json.load(f)
        
        print(f"✅ Loaded relation chains for {len(data['graph'])} words")
        print(f"📊 Embedding dimension: {data['embedding_dim']}")
        
        # Test question
        question = "What is artificial intelligence?"
        print(f"\n❓ QUESTION: {question}")
        
        # Find relevant words from the question
        question_words = question.lower().split()
        relevant_words = []
        
        for word in question_words:
            if word in data['graph']:
                relevant_words.append(word)
                print(f"✅ Found '{word}' in knowledge base")
        
        if not relevant_words:
            print("❌ No direct matches found")
            return
        
        # Show relation chains for relevant words
        print(f"\n🔗 RELATION CHAINS FOR: {', '.join(relevant_words)}")
        
        for word in relevant_words[:3]:  # Show first 3 words
            if word in data['chains']:
                chains = data['chains'][word][:3]  # Top 3 chains
                print(f"\n📈 {word.upper()}:")
                for i, chain in enumerate(chains, 1):
                    path = ' → '.join(chain['path'])
                    score = chain['score']
                    print(f"  {i}. {path} (score: {score:.4f})")
        
        # Generate answer using chain reasoning
        print(f"\n🎯 CHAIN-BASED ANSWER:")
        answer_parts = []
        
        for word in relevant_words[:2]:
            if word in data['chains']:
                best_chain = data['chains'][word][0]  # Best chain
                path = best_chain['path']
                # Use the last few words from the chain as answer components
                answer_parts.extend(path[-2:])
        
        if answer_parts:
            unique_parts = list(dict.fromkeys(answer_parts))  # Remove duplicates, preserve order
            answer = f"Based on chain reasoning: {' '.join(unique_parts[:5])}"
            print(answer)
        else:
            print("No chains found for answer generation")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_with_chains()



