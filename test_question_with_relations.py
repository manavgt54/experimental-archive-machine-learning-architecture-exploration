#!/usr/bin/env python3
"""
Test the groundbreaking Chain-Based Deductive Intelligence system
with both vector embeddings and relation chains
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
import json

def test_question_with_relations():
    print("🧠 TESTING CHAIN-BASED DEDUCTIVE INTELLIGENCE")
    print("=" * 60)
    
    # Load the system with existing data
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    
    print("📂 Loading vector embeddings and relationships...")
    processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
    
    # Load relation chains
    print("🔗 Loading relation chains...")
    try:
        with open("relation_chains.json", 'r') as f:
            chains_data = json.load(f)
        processor.relation_chains = chains_data.get('chains', {})
        print(f"✅ Loaded relation chains for {len(processor.relation_chains)} words")
    except Exception as e:
        print(f"❌ Error loading relation chains: {e}")
        processor.relation_chains = {}
    
    # Test question
    question = "What is artificial intelligence?"
    print(f"\n❓ QUESTION: {question}")
    print()
    
    # Generate answer using the full system
    try:
        # Use the enhanced mathematical processing
        equation = processor.question_to_equation(question)
        similarities = processor.calculate_similarity_scores(equation)
        top_words = [word for word, score in similarities[:10]]
        
        print("🎯 MATHEMATICAL ANSWER:")
        print(" ".join(top_words))
        print()
        
        # Show vector-based relationships
        print("🔍 VECTOR-BASED RELATIONSHIPS:")
        question_words = [w.lower() for w in question.split() if w.isalpha()]
        for word in question_words[:3]:  # Check first 3 words
            if word in processor.word_embeddings:
                related = processor.find_most_related_words(word, top_k=5)
                if related:
                    print(f"  {word.upper()}:")
                    for rel_word, score in related:
                        if isinstance(score, (int, float)):
                            print(f"    → {rel_word} (score: {score:.4f})")
                        else:
                            print(f"    → {rel_word} (score: {score})")
        
        # Show relation chains for deductive reasoning
        print("\n🧠 DEDUCTIVE REASONING CHAINS:")
        for word in question_words[:3]:
            if word in processor.relation_chains:
                chains = processor.relation_chains[word][:2]  # Show first 2 chains
                print(f"\n  {word.upper()} REASONING PATHS:")
                for i, chain in enumerate(chains, 1):
                    path = ' → '.join(chain['path'])
                    score = chain['score']
                    print(f"    {i}. {path} (confidence: {score:.4f})")
        
        # Try to find unexpected connections
        print("\n🌟 UNEXPECTED CONNECTIONS (Emergent Intelligence):")
        all_chain_words = set()
        for word in question_words:
            if word in processor.relation_chains:
                for chain in processor.relation_chains[word][:1]:  # First chain only
                    all_chain_words.update(chain['path'])
        
        # Find words that appear in multiple chains (cross-connections)
        cross_connections = {}
        for word in question_words:
            if word in processor.relation_chains:
                for chain in processor.relation_chains[word]:
                    for chain_word in chain['path']:
                        if chain_word not in cross_connections:
                            cross_connections[chain_word] = []
                        cross_connections[chain_word].append(word)
        
        # Show words that connect multiple question concepts
        for chain_word, connected_to in cross_connections.items():
            if len(connected_to) > 1 and chain_word not in question_words:
                print(f"  🔗 {chain_word} connects: {', '.join(connected_to)}")
        
        # Show system stats
        print(f"\n📊 SYSTEM STATS:")
        print(f"  - Total words: {len(processor.word_embeddings)}")
        print(f"  - Embedding dimension: {processor.embedding_dim}")
        print(f"  - Relation chains: {len(processor.relation_chains)}")
        print(f"  - Top K relationships: {processor.top_k_relationships}")
        
        # Calculate average relationship strength
        if processor.word_relationships:
            total_rels = 0
            total_score = 0
            for word, rels in processor.word_relationships.items():
                for rel_word, rel_data in rels.items():
                    if isinstance(rel_data, dict) and 'combined_score' in rel_data:
                        total_score += rel_data['combined_score']
                        total_rels += 1
            
            if total_rels > 0:
                avg_score = total_score / total_rels
                print(f"  - Average relationship strength: {avg_score:.4f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_question_with_relations()
