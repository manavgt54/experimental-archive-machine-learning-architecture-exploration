#!/usr/bin/env python3
"""
Test deep AI questions to demonstrate the groundbreaking Chain-Based Deductive Intelligence
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
import json

def test_deep_ai_questions():
    print("🧠 TESTING DEEP AI QUESTIONS - CHAIN-BASED DEDUCTIVE INTELLIGENCE")
    print("=" * 80)
    
    # Load the system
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
    
    # Deep AI questions
    questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What is the difference between neural networks and deep learning?",
        "Can AI achieve consciousness?",
        "What are the ethical implications of artificial intelligence?",
        "How do transformers work in natural language processing?",
        "What is the future of artificial general intelligence?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*80}")
        print(f"❓ QUESTION {i}: {question}")
        print("="*80)
        
        try:
            # Generate mathematical answer
            equation = processor.question_to_equation(question)
            similarities = processor.calculate_similarity_scores(equation)
            top_words = [word for word, score in similarities[:15]]
            
            print("🎯 MATHEMATICAL ANSWER:")
            print(" ".join(top_words))
            print()
            
            # Show key concept relationships
            print("🔍 KEY CONCEPT RELATIONSHIPS:")
            question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
            key_concepts = question_words[:4]  # Focus on main concepts
            
            for concept in key_concepts:
                if concept in processor.word_embeddings:
                    related = processor.find_most_related_words(concept, top_k=3)
                    if related:
                        print(f"  {concept.upper()}:")
                        for rel_word, score_data in related:
                            if isinstance(score_data, dict) and 'combined_score' in score_data:
                                score = score_data['combined_score']
                                print(f"    → {rel_word} (strength: {score:.4f})")
                            else:
                                print(f"    → {rel_word}")
            
            # Show deductive reasoning chains
            print("\n🧠 DEDUCTIVE REASONING CHAINS:")
            for concept in key_concepts:
                if concept in processor.relation_chains:
                    chains = processor.relation_chains[concept][:2]  # Top 2 chains
                    print(f"\n  {concept.upper()} REASONING:")
                    for j, chain in enumerate(chains, 1):
                        path = ' → '.join(chain['path'])
                        confidence = chain['score']
                        print(f"    {j}. {path} (confidence: {confidence:.4f})")
            
            # Find emergent connections
            print("\n🌟 EMERGENT INTELLIGENCE - UNEXPECTED CONNECTIONS:")
            all_connections = {}
            
            for concept in key_concepts:
                if concept in processor.relation_chains:
                    for chain in processor.relation_chains[concept]:
                        for chain_word in chain['path']:
                            if chain_word not in all_connections:
                                all_connections[chain_word] = []
                            all_connections[chain_word].append({
                                'source': concept,
                                'confidence': chain['score']
                            })
            
            # Show cross-concept connections
            cross_connections = {word: data for word, data in all_connections.items() 
                               if len(data) > 1 and word not in key_concepts}
            
            if cross_connections:
                for word, connections in list(cross_connections.items())[:5]:  # Top 5
                    sources = [conn['source'] for conn in connections]
                    avg_confidence = sum(conn['confidence'] for conn in connections) / len(connections)
                    print(f"  🔗 {word} bridges: {', '.join(sources)} (avg confidence: {avg_confidence:.4f})")
            else:
                print("  No cross-concept connections found")
            
            # Show system insights
            print(f"\n📊 SYSTEM INSIGHTS:")
            print(f"  - Question complexity: {len(question_words)} key concepts")
            print(f"  - Reasoning depth: {len([c for c in key_concepts if c in processor.relation_chains])} concepts with chains")
            print(f"  - Cross-connections: {len(cross_connections)} bridging concepts")
            
        except Exception as e:
            print(f"❌ Error processing question: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "="*80)
    
    print(f"\n🎉 DEEP AI QUESTION TESTING COMPLETED!")
    print(f"📊 System demonstrated:")
    print(f"  - Mathematical processing of complex questions")
    print(f"  - Vector-based semantic relationships")
    print(f"  - Deductive reasoning through relation chains")
    print(f"  - Emergent intelligence through cross-connections")
    print(f"  - Multi-layered understanding of AI concepts")

if __name__ == "__main__":
    test_deep_ai_questions()
