#!/usr/bin/env python3
"""
Test the system with a specific question to see actual response quality
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
import json

def test_specific_question():
    """Test with a specific question to see actual response"""
    
    print("🧠 TESTING SPECIFIC QUESTION")
    print("=" * 60)
    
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
        relation_chains = chains_data.get('chains', {})
        print(f"✅ Loaded relation chains for {len(relation_chains)} words")
    except Exception as e:
        print(f"❌ Error loading relation chains: {e}")
        relation_chains = {}
    
    # Test with a specific question
    question = "How do neural networks learn from data?"
    print(f"\n❓ QUESTION: {question}")
    print("=" * 60)
    
    # Method 1: Basic mathematical processing
    print("\n🔢 METHOD 1: Basic Mathematical Processing")
    try:
        equation = processor.question_to_equation(question)
        similarities = processor.calculate_similarity_scores(equation)
        top_words = [word for word, score in similarities[:15]]
        answer1 = " ".join(top_words)
        print(f"   Equation: {equation}")
        print(f"   Answer: {answer1}")
        print(f"   Similarities found: {len(similarities)}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Method 2: Mathematical answer generation
    print("\n🧮 METHOD 2: Mathematical Answer Generation")
    try:
        answer2 = processor.generate_mathematical_answer(question, top_words=15)
        print(f"   Answer: {answer2}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Method 3: Vector-based analysis
    print("\n🔍 METHOD 3: Vector-Based Analysis")
    try:
        question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
        print(f"   Question words: {question_words}")
        
        for word in question_words[:3]:
            if word in processor.word_embeddings:
                related = processor.find_most_related_words(word, top_k=5)
                if related:
                    print(f"   {word} related to: {[w for w, _ in related]}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Method 4: Relation chain analysis
    print("\n🔗 METHOD 4: Relation Chain Analysis")
    try:
        question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
        
        for word in question_words[:3]:
            if word in relation_chains:
                chains = relation_chains[word][:2]
                print(f"   {word} chains:")
                for i, chain in enumerate(chains, 1):
                    path = ' → '.join(chain['path'])
                    score = chain['score']
                    print(f"     {i}. {path} (score: {score:.4f})")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Method 5: Combined approach
    print("\n🌟 METHOD 5: Combined Approach")
    try:
        # Get mathematical keywords
        equation = processor.question_to_equation(question)
        similarities = processor.calculate_similarity_scores(equation)
        math_keywords = [word for word, score in similarities[:10]]
        
        # Get vector insights
        question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
        vector_insights = {}
        for word in question_words[:3]:
            if word in processor.word_embeddings:
                related = processor.find_most_related_words(word, top_k=3)
                if related:
                    vector_insights[word] = [w for w, _ in related]
        
        # Get relation chain insights
        chain_insights = {}
        for word in question_words[:3]:
            if word in relation_chains:
                chains = relation_chains[word][:1]
                if chains:
                    chain_insights[word] = chains[0]['path'][1:4]  # Skip first word, take next 3
        
        # Combine all insights
        combined_answer = []
        combined_answer.append(" ".join(math_keywords[:8]))
        
        for word, related in vector_insights.items():
            combined_answer.append(f"{word}: {' '.join(related)}")
        
        for word, chain_words in chain_insights.items():
            combined_answer.append(f"chain: {' '.join(chain_words)}")
        
        final_answer = " | ".join(combined_answer)
        print(f"   Combined Answer: {final_answer}")
        
    except Exception as e:
        print(f"   Error: {e}")
    
    print(f"\n{'='*60}")

if __name__ == "__main__":
    test_specific_question()
