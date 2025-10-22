#!/usr/bin/env python3
"""
COMPREHENSIVE COMBINATORIAL VECTOR GENERATOR
Creates vector embeddings where each word's meaning is coherent to every other word
using square root relationships and combinatorial possibilities from cause-effect data.
"""

import json
import math
import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import random

class ComprehensiveCombinatorialVectorGenerator:
    def __init__(self):
        """Initialize the comprehensive vector generator."""
        self.cause_effect_pairs = []
        self.all_words = set()
        self.word_relationships = defaultdict(dict)
        self.vector_dimensions = 64  # Increased for comprehensive coverage
        
    def load_cause_effect_data(self, filename: str = 'extracted_cause_effect_dataset.json'):
        """Load cause-effect pairs from the extracted dataset."""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
                self.cause_effect_pairs = data.get('cause_effect_pairs', [])
                
            print(f"📊 Loaded {len(self.cause_effect_pairs)} cause-effect pairs")
            
            # Extract all unique words
            for pair in self.cause_effect_pairs:
                cause_words = pair['cause'].lower().split()
                effect_words = pair['effect'].lower().split()
                self.all_words.update(cause_words)
                self.all_words.update(effect_words)
            
            print(f"🔤 Found {len(self.all_words)} unique words")
            return True
            
        except FileNotFoundError:
            print(f"❌ File {filename} not found")
            return False
    
    def build_comprehensive_relationships(self):
        """Build comprehensive relationships between all words."""
        print("🔗 Building comprehensive word relationships...")
        
        # Initialize relationship matrix
        for word in self.all_words:
            self.word_relationships[word] = {}
        
        # Process each cause-effect pair
        for pair in self.cause_effect_pairs:
            cause_words = pair['cause'].lower().split()
            effect_words = pair['effect'].lower().split()
            strength = pair.get('strength', 0.5)
            
            # Create relationships between all words in the pair
            all_words_in_pair = cause_words + effect_words
            
            for i, word1 in enumerate(all_words_in_pair):
                for j, word2 in enumerate(all_words_in_pair):
                    if i != j and word1 in self.all_words and word2 in self.all_words:
                        # Calculate relationship strength using square root
                        distance = abs(i - j)
                        relationship_strength = strength * math.sqrt(1.0 / (distance + 1))
                        
                        # Store bidirectional relationship
                        if word2 not in self.word_relationships[word1]:
                            self.word_relationships[word1][word2] = 0.0
                        self.word_relationships[word1][word2] += relationship_strength
        
        print(f"✅ Built relationships for {len(self.word_relationships)} words")
    
    def generate_combinatorial_vector(self, word: str) -> List[float]:
        """Generate comprehensive vector for a word using combinatorial relationships."""
        if word not in self.word_relationships:
            return [0.0] * self.vector_dimensions
        
        # Initialize vector with random seed based on word
        random.seed(hash(word) % 10000)
        vector = [random.uniform(-0.1, 0.1) for _ in range(self.vector_dimensions)]
        
        # Get all relationships for this word
        relationships = self.word_relationships[word]
        
        # Create combinatorial embeddings
        for i, (related_word, strength) in enumerate(relationships.items()):
            if i >= self.vector_dimensions:
                break
            
            # Use square root relationship for embedding
            embedding_value = math.sqrt(strength) * (1.0 if i % 2 == 0 else -1.0)
            
            # Apply to multiple dimensions for comprehensive coverage
            for dim_offset in range(0, min(4, self.vector_dimensions - i)):
                dim_index = (i + dim_offset) % self.vector_dimensions
                vector[dim_index] += embedding_value * (0.5 ** dim_offset)
        
        # Normalize vector
        magnitude = math.sqrt(sum(x * x for x in vector))
        if magnitude > 0:
            vector = [x / magnitude for x in vector]
        
        return vector
    
    def generate_all_vectors(self) -> Dict[str, List[float]]:
        """Generate comprehensive vectors for all words."""
        print("🧠 Generating comprehensive combinatorial vectors...")
        
        all_vectors = {}
        
        for word in self.all_words:
            vector = self.generate_combinatorial_vector(word)
            all_vectors[word] = vector
        
        print(f"✅ Generated {len(all_vectors)} comprehensive vectors")
        return all_vectors
    
    def calculate_vector_coherence(self, vectors: Dict[str, List[float]]) -> Dict[str, float]:
        """Calculate how coherent each word's vector is to all other words."""
        print("🔍 Calculating vector coherence scores...")
        
        coherence_scores = {}
        
        for word, vector in vectors.items():
            total_coherence = 0.0
            count = 0
            
            for other_word, other_vector in vectors.items():
                if word != other_word:
                    # Calculate cosine similarity
                    dot_product = sum(a * b for a, b in zip(vector, other_vector))
                    magnitude1 = math.sqrt(sum(a * a for a in vector))
                    magnitude2 = math.sqrt(sum(a * a for a in other_vector))
                    
                    if magnitude1 > 0 and magnitude2 > 0:
                        similarity = dot_product / (magnitude1 * magnitude2)
                        total_coherence += similarity
                        count += 1
            
            coherence_scores[word] = total_coherence / count if count > 0 else 0.0
        
        print(f"✅ Calculated coherence for {len(coherence_scores)} words")
        return coherence_scores
    
    def save_comprehensive_vectors(self, vectors: Dict[str, List[float]], 
                                 coherence_scores: Dict[str, float],
                                 filename: str = 'comprehensive_combinatorial_vectors.json'):
        """Save comprehensive vectors to JSON file."""
        
        # Prepare data structure
        vector_data = {
            "metadata": {
                "total_words": len(vectors),
                "vector_dimensions": self.vector_dimensions,
                "generation_method": "comprehensive_combinatorial_with_square_root_relationships",
                "source_dataset": "extracted_cause_effect_dataset.json",
                "average_coherence": sum(coherence_scores.values()) / len(coherence_scores)
            },
            "vectors": vectors,
            "coherence_scores": coherence_scores,
            "word_relationships": dict(self.word_relationships)
        }
        
        with open(filename, 'w') as f:
            json.dump(vector_data, f, indent=2)
        
        print(f"💾 Saved comprehensive vectors to {filename}")
        
        # Show statistics
        print(f"\n📊 VECTOR STATISTICS:")
        print(f"   Total words: {len(vectors)}")
        print(f"   Vector dimensions: {self.vector_dimensions}")
        print(f"   Average coherence: {sum(coherence_scores.values()) / len(coherence_scores):.4f}")
        
        # Show top coherent words
        top_coherent = sorted(coherence_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n🏆 TOP 10 MOST COHERENT WORDS:")
        for i, (word, score) in enumerate(top_coherent, 1):
            print(f"   {i:2d}. {word}: {score:.4f}")

def test_comprehensive_vectors():
    """Test the comprehensive vector generation."""
    print("🚀 TESTING COMPREHENSIVE COMBINATORIAL VECTOR GENERATION")
    print("=" * 70)
    
    generator = ComprehensiveCombinatorialVectorGenerator()
    
    # Load data
    if not generator.load_cause_effect_data():
        return
    
    # Build relationships
    generator.build_comprehensive_relationships()
    
    # Generate vectors
    vectors = generator.generate_all_vectors()
    
    # Calculate coherence
    coherence_scores = generator.calculate_vector_coherence(vectors)
    
    # Save results
    generator.save_comprehensive_vectors(vectors, coherence_scores)
    
    # Show sample vectors
    print(f"\n🔍 SAMPLE VECTORS:")
    sample_words = list(vectors.keys())[:5]
    for word in sample_words:
        vector = vectors[word]
        coherence = coherence_scores[word]
        print(f"   {word}: [{vector[0]:.4f}, {vector[1]:.4f}, {vector[2]:.4f}, ...] (coherence: {coherence:.4f})")

if __name__ == "__main__":
    test_comprehensive_vectors()





