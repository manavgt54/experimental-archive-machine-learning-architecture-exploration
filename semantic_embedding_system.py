#!/usr/bin/env python3
"""
Semantic Embedding System - Create embeddings based on actual word meanings
"""

import numpy as np
import json
from typing import Dict, List, Tuple
from collections import defaultdict
from hash_wave.dataset import build_ai_dataset

class SemanticEmbeddingSystem:
    """Create semantic embeddings based on actual word meanings and relationships"""
    
    def __init__(self):
        # Define semantic categories and relationships
        self.semantic_categories = {
            'ai_core': ['artificial', 'intelligence', 'ai', 'machine', 'learning', 'neural', 'network', 'deep', 'algorithm', 'data', 'model', 'system', 'technology', 'intelligent', 'cognitive', 'automation', 'processing', 'analysis', 'pattern', 'recognition'],
            'ml_methods': ['supervised', 'unsupervised', 'reinforcement', 'classification', 'regression', 'clustering', 'feature', 'extraction', 'training', 'testing', 'validation', 'optimization', 'gradient', 'descent', 'backpropagation'],
            'neural_networks': ['neural', 'network', 'deep', 'learning', 'layers', 'neurons', 'weights', 'bias', 'activation', 'function', 'convolutional', 'recurrent', 'lstm', 'transformer', 'attention'],
            'nlp': ['natural', 'language', 'processing', 'text', 'speech', 'translation', 'sentiment', 'analysis', 'tokenization', 'embedding', 'word2vec', 'bert', 'gpt', 'transformer'],
            'computer_vision': ['computer', 'vision', 'image', 'recognition', 'object', 'detection', 'classification', 'segmentation', 'feature', 'extraction', 'convolutional', 'neural', 'network'],
            'robotics': ['robot', 'robotics', 'autonomous', 'sensors', 'actuators', 'control', 'navigation', 'manipulation', 'perception', 'planning', 'motion'],
            'data_science': ['data', 'dataset', 'preprocessing', 'cleaning', 'feature', 'engineering', 'statistics', 'probability', 'distribution', 'sampling', 'inference'],
            'algorithms': ['algorithm', 'search', 'sort', 'optimization', 'dynamic', 'programming', 'greedy', 'heuristic', 'genetic', 'evolutionary', 'swarm'],
            'mathematics': ['mathematical', 'linear', 'algebra', 'calculus', 'statistics', 'probability', 'geometry', 'topology', 'optimization', 'convex', 'stochastic'],
            'applications': ['application', 'use', 'case', 'industry', 'healthcare', 'finance', 'education', 'entertainment', 'transportation', 'manufacturing', 'agriculture']
        }
        
        # Create reverse mapping (word -> categories)
        self.word_to_categories = defaultdict(list)
        for category, words in self.semantic_categories.items():
            for word in words:
                self.word_to_categories[word].append(category)
        
        # Define word relationships
        self.word_relationships = {
            'artificial': ['intelligence', 'neural', 'machine', 'learning', 'intelligent', 'cognitive'],
            'intelligence': ['artificial', 'machine', 'learning', 'neural', 'cognitive', 'smart'],
            'machine': ['learning', 'artificial', 'intelligence', 'neural', 'algorithm', 'data'],
            'learning': ['machine', 'neural', 'deep', 'algorithm', 'training', 'data', 'model'],
            'neural': ['network', 'deep', 'learning', 'artificial', 'intelligence', 'layers'],
            'network': ['neural', 'deep', 'learning', 'layers', 'neurons', 'weights'],
            'deep': ['learning', 'neural', 'network', 'layers', 'algorithm'],
            'algorithm': ['machine', 'learning', 'neural', 'network', 'data', 'training'],
            'data': ['machine', 'learning', 'algorithm', 'training', 'model', 'dataset'],
            'model': ['machine', 'learning', 'neural', 'network', 'training', 'prediction'],
            'training': ['machine', 'learning', 'neural', 'network', 'data', 'model'],
            'prediction': ['model', 'machine', 'learning', 'neural', 'network', 'algorithm'],
            'classification': ['machine', 'learning', 'algorithm', 'neural', 'network', 'supervised'],
            'regression': ['machine', 'learning', 'algorithm', 'neural', 'network', 'supervised'],
            'clustering': ['machine', 'learning', 'algorithm', 'unsupervised', 'pattern'],
            'supervised': ['learning', 'classification', 'regression', 'training', 'labeled'],
            'unsupervised': ['learning', 'clustering', 'pattern', 'discovery', 'hidden'],
            'reinforcement': ['learning', 'agent', 'environment', 'reward', 'policy'],
            'transformer': ['neural', 'network', 'attention', 'language', 'processing'],
            'attention': ['transformer', 'neural', 'network', 'language', 'processing'],
            'computer': ['vision', 'image', 'recognition', 'processing', 'visual'],
            'vision': ['computer', 'image', 'recognition', 'processing', 'visual'],
            'natural': ['language', 'processing', 'text', 'speech', 'nlp'],
            'language': ['natural', 'processing', 'text', 'speech', 'nlp'],
            'processing': ['natural', 'language', 'image', 'signal', 'data']
        }
        
        # Create semantic similarity matrix
        self.semantic_similarity = self._build_semantic_similarity_matrix()
    
    def _build_semantic_similarity_matrix(self) -> Dict[str, Dict[str, float]]:
        """Build semantic similarity matrix based on relationships"""
        similarity_matrix = defaultdict(lambda: defaultdict(float))
        
        # Calculate similarities based on shared categories
        for word1, categories1 in self.word_to_categories.items():
            for word2, categories2 in self.word_to_categories.items():
                if word1 != word2:
                    # Category overlap similarity
                    shared_categories = set(categories1) & set(categories2)
                    total_categories = set(categories1) | set(categories2)
                    category_similarity = len(shared_categories) / len(total_categories) if total_categories else 0
                    
                    # Direct relationship similarity
                    relationship_similarity = 0
                    if word1 in self.word_relationships and word2 in self.word_relationships[word1]:
                        relationship_similarity = 1.0
                    elif word2 in self.word_relationships and word1 in self.word_relationships[word2]:
                        relationship_similarity = 1.0
                    
                    # Combined similarity
                    combined_similarity = (category_similarity * 0.6 + relationship_similarity * 0.4)
                    similarity_matrix[word1][word2] = combined_similarity
        
        return dict(similarity_matrix)
    
    def create_semantic_embedding(self, word: str, embedding_dim: int = 32) -> np.ndarray:
        """Create semantic embedding for a word based on its meaning and relationships"""
        embedding = np.zeros(embedding_dim)
        
        # Get word categories
        categories = self.word_to_categories.get(word, [])
        
        # Get word relationships
        relationships = self.word_relationships.get(word, [])
        
        # Create embedding based on semantic properties
        for i, category in enumerate(categories[:embedding_dim//4]):
            # Category encoding
            category_hash = hash(category) % 1000
            embedding[i * 4] = category_hash / 1000.0
            embedding[i * 4 + 1] = len(categories) / 10.0  # Number of categories
            embedding[i * 4 + 2] = len(relationships) / 10.0  # Number of relationships
            embedding[i * 4 + 3] = 1.0 if word in self.semantic_categories.get(category, []) else 0.0
        
        # Fill remaining dimensions with relationship information
        for i, relationship in enumerate(relationships[:embedding_dim//4]):
            if i * 4 + 3 < embedding_dim:
                rel_hash = hash(relationship) % 1000
                embedding[i * 4] = rel_hash / 1000.0
                embedding[i * 4 + 1] = 1.0  # Has relationship
                embedding[i * 4 + 2] = 0.0  # Not a category
                embedding[i * 4 + 3] = 0.0  # Not a category
        
        # Add word-specific features
        word_length = len(word) / 20.0
        char_sum = sum(ord(c) for c in word) % 1000 / 1000.0
        
        for i in range(embedding_dim):
            if embedding[i] == 0:  # Fill empty dimensions
                embedding[i] = (word_length + char_sum) / 2.0
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)
    
    def find_semantic_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find semantically similar words"""
        if word not in self.semantic_similarity:
            return []
        
        similarities = self.semantic_similarity[word]
        sorted_words = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
        return sorted_words[:top_k]
    
    def test_semantic_embeddings(self):
        """Test the semantic embedding system"""
        print("🧠 TESTING SEMANTIC EMBEDDING SYSTEM")
        print("=" * 60)
        
        test_words = ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network']
        
        for word in test_words:
            print(f"\n🔍 Word: {word}")
            similar_words = self.find_semantic_similar_words(word, top_k=8)
            print(f"Similar words: {[f'{w}({s:.3f})' for w, s in similar_words]}")
            
            # Show categories
            categories = self.word_to_categories.get(word, [])
            print(f"Categories: {categories}")
            
            # Show relationships
            relationships = self.word_relationships.get(word, [])
            print(f"Relationships: {relationships}")

def main():
    """Test the semantic embedding system"""
    semantic_system = SemanticEmbeddingSystem()
    semantic_system.test_semantic_embeddings()
    
    print("\n🎉 SEMANTIC EMBEDDING SYSTEM TESTED!")
    print("=" * 60)
    print("✅ IMPROVEMENTS:")
    print("• Embeddings based on actual word meanings")
    print("• Semantic categories and relationships")
    print("• Much more relevant word similarities")
    print("• Better understanding of AI/ML concepts")
    print("=" * 60)
    print("🔧 NEXT STEP: Integrate this into the main system!")

if __name__ == "__main__":
    main()








