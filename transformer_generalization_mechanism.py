#!/usr/bin/env python3
"""
TRANSFORMER GENERALIZATION MECHANISM
Use the structured essay from dataset.py to create transformer-like attention
by tracking word sequences and building vector embeddings from context
"""

import json
import math
import random
from typing import Dict, List, Tuple, Set
from collections import defaultdict, Counter
import re

class TransformerGeneralizationMechanism:
    def __init__(self):
        """Initialize the transformer generalization mechanism."""
        self.word_sequences = {}  # word -> [next_words]
        self.word_contexts = {}   # word -> [contexts where it appears]
        self.word_positions = {}  # word -> [positions in essay]
        self.attention_weights = {}  # word -> {other_word: weight}
        self.vector_embeddings = {}  # word -> vector
        self.essay_text = ""
        self.essay_words = []
        
    def load_essay_from_dataset(self):
        """Load the structured essay from dataset.py"""
        try:
            # Import the essay from dataset.py
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), 'hash_wave'))
            from dataset import BASE_ESSAY
            
            self.essay_text = BASE_ESSAY
            print(f"✅ Loaded essay with {len(self.essay_text)} characters")
            
            # Clean and tokenize
            self.essay_words = self._tokenize_essay(self.essay_text)
            print(f"✅ Tokenized into {len(self.essay_words)} words")
            
        except Exception as e:
            print(f"❌ Error loading essay: {e}")
            return False
        
        return True
    
    def _tokenize_essay(self, text: str) -> List[str]:
        """Tokenize essay into words."""
        # Clean text
        text = re.sub(r'[^\w\s]', ' ', text)  # Remove punctuation
        text = re.sub(r'\s+', ' ', text)      # Normalize whitespace
        
        # Split into words
        words = text.lower().split()
        
        # Filter out very short words
        words = [word for word in words if len(word) > 2]
        
        return words
    
    def build_word_sequences(self):
        """Build word sequences: each word -> next words"""
        print("🔄 Building word sequences...")
        
        for i, word in enumerate(self.essay_words):
            # Track word positions
            if word not in self.word_positions:
                self.word_positions[word] = []
            self.word_positions[word].append(i)
            
            # Track next words
            if i < len(self.essay_words) - 1:
                next_word = self.essay_words[i + 1]
                if word not in self.word_sequences:
                    self.word_sequences[word] = []
                self.word_sequences[word].append(next_word)
            
            # Track context (surrounding words)
            context_start = max(0, i - 3)
            context_end = min(len(self.essay_words), i + 4)
            context = self.essay_words[context_start:context_end]
            
            if word not in self.word_contexts:
                self.word_contexts[word] = []
            self.word_contexts[word].append(context)
        
        print(f"✅ Built sequences for {len(self.word_sequences)} unique words")
    
    def analyze_word_repetitions(self):
        """Analyze when words repeat and compare contexts"""
        print("🔄 Analyzing word repetitions and contexts...")
        
        for word, positions in self.word_positions.items():
            if len(positions) > 1:  # Word appears multiple times
                print(f"📝 Word '{word}' appears {len(positions)} times")
                
                # Compare contexts for repeated words
                contexts = self.word_contexts[word]
                unique_contexts = []
                
                for context in contexts:
                    context_str = ' '.join(context)
                    if context_str not in unique_contexts:
                        unique_contexts.append(context_str)
                
                print(f"   🔍 Found {len(unique_contexts)} unique contexts")
                
                # Analyze next word patterns
                next_words = self.word_sequences.get(word, [])
                if next_words:
                    next_word_counts = Counter(next_words)
                    print(f"   ➡️  Next words: {dict(next_word_counts.most_common(5))}")
    
    def build_attention_weights(self):
        """Build attention weights based on word relationships"""
        print("🔄 Building attention weights...")
        
        for word in self.word_sequences:
            next_words = self.word_sequences[word]
            contexts = self.word_contexts[word]
            
            # Calculate attention to other words
            attention_scores = {}
            
            # Attention from next word relationships
            next_word_counts = Counter(next_words)
            total_next = len(next_words)
            
            for next_word, count in next_word_counts.items():
                attention_scores[next_word] = count / total_next
            
            # Attention from context co-occurrence
            all_context_words = []
            for context in contexts:
                all_context_words.extend(context)
            
            context_word_counts = Counter(all_context_words)
            total_context = len(all_context_words)
            
            for context_word, count in context_word_counts.items():
                if context_word != word:  # Don't include self
                    if context_word in attention_scores:
                        attention_scores[context_word] += count / total_context
                    else:
                        attention_scores[context_word] = count / total_context
            
            # Normalize attention scores
            total_attention = sum(attention_scores.values())
            if total_attention > 0:
                for other_word in attention_scores:
                    attention_scores[other_word] /= total_attention
            
            self.attention_weights[word] = attention_scores
        
        print(f"✅ Built attention weights for {len(self.attention_weights)} words")
    
    def create_vector_embeddings(self, dimensions: int = 64):
        """Create vector embeddings based on word relationships"""
        print(f"🔄 Creating {dimensions}-dimensional vector embeddings...")
        
        for word in self.word_sequences:
            vector = [0.0] * dimensions
            
            # Base vector from word characteristics
            char_sum = sum(ord(c) for c in word)
            for i in range(dimensions):
                vector[i] = (char_sum * (i + 1) / dimensions) % 1.0
            
            # Enhance vector with attention relationships
            if word in self.attention_weights:
                attention_scores = self.attention_weights[word]
                
                for other_word, attention_score in attention_scores.items():
                    # Add attention influence to vector
                    other_char_sum = sum(ord(c) for c in other_word)
                    for i in range(dimensions):
                        influence = attention_score * (other_char_sum * (i + 1) / dimensions) % 1.0
                        vector[i] += influence * 0.1  # Small influence
            
            # Normalize vector
            magnitude = math.sqrt(sum(x * x for x in vector))
            if magnitude > 0:
                vector = [x / magnitude for x in vector]
            
            self.vector_embeddings[word] = vector
        
        print(f"✅ Created embeddings for {len(self.vector_embeddings)} words")
    
    def calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def find_most_similar_words(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find most similar words using vector embeddings"""
        if word not in self.vector_embeddings:
            return []
        
        word_vector = self.vector_embeddings[word]
        similarities = []
        
        for other_word, other_vector in self.vector_embeddings.items():
            if other_word != word:
                similarity = self.calculate_cosine_similarity(word_vector, other_vector)
                similarities.append((other_word, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def generate_transformer_like_answer(self, question: str) -> str:
        """Generate answer using transformer-like attention mechanism"""
        print(f"\n🧠 TRANSFORMER-LIKE PROCESSING: {question}")
        
        # Extract question words
        question_words = re.findall(r'\b\w+\b', question.lower())
        question_words = [word for word in question_words if len(word) > 2]
        
        if not question_words:
            return "No meaningful question words found."
        
        # Find relevant words using attention
        relevant_words = []
        for q_word in question_words:
            if q_word in self.attention_weights:
                # Get words with high attention to this question word
                attention_scores = self.attention_weights[q_word]
                top_attention = sorted(attention_scores.items(), key=lambda x: x[1], reverse=True)[:5]
                relevant_words.extend([word for word, score in top_attention if score > 0.1])
            
            # Also get similar words using vector embeddings
            if q_word in self.vector_embeddings:
                similar_words = self.find_most_similar_words(q_word, 5)
                relevant_words.extend([word for word, score in similar_words if score > 0.5])
        
        # Remove duplicates and question words
        relevant_words = list(set(relevant_words))
        relevant_words = [word for word in relevant_words if word not in question_words]
        
        # Generate answer using top relevant words
        if len(relevant_words) >= 3:
            answer = f"{relevant_words[0].capitalize()} {relevant_words[1]} {relevant_words[2]}."
        elif len(relevant_words) == 2:
            answer = f"{relevant_words[0].capitalize()} {relevant_words[1]}."
        elif len(relevant_words) == 1:
            answer = f"{relevant_words[0].capitalize()} is a concept."
        else:
            answer = "No relevant information found."
        
        print(f"🎯 Relevant words: {relevant_words[:5]}")
        print(f"📝 Answer: {answer}")
        
        return answer
    
    def save_transformer_data(self):
        """Save all transformer data to files"""
        print("💾 Saving transformer data...")
        
        # Save attention weights
        with open('transformer_attention_weights.json', 'w') as f:
            json.dump(self.attention_weights, f, indent=2)
        
        # Save vector embeddings
        with open('transformer_vector_embeddings.json', 'w') as f:
            json.dump(self.vector_embeddings, f, indent=2)
        
        # Save word sequences
        with open('transformer_word_sequences.json', 'w') as f:
            json.dump(self.word_sequences, f, indent=2)
        
        print("✅ Saved transformer data to files")
    
    def run_full_analysis(self):
        """Run the complete transformer generalization analysis"""
        print("🚀 TRANSFORMER GENERALIZATION MECHANISM")
        print("=" * 60)
        
        # Load essay
        if not self.load_essay_from_dataset():
            return
        
        # Build word sequences
        self.build_word_sequences()
        
        # Analyze repetitions
        self.analyze_word_repetitions()
        
        # Build attention weights
        self.build_attention_weights()
        
        # Create vector embeddings
        self.create_vector_embeddings()
        
        # Save data
        self.save_transformer_data()
        
        # Test with questions
        test_questions = [
            "What is artificial intelligence?",
            "How does machine learning work?",
            "What is neural network?",
            "What causes bias in AI?",
            "How do algorithms process data?"
        ]
        
        print(f"\n🧪 TESTING TRANSFORMER-LIKE ANSWERS:")
        print("=" * 60)
        
        for question in test_questions:
            answer = self.generate_transformer_like_answer(question)
            print(f"✅ {answer}")
            print("-" * 40)

def test_transformer_mechanism():
    """Test the transformer generalization mechanism"""
    mechanism = TransformerGeneralizationMechanism()
    mechanism.run_full_analysis()

if __name__ == "__main__":
    test_transformer_mechanism()





