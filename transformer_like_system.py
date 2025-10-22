#!/usr/bin/env python3
"""
Transformer-Like System
Compares tokens, learns co-occurrence weights, prioritizes relationships
Answers questions clearly like a transformer but takes actual time for quality
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class TransformerLikeSystem:
    def __init__(self):
        self.all_tokens = set()
        self.token_embeddings = {}
        self.token_relationships = defaultdict(dict)
        self.token_weights = defaultdict(float)
        self.token_priorities = defaultdict(float)
        self.cooccurrence_matrix = defaultdict(int)
        self.attention_weights = defaultdict(dict)
        self.learning_rate = 0.01
        self.embedding_dim = 32
        
        # Load existing data
        self.load_existing_data()
        
    def load_existing_data(self):
        """Load existing tokenized data"""
        try:
            with open('batch_all_tokens.json', 'r') as f:
                self.all_tokens = set(json.load(f))
                print(f"✅ Loaded {len(self.all_tokens)} existing tokens")
        except:
            print("⚠️ No existing tokens found")
            
        try:
            with open('batch_token_embeddings.json', 'r') as f:
                self.token_embeddings = json.load(f)
                print(f"✅ Loaded {len(self.token_embeddings)} existing embeddings")
        except:
            print("⚠️ No existing embeddings found")
            
        try:
            with open('batch_token_relationships.json', 'r') as f:
                relationships = json.load(f)
                for token, rels in relationships.items():
                    self.token_relationships[token] = rels
                print(f"✅ Loaded {sum(len(rels) for rels in self.token_relationships.values())} existing relationships")
        except:
            print("⚠️ No existing relationships found")
            
        try:
            with open('batch_token_weights.json', 'r') as f:
                self.token_weights = defaultdict(float, json.load(f))
                print(f"✅ Loaded {len(self.token_weights)} existing weights")
        except:
            print("⚠️ No existing weights found")
    
    def load_ai_research_lines(self) -> List[str]:
        """Load AI research data line by line"""
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                cleaned_lines = []
                for line in lines:
                    line = line.strip()
                    if len(line) > 0:
                        cleaned_lines.append(line)
                return cleaned_lines
        except Exception as e:
            print(f"❌ Error loading AI research data: {e}")
            return []
    
    def tokenize_word(self, word: str) -> List[str]:
        """Tokenize a single word into smaller pieces"""
        tokens = []
        
        # Clean word
        clean_word = word.lower().strip('.,!?;:"()[]{}')
        if len(clean_word) < 2:
            return [clean_word] if clean_word else []
        
        # Add the whole word
        tokens.append(clean_word)
        
        # Break into smaller pieces for longer words
        if len(clean_word) > 4:
            # Split into chunks of 2-3 characters
            for i in range(len(clean_word) - 1):
                chunk = clean_word[i:i+2]
                if len(chunk) >= 2:
                    tokens.append(chunk)
        
        # Add common suffixes
        if clean_word.endswith('ing'):
            tokens.append(clean_word[:-3])
            tokens.append('ing')
        elif clean_word.endswith('ed'):
            tokens.append(clean_word[:-2])
            tokens.append('ed')
        
        return list(set(tokens))  # Remove duplicates
    
    def tokenize_line(self, line: str) -> List[str]:
        """Tokenize a line into tokens"""
        words = line.split()
        all_tokens = []
        
        # If line is very short, treat it as a single token
        if len(line) <= 5:
            all_tokens.append(line.lower().strip())
            return all_tokens
        
        for word in words:
            tokens = self.tokenize_word(word)
            all_tokens.extend(tokens)
        
        return all_tokens
    
    def calculate_attention_weight(self, token1: str, token2: str) -> float:
        """Calculate attention weight between two tokens"""
        if token1 not in self.token_embeddings or token2 not in self.token_embeddings:
            return 0.0
        
        vec1 = self.token_embeddings[token1]
        vec2 = self.token_embeddings[token2]
        
        if len(vec1) != len(vec2):
            return 0.0
        
        # Calculate dot product attention
        dot_product = np.dot(vec1, vec2)
        
        # Scale by sqrt of embedding dimension
        scaled_attention = dot_product / math.sqrt(len(vec1))
        
        # Apply softmax-like normalization
        attention_weight = math.exp(scaled_attention)
        
        return attention_weight
    
    def train_token_relationships(self):
        """Train token relationships with attention mechanism"""
        print("🔄 TRAINING TOKEN RELATIONSHIPS WITH ATTENTION")
        print("="*60)
        
        # Load lines
        lines = self.load_ai_research_lines()
        if not lines:
            print("❌ No lines to process")
            return
        
        print(f"📚 Processing {len(lines)} lines for relationship training")
        
        start_time = time.time()
        
        # Step 1: Build co-occurrence matrix
        print("🔄 Building co-occurrence matrix...")
        for line in lines:
            tokens = self.tokenize_line(line)
            for i, token1 in enumerate(tokens):
                for j, token2 in enumerate(tokens):
                    if i != j:  # Don't count self-co-occurrence
                        self.cooccurrence_matrix[(token1, token2)] += 1
        
        print(f"✅ Built co-occurrence matrix with {len(self.cooccurrence_matrix)} pairs")
        
        # Step 2: Calculate attention weights for each token pair
        print("🔄 Calculating attention weights...")
        attention_updates = 0
        
        for (token1, token2), cooccurrence_count in self.cooccurrence_matrix.items():
            if cooccurrence_count > 0:
                # Calculate attention weight
                attention_weight = self.calculate_attention_weight(token1, token2)
                
                # Store attention weight
                if token1 not in self.attention_weights:
                    self.attention_weights[token1] = {}
                self.attention_weights[token1][token2] = attention_weight
                
                # Update relationship with attention
                if token1 not in self.token_relationships:
                    self.token_relationships[token1] = {}
                
                # Combine co-occurrence count with attention weight
                relationship_strength = min(1.0, cooccurrence_count / 10.0) * attention_weight
                
                if token2 not in self.token_relationships[token1]:
                    self.token_relationships[token1][token2] = relationship_strength
                else:
                    old_strength = self.token_relationships[token1][token2]
                    new_strength = old_strength + self.learning_rate * (relationship_strength - old_strength)
                    self.token_relationships[token1][token2] = new_strength
                
                # Update token priorities based on attention
                priority_increase = attention_weight * self.learning_rate
                self.token_priorities[token1] += priority_increase
                self.token_priorities[token2] += priority_increase
                
                attention_updates += 1
        
        training_time = time.time() - start_time
        
        print(f"✅ Calculated {attention_updates} attention weights in {training_time:.1f}s")
        print(f"🔗 Total relationships: {sum(len(rels) for rels in self.token_relationships.values())}")
        print(f"🎯 Total priorities: {len(self.token_priorities)}")
        
        return {
            'training_time': training_time,
            'attention_updates': attention_updates,
            'total_relationships': sum(len(rels) for rels in self.token_relationships.values()),
            'total_priorities': len(self.token_priorities)
        }
    
    def answer_question(self, question: str) -> str:
        """Answer a question using transformer-like attention mechanism"""
        print(f"🧠 ANSWERING QUESTION: {question}")
        print("="*60)
        
        # Tokenize question
        question_tokens = []
        for word in question.split():
            tokens = self.tokenize_word(word)
            question_tokens.extend(tokens)
        
        print(f"🔍 Question tokens: {question_tokens}")
        
        # Find relevant tokens with highest priorities
        relevant_tokens = []
        for token in question_tokens:
            if token in self.token_priorities:
                relevant_tokens.append((token, self.token_priorities[token]))
        
        if not relevant_tokens:
            return "No relevant tokens found in training data."
        
        # Sort by priority
        relevant_tokens.sort(key=lambda x: x[1], reverse=True)
        print(f"🎯 Relevant tokens by priority: {relevant_tokens[:5]}")
        
        # Use attention mechanism to find best answer tokens
        answer_tokens = []
        attention_scores = {}
        
        for token, priority in relevant_tokens[:3]:  # Top 3 tokens
            if token in self.attention_weights:
                # Calculate attention scores for this token
                for other_token, attention_weight in self.attention_weights[token].items():
                    if other_token not in question_tokens:  # Don't repeat question tokens
                        attention_scores[other_token] = attention_scores.get(other_token, 0) + attention_weight
        
        # Sort by attention scores
        sorted_tokens = sorted(attention_scores.items(), key=lambda x: x[1], reverse=True)
        print(f"🔗 Top attention tokens: {sorted_tokens[:5]}")
        
        # Select answer tokens based on attention
        for token, score in sorted_tokens[:4]:  # Top 4 tokens
            if token not in answer_tokens:
                answer_tokens.append(token)
        
        # If not enough tokens, use relationship-based selection
        if len(answer_tokens) < 3:
            for token, priority in relevant_tokens:
                if token in self.token_relationships:
                    relationships = self.token_relationships[token]
                    if relationships:
                        strongest_related = max(relationships.items(), key=lambda x: x[1])
                        if strongest_related[0] not in answer_tokens:
                            answer_tokens.append(strongest_related[0])
        
        # Create answer
        if answer_tokens:
            answer = " ".join(answer_tokens[:4])
            print(f"✅ Generated answer: {answer}")
            return answer.capitalize()
        else:
            return "No answer generated."
    
    def test_question_answering(self, test_questions: List[str]) -> Dict[str, str]:
        """Test the system's question answering ability"""
        print("\n🧪 TESTING TRANSFORMER-LIKE QUESTION ANSWERING")
        print("="*60)
        
        results = {}
        
        for question in test_questions:
            start_time = time.time()
            answer = self.answer_question(question)
            answer_time = time.time() - start_time
            
            results[question] = answer
            print(f"⏱️ Answer time: {answer_time:.2f}s")
            print("-" * 40)
        
        return results
    
    def save_trained_data(self):
        """Save all trained data"""
        print("\n💾 SAVING TRANSFORMER-LIKE TRAINED DATA")
        print("="*60)
        
        # Save token embeddings
        with open('transformer_token_embeddings.json', 'w') as f:
            json.dump(self.token_embeddings, f, indent=2)
        print(f"✅ Saved {len(self.token_embeddings)} token embeddings")
        
        # Save token relationships
        with open('transformer_token_relationships.json', 'w') as f:
            json.dump(dict(self.token_relationships), f, indent=2)
        print(f"✅ Saved {sum(len(rels) for rels in self.token_relationships.values())} token relationships")
        
        # Save token weights
        with open('transformer_token_weights.json', 'w') as f:
            json.dump(dict(self.token_weights), f, indent=2)
        print(f"✅ Saved {len(self.token_weights)} token weights")
        
        # Save token priorities
        with open('transformer_token_priorities.json', 'w') as f:
            json.dump(dict(self.token_priorities), f, indent=2)
        print(f"✅ Saved {len(self.token_priorities)} token priorities")
        
        # Save attention weights
        with open('transformer_attention_weights.json', 'w') as f:
            json.dump(dict(self.attention_weights), f, indent=2)
        print(f"✅ Saved {sum(len(weights) for weights in self.attention_weights.values())} attention weights")
        
        # Save co-occurrence matrix
        with open('transformer_cooccurrence_matrix.json', 'w') as f:
            json.dump(dict(self.cooccurrence_matrix), f, indent=2)
        print(f"✅ Saved {len(self.cooccurrence_matrix)} co-occurrence pairs")
        
        print("✅ ALL TRANSFORMER-LIKE TRAINED DATA SAVED SUCCESSFULLY")

def main():
    """Main execution function"""
    print("🚀 TRANSFORMER-LIKE SYSTEM")
    print("="*60)
    
    # Initialize system
    system = TransformerLikeSystem()
    
    # Train token relationships
    stats = system.train_token_relationships()
    
    # Save trained data
    system.save_trained_data()
    
    # Test question answering
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How do algorithms process data?",
        "What is deep learning?",
        "How does natural language processing work?",
        "What causes bias in AI?",
        "How do transformers work?",
        "What is reinforcement learning?",
        "How does computer vision work?"
    ]
    
    results = system.test_question_answering(test_questions)
    
    print(f"\n🎯 FINAL RESULTS")
    print(f"✅ Training time: {stats['training_time']:.1f}s")
    print(f"🔗 Total relationships: {stats['total_relationships']}")
    print(f"🎯 Total priorities: {stats['total_priorities']}")
    print(f"⚖️ Attention updates: {stats['attention_updates']}")

if __name__ == "__main__":
    main()



