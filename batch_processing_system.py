#!/usr/bin/env python3
"""
Batch Processing System
Process all lines at once instead of one-by-one
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class BatchProcessingSystem:
    def __init__(self):
        self.all_tokens = set()
        self.token_embeddings = {}
        self.token_relationships = defaultdict(dict)
        self.token_weights = defaultdict(float)
        self.learning_rate = 0.01
        self.embedding_dim = 16
        
        # Load existing data
        self.load_existing_data()
        
    def load_existing_data(self):
        """Load existing tokenized data"""
        try:
            with open('sequential_word_sequence.json', 'r') as f:
                word_sequence = json.load(f)
                self.all_tokens = set(word_sequence)
                print(f"✅ Loaded {len(self.all_tokens)} existing tokens")
        except:
            print("⚠️ No existing tokens found")
            
        try:
            with open('sequential_causal_embeddings.json', 'r') as f:
                self.token_embeddings = json.load(f)
                print(f"✅ Loaded {len(self.token_embeddings)} existing embeddings")
        except:
            print("⚠️ No existing embeddings found")
    
    def load_ai_research_lines(self) -> List[str]:
        """Load AI research data line by line - ALL LINES"""
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                cleaned_lines = []
                for line in lines:
                    line = line.strip()
                    if len(line) > 0:  # Only skip completely empty lines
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
    
    def create_random_embedding(self, token: str) -> List[float]:
        """Create random embedding for a token"""
        embedding = [np.random.normal(0, 0.1) for _ in range(self.embedding_dim)]
        
        # Normalize
        magnitude = math.sqrt(sum(x**2 for x in embedding))
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]
        
        return embedding
    
    def calculate_token_similarity(self, token1: str, token2: str) -> float:
        """Calculate similarity between two tokens"""
        if token1 not in self.token_embeddings or token2 not in self.token_embeddings:
            return 0.0
        
        vec1 = self.token_embeddings[token1]
        vec2 = self.token_embeddings[token2]
        
        if len(vec1) != len(vec2):
            return 0.0
        
        # Use numpy for faster dot product
        dot_product = np.dot(vec1, vec2)
        magnitude1 = np.linalg.norm(vec1)
        magnitude2 = np.linalg.norm(vec2)
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def process_all_lines_at_once(self):
        """Process all lines at once - BATCH PROCESSING"""
        print("🚀 BATCH PROCESSING SYSTEM")
        print("="*60)
        
        # Load lines
        lines = self.load_ai_research_lines()
        if not lines:
            print("❌ No lines to process")
            return
        
        print(f"📚 Loaded {len(lines)} lines to process")
        
        # Step 1: Tokenize all lines at once
        print("\n🔄 STEP 1: TOKENIZING ALL LINES AT ONCE")
        print("="*40)
        
        start_time = time.time()
        all_line_tokens = []
        
        for i, line in enumerate(lines):
            tokens = self.tokenize_line(line)
            all_line_tokens.append(tokens)
            
            # Add tokens to global set
            for token in tokens:
                self.all_tokens.add(token)
                if token not in self.token_embeddings:
                    self.token_embeddings[token] = self.create_random_embedding(token)
        
        tokenize_time = time.time() - start_time
        print(f"✅ Tokenized all {len(lines)} lines in {tokenize_time:.1f}s")
        print(f"🔗 Created {len(self.all_tokens)} unique tokens")
        
        # Step 2: Process all tokens at once
        print("\n🔄 STEP 2: PROCESSING ALL TOKENS AT ONCE")
        print("="*40)
        
        start_time = time.time()
        total_updates = 0
        
        # Create token co-occurrence matrix
        token_cooccurrence = defaultdict(int)
        
        # Count co-occurrences across all lines
        for line_tokens in all_line_tokens:
            for i, token1 in enumerate(line_tokens):
                for j, token2 in enumerate(line_tokens):
                    if i != j:  # Don't count self-co-occurrence
                        token_cooccurrence[(token1, token2)] += 1
        
        print(f"🔗 Found {len(token_cooccurrence)} token co-occurrences")
        
        # Process all co-occurrences at once
        for (token1, token2), count in token_cooccurrence.items():
            if count > 0:
                # Calculate relationship strength based on co-occurrence
                strength = min(1.0, count / 10.0)  # Normalize by max expected count
                
                # Update relationship
                if token1 not in self.token_relationships:
                    self.token_relationships[token1] = {}
                
                if token2 not in self.token_relationships[token1]:
                    self.token_relationships[token1][token2] = strength
                else:
                    old_strength = self.token_relationships[token1][token2]
                    new_strength = old_strength + self.learning_rate * (strength - old_strength)
                    self.token_relationships[token1][token2] = new_strength
                
                # Update weights
                weight_increase = strength * self.learning_rate
                self.token_weights[token1] += weight_increase
                self.token_weights[token2] += weight_increase
                
                total_updates += 1
        
        process_time = time.time() - start_time
        print(f"✅ Processed all tokens in {process_time:.1f}s")
        print(f"⚖️ Total weight updates: {total_updates}")
        
        # Calculate final statistics
        total_time = tokenize_time + process_time
        
        stats = {
            'total_lines': len(lines),
            'total_time': total_time,
            'tokenize_time': tokenize_time,
            'process_time': process_time,
            'total_tokens': len(self.all_tokens),
            'total_embeddings': len(self.token_embeddings),
            'total_weight_updates': total_updates,
            'total_relationships': sum(len(rels) for rels in self.token_relationships.values()),
            'cooccurrences': len(token_cooccurrence)
        }
        
        print(f"\n📊 BATCH PROCESSING COMPLETE")
        print(f"✅ Processed {stats['total_lines']} lines in {stats['total_time']:.1f}s")
        print(f"⏱️ Tokenization: {stats['tokenize_time']:.1f}s")
        print(f"⏱️ Processing: {stats['process_time']:.1f}s")
        print(f"🔗 Total tokens: {stats['total_tokens']}")
        print(f"🔗 Total embeddings: {stats['total_embeddings']}")
        print(f"⚖️ Total weight updates: {stats['total_weight_updates']}")
        print(f"🔗 Total relationships: {stats['total_relationships']}")
        print(f"🔗 Co-occurrences: {stats['cooccurrences']}")
        
        return stats
    
    def save_trained_data(self):
        """Save all trained data"""
        print("\n💾 SAVING BATCH TRAINED DATA")
        print("="*60)
        
        # Save all token embeddings
        with open('batch_token_embeddings.json', 'w') as f:
            json.dump(self.token_embeddings, f, indent=2)
        print(f"✅ Saved {len(self.token_embeddings)} token embeddings")
        
        # Save token relationships
        with open('batch_token_relationships.json', 'w') as f:
            json.dump(dict(self.token_relationships), f, indent=2)
        print(f"✅ Saved {sum(len(rels) for rels in self.token_relationships.values())} token relationships")
        
        # Save token weights
        with open('batch_token_weights.json', 'w') as f:
            json.dump(dict(self.token_weights), f, indent=2)
        print(f"✅ Saved {len(self.token_weights)} token weights")
        
        # Save all tokens
        with open('batch_all_tokens.json', 'w') as f:
            json.dump(list(self.all_tokens), f, indent=2)
        print(f"✅ Saved {len(self.all_tokens)} all tokens")
        
        print("✅ ALL BATCH TRAINED DATA SAVED SUCCESSFULLY")
    
    def test_generalization(self, test_questions: List[str]) -> Dict[str, str]:
        """Test the system's generalization ability"""
        print("\n🧪 TESTING BATCH GENERALIZATION")
        print("="*60)
        
        results = {}
        
        for question in test_questions:
            question_tokens = []
            for word in question.split():
                tokens = self.tokenize_word(word)
                question_tokens.extend(tokens)
            
            # Find relevant tokens with highest weights
            relevant_tokens = []
            for token in question_tokens:
                if token in self.token_weights:
                    relevant_tokens.append((token, self.token_weights[token]))
            
            if not relevant_tokens:
                results[question] = "No relevant tokens found."
                continue
            
            # Sort by weight
            relevant_tokens.sort(key=lambda x: x[1], reverse=True)
            
            # Generate answer based on relationships
            answer_tokens = []
            for token, weight in relevant_tokens[:3]:  # Top 3 tokens
                if token in self.token_relationships:
                    relationships = self.token_relationships[token]
                    if relationships:
                        strongest_related = max(relationships.items(), key=lambda x: x[1])
                        answer_tokens.append(strongest_related[0])
            
            # Create answer
            if answer_tokens:
                answer = " ".join(answer_tokens[:4])
                results[question] = answer.capitalize()
            else:
                results[question] = "No answer generated."
        
        # Print results
        for question, answer in results.items():
            print(f"❓ {question}")
            print(f"✅ {answer}")
            print("-" * 40)
        
        return results

def main():
    """Main execution function"""
    print("🚀 BATCH PROCESSING SYSTEM")
    print("="*60)
    
    # Initialize system
    system = BatchProcessingSystem()
    
    # Process all lines at once
    stats = system.process_all_lines_at_once()
    
    # Save trained data
    system.save_trained_data()
    
    # Test generalization
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How do algorithms process data?",
        "What is deep learning?"
    ]
    
    system.test_generalization(test_questions)
    
    print(f"\n🎯 FINAL RESULTS")
    print(f"✅ Processed {stats['total_lines']} lines")
    print(f"🔗 Total tokens: {stats['total_tokens']}")
    print(f"⚖️ Total weight updates: {stats['total_weight_updates']}")
    print(f"🔗 Total relationships: {stats['total_relationships']}")

if __name__ == "__main__":
    main()



