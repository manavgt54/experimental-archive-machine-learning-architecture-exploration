#!/usr/bin/env python3
"""
Cross-Line Training System
Each line trains on all other lines, tokenizing each term and updating weights
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class CrossLineTrainingSystem:
    def __init__(self):
        self.all_tokens = set()
        self.token_embeddings = {}
        self.token_relationships = defaultdict(dict)
        self.line_tokens = {}  # line_num -> list of tokens
        self.token_weights = defaultdict(float)
        self.learning_rate = 0.01
        self.embedding_dim = 32
        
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
        
        # Break into smaller pieces
        if len(clean_word) > 4:
            # Split into chunks of 2-3 characters
            for i in range(len(clean_word) - 1):
                chunk = clean_word[i:i+2]
                if len(chunk) >= 2:
                    tokens.append(chunk)
            
            # Split into chunks of 3 characters
            for i in range(len(clean_word) - 2):
                chunk = clean_word[i:i+3]
                if len(chunk) >= 3:
                    tokens.append(chunk)
        
        # Add common suffixes/prefixes
        if clean_word.endswith('ing'):
            tokens.append(clean_word[:-3])
            tokens.append('ing')
        elif clean_word.endswith('ed'):
            tokens.append(clean_word[:-2])
            tokens.append('ed')
        elif clean_word.endswith('er'):
            tokens.append(clean_word[:-2])
            tokens.append('er')
        elif clean_word.endswith('ly'):
            tokens.append(clean_word[:-2])
            tokens.append('ly')
        
        # Add common prefixes
        if clean_word.startswith('un'):
            tokens.append('un')
            tokens.append(clean_word[2:])
        elif clean_word.startswith('re'):
            tokens.append('re')
            tokens.append(clean_word[2:])
        elif clean_word.startswith('pre'):
            tokens.append('pre')
            tokens.append(clean_word[3:])
        
        return list(set(tokens))  # Remove duplicates
    
    def tokenize_line(self, line: str) -> List[str]:
        """Tokenize a line into tokens - HANDLE SHORT LINES"""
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
    
    def save_tokens_to_file(self, line_num: int, tokens: List[str]):
        """Save tokens for a line to file"""
        filename = f'line_{line_num}_tokens.json'
        with open(filename, 'w') as f:
            json.dump({
                'line_num': line_num,
                'tokens': tokens,
                'token_count': len(tokens)
            }, f, indent=2)
    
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
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def train_line_on_other_lines(self, target_line_num: int, target_tokens: List[str], all_other_lines: List[Tuple[int, List[str]]]) -> Dict[str, Any]:
        """Train target line on all other lines"""
        print(f"🔄 Training line {target_line_num} on {len(all_other_lines)} other lines")
        
        weight_updates = 0
        relationship_updates = 0
        
        # For each token in target line
        for target_token in target_tokens:
            if target_token not in self.token_embeddings:
                self.token_embeddings[target_token] = self.create_random_embedding(target_token)
                self.all_tokens.add(target_token)
            
            # Train this token on all other lines
            for other_line_num, other_tokens in all_other_lines:
                if other_line_num == target_line_num:
                    continue
                
                # Find similar tokens in other line
                for other_token in other_tokens:
                    if other_token not in self.token_embeddings:
                        self.token_embeddings[other_token] = self.create_random_embedding(other_token)
                        self.all_tokens.add(other_token)
                    
                    # Calculate similarity
                    similarity = self.calculate_token_similarity(target_token, other_token)
                    
                    if similarity > 0.1:  # Only update if there's some similarity
                        # Update relationship
                        if target_token not in self.token_relationships:
                            self.token_relationships[target_token] = {}
                        
                        if other_token not in self.token_relationships[target_token]:
                            self.token_relationships[target_token][other_token] = similarity
                        else:
                            # Update existing relationship
                            old_strength = self.token_relationships[target_token][other_token]
                            new_strength = old_strength + self.learning_rate * (similarity - old_strength)
                            self.token_relationships[target_token][other_token] = new_strength
                        
                        relationship_updates += 1
                        
                        # Update token weight based on cross-line training
                        weight_increase = similarity * self.learning_rate
                        self.token_weights[target_token] += weight_increase
                        weight_updates += 1
        
        return {
            'line_num': target_line_num,
            'weight_updates': weight_updates,
            'relationship_updates': relationship_updates,
            'tokens_trained': len(target_tokens)
        }
    
    def train_all_lines_cross(self):
        """Train each line on all other lines"""
        print("🚀 CROSS-LINE TRAINING SYSTEM")
        print("="*60)
        
        # Load lines
        lines = self.load_ai_research_lines()
        if not lines:
            print("❌ No lines to process")
            return
        
        print(f"📚 Loaded {len(lines)} lines to process")
        
        # First pass: Tokenize all lines and save tokens
        print("\n🔄 STEP 1: TOKENIZING ALL LINES")
        print("="*40)
        
        for i, line in enumerate(lines):
            tokens = self.tokenize_line(line)
            self.line_tokens[i] = tokens
            self.save_tokens_to_file(i, tokens)
            
            # Add tokens to global set
            for token in tokens:
                self.all_tokens.add(token)
                if token not in self.token_embeddings:
                    self.token_embeddings[token] = self.create_random_embedding(token)
            
            if (i + 1) % 50 == 0:
                print(f"📍 Tokenized {i + 1}/{len(lines)} lines")
        
        print(f"✅ Tokenized all lines, created {len(self.all_tokens)} unique tokens")
        
        # Second pass: Cross-line training
        print("\n🔄 STEP 2: CROSS-LINE TRAINING")
        print("="*40)
        
        start_time = time.time()
        results = []
        
        for i, line in enumerate(lines):
            target_tokens = self.line_tokens[i]
            
            # Get all other lines
            other_lines = [(j, self.line_tokens[j]) for j in range(len(lines)) if j != i]
            
            # Train this line on all other lines
            result = self.train_line_on_other_lines(i, target_tokens, other_lines)
            results.append(result)
            
            # Progress update
            if (i + 1) % 25 == 0:
                elapsed = time.time() - start_time
                print(f"⏱️ Trained {i + 1}/{len(lines)} lines in {elapsed:.1f}s")
        
        # Calculate final statistics
        total_time = time.time() - start_time
        total_weight_updates = sum(r['weight_updates'] for r in results)
        total_relationship_updates = sum(r['relationship_updates'] for r in results)
        
        stats = {
            'total_lines': len(lines),
            'total_time': total_time,
            'total_tokens': len(self.all_tokens),
            'total_embeddings': len(self.token_embeddings),
            'total_weight_updates': total_weight_updates,
            'total_relationship_updates': total_relationship_updates,
            'total_relationships': sum(len(rels) for rels in self.token_relationships.values())
        }
        
        print(f"\n📊 CROSS-LINE TRAINING COMPLETE")
        print(f"✅ Processed {stats['total_lines']} lines in {stats['total_time']:.1f}s")
        print(f"🔗 Total tokens: {stats['total_tokens']}")
        print(f"🔗 Total embeddings: {stats['total_embeddings']}")
        print(f"⚖️ Total weight updates: {stats['total_weight_updates']}")
        print(f"🔗 Total relationship updates: {stats['total_relationship_updates']}")
        print(f"🔗 Total relationships: {stats['total_relationships']}")
        
        return stats, results
    
    def save_trained_data(self):
        """Save all trained data"""
        print("\n💾 SAVING CROSS-LINE TRAINED DATA")
        print("="*60)
        
        # Save all token embeddings
        with open('cross_line_token_embeddings.json', 'w') as f:
            json.dump(self.token_embeddings, f, indent=2)
        print(f"✅ Saved {len(self.token_embeddings)} token embeddings")
        
        # Save token relationships
        with open('cross_line_token_relationships.json', 'w') as f:
            json.dump(dict(self.token_relationships), f, indent=2)
        print(f"✅ Saved {sum(len(rels) for rels in self.token_relationships.values())} token relationships")
        
        # Save token weights
        with open('cross_line_token_weights.json', 'w') as f:
            json.dump(dict(self.token_weights), f, indent=2)
        print(f"✅ Saved {len(self.token_weights)} token weights")
        
        # Save all tokens
        with open('cross_line_all_tokens.json', 'w') as f:
            json.dump(list(self.all_tokens), f, indent=2)
        print(f"✅ Saved {len(self.all_tokens)} all tokens")
        
        # Save line tokens
        with open('cross_line_line_tokens.json', 'w') as f:
            json.dump(self.line_tokens, f, indent=2)
        print(f"✅ Saved {len(self.line_tokens)} line tokens")
        
        # Save training statistics
        with open('cross_line_training_stats.json', 'w') as f:
            json.dump({
                'learning_rate': self.learning_rate,
                'embedding_dim': self.embedding_dim,
                'total_tokens': len(self.all_tokens),
                'total_embeddings': len(self.token_embeddings),
                'total_relationships': sum(len(rels) for rels in self.token_relationships.values()),
                'total_weights': len(self.token_weights),
                'training_completed': True
            }, f, indent=2)
        print("✅ Saved training statistics")
        
        print("✅ ALL CROSS-LINE TRAINED DATA SAVED SUCCESSFULLY")
    
    def test_generalization(self, test_questions: List[str]) -> Dict[str, str]:
        """Test the system's generalization ability"""
        print("\n🧪 TESTING CROSS-LINE GENERALIZATION")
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
            
            # Add tokens based on embedding similarity
            if len(answer_tokens) < 3:
                for token, weight in relevant_tokens:
                    if token in self.token_embeddings:
                        similarities = []
                        for other_token, embedding in self.token_embeddings.items():
                            if other_token != token:
                                similarity = self.calculate_token_similarity(token, other_token)
                                similarities.append((other_token, similarity))
                        
                        similarities.sort(key=lambda x: x[1], reverse=True)
                        for similar_token, _ in similarities[:2]:
                            if similar_token not in answer_tokens:
                                answer_tokens.append(similar_token)
                                break
            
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
    print("🚀 CROSS-LINE TRAINING SYSTEM")
    print("="*60)
    
    # Initialize system
    system = CrossLineTrainingSystem()
    
    # Train all lines cross
    stats, results = system.train_all_lines_cross()
    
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
