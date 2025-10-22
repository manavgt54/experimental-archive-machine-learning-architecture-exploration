#!/usr/bin/env python3
"""
Line-by-Line Training System
Uses existing tokenized words to train on each line of AI research data
Generates missing tokens and learns sentence relationships
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class LineByLineTrainingSystem:
    def __init__(self):
        self.existing_words = set()
        self.word_embeddings = {}
        self.word_relationships = defaultdict(dict)
        self.sentence_sequences = []
        self.missing_tokens = {}
        self.learning_rate = 0.01
        self.embedding_dim = 32  # Smaller for faster processing
        
        # Load existing tokenized data
        self.load_existing_tokens()
        
    def load_existing_tokens(self):
        """Load existing tokenized words from sequential processing"""
        try:
            with open('sequential_word_sequence.json', 'r') as f:
                word_sequence = json.load(f)
                self.existing_words = set(word_sequence)
                print(f"✅ Loaded {len(self.existing_words)} existing tokens")
        except:
            print("⚠️ No existing tokens found")
            
        try:
            with open('sequential_causal_embeddings.json', 'r') as f:
                self.word_embeddings = json.load(f)
                print(f"✅ Loaded {len(self.word_embeddings)} existing embeddings")
        except:
            print("⚠️ No existing embeddings found")
            
        try:
            with open('sequential_causal_graph.json', 'r') as f:
                causal_graph = json.load(f)
                for word, data in causal_graph.items():
                    if 'causes' in data:
                        self.word_relationships[word].update(data['causes'])
                    if 'effects' in data:
                        for effect, strength in data['effects'].items():
                            self.word_relationships[effect][word] = strength
                print(f"✅ Loaded {len(self.word_relationships)} existing relationships")
        except:
            print("⚠️ No existing relationships found")
    
    def load_ai_research_lines(self) -> List[str]:
        """Load AI research data line by line"""
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # Clean lines
                cleaned_lines = []
                for line in lines:
                    line = line.strip()
                    if len(line) > 10:  # Skip very short lines
                        cleaned_lines.append(line)
                return cleaned_lines
        except Exception as e:
            print(f"❌ Error loading AI research data: {e}")
            return []
    
    def tokenize_line(self, line: str) -> List[str]:
        """Tokenize a line into words"""
        # Clean and split
        words = []
        for word in line.split():
            clean_word = word.lower().strip('.,!?;:"()[]{}')
            if clean_word and len(clean_word) > 1:
                words.append(clean_word)
        return words
    
    def find_missing_tokens(self, words: List[str]) -> List[str]:
        """Find words that are not in existing tokens"""
        missing = []
        for word in words:
            if word not in self.existing_words:
                missing.append(word)
        return missing
    
    def generate_token_pieces(self, word: str) -> List[str]:
        """Break word into smaller token pieces"""
        pieces = []
        
        # Try different splitting strategies
        if len(word) > 6:
            # Split into chunks
            chunk_size = 3
            for i in range(0, len(word), chunk_size):
                chunk = word[i:i+chunk_size]
                if len(chunk) >= 2:
                    pieces.append(chunk)
        
        # Add common prefixes/suffixes
        if word.endswith('ing'):
            pieces.append(word[:-3])
            pieces.append('ing')
        elif word.endswith('ed'):
            pieces.append(word[:-2])
            pieces.append('ed')
        elif word.endswith('er'):
            pieces.append(word[:-2])
            pieces.append('er')
        elif word.endswith('ly'):
            pieces.append(word[:-2])
            pieces.append('ly')
        
        # Add the whole word
        pieces.append(word)
        
        return list(set(pieces))  # Remove duplicates
    
    def create_embedding_for_token(self, token: str) -> List[float]:
        """Create embedding for a new token"""
        # Start with random embedding
        embedding = [np.random.normal(0, 0.1) for _ in range(self.embedding_dim)]
        
        # If token is a piece of existing word, use similarity
        for existing_word in self.existing_words:
            if token in existing_word or existing_word in token:
                if existing_word in self.word_embeddings:
                    existing_embedding = self.word_embeddings[existing_word]
                    # Blend with existing embedding
                    for i in range(min(len(embedding), len(existing_embedding))):
                        embedding[i] = 0.7 * embedding[i] + 0.3 * existing_embedding[i]
        
        # Normalize
        magnitude = math.sqrt(sum(x**2 for x in embedding))
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]
        
        return embedding
    
    def calculate_sentence_fit(self, words: List[str]) -> float:
        """Calculate how well words fit together in a sentence"""
        if len(words) < 2:
            return 0.0
        
        fit_scores = []
        for i in range(len(words) - 1):
            word1, word2 = words[i], words[i + 1]
            
            # Check if words have relationships
            if word1 in self.word_relationships and word2 in self.word_relationships[word1]:
                fit_scores.append(self.word_relationships[word1][word2])
            elif word2 in self.word_relationships and word1 in self.word_relationships[word2]:
                fit_scores.append(self.word_relationships[word2][word1])
            else:
                # Check embedding similarity
                if word1 in self.word_embeddings and word2 in self.word_embeddings:
                    similarity = self._cosine_similarity(
                        self.word_embeddings[word1],
                        self.word_embeddings[word2]
                    )
                    fit_scores.append(similarity)
                else:
                    fit_scores.append(0.0)
        
        return np.mean(fit_scores) if fit_scores else 0.0
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def train_line(self, line: str, line_num: int) -> Dict[str, Any]:
        """Train on a single line - ACTUALLY UPDATE WEIGHTS"""
        print(f"📍 Training line {line_num}: {line[:50]}...")
        
        # Tokenize line
        words = self.tokenize_line(line)
        if len(words) < 3:
            return {'line_num': line_num, 'words': len(words), 'fit_score': 0.0, 'new_tokens': 0, 'weight_updates': 0}
        
        # Find missing tokens
        missing_tokens = self.find_missing_tokens(words)
        
        # Generate token pieces for missing words
        new_tokens = []
        for missing_word in missing_tokens:
            pieces = self.generate_token_pieces(missing_word)
            for piece in pieces:
                if piece not in self.existing_words and piece not in new_tokens:
                    new_tokens.append(piece)
        
        # Create embeddings for new tokens
        for token in new_tokens:
            self.word_embeddings[token] = self.create_embedding_for_token(token)
            self.existing_words.add(token)
        
        # Calculate sentence fit
        fit_score = self.calculate_sentence_fit(words)
        
        # ACTUALLY UPDATE WEIGHTS FOR EACH TERM
        weight_updates = 0
        
        # Update relationships for EVERY word pair in the line
        for i in range(len(words) - 1):
            word1, word2 = words[i], words[i + 1]
            
            # Initialize if not exists
            if word1 not in self.word_relationships:
                self.word_relationships[word1] = {}
            
            # Calculate relationship strength based on context
            context_strength = self._calculate_context_strength(words, i, i+1)
            
            # Update relationship weight
            if word2 not in self.word_relationships[word1]:
                self.word_relationships[word1][word2] = context_strength
            else:
                # Update existing weight with learning rate
                old_weight = self.word_relationships[word1][word2]
                new_weight = old_weight + self.learning_rate * (context_strength - old_weight)
                self.word_relationships[word1][word2] = new_weight
            
            weight_updates += 1
        
        # Update embeddings for EVERY word in the line
        for word in words:
            if word in self.word_embeddings:
                # Get context embedding from entire line
                context_embedding = self._get_context_embedding(words, word)
                
                # Update embedding with learning rate
                old_embedding = self.word_embeddings[word]
                new_embedding = []
                
                for i in range(len(old_embedding)):
                    if i < len(context_embedding):
                        # Weight update based on fit score and context
                        weight_update = self.learning_rate * fit_score * (context_embedding[i] - old_embedding[i])
                        new_embedding.append(old_embedding[i] + weight_update)
                    else:
                        new_embedding.append(old_embedding[i])
                
                # Normalize updated embedding
                magnitude = math.sqrt(sum(x**2 for x in new_embedding))
                if magnitude > 0:
                    self.word_embeddings[word] = [x / magnitude for x in new_embedding]
                
                weight_updates += 1
        
        return {
            'line_num': line_num,
            'words': len(words),
            'fit_score': fit_score,
            'new_tokens': len(new_tokens),
            'weight_updates': weight_updates,
            'missing_tokens': missing_tokens[:3]
        }
    
    def _update_relationships_from_line(self, words: List[str], fit_score: float):
        """Update relationships based on line fit"""
        for i in range(len(words) - 1):
            word1, word2 = words[i], words[i + 1]
            
            # Update relationship
            if word1 not in self.word_relationships:
                self.word_relationships[word1] = {}
            
            if word2 not in self.word_relationships[word1]:
                self.word_relationships[word1][word2] = fit_score
            else:
                # Update existing relationship
                old_strength = self.word_relationships[word1][word2]
                new_strength = old_strength + self.learning_rate * (fit_score - old_strength)
                self.word_relationships[word1][word2] = new_strength
    
    def _update_embeddings_from_line(self, words: List[str], fit_score: float):
        """Update embeddings based on line context"""
        if fit_score < 0.3:
            return
        
        for word in words:
            if word in self.word_embeddings:
                # Get context embedding
                context_embedding = self._get_context_embedding(words, word)
                
                # Update embedding
                old_embedding = self.word_embeddings[word]
                new_embedding = []
                
                for i in range(len(old_embedding)):
                    if i < len(context_embedding):
                        update = self.learning_rate * fit_score * (context_embedding[i] - old_embedding[i])
                        new_embedding.append(old_embedding[i] + update)
                    else:
                        new_embedding.append(old_embedding[i])
                
                # Normalize
                magnitude = math.sqrt(sum(x**2 for x in new_embedding))
                if magnitude > 0:
                    self.word_embeddings[word] = [x / magnitude for x in new_embedding]
    
    def _calculate_context_strength(self, words: List[str], idx1: int, idx2: int) -> float:
        """Calculate relationship strength between two words based on context"""
        word1, word2 = words[idx1], words[idx2]
        
        # Base strength from position
        position_strength = 1.0 - (abs(idx1 - idx2) / len(words))
        
        # Check if words have existing relationships
        if word1 in self.word_relationships and word2 in self.word_relationships[word1]:
            existing_strength = self.word_relationships[word1][word2]
            return max(existing_strength, position_strength)
        
        # Check embedding similarity
        if word1 in self.word_embeddings and word2 in self.word_embeddings:
            similarity = self._cosine_similarity(
                self.word_embeddings[word1],
                self.word_embeddings[word2]
            )
            return max(similarity, position_strength)
        
        # Default strength based on position
        return position_strength
    
    def _get_context_embedding(self, words: List[str], target_word: str) -> List[float]:
        """Get context embedding for a word"""
        context_embedding = [0.0] * self.embedding_dim
        
        for word in words:
            if word != target_word and word in self.word_embeddings:
                word_embedding = self.word_embeddings[word]
                for i in range(min(len(context_embedding), len(word_embedding))):
                    context_embedding[i] += word_embedding[i]
        
        # Normalize
        magnitude = math.sqrt(sum(x**2 for x in context_embedding))
        if magnitude > 0:
            context_embedding = [x / magnitude for x in context_embedding]
        
        return context_embedding
    
    def train_on_all_lines(self):
        """Train on all lines of AI research data"""
        print("🚀 LINE-BY-LINE TRAINING SYSTEM")
        print("="*60)
        
        # Load lines
        lines = self.load_ai_research_lines()
        if not lines:
            print("❌ No lines to process")
            return
        
        print(f"📚 Loaded {len(lines)} lines to process")
        
        # Process each line
        results = []
        start_time = time.time()
        
        for i, line in enumerate(lines):
            result = self.train_line(line, i + 1)
            results.append(result)
            
            # Progress update every 50 lines
            if (i + 1) % 50 == 0:
                elapsed = time.time() - start_time
                print(f"⏱️ Processed {i + 1}/{len(lines)} lines in {elapsed:.1f}s")
        
        # Calculate final statistics
        total_time = time.time() - start_time
        avg_fit_score = np.mean([r['fit_score'] for r in results])
        total_new_tokens = sum(r['new_tokens'] for r in results)
        total_weight_updates = sum(r['weight_updates'] for r in results)
        high_fit_lines = sum(1 for r in results if r['fit_score'] > 0.5)
        
        stats = {
            'total_lines': len(lines),
            'total_time': total_time,
            'avg_fit_score': avg_fit_score,
            'total_new_tokens': total_new_tokens,
            'total_weight_updates': total_weight_updates,
            'high_fit_lines': high_fit_lines,
            'total_words': len(self.existing_words),
            'total_embeddings': len(self.word_embeddings),
            'total_relationships': sum(len(rels) for rels in self.word_relationships.values())
        }
        
        print(f"\n📊 TRAINING COMPLETE")
        print(f"✅ Processed {stats['total_lines']} lines in {stats['total_time']:.1f}s")
        print(f"📈 Average fit score: {stats['avg_fit_score']:.3f}")
        print(f"🆕 Generated {stats['total_new_tokens']} new tokens")
        print(f"⚖️ Total weight updates: {stats['total_weight_updates']}")
        print(f"🎯 High fit lines: {stats['high_fit_lines']}")
        print(f"🔗 Total words: {stats['total_words']}")
        print(f"🔗 Total embeddings: {stats['total_embeddings']}")
        print(f"🔗 Total relationships: {stats['total_relationships']}")
        
        return stats, results
    
    def save_trained_data(self):
        """Save all trained data - ACTUALLY SAVE THE UPDATED WEIGHTS"""
        print("\n💾 SAVING TRAINED DATA")
        print("="*60)
        
        # Save updated embeddings (these are the actual trained weights)
        with open('line_trained_embeddings.json', 'w') as f:
            json.dump(self.word_embeddings, f, indent=2)
        print(f"✅ Saved {len(self.word_embeddings)} updated embeddings")
        
        # Save updated relationships (these are the actual trained weights)
        with open('line_trained_relationships.json', 'w') as f:
            json.dump(dict(self.word_relationships), f, indent=2)
        print(f"✅ Saved {sum(len(rels) for rels in self.word_relationships.values())} updated relationships")
        
        # Save word sequence
        with open('line_trained_word_sequence.json', 'w') as f:
            json.dump(list(self.existing_words), f, indent=2)
        print(f"✅ Saved {len(self.existing_words)} word sequence")
        
        # Save training statistics
        with open('line_training_statistics.json', 'w') as f:
            json.dump({
                'learning_rate': self.learning_rate,
                'embedding_dim': self.embedding_dim,
                'total_words': len(self.existing_words),
                'total_embeddings': len(self.word_embeddings),
                'total_relationships': sum(len(rels) for rels in self.word_relationships.values()),
                'training_completed': True
            }, f, indent=2)
        print("✅ Saved training statistics")
        
        print("✅ ALL TRAINED WEIGHTS SAVED SUCCESSFULLY")
    
    def test_generalization(self, test_questions: List[str]) -> Dict[str, str]:
        """Test the system's generalization ability"""
        print("\n🧪 TESTING GENERALIZATION")
        print("="*60)
        
        results = {}
        
        for question in test_questions:
            question_words = [word.lower().strip('.,!?') for word in question.split()]
            question_words = [word for word in question_words if len(word) > 1]
            
            # Find relevant words
            relevant_words = []
            for word in question_words:
                if word in self.existing_words:
                    relevant_words.append(word)
            
            if not relevant_words:
                results[question] = "No relevant words found."
                continue
            
            # Generate answer based on relationships
            answer_words = []
            for word in relevant_words:
                if word in self.word_relationships:
                    relationships = self.word_relationships[word]
                    if relationships:
                        strongest_related = max(relationships.items(), key=lambda x: x[1])
                        answer_words.append(strongest_related[0])
            
            # Add words based on embedding similarity
            if len(answer_words) < 3:
                for word in relevant_words:
                    if word in self.word_embeddings:
                        similarities = []
                        for other_word, embedding in self.word_embeddings.items():
                            if other_word != word:
                                similarity = self._cosine_similarity(
                                    self.word_embeddings[word],
                                    embedding
                                )
                                similarities.append((other_word, similarity))
                        
                        similarities.sort(key=lambda x: x[1], reverse=True)
                        for similar_word, _ in similarities[:2]:
                            if similar_word not in answer_words:
                                answer_words.append(similar_word)
                                break
            
            # Create answer
            if answer_words:
                answer = " ".join(answer_words[:4])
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
    print("🚀 LINE-BY-LINE TRAINING SYSTEM")
    print("="*60)
    
    # Initialize system
    system = LineByLineTrainingSystem()
    
    # Train on all lines
    stats, results = system.train_on_all_lines()
    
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
    print(f"📈 Average fit score: {stats['avg_fit_score']:.3f}")
    print(f"🆕 Generated {stats['total_new_tokens']} new tokens")
    print(f"🔗 Total words: {stats['total_words']}")

if __name__ == "__main__":
    main()
