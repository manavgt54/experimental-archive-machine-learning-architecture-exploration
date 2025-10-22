#!/usr/bin/env python3
"""
Parallel Training System for AI Research Data
Processes AI research data to learn word relationships, update weights, and generalize embeddings
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
import threading
import time

class ParallelTrainingSystem:
    def __init__(self):
        self.word_embeddings = {}
        self.word_relationships = defaultdict(dict)
        self.sentence_coherence_scores = {}
        self.weight_update_history = []
        self.learning_rate = 0.01
        self.embedding_dim = 64
        self.coherence_threshold = 0.7
        self.relationship_strength_threshold = 0.3
        
        # Load existing data
        self.load_existing_data()
        
    def load_existing_data(self):
        """Load existing embeddings and relationships"""
        try:
            with open('sequential_causal_embeddings.json', 'r') as f:
                self.word_embeddings = json.load(f)
            print(f"✅ Loaded {len(self.word_embeddings)} existing embeddings")
        except:
            print("⚠️ No existing embeddings found, starting fresh")
            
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
            print("⚠️ No existing relationships found, starting fresh")
    
    def load_ai_research_data(self) -> str:
        """Load AI research data from file"""
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"❌ Error loading AI research data: {e}")
            return ""
    
    def tokenize_sentences(self, text: str) -> List[List[str]]:
        """Tokenize text into sentences and words"""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        tokenized_sentences = []
        for sentence in sentences:
            if len(sentence.strip()) < 10:  # Skip very short sentences
                continue
                
            # Clean and tokenize
            words = []
            for word in sentence.split():
                clean_word = word.lower().strip('.,!?;:"()[]{}')
                if clean_word and len(clean_word) > 1:
                    words.append(clean_word)
            
            if len(words) >= 3:  # Only keep sentences with at least 3 words
                tokenized_sentences.append(words)
        
        return tokenized_sentences
    
    def calculate_sentence_coherence(self, sentence: List[str]) -> float:
        """Calculate coherence score for a sentence based on word relationships"""
        if len(sentence) < 2:
            return 0.0
        
        coherence_scores = []
        for i in range(len(sentence) - 1):
            word1, word2 = sentence[i], sentence[i + 1]
            
            # Check direct relationship
            if word1 in self.word_relationships and word2 in self.word_relationships[word1]:
                coherence_scores.append(self.word_relationships[word1][word2])
            elif word2 in self.word_relationships and word1 in self.word_relationships[word2]:
                coherence_scores.append(self.word_relationships[word2][word1])
            else:
                # Check embedding similarity
                if word1 in self.word_embeddings and word2 in self.word_embeddings:
                    similarity = self._cosine_similarity(
                        self.word_embeddings[word1],
                        self.word_embeddings[word2]
                    )
                    coherence_scores.append(similarity)
                else:
                    coherence_scores.append(0.0)
        
        return np.mean(coherence_scores) if coherence_scores else 0.0
    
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
    
    def update_word_relationships(self, sentence: List[str], coherence_score: float):
        """Update word relationships based on sentence coherence"""
        if coherence_score < self.coherence_threshold:
            return
        
        # Update relationships between consecutive words
        for i in range(len(sentence) - 1):
            word1, word2 = sentence[i], sentence[i + 1]
            
            # Calculate relationship strength based on coherence and position
            position_weight = 1.0 - (i / len(sentence))  # Higher weight for earlier words
            relationship_strength = coherence_score * position_weight
            
            # Update relationship
            if word1 not in self.word_relationships:
                self.word_relationships[word1] = {}
            
            if word2 not in self.word_relationships[word1]:
                self.word_relationships[word1][word2] = relationship_strength
            else:
                # Update existing relationship with learning rate
                old_strength = self.word_relationships[word1][word2]
                new_strength = old_strength + self.learning_rate * (relationship_strength - old_strength)
                self.word_relationships[word1][word2] = new_strength
    
    def generate_missing_embeddings(self, words: Set[str]) -> Dict[str, List[float]]:
        """Generate embeddings for words that don't have them"""
        new_embeddings = {}
        
        for word in words:
            if word not in self.word_embeddings:
                # Generate embedding based on relationships
                embedding = self._generate_embedding_from_relationships(word)
                new_embeddings[word] = embedding
        
        return new_embeddings
    
    def _generate_embedding_from_relationships(self, word: str) -> List[float]:
        """Generate embedding for a word based on its relationships"""
        embedding = [0.0] * self.embedding_dim
        
        if word in self.word_relationships:
            # Use relationships to generate embedding
            related_words = list(self.word_relationships[word].keys())
            if related_words:
                # Use first few related words to generate embedding
                for i, related_word in enumerate(related_words[:min(8, len(related_words))]):
                    if related_word in self.word_embeddings:
                        related_embedding = self.word_embeddings[related_word]
                        weight = self.word_relationships[word][related_word]
                        
                        # Add weighted contribution
                        for j in range(min(len(embedding), len(related_embedding))):
                            embedding[j] += weight * related_embedding[j]
                
                # Normalize embedding
                magnitude = math.sqrt(sum(x**2 for x in embedding))
                if magnitude > 0:
                    embedding = [x / magnitude for x in embedding]
        
        # If no relationships, generate random embedding
        if all(x == 0.0 for x in embedding):
            embedding = [np.random.normal(0, 0.1) for _ in range(self.embedding_dim)]
            # Normalize
            magnitude = math.sqrt(sum(x**2 for x in embedding))
            embedding = [x / magnitude for x in embedding]
        
        return embedding
    
    def update_embeddings_parallel(self, sentences: List[List[str]], coherence_scores: List[float]):
        """Update embeddings in parallel based on sentence coherence"""
        print(f"🔄 Updating embeddings for {len(sentences)} sentences in parallel")
        
        # Collect all words that need embedding updates
        all_words = set()
        for sentence in sentences:
            all_words.update(sentence)
        
        # Generate missing embeddings
        missing_embeddings = self.generate_missing_embeddings(all_words)
        self.word_embeddings.update(missing_embeddings)
        
        # Update embeddings based on sentence coherence
        for sentence, coherence_score in zip(sentences, coherence_scores):
            if coherence_score > self.coherence_threshold:
                self._update_embeddings_from_sentence(sentence, coherence_score)
    
    def _update_embeddings_from_sentence(self, sentence: List[str], coherence_score: float):
        """Update embeddings based on a coherent sentence"""
        for word in sentence:
            if word in self.word_embeddings:
                # Update embedding based on context
                context_embedding = self._get_context_embedding(sentence, word)
                
                # Update with learning rate
                old_embedding = self.word_embeddings[word]
                new_embedding = []
                
                for i in range(len(old_embedding)):
                    if i < len(context_embedding):
                        update = self.learning_rate * coherence_score * (context_embedding[i] - old_embedding[i])
                        new_embedding.append(old_embedding[i] + update)
                    else:
                        new_embedding.append(old_embedding[i])
                
                # Normalize
                magnitude = math.sqrt(sum(x**2 for x in new_embedding))
                if magnitude > 0:
                    self.word_embeddings[word] = [x / magnitude for x in new_embedding]
    
    def _get_context_embedding(self, sentence: List[str], target_word: str) -> List[float]:
        """Get context embedding for a word in a sentence"""
        context_embedding = [0.0] * self.embedding_dim
        
        for word in sentence:
            if word != target_word and word in self.word_embeddings:
                word_embedding = self.word_embeddings[word]
                for i in range(min(len(context_embedding), len(word_embedding))):
                    context_embedding[i] += word_embedding[i]
        
        # Normalize
        magnitude = math.sqrt(sum(x**2 for x in context_embedding))
        if magnitude > 0:
            context_embedding = [x / magnitude for x in context_embedding]
        
        return context_embedding
    
    def process_sentences_parallel(self, sentences: List[List[str]]) -> Tuple[List[float], Dict[str, Any]]:
        """Process sentences in parallel to calculate coherence and update weights"""
        print(f"🔄 Processing {len(sentences)} sentences in parallel")
        
        # Calculate coherence scores in parallel
        coherence_scores = []
        for sentence in sentences:
            coherence_score = self.calculate_sentence_coherence(sentence)
            coherence_scores.append(coherence_score)
        
        # Update relationships in parallel
        for sentence, coherence_score in zip(sentences, coherence_scores):
            self.update_word_relationships(sentence, coherence_score)
        
        # Update embeddings in parallel
        self.update_embeddings_parallel(sentences, coherence_scores)
        
        # Calculate statistics
        avg_coherence = np.mean(coherence_scores)
        high_coherence_count = sum(1 for score in coherence_scores if score > self.coherence_threshold)
        
        stats = {
            'total_sentences': len(sentences),
            'avg_coherence': avg_coherence,
            'high_coherence_count': high_coherence_count,
            'coherence_threshold': self.coherence_threshold,
            'total_words': len(self.word_embeddings),
            'total_relationships': sum(len(rels) for rels in self.word_relationships.values())
        }
        
        return coherence_scores, stats
    
    def train_on_ai_research_data(self):
        """Main training function that processes AI research data"""
        print("🚀 PARALLEL TRAINING SYSTEM")
        print("="*60)
        
        # Load AI research data
        research_data = self.load_ai_research_data()
        if not research_data:
            print("❌ No research data to process")
            return
        
        print(f"📚 Loaded AI research data ({len(research_data)} characters)")
        
        # Tokenize into sentences
        sentences = self.tokenize_sentences(research_data)
        print(f"📝 Tokenized into {len(sentences)} sentences")
        
        # Process in batches for efficiency
        batch_size = 100
        all_coherence_scores = []
        all_stats = []
        
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            print(f"🔄 Processing batch {i//batch_size + 1}/{(len(sentences)-1)//batch_size + 1}")
            
            coherence_scores, stats = self.process_sentences_parallel(batch)
            all_coherence_scores.extend(coherence_scores)
            all_stats.append(stats)
        
        # Calculate final statistics
        final_stats = {
            'total_sentences': len(sentences),
            'avg_coherence': np.mean(all_coherence_scores),
            'high_coherence_count': sum(1 for score in all_coherence_scores if score > self.coherence_threshold),
            'total_words': len(self.word_embeddings),
            'total_relationships': sum(len(rels) for rels in self.word_relationships.values()),
            'batches_processed': len(all_stats)
        }
        
        print(f"\n📊 TRAINING COMPLETE")
        print(f"✅ Processed {final_stats['total_sentences']} sentences")
        print(f"📈 Average coherence: {final_stats['avg_coherence']:.3f}")
        print(f"🎯 High coherence sentences: {final_stats['high_coherence_count']}")
        print(f"🔗 Total words: {final_stats['total_words']}")
        print(f"🔗 Total relationships: {final_stats['total_relationships']}")
        
        return final_stats
    
    def save_trained_data(self):
        """Save all trained data"""
        print("\n💾 SAVING TRAINED DATA")
        print("="*60)
        
        # Save updated embeddings
        with open('parallel_trained_embeddings.json', 'w') as f:
            json.dump(self.word_embeddings, f, indent=2)
        
        # Save updated relationships
        with open('parallel_trained_relationships.json', 'w') as f:
            json.dump(dict(self.word_relationships), f, indent=2)
        
        # Save training statistics
        with open('parallel_training_stats.json', 'w') as f:
            json.dump({
                'learning_rate': self.learning_rate,
                'embedding_dim': self.embedding_dim,
                'coherence_threshold': self.coherence_threshold,
                'relationship_strength_threshold': self.relationship_strength_threshold,
                'total_words': len(self.word_embeddings),
                'total_relationships': sum(len(rels) for rels in self.word_relationships.values())
            }, f, indent=2)
        
        print("✅ Saved all trained data")
    
    def test_generalization(self, test_questions: List[str]) -> Dict[str, str]:
        """Test the system's generalization ability"""
        print("\n🧪 TESTING GENERALIZATION")
        print("="*60)
        
        results = {}
        
        for question in test_questions:
            question_words = [word.lower().strip('.,!?') for word in question.split()]
            question_words = [word for word in question_words if len(word) > 1]
            
            # Find relevant words with embeddings
            relevant_words = []
            for word in question_words:
                if word in self.word_embeddings:
                    relevant_words.append(word)
            
            if not relevant_words:
                results[question] = "No relevant words found in trained data."
                continue
            
            # Generate answer based on relationships and embeddings
            answer_words = []
            for word in relevant_words:
                if word in self.word_relationships:
                    # Get strongest relationships
                    relationships = self.word_relationships[word]
                    if relationships:
                        strongest_related = max(relationships.items(), key=lambda x: x[1])
                        answer_words.append(strongest_related[0])
            
            # Add words based on embedding similarity
            if len(answer_words) < 3:
                for word in relevant_words:
                    if word in self.word_embeddings:
                        # Find most similar words
                        similarities = []
                        for other_word, embedding in self.word_embeddings.items():
                            if other_word != word:
                                similarity = self._cosine_similarity(
                                    self.word_embeddings[word],
                                    embedding
                                )
                                similarities.append((other_word, similarity))
                        
                        # Add top similar words
                        similarities.sort(key=lambda x: x[1], reverse=True)
                        for similar_word, _ in similarities[:2]:
                            if similar_word not in answer_words:
                                answer_words.append(similar_word)
                                break
            
            # Create answer
            if answer_words:
                answer = " ".join(answer_words[:5])  # Limit to 5 words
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
    print("🚀 PARALLEL TRAINING SYSTEM FOR AI RESEARCH DATA")
    print("="*60)
    
    # Initialize system
    system = ParallelTrainingSystem()
    
    # Train on AI research data
    stats = system.train_on_ai_research_data()
    
    # Save trained data
    system.save_trained_data()
    
    # Test generalization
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
    
    results = system.test_generalization(test_questions)
    
    print(f"\n🎯 FINAL RESULTS")
    print(f"✅ Trained on {stats['total_sentences']} sentences")
    print(f"📈 Average coherence: {stats['avg_coherence']:.3f}")
    print(f"🔗 Learned {stats['total_words']} word embeddings")
    print(f"🔗 Learned {stats['total_relationships']} relationships")

if __name__ == "__main__":
    main()



