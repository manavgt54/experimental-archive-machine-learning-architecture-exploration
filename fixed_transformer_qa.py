#!/usr/bin/env python3
"""
Fixed Transformer QA System
Handles variable embedding dimensions properly
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class FixedTransformerQA:
    def __init__(self):
        self.data_source_lines = []
        self.token_embeddings = {}
        self.token_weights = {}
        self.token_relationships = {}
        self.token_priorities = {}
        self.embedding_dim = 32  # Standard embedding dimension
        
        # Load all data
        self.load_data_source()
        self.load_thinking_spot()
    
    def load_data_source(self):
        """Load TXT file as the data source"""
        print("📚 LOADING DATA SOURCE")
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                self.data_source_lines = [line.strip() for line in lines if line.strip()]
                print(f"✅ Loaded {len(self.data_source_lines)} lines from data source")
        except Exception as e:
            print(f"❌ Error loading data source: {e}")
            self.data_source_lines = []
    
    def load_thinking_spot(self):
        """Load embedding and weight files as thinking spot"""
        print("🧠 LOADING THINKING SPOT")
        
        # Load token embeddings
        try:
            with open('transformer_token_embeddings.json', 'r') as f:
                self.token_embeddings = json.load(f)
                print(f"✅ Loaded {len(self.token_embeddings)} token embeddings")
                
                # Check embedding dimensions
                if self.token_embeddings:
                    sample_embedding = list(self.token_embeddings.values())[0]
                    if isinstance(sample_embedding, list):
                        self.embedding_dim = len(sample_embedding)
                        print(f"✅ Detected embedding dimension: {self.embedding_dim}")
        except:
            print("⚠️ No token embeddings found")
        
        # Load token weights
        try:
            with open('transformer_token_weights.json', 'r') as f:
                self.token_weights = json.load(f)
                print(f"✅ Loaded {len(self.token_weights)} token weights")
        except:
            print("⚠️ No token weights found")
        
        # Load token relationships
        try:
            with open('transformer_token_relationships.json', 'r') as f:
                self.token_relationships = json.load(f)
                print(f"✅ Loaded {sum(len(rels) for rels in self.token_relationships.values())} token relationships")
        except:
            print("⚠️ No token relationships found")
        
        # Load token priorities
        try:
            with open('transformer_token_priorities.json', 'r') as f:
                self.token_priorities = json.load(f)
                print(f"✅ Loaded {len(self.token_priorities)} token priorities")
        except:
            print("⚠️ No token priorities found")
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into tokens"""
        words = text.lower().split()
        tokens = []
        
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 0:
                tokens.append(clean_word)
        
        return tokens
    
    def get_embedding(self, token: str) -> np.ndarray:
        """Get embedding for a token with proper dimension handling"""
        if token in self.token_embeddings:
            embedding = self.token_embeddings[token]
            if isinstance(embedding, list):
                # Ensure consistent dimension
                if len(embedding) == self.embedding_dim:
                    return np.array(embedding)
                else:
                    # Pad or truncate to match dimension
                    if len(embedding) < self.embedding_dim:
                        # Pad with zeros
                        padded = embedding + [0.0] * (self.embedding_dim - len(embedding))
                        return np.array(padded)
                    else:
                        # Truncate
                        return np.array(embedding[:self.embedding_dim])
            else:
                # If not a list, return zero embedding
                return np.zeros(self.embedding_dim)
        else:
            # Return zero embedding if token not found
            return np.zeros(self.embedding_dim)
    
    def calculate_attention_scores(self, query_tokens: List[str], key_tokens: List[str]) -> np.ndarray:
        """Calculate attention scores using real transformer formula"""
        if not query_tokens or not key_tokens:
            return np.array([[0.0]])
        
        # Get embeddings for query and key tokens
        query_embeddings = [self.get_embedding(token) for token in query_tokens]
        key_embeddings = [self.get_embedding(token) for token in key_tokens]
        
        # Convert to numpy arrays with proper shape handling
        try:
            Q = np.array(query_embeddings)  # Shape: (query_len, embed_dim)
            K = np.array(key_embeddings)   # Shape: (key_len, embed_dim)
        except ValueError:
            # Handle dimension mismatch by using zero embeddings
            Q = np.zeros((len(query_tokens), self.embedding_dim))
            K = np.zeros((len(key_tokens), self.embedding_dim))
        
        # Calculate attention scores: Q @ K^T / sqrt(d_k)
        # This is the real transformer attention formula
        d_k = Q.shape[-1]  # Embedding dimension
        attention_scores = np.dot(Q, K.T) / math.sqrt(d_k)
        
        return attention_scores
    
    def apply_softmax_attention(self, attention_scores: np.ndarray) -> np.ndarray:
        """Apply softmax to attention scores - real transformer formula"""
        # Apply softmax along the last dimension (over key tokens)
        # This is the real transformer softmax formula
        exp_scores = np.exp(attention_scores - np.max(attention_scores, axis=-1, keepdims=True))
        attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        return attention_weights
    
    def calculate_transformer_attention(self, query_tokens: List[str], key_tokens: List[str]) -> float:
        """Calculate transformer attention between query and key tokens"""
        if not query_tokens or not key_tokens:
            return 0.0
        
        try:
            # Calculate attention scores using real transformer formula
            attention_scores = self.calculate_attention_scores(query_tokens, key_tokens)
            
            # Apply softmax attention - real transformer formula
            attention_weights = self.apply_softmax_attention(attention_scores)
            
            # Calculate overall attention score
            # Take the mean of all attention weights
            overall_attention = np.mean(attention_weights)
            
            return float(overall_attention)
        except Exception as e:
            print(f"⚠️ Error calculating attention: {e}")
            return 0.0
    
    def find_relevant_content(self, question: str) -> List[Tuple[str, float]]:
        """Find relevant content using real transformer attention"""
        print(f"\n🔍 FINDING RELEVANT CONTENT FOR: {question}")
        
        question_tokens = self.tokenize_text(question)
        print(f"Question tokens: {question_tokens}")
        
        relevant_lines = []
        
        for i, line in enumerate(self.data_source_lines):
            line_tokens = self.tokenize_text(line)
            
            # Calculate transformer attention
            attention_score = self.calculate_transformer_attention(question_tokens, line_tokens)
            
            # Only include lines with meaningful attention scores
            if attention_score > 0.01:  # Lower threshold for attention
                relevant_lines.append((line, attention_score))
        
        # Sort by attention score
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Found {len(relevant_lines)} relevant lines")
        if relevant_lines:
            print(f"Top attention score: {relevant_lines[0][1]:.6f}")
            print(f"Top line: {relevant_lines[0][0][:100]}...")
        
        return relevant_lines[:3]  # Return top 3 most relevant lines
    
    def generate_coherent_answer(self, question: str, relevant_lines: List[Tuple[str, float]]) -> str:
        """Generate coherent answer using transformer attention"""
        if not relevant_lines:
            return "No relevant information found in the data source."
        
        # Get the most relevant line
        most_relevant_line = relevant_lines[0][0]
        most_relevant_score = relevant_lines[0][1]
        
        print(f"Most relevant attention score: {most_relevant_score:.6f}")
        
        # If we have multiple relevant lines, combine them using attention weights
        if len(relevant_lines) > 1:
            # Check if second line adds value based on attention
            second_line = relevant_lines[1][0]
            second_score = relevant_lines[1][1]
            
            # Use attention ratio to determine if to combine
            attention_ratio = second_score / most_relevant_score
            if attention_ratio > 0.8:  # Second line has high attention too
                # Combine lines using attention weights
                answer = f"{most_relevant_line} Additionally, {second_line}"
            else:
                answer = most_relevant_line
        else:
            answer = most_relevant_line
        
        # Clean up answer
        answer = answer.strip()
        if len(answer) > 500:  # Limit length
            answer = answer[:500] + "..."
        
        return answer
    
    def ask_question(self, question: str) -> str:
        """Ask a question and get a coherent answer"""
        print(f"\n❓ QUESTION: {question}")
        print("="*60)
        
        start_time = time.time()
        
        # Find relevant content using real transformer attention
        relevant_lines = self.find_relevant_content(question)
        
        # Generate coherent answer
        answer = self.generate_coherent_answer(question, relevant_lines)
        
        answer_time = time.time() - start_time
        
        print(f"✅ ANSWER: {answer}")
        print(f"⏱️ Answer time: {answer_time:.2f}s")
        
        return answer
    
    def interactive_qa(self):
        """Interactive question answering session"""
        print("\n🤖 INTERACTIVE QUESTION ANSWERING")
        print("="*60)
        print("Ask questions about the AI research data!")
        print("Type 'quit' to exit.")
        
        while True:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            try:
                answer = self.ask_question(question)
            except Exception as e:
                print(f"❌ Error: {e}")
                answer = "Sorry, I encountered an error processing your question."

def main():
    """Main execution function"""
    print("🚀 FIXED TRANSFORMER QA SYSTEM")
    print("="*60)
    print("Uses actual transformer softmax attention formulas with proper dimension handling")
    
    # Initialize system
    system = FixedTransformerQA()
    
    # Test with sample questions
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are neural networks?",
        "How do algorithms work?",
        "What is deep learning?"
    ]
    
    print(f"\n🧪 TESTING WITH {len(test_questions)} SAMPLE QUESTIONS")
    print("="*60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n--- Question {i}/{len(test_questions)} ---")
        answer = system.ask_question(question)
        print("-" * 40)
    
    # Start interactive mode
    print("\n🎯 STARTING INTERACTIVE MODE")
    system.interactive_qa()

if __name__ == "__main__":
    main()

