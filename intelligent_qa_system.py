#!/usr/bin/env python3
"""
Intelligent Question Answering System
Uses TXT file as data source and embedding/weight files as thinking spot
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class IntelligentQASystem:
    def __init__(self):
        self.data_source_lines = []
        self.token_embeddings = {}
        self.token_weights = {}
        self.token_relationships = {}
        self.token_priorities = {}
        self.attention_weights = {}
        self.cooccurrence_matrix = {}
        
        # Load all data
        self.load_data_source()
        self.load_thinking_spot()
        
    def load_data_source(self):
        """Load TXT file as the data source"""
        print("📚 LOADING DATA SOURCE (TXT FILE)")
        print("="*50)
        
        try:
            with open('AI_RESEARCH_DATA.TXT', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                self.data_source_lines = [line.strip() for line in lines if line.strip()]
                print(f"✅ Loaded {len(self.data_source_lines)} lines from data source")
                
                # Show sample lines
                print("\n📖 Sample data source lines:")
                for i, line in enumerate(self.data_source_lines[:3]):
                    print(f"  {i+1}. {line[:80]}...")
                    
        except Exception as e:
            print(f"❌ Error loading data source: {e}")
            self.data_source_lines = []
    
    def load_thinking_spot(self):
        """Load embedding and weight files as thinking spot"""
        print("\n🧠 LOADING THINKING SPOT (EMBEDDINGS & WEIGHTS)")
        print("="*50)
        
        # Load token embeddings
        try:
            with open('transformer_token_embeddings.json', 'r') as f:
                self.token_embeddings = json.load(f)
                print(f"✅ Loaded {len(self.token_embeddings)} token embeddings")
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
        
        # Load attention weights
        try:
            with open('transformer_attention_weights.json', 'r') as f:
                self.attention_weights = json.load(f)
                print(f"✅ Loaded {sum(len(weights) for weights in self.attention_weights.values())} attention weights")
        except:
            print("⚠️ No attention weights found")
        
        # Load co-occurrence matrix
        try:
            with open('transformer_cooccurrence_matrix.json', 'r') as f:
                self.cooccurrence_matrix = json.load(f)
                print(f"✅ Loaded {len(self.cooccurrence_matrix)} co-occurrence pairs")
        except:
            print("⚠️ No co-occurrence matrix found")
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into tokens"""
        words = text.lower().split()
        tokens = []
        
        for word in words:
            # Clean word
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 0:
                tokens.append(clean_word)
                
                # Add sub-tokens for longer words
                if len(clean_word) > 4:
                    for i in range(len(clean_word) - 1):
                        chunk = clean_word[i:i+2]
                        if len(chunk) >= 2:
                            tokens.append(chunk)
        
        return tokens
    
    def find_relevant_lines(self, question: str) -> List[Tuple[str, float]]:
        """Find most relevant lines from data source using thinking spot"""
        print(f"\n🔍 FINDING RELEVANT LINES FOR: {question}")
        
        question_tokens = self.tokenize_text(question)
        print(f"Question tokens: {question_tokens}")
        
        relevant_lines = []
        
        for i, line in enumerate(self.data_source_lines):
            line_tokens = self.tokenize_text(line)
            
            # Calculate relevance score using thinking spot
            relevance_score = 0.0
            
            for q_token in question_tokens:
                for line_token in line_tokens:
                    # Use token weights from thinking spot
                    if q_token in self.token_weights and line_token in self.token_weights:
                        weight_similarity = abs(self.token_weights[q_token] - self.token_weights[line_token])
                        relevance_score += (1.0 - weight_similarity)
                    
                    # Use token relationships from thinking spot
                    if q_token in self.token_relationships and line_token in self.token_relationships[q_token]:
                        relationship_strength = self.token_relationships[q_token][line_token]
                        relevance_score += relationship_strength
                    
                    # Use attention weights from thinking spot
                    if q_token in self.attention_weights and line_token in self.attention_weights[q_token]:
                        attention_weight = self.attention_weights[q_token][line_token]
                        relevance_score += attention_weight
            
            if relevance_score > 0:
                relevant_lines.append((line, relevance_score))
        
        # Sort by relevance score
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Found {len(relevant_lines)} relevant lines")
        if relevant_lines:
            print(f"Top relevance score: {relevant_lines[0][1]:.3f}")
        
        return relevant_lines[:5]  # Return top 5 most relevant lines
    
    def generate_answer(self, question: str, relevant_lines: List[Tuple[str, float]]) -> str:
        """Generate answer using thinking spot and relevant lines"""
        print(f"\n🧠 GENERATING ANSWER USING THINKING SPOT")
        
        if not relevant_lines:
            return "No relevant information found in the data source."
        
        # Extract key concepts from question
        question_tokens = self.tokenize_text(question)
        key_concepts = []
        
        for token in question_tokens:
            if token in self.token_priorities:
                priority = self.token_priorities[token]
                key_concepts.append((token, priority))
        
        # Sort by priority
        key_concepts.sort(key=lambda x: x[1], reverse=True)
        print(f"Key concepts by priority: {key_concepts[:3]}")
        
        # Use thinking spot to find related concepts
        related_concepts = []
        for concept, priority in key_concepts[:3]:
            if concept in self.token_relationships:
                relationships = self.token_relationships[concept]
                for related_token, strength in relationships.items():
                    if strength > 0.1:  # Threshold for relevance
                        related_concepts.append((related_token, strength))
        
        # Sort related concepts by strength
        related_concepts.sort(key=lambda x: x[1], reverse=True)
        print(f"Related concepts: {related_concepts[:5]}")
        
        # Build answer from relevant lines and thinking spot
        answer_parts = []
        
        # Add most relevant line
        most_relevant_line = relevant_lines[0][0]
        answer_parts.append(most_relevant_line)
        
        # Add concepts from thinking spot
        for concept, strength in related_concepts[:3]:
            if concept not in most_relevant_line.lower():
                answer_parts.append(f"Related concept: {concept}")
        
        # Combine into final answer
        answer = " ".join(answer_parts[:2])  # Limit to 2 parts for clarity
        
        return answer
    
    def ask_question(self, question: str) -> str:
        """Ask a question and get an intelligent answer"""
        print(f"\n❓ QUESTION: {question}")
        print("="*60)
        
        start_time = time.time()
        
        # Step 1: Find relevant lines from data source
        relevant_lines = self.find_relevant_lines(question)
        
        # Step 2: Generate answer using thinking spot
        answer = self.generate_answer(question, relevant_lines)
        
        answer_time = time.time() - start_time
        
        print(f"✅ ANSWER: {answer}")
        print(f"⏱️ Answer time: {answer_time:.2f}s")
        print(f"📊 Used {len(relevant_lines)} relevant lines from data source")
        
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
    print("🚀 INTELLIGENT QUESTION ANSWERING SYSTEM")
    print("="*60)
    print("Uses TXT file as data source and embedding/weight files as thinking spot")
    
    # Initialize system
    system = IntelligentQASystem()
    
    # Test with sample questions
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are the main components of AI systems?",
        "How do neural networks process information?",
        "What is the difference between supervised and unsupervised learning?",
        "How does natural language processing work?",
        "What are the ethical concerns with AI?",
        "How do transformers work?",
        "What is reinforcement learning?",
        "How does computer vision work?"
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

