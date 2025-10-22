#!/usr/bin/env python3
"""
Smart Relational QA System
Uses relational formulas more effectively to find truly relevant content
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class SmartRelationalQA:
    def __init__(self):
        self.data_source_lines = []
        self.token_embeddings = {}
        self.token_weights = {}
        self.token_relationships = {}
        self.token_priorities = {}
        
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
    
    def calculate_smart_relational_score(self, question_tokens: List[str], line_tokens: List[str]) -> float:
        """Calculate smart relational score using multiple factors"""
        total_score = 0.0
        direct_matches = 0
        relational_matches = 0
        weight_matches = 0
        
        for q_token in question_tokens:
            for line_token in line_tokens:
                # Direct match - highest score
                if q_token == line_token:
                    total_score += 3.0  # High weight for direct matches
                    direct_matches += 1
                # Relational match using thinking spot
                elif q_token in self.token_relationships and line_token in self.token_relationships[q_token]:
                    relationship_strength = self.token_relationships[q_token][line_token]
                    if relationship_strength > 0.3:  # Higher threshold
                        total_score += relationship_strength * 2.0  # Boost relational matches
                        relational_matches += 1
                # Weight-based similarity
                elif q_token in self.token_weights and line_token in self.token_weights:
                    weight_diff = abs(self.token_weights[q_token] - self.token_weights[line_token])
                    if weight_diff < 0.2:  # Very similar weights
                        total_score += (1.0 - weight_diff) * 1.5  # Moderate weight
                        weight_matches += 1
        
        # Normalize by number of question tokens
        if len(question_tokens) > 0:
            normalized_score = total_score / len(question_tokens)
        else:
            normalized_score = 0.0
        
        # Bonus for direct matches
        if direct_matches > 0:
            normalized_score += direct_matches * 1.0
        
        # Bonus for relational matches
        if relational_matches > 0:
            normalized_score += relational_matches * 0.5
        
        # Bonus for weight matches
        if weight_matches > 0:
            normalized_score += weight_matches * 0.3
        
        return normalized_score
    
    def find_relevant_content(self, question: str) -> List[Tuple[str, float]]:
        """Find relevant content using smart relational formulas"""
        print(f"\n🔍 FINDING RELEVANT CONTENT FOR: {question}")
        
        question_tokens = self.tokenize_text(question)
        print(f"Question tokens: {question_tokens}")
        
        relevant_lines = []
        
        for i, line in enumerate(self.data_source_lines):
            line_tokens = self.tokenize_text(line)
            
            # Calculate smart relational score
            relational_score = self.calculate_smart_relational_score(question_tokens, line_tokens)
            
            # Only include lines with meaningful scores
            if relational_score > 1.0:  # Higher threshold
                relevant_lines.append((line, relational_score))
        
        # Sort by relational score
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Found {len(relevant_lines)} relevant lines")
        if relevant_lines:
            print(f"Top score: {relevant_lines[0][1]:.3f}")
            print(f"Top line: {relevant_lines[0][0][:100]}...")
        
        return relevant_lines[:3]  # Return top 3 most relevant lines
    
    def generate_coherent_answer(self, question: str, relevant_lines: List[Tuple[str, float]]) -> str:
        """Generate coherent answer using smart relational formulas"""
        if not relevant_lines:
            return "No relevant information found in the data source."
        
        # Get the most relevant line
        most_relevant_line = relevant_lines[0][0]
        most_relevant_score = relevant_lines[0][1]
        
        print(f"Most relevant line score: {most_relevant_score:.3f}")
        
        # If we have multiple relevant lines, combine them using smart relational logic
        if len(relevant_lines) > 1:
            # Check if second line adds value
            second_line = relevant_lines[1][0]
            second_score = relevant_lines[1][1]
            
            # Use smart relational formula to determine if to combine
            score_ratio = second_score / most_relevant_score
            if score_ratio > 0.8:  # Second line is also highly relevant
                # Combine lines using smart relational logic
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
        
        # Find relevant content using smart relational formulas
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
    print("🚀 SMART RELATIONAL QA SYSTEM")
    print("="*60)
    print("Uses smart relational formulas to find truly relevant content")
    
    # Initialize system
    system = SmartRelationalQA()
    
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

