#!/usr/bin/env python3
"""
Relational Answer Generator
Uses relational formulas to combine concepts and generate coherent answers
Not just throwing random tokens - proper mathematical combination
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class RelationalAnswerGenerator:
    def __init__(self):
        self.data_source_lines = []
        self.token_embeddings = {}
        self.token_weights = {}
        self.token_relationships = {}
        self.token_priorities = {}
        self.attention_weights = {}
        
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
    
    def calculate_relational_strength(self, token1: str, token2: str) -> float:
        """Calculate relational strength between two tokens using mathematical formula"""
        if token1 not in self.token_relationships or token2 not in self.token_relationships[token1]:
            return 0.0
        
        # Get relationship strength
        relationship_strength = self.token_relationships[token1][token2]
        
        # Get token weights
        weight1 = self.token_weights.get(token1, 0.0)
        weight2 = self.token_weights.get(token2, 0.0)
        
        # Get token priorities
        priority1 = self.token_priorities.get(token1, 0.0)
        priority2 = self.token_priorities.get(token2, 0.0)
        
        # Relational formula: combine relationship, weights, and priorities
        relational_strength = (
            relationship_strength * 0.4 +  # Base relationship
            (weight1 + weight2) * 0.3 +    # Combined weights
            (priority1 + priority2) * 0.3   # Combined priorities
        )
        
        return min(1.0, relational_strength)  # Cap at 1.0
    
    def find_concept_clusters(self, question_tokens: List[str]) -> List[Tuple[str, float]]:
        """Find concept clusters using relational formulas"""
        concept_clusters = []
        
        for token in question_tokens:
            if token in self.token_relationships:
                # Calculate total relational strength for this token
                total_strength = 0.0
                related_count = 0
                
                for related_token, relationship_strength in self.token_relationships[token].items():
                    if relationship_strength > 0.1:  # Threshold
                        relational_strength = self.calculate_relational_strength(token, related_token)
                        total_strength += relational_strength
                        related_count += 1
                
                if related_count > 0:
                    avg_strength = total_strength / related_count
                    concept_clusters.append((token, avg_strength))
        
        # Sort by strength
        concept_clusters.sort(key=lambda x: x[1], reverse=True)
        return concept_clusters
    
    def generate_coherent_answer(self, question: str) -> str:
        """Generate coherent answer using relational formulas"""
        print(f"\n🧠 GENERATING COHERENT ANSWER FOR: {question}")
        
        # Tokenize question
        question_tokens = self.tokenize_text(question)
        print(f"Question tokens: {question_tokens}")
        
        # Find concept clusters
        concept_clusters = self.find_concept_clusters(question_tokens)
        print(f"Concept clusters: {concept_clusters[:3]}")
        
        # Find relevant lines from data source
        relevant_lines = self.find_relevant_lines(question_tokens)
        print(f"Found {len(relevant_lines)} relevant lines")
        
        if not relevant_lines:
            return "No relevant information found in the data source."
        
        # Use relational formulas to combine concepts
        answer_components = []
        
        # Get the most relevant line as base
        base_line = relevant_lines[0][0]
        answer_components.append(base_line)
        
        # Add related concepts using relational strength
        for concept, strength in concept_clusters[:3]:
            if concept in self.token_relationships:
                # Find strongest related concept
                strongest_related = None
                max_strength = 0.0
                
                for related_token, relationship_strength in self.token_relationships[concept].items():
                    if relationship_strength > max_strength:
                        max_strength = relationship_strength
                        strongest_related = related_token
                
                if strongest_related and strongest_related not in base_line.lower():
                    # Use relational formula to determine if to include
                    inclusion_score = strength * max_strength
                    if inclusion_score > 0.2:  # Threshold for inclusion
                        answer_components.append(f"Related: {strongest_related}")
        
        # Combine components using relational logic
        if len(answer_components) > 1:
            # Use relational formula to determine combination
            combination_strength = 0.0
            for i, component in enumerate(answer_components):
                component_tokens = self.tokenize_text(component)
                for token in component_tokens:
                    if token in self.token_priorities:
                        combination_strength += self.token_priorities[token]
            
            # If combination strength is high enough, combine components
            if combination_strength > 0.5:
                answer = " ".join(answer_components[:2])  # Limit to 2 components
            else:
                answer = answer_components[0]  # Use only base line
        else:
            answer = answer_components[0]
        
        return answer
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into tokens"""
        words = text.lower().split()
        tokens = []
        
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 0:
                tokens.append(clean_word)
        
        return tokens
    
    def find_relevant_lines(self, question_tokens: List[str]) -> List[Tuple[str, float]]:
        """Find relevant lines using relational formulas"""
        relevant_lines = []
        
        for i, line in enumerate(self.data_source_lines):
            line_tokens = self.tokenize_text(line)
            
            # Calculate relevance using relational formulas
            relevance_score = 0.0
            
            for q_token in question_tokens:
                for line_token in line_tokens:
                    # Use relational strength formula
                    relational_strength = self.calculate_relational_strength(q_token, line_token)
                    relevance_score += relational_strength
            
            if relevance_score > 0:
                relevant_lines.append((line, relevance_score))
        
        # Sort by relevance score
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        return relevant_lines[:3]  # Return top 3 most relevant lines
    
    def ask_question(self, question: str) -> str:
        """Ask a question and get a coherent answer"""
        print(f"\n❓ QUESTION: {question}")
        print("="*60)
        
        start_time = time.time()
        
        # Generate coherent answer using relational formulas
        answer = self.generate_coherent_answer(question)
        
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
    print("🚀 RELATIONAL ANSWER GENERATOR")
    print("="*60)
    print("Uses relational formulas to combine concepts and generate coherent answers")
    
    # Initialize system
    system = RelationalAnswerGenerator()
    
    # Test with sample questions
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are the main components of AI systems?",
        "How do neural networks process information?",
        "What is the difference between supervised and unsupervised learning?"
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

