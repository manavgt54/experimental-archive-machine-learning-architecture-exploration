#!/usr/bin/env python3
"""
Advanced Concept Level QA System
Uses sophisticated concept level formulas to find truly diverse content
"""

import json
import math
import re
import numpy as np
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import time

class AdvancedConceptQA:
    def __init__(self):
        self.data_source_lines = []
        self.token_embeddings = {}
        self.token_weights = {}
        self.token_relationships = {}
        self.token_priorities = {}
        
        # Advanced concept levels for different question types
        self.concept_levels = {
            'definition': ['what', 'is', 'are', 'define', 'definition', 'meaning'],
            'process': ['how', 'does', 'work', 'process', 'function', 'operate'],
            'comparison': ['difference', 'compare', 'versus', 'vs', 'between', 'contrast'],
            'application': ['use', 'used', 'application', 'applied', 'practical', 'implement'],
            'technical': ['algorithm', 'neural', 'network', 'deep', 'learning', 'machine', 'model'],
            'regulation': ['regulation', 'policy', 'law', 'governance', 'ethics', 'compliance'],
            'research': ['study', 'research', 'experiment', 'analysis', 'investigation'],
            'history': ['history', 'evolution', 'development', 'timeline', 'origin']
        }
        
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
    
    def identify_question_concept_level(self, question: str) -> str:
        """Identify the concept level of the question"""
        question_tokens = self.tokenize_text(question)
        
        concept_scores = {}
        
        for concept_level, keywords in self.concept_levels.items():
            score = 0
            for keyword in keywords:
                if keyword in question_tokens:
                    score += 1
            concept_scores[concept_level] = score
        
        # Find the concept level with highest score
        if concept_scores:
            identified_level = max(concept_scores.items(), key=lambda x: x[1])
            if identified_level[1] > 0:
                return identified_level[0]
        
        return 'general'  # Default level
    
    def calculate_advanced_concept_score(self, question_tokens: List[str], line_tokens: List[str], concept_level: str) -> float:
        """Calculate advanced concept score using sophisticated formulas"""
        total_score = 0.0
        direct_matches = 0
        relational_matches = 0
        concept_matches = 0
        weight_matches = 0
        
        # Get concept level keywords
        concept_keywords = self.concept_levels.get(concept_level, [])
        
        for q_token in question_tokens:
            for line_token in line_tokens:
                # Direct match - highest score
                if q_token == line_token:
                    total_score += 4.0  # Higher weight for direct matches
                    direct_matches += 1
                # Concept level match - boost for relevant concepts
                elif q_token in concept_keywords and line_token in concept_keywords:
                    total_score += 3.0  # High weight for concept matches
                    concept_matches += 1
                # Relational match using thinking spot
                elif q_token in self.token_relationships and line_token in self.token_relationships[q_token]:
                    relationship_strength = self.token_relationships[q_token][line_token]
                    if relationship_strength > 0.4:  # Higher threshold
                        total_score += relationship_strength * 2.5  # Boost relational matches
                        relational_matches += 1
                # Weight-based similarity
                elif q_token in self.token_weights and line_token in self.token_weights:
                    weight_diff = abs(self.token_weights[q_token] - self.token_weights[line_token])
                    if weight_diff < 0.15:  # Very similar weights
                        total_score += (1.0 - weight_diff) * 2.0  # Higher weight for weight matches
                        weight_matches += 1
        
        # Normalize by number of question tokens
        if len(question_tokens) > 0:
            normalized_score = total_score / len(question_tokens)
        else:
            normalized_score = 0.0
        
        # Advanced bonuses based on concept level
        if concept_level == 'definition':
            # Boost for definition-related content
            if concept_matches > 0:
                normalized_score += concept_matches * 1.5
        elif concept_level == 'process':
            # Boost for process-related content
            if relational_matches > 0:
                normalized_score += relational_matches * 1.2
        elif concept_level == 'technical':
            # Boost for technical content
            if direct_matches > 0:
                normalized_score += direct_matches * 1.3
        
        # Bonus for direct matches
        if direct_matches > 0:
            normalized_score += direct_matches * 1.0
        
        # Bonus for concept matches
        if concept_matches > 0:
            normalized_score += concept_matches * 0.8
        
        # Bonus for relational matches
        if relational_matches > 0:
            normalized_score += relational_matches * 0.6
        
        # Bonus for weight matches
        if weight_matches > 0:
            normalized_score += weight_matches * 0.4
        
        return normalized_score
    
    def find_relevant_content(self, question: str) -> List[Tuple[str, float]]:
        """Find relevant content using advanced concept level formulas"""
        print(f"\n🔍 FINDING RELEVANT CONTENT FOR: {question}")
        
        # Identify concept level
        concept_level = self.identify_question_concept_level(question)
        print(f"Identified concept level: {concept_level}")
        
        question_tokens = self.tokenize_text(question)
        print(f"Question tokens: {question_tokens}")
        
        relevant_lines = []
        
        for i, line in enumerate(self.data_source_lines):
            line_tokens = self.tokenize_text(line)
            
            # Calculate advanced concept score
            concept_score = self.calculate_advanced_concept_score(question_tokens, line_tokens, concept_level)
            
            # Only include lines with meaningful scores
            if concept_score > 2.0:  # Higher threshold for advanced concept level
                relevant_lines.append((line, concept_score))
        
        # Sort by advanced concept score
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Found {len(relevant_lines)} relevant lines")
        if relevant_lines:
            print(f"Top score: {relevant_lines[0][1]:.3f}")
            print(f"Top line: {relevant_lines[0][0][:100]}...")
        
        return relevant_lines[:3]  # Return top 3 most relevant lines
    
    def generate_coherent_answer(self, question: str, relevant_lines: List[Tuple[str, float]]) -> str:
        """Generate coherent answer using advanced concept level formulas"""
        if not relevant_lines:
            return "No relevant information found in the data source."
        
        # Get the most relevant line
        most_relevant_line = relevant_lines[0][0]
        most_relevant_score = relevant_lines[0][1]
        
        print(f"Most relevant line score: {most_relevant_score:.3f}")
        
        # If we have multiple relevant lines, combine them using advanced concept level logic
        if len(relevant_lines) > 1:
            # Check if second line adds value
            second_line = relevant_lines[1][0]
            second_score = relevant_lines[1][1]
            
            # Use advanced concept level formula to determine if to combine
            score_ratio = second_score / most_relevant_score
            if score_ratio > 0.85:  # Second line is also highly relevant
                # Combine lines using advanced concept level logic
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
        
        # Find relevant content using advanced concept level formulas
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
    print("🚀 ADVANCED CONCEPT LEVEL QA SYSTEM")
    print("="*60)
    print("Uses sophisticated concept level formulas to find truly diverse content")
    
    # Initialize system
    system = AdvancedConceptQA()
    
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

