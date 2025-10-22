#!/usr/bin/env python3
"""
Intelligent Next Token Predictor - Uses all hash_wave components
Maps grammar sequences from dataset and uses generated keywords for coherent answers
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
from hash_wave.answer import stream_sequenced_words, stream_grammar_enhanced
from hash_wave.memory import HashMemory
from hash_wave.grammar import GrammarSupport
from hash_wave.pattern_matching import PatternMatcher

class IntelligentNextTokenPredictor:
    """Intelligent next token predictor using all hash_wave components"""
    
    def __init__(self):
        print("🧠 INITIALIZING INTELLIGENT NEXT TOKEN PREDICTOR")
        print("=" * 70)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = {w: w for w in words}
        
        print("📂 Loading vector embeddings and relationships...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        # Load relation chains
        print("🔗 Loading relation chains...")
        try:
            with open("relation_chains.json", 'r') as f:
                chains_data = json.load(f)
            self.relation_chains = chains_data.get('chains', {})
            print(f"✅ Loaded relation chains for {len(self.relation_chains)} words")
        except Exception as e:
            print(f"❌ Error loading relation chains: {e}")
            self.relation_chains = {}
        
        # Initialize memory and grammar support
        self.memory = HashMemory()
        self.grammar_support = GrammarSupport(hash_dataset)
        
        # Build grammar sequence patterns from dataset
        print("📊 Building grammar sequence patterns from dataset...")
        self.grammar_sequences = self._build_grammar_sequences(words)
        self.token_transitions = self._build_token_transitions(words)
        
        print("✅ Intelligent Next Token Predictor initialized!")
    
    def _build_grammar_sequences(self, words: List[str]) -> Dict[str, List[str]]:
        """Build grammar sequence patterns from the dataset"""
        sequences = defaultdict(list)
        
        # Create word sequences from the dataset
        for i in range(len(words) - 2):
            # Create 3-word sequences
            seq = words[i:i+3]
            if len(seq) == 3:
                # Use first word as key, store the sequence
                sequences[seq[0]].append(seq)
        
        # Also build from essay tokens if available
        try:
            from hash_wave.dataset import build_essay_tokens
            essay_tokens = build_essay_tokens()
            
            for i in range(len(essay_tokens) - 2):
                seq = essay_tokens[i:i+3]
                if len(seq) == 3:
                    sequences[seq[0]].append(seq)
        except:
            pass
        
        return dict(sequences)
    
    def _build_token_transitions(self, words: List[str]) -> Dict[str, Dict[str, int]]:
        """Build token transition probabilities from dataset"""
        transitions = defaultdict(lambda: defaultdict(int))
        
        # Process each word as a sequence of tokens
        for word in words:
            # Split word into character-level tokens
            tokens = list(word.lower())
            
            # Build transitions between consecutive tokens
            for i in range(len(tokens) - 1):
                current_token = tokens[i]
                next_token = tokens[i + 1]
                transitions[current_token][next_token] += 1
        
        # Also build word-level transitions from the dataset
        word_transitions = defaultdict(lambda: defaultdict(int))
        
        # Create word sequences from the dataset
        for i in range(len(words) - 1):
            current_word = words[i].lower()
            next_word = words[i + 1].lower()
            word_transitions[current_word][next_word] += 1
        
        return {
            'char_transitions': dict(transitions),
            'word_transitions': dict(word_transitions)
        }
    
    def generate_intelligent_answer(self, question: str, max_tokens: int = 20) -> str:
        """Generate intelligent answer using all components"""
        print(f"\n🎯 GENERATING INTELLIGENT ANSWER FOR: '{question}'")
        print("=" * 70)
        
        # Step 1: Get mathematical keywords using keyword chaining
        print("🔢 Step 1: Mathematical keyword extraction with chaining...")
        equation = self.processor.question_to_equation(question)
        similarities = self.processor.calculate_similarity_scores(equation)
        math_keywords = [word for word, score in similarities[:15]]
        print(f"   Mathematical keywords: {math_keywords[:5]}")
        
        # Step 2: Use the existing keyword chaining system
        print("🔗 Step 2: Enhanced keyword chaining...")
        try:
            # Use the mathematical processor's keyword chaining
            chained_answer = self.processor.generate_mathematical_answer(question)
            print(f"   Chained answer preview: {chained_answer[:100]}...")
        except Exception as e:
            print(f"   Error in keyword chaining: {e}")
            chained_answer = ""
        
        # Step 3: Get vector-based related words
        print("🧮 Step 3: Vector-based word relationships...")
        question_words = [w.lower() for w in question.split() if w.isalpha() and len(w) > 2]
        vector_insights = {}
        
        for word in question_words[:3]:
            if word in self.processor.word_embeddings:
                related = self.processor.find_most_related_words(word, top_k=5)
                if related:
                    vector_insights[word] = [w for w, _ in related]
        
        print(f"   Vector insights: {vector_insights}")
        
        # Step 4: Get relation chain insights
        print("🔗 Step 4: Relation chain analysis...")
        chain_insights = {}
        for word in question_words[:3]:
            if word in self.relation_chains:
                chains = self.relation_chains[word][:2]
                if chains:
                    chain_words = []
                    for chain in chains:
                        chain_words.extend(chain['path'][1:3])  # Take next 2 words from each chain
                    chain_insights[word] = chain_words
        
        print(f"   Chain insights: {chain_insights}")
        
        # Step 5: Combine all insights into candidate words
        print("🌟 Step 5: Combining all insights...")
        candidate_words = set()
        
        # Add mathematical keywords
        candidate_words.update(math_keywords[:10])
        
        # Add vector insights
        for word, related in vector_insights.items():
            candidate_words.update(related[:3])
        
        # Add chain insights
        for word, chain_words in chain_insights.items():
            candidate_words.update(chain_words[:3])
        
        # Filter to meaningful words
        meaningful_words = [w for w in candidate_words if len(w) > 2 and w.isalpha()]
        print(f"   Candidate words: {len(meaningful_words)}")
        
        # Step 6: Use grammar sequences to build coherent answer
        print("📝 Step 6: Grammar sequence mapping...")
        coherent_answer = self._build_coherent_answer_with_grammar(
            question, meaningful_words, max_tokens
        )
        
        return coherent_answer
    
    def _build_coherent_answer_with_grammar(self, question: str, candidate_words: List[str], max_tokens: int) -> str:
        """Build coherent answer using grammar sequences and candidate words"""
        
        # Start with a relevant word from candidates
        if not candidate_words:
            return "Unable to generate answer."
        
        # Choose starting word based on question type
        question_lower = question.lower()
        start_word = self._choose_start_word(question_lower, candidate_words)
        
        answer_tokens = [start_word]
        used_words = {start_word}
        
        print(f"   Starting with: {start_word}")
        
        # Build answer using grammar sequences
        for i in range(max_tokens - 1):
            if not answer_tokens:
                break
            
            current_word = answer_tokens[-1]
            
            # Try to find next word using grammar sequences
            next_word = self._find_next_word_from_grammar(current_word, candidate_words, used_words)
            
            if next_word:
                answer_tokens.append(next_word)
                used_words.add(next_word)
                print(f"   Token {i+2}: {next_word} (from grammar sequence)")
            else:
                # Fallback: use candidate words
                available_words = [w for w in candidate_words if w not in used_words]
                if available_words:
                    next_word = random.choice(available_words[:5])  # Choose from top 5
                    answer_tokens.append(next_word)
                    used_words.add(next_word)
                    print(f"   Token {i+2}: {next_word} (from candidates)")
                else:
                    break
        
        # Step 7: Post-process for coherence
        print("✨ Step 7: Post-processing for coherence...")
        final_answer = self._post_process_answer(answer_tokens, question)
        
        return final_answer
    
    def _choose_start_word(self, question_lower: str, candidate_words: List[str]) -> str:
        """Choose the best starting word based on question type"""
        
        # Priority words for different question types
        if 'what' in question_lower:
            priority_words = ['artificial', 'intelligence', 'machine', 'neural', 'deep']
        elif 'how' in question_lower:
            priority_words = ['neural', 'networks', 'work', 'process', 'learn']
        elif 'why' in question_lower:
            priority_words = ['important', 'useful', 'beneficial', 'advantage']
        elif 'when' in question_lower:
            priority_words = ['history', 'development', 'evolution', 'timeline']
        elif 'where' in question_lower:
            priority_words = ['application', 'industry', 'field', 'domain']
        else:
            priority_words = ['artificial', 'intelligence', 'machine', 'learning']
        
        # Find the best match
        for priority_word in priority_words:
            for candidate in candidate_words:
                if priority_word in candidate.lower() or candidate.lower() in priority_word:
                    return candidate
        
        # Fallback to first candidate
        return candidate_words[0] if candidate_words else "artificial"
    
    def _find_next_word_from_grammar(self, current_word: str, candidate_words: List[str], used_words: set) -> str:
        """Find next word using grammar sequences"""
        
        # Check if current word has grammar sequences
        if current_word in self.grammar_sequences:
            sequences = self.grammar_sequences[current_word]
            
            # Find sequences that continue with candidate words
            for seq in sequences:
                if len(seq) > 1:
                    next_word = seq[1]
                    if next_word in candidate_words and next_word not in used_words:
                        return next_word
        
        # Check word transitions
        if current_word in self.token_transitions['word_transitions']:
            transitions = self.token_transitions['word_transitions'][current_word]
            
            # Find transitions to candidate words
            for next_word, count in transitions.items():
                if next_word in candidate_words and next_word not in used_words:
                    return next_word
        
        return None
    
    def _post_process_answer(self, tokens: List[str], question: str) -> str:
        """Post-process tokens to create coherent answer"""
        if not tokens:
            return "Unable to generate answer."
        
        # Basic grammar rules
        answer = " ".join(tokens)
        
        # Capitalize first letter
        answer = answer.capitalize()
        
        # Add period if not ending with punctuation
        if not answer.endswith(('.', '!', '?')):
            answer += "."
        
        # Try to make it more coherent by adding connecting words
        if len(tokens) > 3:
            # Insert connecting words at strategic positions
            words = answer.split()
            if len(words) > 4:
                # Add "is" or "are" after first word if it makes sense
                if words[0].lower() in ['artificial', 'machine', 'neural', 'deep']:
                    words.insert(1, 'is')
                elif words[0].lower() in ['networks', 'algorithms', 'systems']:
                    words.insert(1, 'are')
            
            answer = " ".join(words)
        
        return answer
    
    def test_intelligent_generation(self):
        """Test intelligent answer generation"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING INTELLIGENT ANSWER GENERATION")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer = self.generate_intelligent_answer(question, max_tokens=15)
            
            print(f"\n🎯 FINAL ANSWER: {answer}")
            
            # Evaluate answer quality
            word_count = len(answer.split())
            meaningful_words = len([w for w in answer.split() if len(w) > 3])
            technical_terms = len([w for w in answer.split() if w.lower() in 
                                 ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai']])
            
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {word_count}")
            print(f"  - Meaningful words: {meaningful_words}")
            print(f"  - Technical terms: {technical_terms}")
            print(f"  - Coherence: {'Good' if word_count > 5 and meaningful_words > 3 else 'Needs improvement'}")

def main():
    """Main function to test the intelligent next token predictor"""
    predictor = IntelligentNextTokenPredictor()
    predictor.test_intelligent_generation()

if __name__ == "__main__":
    main()








