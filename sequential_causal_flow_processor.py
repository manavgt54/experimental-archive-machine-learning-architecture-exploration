#!/usr/bin/env python3
"""
Sequential Causal Flow Processor
Processes every word sequentially from start to end in BASE_ESSAY
Computes causal weights and directional influence for each token
"""

import json
import math
import re
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any
import numpy as np

class SequentialCausalFlowProcessor:
    def __init__(self):
        self.word_sequence = []
        self.causal_weights = {}
        self.directional_influence = {}
        self.word_contexts = defaultdict(list)
        self.causal_graph = defaultdict(dict)
        self.temporal_distances = {}
        self.context_similarities = {}
        self.manual_cause_effect_data = {}
        self.grammar_roles = {}
        self.word_frequencies = Counter()
        
    def load_manual_cause_effect_data(self) -> None:
        """Load manual cause-effect dataset"""
        try:
            with open('manual_cause_effect_dataset.json', 'r') as f:
                self.manual_cause_effect_data = json.load(f)
            
            # Extract grammar roles
            for word, data in self.manual_cause_effect_data.items():
                if 'grammar' in data:
                    self.grammar_roles[word] = data['grammar']
            
            print(f"✅ Loaded manual cause-effect data for {len(self.manual_cause_effect_data)} words")
            print(f"📝 Found grammar roles for {len(self.grammar_roles)} words")
            
        except Exception as e:
            print(f"❌ Error loading manual cause-effect data: {e}")
            self.manual_cause_effect_data = {}
    
    def load_base_essay(self) -> str:
        """Load the BASE_ESSAY from dataset.py"""
        try:
            from hash_wave.dataset import BASE_ESSAY
            return BASE_ESSAY
        except ImportError:
            print("❌ Could not import BASE_ESSAY from hash_wave.dataset")
            return ""
    
    def process_sequential_words(self, essay: str) -> None:
        """Process every word sequentially from start to end"""
        print("🔄 PROCESSING EVERY WORD SEQUENTIALLY FROM START TO END")
        print("="*60)
        
        # Clean and tokenize the essay
        words = self._tokenize_essay(essay)
        print(f"📝 Total words to process: {len(words)}")
        
        # Process each word sequentially
        for i, word in enumerate(words):
            if i % 100 == 0:  # Progress indicator
                print(f"📍 Processing word {i+1}/{len(words)}: '{word}'")
            
            self._process_single_word(word, i, words)
        
        print(f"✅ Processed {len(words)} words sequentially")
        print(f"🔗 Built causal graph with {len(self.causal_graph)} nodes")
    
    def _tokenize_essay(self, essay: str) -> List[str]:
        """Tokenize essay into words, preserving sequence"""
        # Remove markdown and special characters
        clean_text = re.sub(r'[#*`\[\](){}]', '', essay)
        clean_text = re.sub(r'\n+', ' ', clean_text)
        
        # Split into words, preserving order
        words = []
        for word in clean_text.split():
            clean_word = word.lower().strip('.,!?;:"()[]{}')
            if clean_word and len(clean_word) > 1:  # Skip single characters
                words.append(clean_word)
        
        return words
    
    def _process_single_word(self, word: str, position: int, all_words: List[str]) -> None:
        """Process a single word and its causal relationships"""
        # Add to sequence
        self.word_sequence.append(word)
        
        # Track word frequency
        self.word_frequencies[word] += 1
        
        # Store context (surrounding words)
        context_window = 5
        start_idx = max(0, position - context_window)
        end_idx = min(len(all_words), position + context_window + 1)
        context = all_words[start_idx:end_idx]
        self.word_contexts[word].append(context)
        
        # Compute causal weights with previous words using manual data
        self._compute_causal_weights(word, position, all_words)
        
        # Compute directional influence
        self._compute_directional_influence(word, position, all_words)
        
        # Update causal graph with grammar awareness
        self._update_causal_graph(word, position, all_words)
    
    def _compute_causal_weights(self, word: str, position: int, all_words: List[str]) -> None:
        """Compute causal weights using: CausalWeight(i,j) = f(cause_strength(i,j), temporal_distance, context_similarity)"""
        if word not in self.causal_weights:
            self.causal_weights[word] = {}
        
        # Look at previous words for causal relationships
        for j in range(max(0, position - 10), position):  # Look back 10 words
            prev_word = all_words[j]
            temporal_dist = position - j
            
            # Cause strength (simplified - could be enhanced with actual cause-effect data)
            cause_strength = self._calculate_cause_strength(prev_word, word)
            
            # Context similarity
            context_sim = self._calculate_context_similarity(prev_word, word)
            
            # Causal weight formula
            causal_weight = cause_strength * math.exp(-temporal_dist/5) * context_sim
            
            if causal_weight > 0.1:  # Only store significant weights
                self.causal_weights[word][prev_word] = causal_weight
                self.temporal_distances[f"{prev_word}->{word}"] = temporal_dist
                self.context_similarities[f"{prev_word}->{word}"] = context_sim
    
    def _calculate_cause_strength(self, cause_word: str, effect_word: str) -> float:
        """Calculate cause strength between two words using manual cause-effect dataset"""
        # Use loaded manual cause-effect data
        if not self.manual_cause_effect_data:
            return 0.0
        
        # Check if cause_word causes effect_word
        if cause_word in self.manual_cause_effect_data:
            word_data = self.manual_cause_effect_data[cause_word]
            
            # Check direct causes
            if 'causes' in word_data and effect_word in word_data['causes']:
                return 1.0  # Direct causal relationship
            
            # Check equals (synonyms) - they have similar causal effects
            if 'equals' in word_data and effect_word in word_data['equals']:
                return 0.8  # High similarity
            
            # Check if any equals of cause_word causes effect_word
            if 'equals' in word_data:
                for synonym in word_data['equals']:
                    if synonym in self.manual_cause_effect_data:
                        synonym_data = self.manual_cause_effect_data[synonym]
                        if 'causes' in synonym_data and effect_word in synonym_data['causes']:
                            return 0.7  # Indirect causal relationship through synonym
            
            # Check if cause_word causes any equals of effect_word
            if 'causes' in word_data:
                for caused_word in word_data['causes']:
                    if caused_word in self.manual_cause_effect_data:
                        caused_data = self.manual_cause_effect_data[caused_word]
                        if 'equals' in caused_data and effect_word in caused_data['equals']:
                            return 0.6  # Indirect causal relationship through synonym
        
        # Fallback: semantic similarity based on word co-occurrence
        if cause_word in self.word_contexts and effect_word in self.word_contexts:
            cause_contexts = self.word_contexts[cause_word]
            effect_contexts = self.word_contexts[effect_word]
            
            # Count co-occurrences
            co_occurrences = 0
            for cause_ctx in cause_contexts:
                for effect_ctx in effect_contexts:
                    if any(w in effect_ctx for w in cause_ctx):
                        co_occurrences += 1
            
            if co_occurrences > 0:
                return min(0.5, co_occurrences / (len(cause_contexts) + len(effect_contexts)))
        
        return 0.0
    
    def _calculate_context_similarity(self, word1: str, word2: str) -> float:
        """Calculate context similarity between two words"""
        if word1 not in self.word_contexts or word2 not in self.word_contexts:
            return 0.0
        
        contexts1 = self.word_contexts[word1]
        contexts2 = self.word_contexts[word2]
        
        # Calculate Jaccard similarity of contexts
        all_words1 = set()
        all_words2 = set()
        
        for ctx in contexts1:
            all_words1.update(ctx)
        for ctx in contexts2:
            all_words2.update(ctx)
        
        intersection = len(all_words1.intersection(all_words2))
        union = len(all_words1.union(all_words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _compute_directional_influence(self, word: str, position: int, all_words: List[str]) -> None:
        """Compute directional influence weights"""
        if word not in self.directional_influence:
            self.directional_influence[word] = {}
        
        # Look at future words for influence
        for j in range(position + 1, min(len(all_words), position + 10)):  # Look ahead 10 words
            future_word = all_words[j]
            temporal_dist = j - position
            
            # Influence strength decreases with distance
            influence_strength = math.exp(-temporal_dist/3)
            
            if influence_strength > 0.1:
                self.directional_influence[word][future_word] = influence_strength
    
    def _update_causal_graph(self, word: str, position: int, all_words: List[str]) -> None:
        """Update the causal graph with new relationships and grammar awareness"""
        # Add node
        if word not in self.causal_graph:
            self.causal_graph[word] = {
                'position': position,
                'frequency': 0,
                'causes': {},
                'effects': {},
                'contexts': [],
                'grammar_roles': self.grammar_roles.get(word, []),
                'manual_data': self.manual_cause_effect_data.get(word, {})
            }
        
        self.causal_graph[word]['frequency'] += 1
        self.causal_graph[word]['contexts'].append(position)
        
        # Add causal relationships
        if word in self.causal_weights:
            for cause_word, weight in self.causal_weights[word].items():
                self.causal_graph[word]['causes'][cause_word] = weight
                if cause_word not in self.causal_graph:
                    self.causal_graph[cause_word] = {
                        'effects': {}, 'causes': {}, 'frequency': 0, 'contexts': [],
                        'grammar_roles': self.grammar_roles.get(cause_word, []),
                        'manual_data': self.manual_cause_effect_data.get(cause_word, {})
                    }
                self.causal_graph[cause_word]['effects'][word] = weight
        
        if word in self.directional_influence:
            for effect_word, influence in self.directional_influence[word].items():
                self.causal_graph[word]['effects'][effect_word] = influence
                if effect_word not in self.causal_graph:
                    self.causal_graph[effect_word] = {
                        'effects': {}, 'causes': {}, 'frequency': 0, 'contexts': [],
                        'grammar_roles': self.grammar_roles.get(effect_word, []),
                        'manual_data': self.manual_cause_effect_data.get(effect_word, {})
                    }
                self.causal_graph[effect_word]['causes'][word] = influence
    
    def generate_causal_embeddings(self) -> Dict[str, List[float]]:
        """Generate causal embeddings based on the causal graph"""
        print("\n🔄 GENERATING CAUSAL EMBEDDINGS FROM CAUSAL GRAPH")
        print("="*60)
        
        embeddings = {}
        
        for word, data in self.causal_graph.items():
            # Create embedding based on causal relationships
            embedding = []
            
            # Frequency component
            embedding.append(math.log(data['frequency'] + 1))
            
            # Cause strength components
            cause_strengths = list(data['causes'].values())
            if cause_strengths:
                embedding.extend([
                    sum(cause_strengths),
                    max(cause_strengths),
                    len(cause_strengths),
                    np.std(cause_strengths) if len(cause_strengths) > 1 else 0
                ])
            else:
                embedding.extend([0, 0, 0, 0])
            
            # Effect strength components
            effect_strengths = list(data['effects'].values())
            if effect_strengths:
                embedding.extend([
                    sum(effect_strengths),
                    max(effect_strengths),
                    len(effect_strengths),
                    np.std(effect_strengths) if len(effect_strengths) > 1 else 0
                ])
            else:
                embedding.extend([0, 0, 0, 0])
            
            # Position and context components
            if data['contexts']:
                positions = data['contexts']
                embedding.extend([
                    min(positions),
                    max(positions),
                    np.mean(positions),
                    np.std(positions) if len(positions) > 1 else 0
                ])
            else:
                embedding.extend([0, 0, 0, 0])
            
            # Normalize embedding
            if len(embedding) > 0:
                norm = math.sqrt(sum(x**2 for x in embedding))
                if norm > 0:
                    embedding = [x/norm for x in embedding]
            
            embeddings[word] = embedding
        
        print(f"✅ Generated {len(embeddings)} causal embeddings")
        return embeddings
    
    def save_results(self) -> None:
        """Save all results to files"""
        print("\n💾 SAVING SEQUENTIAL CAUSAL FLOW RESULTS")
        print("="*60)
        
        # Save causal graph
        with open('sequential_causal_graph.json', 'w') as f:
            json.dump(self.causal_graph, f, indent=2)
        
        # Save causal weights
        with open('sequential_causal_weights.json', 'w') as f:
            json.dump(self.causal_weights, f, indent=2)
        
        # Save directional influence
        with open('sequential_directional_influence.json', 'w') as f:
            json.dump(self.directional_influence, f, indent=2)
        
        # Save causal embeddings
        embeddings = self.generate_causal_embeddings()
        with open('sequential_causal_embeddings.json', 'w') as f:
            json.dump(embeddings, f, indent=2)
        
        # Save word sequence
        with open('sequential_word_sequence.json', 'w') as f:
            json.dump(self.word_sequence, f, indent=2)
        
        print("✅ Saved all sequential causal flow results")
    
    def test_causal_reasoning(self, question: str) -> str:
        """Test causal reasoning on a question"""
        print(f"\n🧪 TESTING CAUSAL REASONING: {question}")
        print("="*60)
        
        question_words = self._tokenize_essay(question)
        relevant_words = []
        
        for word in question_words:
            if word in self.causal_graph:
                relevant_words.append(word)
        
        print(f"🎯 Relevant words found: {relevant_words}")
        
        if not relevant_words:
            return "No relevant words found in causal graph."
        
        # Find strongest causal chains
        causal_chains = []
        for word in relevant_words:
            if word in self.causal_graph:
                causes = self.causal_graph[word]['causes']
                effects = self.causal_graph[word]['effects']
                
                if causes:
                    strongest_cause = max(causes.items(), key=lambda x: x[1])
                    causal_chains.append(f"{strongest_cause[0]} → {word} (strength: {strongest_cause[1]:.3f})")
                
                if effects:
                    strongest_effect = max(effects.items(), key=lambda x: x[1])
                    causal_chains.append(f"{word} → {strongest_effect[0]} (strength: {strongest_effect[1]:.3f})")
        
        print(f"🔗 Causal chains found: {len(causal_chains)}")
        for chain in causal_chains[:5]:
            print(f"  {chain}")
        
        # Generate answer based on causal chains
        if causal_chains:
            answer_words = []
            for chain in causal_chains[:3]:
                parts = chain.split(' → ')
                answer_words.extend(parts[0].split())
                answer_words.extend(parts[1].split())
            
            # Remove duplicates and create answer
            unique_words = list(dict.fromkeys(answer_words))
            answer = " ".join(unique_words[:5])
            return answer.capitalize()
        
        return "No causal chains found."

def main():
    """Main execution function"""
    print("🚀 SEQUENTIAL CAUSAL FLOW PROCESSOR")
    print("="*60)
    
    processor = SequentialCausalFlowProcessor()
    
    # Load manual cause-effect data first
    processor.load_manual_cause_effect_data()
    
    # Load BASE_ESSAY
    essay = processor.load_base_essay()
    if not essay:
        print("❌ Could not load BASE_ESSAY")
        return
    
    print(f"📚 Loaded BASE_ESSAY ({len(essay)} characters)")
    
    # Process every word sequentially
    processor.process_sequential_words(essay)
    
    # Save results
    processor.save_results()
    
    # Test causal reasoning
    test_questions = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What causes bias in AI?",
        "How do neural networks process information?",
        "What is the history of AI?"
    ]
    
    print("\n🧪 TESTING CAUSAL REASONING:")
    print("="*60)
    
    for question in test_questions:
        answer = processor.test_causal_reasoning(question)
        print(f"❓ {question}")
        print(f"✅ {answer}")
        print("-" * 40)

if __name__ == "__main__":
    main()
