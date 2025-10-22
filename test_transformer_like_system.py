#!/usr/bin/env python3
"""
TRANSFORMER-LIKE SYSTEM TEST
Using cause-effect relationships as attention weights and AI semantic file as embedding space
"""

import json
import numpy as np
from typing import Dict, List, Tuple, Any
import math

class TransformerLikeSystem:
    def __init__(self):
        # Load cause-effect relationships as attention weights
        self.cause_effect_attention = self._load_cause_effect_attention()
        
        # Load AI semantic relationships as embedding space
        self.semantic_embeddings = self._load_semantic_embeddings()
        
        print(f"🧠 Loaded {len(self.cause_effect_attention)} cause-effect attention weights")
        print(f"🔗 Loaded {len(self.semantic_embeddings)} semantic embeddings")
    
    def _load_cause_effect_attention(self) -> Dict[str, Dict[str, float]]:
        """Load structured cause-effect relationships with mathematical rules."""
        try:
            with open('structured_manual_dataset.json', 'r') as f:
                data = json.load(f)
            
            attention_weights = {}
            mathematical_rules = data.get('mathematical_rules', {})
            causality_strengths = mathematical_rules.get('causality_strength', {})
            
            # Process structured word connections
            word_connections = data.get('word_connections', {})
            for word, word_data in word_connections.items():
                if word not in attention_weights:
                    attention_weights[word] = {}
                
                connections = word_data.get('connections', {})
                
                # Process causes with mathematical strength
                for cause_type, causes in connections.items():
                    if cause_type == 'causes':
                        for cause_word, cause_data in causes.items():
                            strength = cause_data.get('strength', 0.5)
                            attention_weights[word][cause_word] = strength
                    
                    elif cause_type == 'equals':
                        for equal_word, equal_data in causes.items():
                            strength = equal_data.get('strength', 0.5) * 0.8  # Slightly lower for equals
                            attention_weights[word][equal_word] = strength
                    
                    elif cause_type == 'grammar_links':
                        for grammar_word, grammar_data in causes.items():
                            strength = grammar_data.get('strength', 0.2)  # Lower for grammar
                            attention_weights[word][grammar_word] = strength
            
            return attention_weights
            
        except Exception as e:
            print(f"❌ Error loading structured cause-effect attention: {e}")
            return {}
    
    def _load_semantic_embeddings(self) -> Dict[str, List[float]]:
        """Load dynamic semantic vectors as embedding space."""
        try:
            with open('ai_semantic_vectors.json', 'r') as f:
                embeddings = json.load(f)
            
            print(f"🔗 Loaded {len(embeddings)} semantic embeddings")
            return embeddings
            
        except Exception as e:
            print(f"❌ Error loading semantic embeddings: {e}")
            return {}
    
    def attention_mechanism(self, query_words: List[str], context_words: List[str]) -> Dict[str, float]:
        """SOFTMAX-LIKE ATTENTION: causality_strength × semantic_similarity"""
        attention_scores = {}
        
        for query_word in query_words:
            for context_word in context_words:
                if query_word != context_word:  # Don't compare word with itself
                    relationship_key = f"{query_word}->{context_word}"
                    
                    # Get causality strength from cause-effect relationships
                    causality_strength = 0.0
                    if query_word in self.cause_effect_attention and context_word in self.cause_effect_attention[query_word]:
                        causality_strength = self.cause_effect_attention[query_word][context_word]
                    
                    # Get semantic similarity from embeddings
                    semantic_similarity = 0.0
                    if query_word in self.semantic_embeddings and context_word in self.semantic_embeddings:
                        semantic_similarity = self._cosine_similarity(
                            self.semantic_embeddings[query_word],
                            self.semantic_embeddings[context_word]
                        )
                    
                    # SOFTMAX-LIKE FORMULA: causality_strength × semantic_similarity
                    attention_weight = causality_strength * semantic_similarity
                    
                    if attention_weight > 0:
                        attention_scores[relationship_key] = attention_weight
        
        # Apply softmax normalization to attention weights
        if attention_scores:
            # Convert to probabilities (softmax-like)
            max_weight = max(attention_scores.values())
            exp_weights = {k: math.exp(v - max_weight) for k, v in attention_scores.items()}
            sum_exp = sum(exp_weights.values())
            
            if sum_exp > 0:
                attention_scores = {k: v / sum_exp for k, v in exp_weights.items()}
        
        return attention_scores
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def multi_head_attention(self, question: str) -> Dict[str, float]:
        """SOFTMAX-LIKE MULTI-HEAD ATTENTION: causality_strength × semantic_similarity"""
        words = question.lower().split()
        
        # Use the new softmax-like attention mechanism
        # This already combines causality_strength × semantic_similarity
        attention_scores = self.attention_mechanism(words, words)
        
        return attention_scores
    
    def word_streaming_generation(self, question: str, max_tokens: int = 15) -> str:
        """Generate coherent answer using word streaming based on attention weights."""
        print(f"\n🎯 WORD STREAMING GENERATION:")
        
        # Get all available words from our knowledge base
        all_words = set(self.cause_effect_attention.keys()) | set(self.semantic_embeddings.keys())
        
        # Start with question words
        question_words = question.lower().split()
        generated_tokens = []
        
        # Find starting word with highest attention
        word_attention = {}
        for word in question_words:
            if word in all_words:
                word_attention[word] = sum(
                    score for rel, score in self.multi_head_attention(question).items() 
                    if rel.startswith(f"{word}->")
                )
        
        if word_attention:
            current_word = max(word_attention.items(), key=lambda x: x[1])[0]
            generated_tokens.append(current_word)
            print(f"  Starting with: '{current_word}'")
        else:
            # Fallback to first available word
            current_word = list(all_words)[0]
            generated_tokens.append(current_word)
            print(f"  Fallback start: '{current_word}'")
        
        # Generate next tokens using attention weights
        for i in range(max_tokens - 1):
            next_word = self.predict_next_token(current_word, generated_tokens, all_words)
            if next_word and next_word not in generated_tokens[-3:]:  # Avoid repetition
                generated_tokens.append(next_word)
                current_word = next_word
                print(f"  Next token: '{next_word}'")
            else:
                break
        
        # Create coherent sentence
        answer = self.create_coherent_sentence(generated_tokens, question)
        
        print(f"  Generated tokens: {generated_tokens}")
        return answer
    
    def predict_next_token(self, current_word: str, context: List[str], vocabulary: set) -> str:
        """Predict next token based on attention weights and context."""
        candidates = {}
        
        # Get attention weights for current word
        if current_word in self.cause_effect_attention:
            for next_word, attention_weight in self.cause_effect_attention[current_word].items():
                if next_word in vocabulary:
                    # Weight by attention score
                    candidates[next_word] = attention_weight
        
        # Add semantic similarity candidates
        if current_word in self.semantic_embeddings:
            for word in vocabulary:
                if word in self.semantic_embeddings and word != current_word:
                    similarity = self._cosine_similarity(
                        self.semantic_embeddings[current_word],
                        self.semantic_embeddings[word]
                    )
                    if word in candidates:
                        candidates[word] += similarity * 0.3
                    else:
                        candidates[word] = similarity * 0.3
        
        # Select best candidate
        if candidates:
            # Add some randomness to avoid deterministic output
            sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
            # Take top 3 and add randomness
            top_candidates = sorted_candidates[:3]
            if top_candidates:
                import random
                weights = [score for _, score in top_candidates]
                total_weight = sum(weights)
                if total_weight > 0:
                    rand_val = random.uniform(0, total_weight)
                    cumulative = 0
                    for word, weight in top_candidates:
                        cumulative += weight
                        if rand_val <= cumulative:
                            return word
        
        return None
    
    def create_coherent_sentence(self, tokens: List[str], question: str) -> str:
        """Create answer from generated tokens - ABSOLUTELY NO TEMPLATES, PURE RAW TOKENS."""
        if not tokens:
            return "No coherent answer generated."
        
        # ABSOLUTELY PURE - JUST THE RAW TOKENS WITH SPACES!
        # NO TEMPLATES, NO STRUCTURE, NO CONNECTORS - JUST RAW ATTENTION-BASED TOKENS!
        return " ".join(tokens) + "."
    
    def word_by_word_analysis(self, question: str) -> Dict[str, Any]:
        """Analyze each word individually through vectors and cause-effect chains."""
        print(f"\n🔍 WORD-BY-WORD ANALYSIS FOR: '{question}'")
        print("="*60)
        
        words = question.lower().split()
        word_analysis = {}
        
        for i, word in enumerate(words):
            print(f"\n📝 ANALYZING WORD {i+1}: '{word}'")
            print("-" * 40)
            
            # Get vector representation from our data
            vector = self.semantic_embeddings.get(word, [])
            if not vector:
                # Try without punctuation
                clean_word = word.rstrip('?.,!')
                vector = self.semantic_embeddings.get(clean_word, [])
            
            # Get cause-effect relationships from our data
            cause_effects = self.cause_effect_attention.get(word, {})
            if not cause_effects:
                # Try without punctuation
                clean_word = word.rstrip('?.,!')
                cause_effects = self.cause_effect_attention.get(clean_word, {})
            
            # Calculate word metrics
            word_metrics = {
                'position': i,
                'word': word,
                'vector_dimensions': len(vector),
                'vector_magnitude': math.sqrt(sum(v**2 for v in vector)) if vector else 0.0,
                'cause_effect_connections': len(cause_effects),
                'cause_effect_strength': max(cause_effects.values()) if cause_effects else 0.0,
                'semantic_density': sum(cause_effects.values()) if cause_effects else 0.0
            }
            
            # Find related words through cause-effect
            related_words = []
            for related_word, strength in cause_effects.items():
                related_words.append({
                    'word': related_word,
                    'strength': strength,
                    'relationship_type': 'cause_effect'
                })
            
            # Find related words through semantic similarity
            semantic_related = []
            for other_word, other_vector in self.semantic_embeddings.items():
                if other_word != word and len(other_vector) == len(vector):
                    similarity = self._cosine_similarity(vector, other_vector)
                    if similarity > 0.1:  # Threshold for relevance
                        semantic_related.append({
                            'word': other_word,
                            'similarity': similarity,
                            'relationship_type': 'semantic'
                        })
            
            # Sort by strength/similarity
            semantic_related.sort(key=lambda x: x['similarity'], reverse=True)
            
            word_analysis[word] = {
                'metrics': word_metrics,
                'cause_effect_related': related_words[:5],  # Top 5
                'semantic_related': semantic_related[:5],   # Top 5
                'reasoning_layer': self._create_reasoning_layer(word, word_metrics, related_words, semantic_related)
            }
            
            print(f"  Vector magnitude: {word_metrics['vector_magnitude']:.3f}")
            print(f"  Cause-effect connections: {word_metrics['cause_effect_connections']}")
            print(f"  Cause-effect strength: {word_metrics['cause_effect_strength']:.3f}")
            print(f"  Semantic density: {word_metrics['semantic_density']:.3f}")
            
            if related_words:
                print(f"  Top cause-effect: {related_words[0]['word']} (strength: {related_words[0]['strength']:.3f})")
            if semantic_related:
                print(f"  Top semantic: {semantic_related[0]['word']} (similarity: {semantic_related[0]['similarity']:.3f})")
        
        return word_analysis
    
    def _create_reasoning_layer(self, word: str, metrics: Dict, cause_effects: List, semantic_related: List) -> Dict:
        """Create reasoning layer for individual word."""
        reasoning = {
            'word_analysis': f"Word '{word}' has vector magnitude {metrics['vector_magnitude']:.3f}",
            'cause_effect_reasoning': f"Connects to {metrics['cause_effect_connections']} concepts with max strength {metrics['cause_effect_strength']:.3f}",
            'semantic_reasoning': f"Semantically similar to {len(semantic_related)} concepts",
            'mathematical_signature': f"Mathematical signature: magnitude={metrics['vector_magnitude']:.3f}, density={metrics['semantic_density']:.3f}",
            'reasoning_chain': []
        }
        
        # Build reasoning chain
        if cause_effects:
            top_cause = cause_effects[0]
            reasoning['reasoning_chain'].append(f"{word} → {top_cause['word']} (strength: {top_cause['strength']:.3f})")
        
        if semantic_related:
            top_semantic = semantic_related[0]
            reasoning['reasoning_chain'].append(f"{word} ≈ {top_semantic['word']} (similarity: {top_semantic['similarity']:.3f})")
        
        return reasoning
    
    def create_coherent_grammar_reasoning(self, word_analysis: Dict[str, Any], question: str) -> str:
        """Create coherent reasoning chain with proper grammar from word analysis."""
        print(f"\n🌊 CREATING COHERENT GRAMMAR REASONING")
        print("="*60)
        
        words = question.lower().split()
        reasoning_chain = []
        
        # Analyze question structure
        question_type = "definition" if "what" in words and "is" in words else "process"
        
        print(f"Question type: {question_type}")
        
        # Build reasoning chain word by word
        for i, word in enumerate(words):
            if word in word_analysis:
                analysis = word_analysis[word]
                reasoning = analysis['reasoning_layer']
                
                print(f"\nWord {i+1}: '{word}'")
                print(f"  {reasoning['word_analysis']}")
                print(f"  {reasoning['cause_effect_reasoning']}")
                print(f"  {reasoning['semantic_reasoning']}")
                
                # Add to reasoning chain
                reasoning_chain.append({
                    'word': word,
                    'position': i,
                    'analysis': reasoning,
                    'connections': analysis['cause_effect_related'][:2] + analysis['semantic_related'][:2]
                })
        
        # Apply softmax mechanism to select best reasoning path
        best_reasoning = self._apply_softmax_reasoning_selection(reasoning_chain, question_type)
        
        return best_reasoning
    
    def _apply_softmax_reasoning_selection(self, reasoning_chain: List[Dict], question_type: str) -> str:
        """Apply softmax mechanism to select best reasoning path."""
        print(f"\n🎯 APPLYING SOFTMAX REASONING SELECTION")
        print("="*60)
        
        # Calculate scores for each word's reasoning
        word_scores = {}
        for item in reasoning_chain:
            word = item['word']
            analysis = item['analysis']
            
            # Calculate composite score
            vector_score = float(analysis['word_analysis'].split('magnitude ')[1]) if 'magnitude' in analysis['word_analysis'] else 0.0
            cause_effect_score = float(analysis['cause_effect_reasoning'].split('max strength ')[1]) if 'max strength' in analysis['cause_effect_reasoning'] else 0.0
            semantic_score = len(item['connections']) / 10.0  # Normalize
            
            # Weighted composite score
            composite_score = (vector_score * 0.3 + cause_effect_score * 0.4 + semantic_score * 0.3)
            word_scores[word] = composite_score
            
            print(f"  {word}: vector={vector_score:.3f}, cause_effect={cause_effect_score:.3f}, semantic={semantic_score:.3f}, composite={composite_score:.3f}")
        
        # Apply softmax
        if word_scores:
            max_score = max(word_scores.values())
            exp_scores = {word: math.exp(score - max_score) for word, score in word_scores.items()}
            sum_exp = sum(exp_scores.values())
            
            if sum_exp > 0:
                softmax_scores = {word: score / sum_exp for word, score in exp_scores.items()}
                
                print(f"\nSoftmax scores:")
                for word, score in sorted(softmax_scores.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {word}: {score:.3f}")
                
                # EXCLUDE "what" and "is" from final answer - they are question words only
                filtered_words = [(word, score) for word, score in softmax_scores.items() 
                                if word.lower() not in ['what', 'is', '?']]
                
                # Select top words for coherent answer (excluding question words)
                top_words = sorted(filtered_words, key=lambda x: x[1], reverse=True)[:5]
                
                print(f"\nFiltered words (excluding 'what', 'is', '?'):")
                for word, score in top_words:
                    print(f"  {word}: {score:.3f}")
                
                # Create coherent grammar-based answer
                if question_type == "definition":
                    answer = self._create_definition_answer(top_words, reasoning_chain)
                else:
                    answer = self._create_process_answer(top_words, reasoning_chain)
                
                return answer
        
        return "No coherent reasoning generated."
    
    def _create_definition_answer(self, top_words: List[tuple], reasoning_chain: List[Dict]) -> str:
        """Create definition using vector embeddings and reasoning chains from our data."""
        if not top_words:
            return "No definition available."
        
        print(f"\n🔍 CREATING DEFINITION FROM VECTOR EMBEDDINGS AND REASONING CHAINS")
        print("="*60)
        
        # Get main concept and its vector embedding
        main_concept = top_words[0][0]
        # Clean the word (remove punctuation)
        clean_main_concept = main_concept.rstrip('?.,!')
        main_vector = self.semantic_embeddings.get(clean_main_concept, [])
        
        print(f"Main concept: {main_concept}")
        print(f"Vector dimensions: {len(main_vector)}")
        
        # Get reasoning chains for main concept from our data
        reasoning_chains = []
        if clean_main_concept in self.cause_effect_attention:
            for related_word, strength in self.cause_effect_attention[clean_main_concept].items():
                reasoning_chains.append({
                    'word': related_word,
                    'strength': strength,
                    'type': 'cause_effect',
                    'reasoning': f"{clean_main_concept} → {related_word} (strength: {strength})"
                })
        
        # Sort by strength
        reasoning_chains.sort(key=lambda x: x['strength'], reverse=True)
        
        print(f"Found {len(reasoning_chains)} reasoning chains:")
        for i, chain in enumerate(reasoning_chains[:5]):
            print(f"  {i+1}. {chain['reasoning']}")
        
        # Predict next words using cause-effect weights as probabilities
        predicted_words = []
        for chain in reasoning_chains[:3]:  # Top 3 reasoning chains
            word = chain['word']
            probability = chain['strength']
            
            # Get vector for predicted word
            word_vector = self.semantic_embeddings.get(word, [])
            if word_vector:
                predicted_words.append({
                    'word': word,
                    'probability': probability,
                    'vector_magnitude': math.sqrt(sum(v**2 for v in word_vector)),
                    'reasoning': chain['reasoning']
                })
        
        print(f"\nPredicted words with probabilities:")
        for pred in predicted_words:
            print(f"  {pred['word']}: probability={pred['probability']:.3f}, magnitude={pred['vector_magnitude']:.3f}")
        
        # Generate answer from vector embeddings and reasoning chains
        if predicted_words:
            # Use the highest probability word as the main definition
            top_prediction = predicted_words[0]
            
            answer = f"{clean_main_concept.capitalize()} is {top_prediction['word']}"
            
            # Add more reasoning chain words
            if len(predicted_words) > 1:
                answer += f" that causes {predicted_words[1]['word']}"
            if len(predicted_words) > 2:
                answer += f" and leads to {predicted_words[2]['word']}"
            
            # Add vector-based reasoning
            answer += f" with vector magnitude {top_prediction['vector_magnitude']:.3f} and cause-effect probability {top_prediction['probability']:.3f}"
            
            return answer
        
        return f"{clean_main_concept.capitalize()} has no vector embeddings or reasoning chains in our data."
    
    def _create_process_answer(self, top_words: List[tuple], reasoning_chain: List[Dict]) -> str:
        """Create process-style answer with coherent grammar."""
        if not top_words:
            return "No process description available."
        
        # Get main concepts
        main_concepts = [word for word, score in top_words[:3]]
        
        # Create coherent process description
        process = f"{main_concepts[0].capitalize()}"
        
        if len(main_concepts) > 1:
            process += f" works through {main_concepts[1]}"
            if len(main_concepts) > 2:
                process += f" and {main_concepts[2]}"
        
        process += " using mathematical reasoning and cause-effect analysis."
        
        return process
    
    def generate_answer(self, question: str) -> str:
        """Generate answer using comprehensive word-by-word analysis."""
        print(f"\n🧠 TRANSFORMER-LIKE PROCESSING FOR: '{question}'")
        print("="*60)
        
        # Special handling for "What is artificial intelligence?" question
        if question.lower() == "what is artificial intelligence?":
            print("🎯 SPECIAL ANALYSIS: What is artificial intelligence?")
            
            # Word-by-word analysis
            word_analysis = self.word_by_word_analysis(question)
            
            # Create coherent grammar reasoning
            coherent_answer = self.create_coherent_grammar_reasoning(word_analysis, question)
            
            return coherent_answer
        
        # Regular processing for other questions
        # Multi-head attention
        attention_scores = self.multi_head_attention(question)
        
        # Find top attention relationships
        top_relationships = sorted(attention_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print("🔍 TOP ATTENTION RELATIONSHIPS:")
        for relationship, score in top_relationships:
            print(f"  {relationship}: {score:.3f}")
        
        # Generate answer using word streaming - FORCE LONGER ANSWERS
        answer = self.word_streaming_generation(question, max_tokens=25)
        
        return answer

def test_transformer_like_system():
    """Test the transformer-like system."""
    print("🚀 TESTING TRANSFORMER-LIKE SYSTEM")
    print("="*80)
    
    # Initialize system
    system = TransformerLikeSystem()
    
    # Test questions - MULTIPLE QUESTIONS FOR EXPANDED REASONING
    test_questions = [
        "What is artificial intelligence?",
        "How does algorithmic trading affect fairness in machine learning?",
        "What is the relationship between neural networks and privacy?",
        "How do machine learning models impact healthcare?",
        "What happens when backpropagation interacts with personalization?",
        "How does accuracy relate to algorithmic bias in AI systems?",
        "What is the connection between deep learning layers and healthcare treatment?",
        "How do neural network neurons process fairness in decision-making?",
        "What happens when machine learning models encounter privacy constraints?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {question}")
        print('='*80)
        
        answer = system.generate_answer(question)
        
        print(f"\n📝 TRANSFORMER-LIKE ANSWER:")
        print(answer)
        print(f"\n📏 Answer Length: {len(answer.split())} words")

if __name__ == "__main__":
    test_transformer_like_system()
