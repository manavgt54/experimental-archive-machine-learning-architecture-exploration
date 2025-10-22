#!/usr/bin/env python3
"""
Complete Hash-Wave System with Comprehensive Filtering
Using ALL 15 Components + Advanced Filtering for Better Quality
"""

import numpy as np
import json
import random
import time
import re
from typing import List, Dict, Any, Tuple, Generator
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

# Import ALL components (excluding NLP)
from hash_wave.enhanced_transformer_traits import (
    enhanced_scaled_attention, enhanced_multi_head_resonance, 
    enhanced_contextual_layer_weighting, enhanced_attention_weighted_token_streaming,
    enhanced_transformer_answer
)
from hash_wave.transformer_traits import (
    scaled_attention, multi_head_resonance, contextual_layer_weighting,
    attention_weighted_token_streaming, residual_skip_path_simulation
)
from hash_wave.sequence import build_bigram, next_by_bigram, sequence_stream
from hash_wave.sequential import SequentialTokenProcessor
from hash_wave.neural_streaming import NeuralTokenStreamer
from hash_wave.streaming import neural_streaming as basic_neural_streaming
from hash_wave.tokenize import tokenize, question_to_wave
from hash_wave.storage import save_question_wave, load_question_wave
from hash_wave.matching import match_question, string_similarity
from hash_wave.finetune import apply_fine_tuning, apply_context_boosts, FINE_TUNE, CONTEXT_TRIGGERS
from hash_wave.hashing import word_to_hash, build_hash_dataset
from hash_wave.grammar import GrammarSupport, GRAMMAR_WORDS
from hash_wave.pattern_matching import PatternMatcher, TOPIC_PATTERNS
from hash_wave.memory import HashMemory
from hash_wave.comparison import hash_similarity, symbol_overlap, compare_question_answer, find_best_matches

class AdvancedFilteringSystem:
    """Advanced filtering system for cleaning and improving outputs"""
    
    def __init__(self):
        # Common stop words to filter out
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
            'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 'shall',
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'that', 'this', 'these', 'those',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs'
        }
        
        # Technical terms that should be prioritized
        self.technical_terms = {
            'artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai', 'deep',
            'algorithm', 'data', 'model', 'system', 'technology', 'intelligent', 'cognitive', 'automation',
            'processing', 'analysis', 'pattern', 'recognition', 'computer', 'vision', 'natural', 'language',
            'reinforcement', 'supervised', 'unsupervised', 'transformer', 'convolutional', 'future', 'history',
            'application', 'optimization', 'complexity', 'theory', 'entropy', 'mutual', 'information',
            'pac', 'dimension', 'vc', 'convex', 'stochastic', 'distributed', 'systems', 'framework',
            'architecture', 'training', 'inference', 'prediction', 'classification', 'regression',
            'clustering', 'feature', 'extraction', 'embedding', 'vector', 'matrix', 'tensor',
            'gradient', 'descent', 'backpropagation', 'activation', 'function', 'layer', 'node',
            'weight', 'bias', 'loss', 'accuracy', 'precision', 'recall', 'f1', 'score'
        }
        
        # Quality thresholds
        self.min_word_length = 3
        self.max_repetition = 2
        self.min_technical_terms = 2
        self.max_answer_length = 100
    
    def filter_words(self, words: List[Tuple[str, float]], min_score: float = 0.3) -> List[Tuple[str, float]]:
        """Filter words based on quality criteria"""
        filtered = []
        seen_words = set()
        
        for word, score in words:
            # Skip if score is too low
            if score < min_score:
                continue
            
            # Skip stop words
            if word.lower() in self.stop_words:
                continue
            
            # Skip very short words
            if len(word) < self.min_word_length:
                continue
            
            # Skip repeated words
            if word.lower() in seen_words:
                continue
            
            # Skip words with special characters (except hyphens)
            if not re.match(r'^[a-zA-Z0-9\-]+$', word):
                continue
            
            filtered.append((word, score))
            seen_words.add(word.lower())
        
        return filtered
    
    def filter_technical_terms(self, words: List[str]) -> List[str]:
        """Filter and prioritize technical terms"""
        technical_found = []
        other_words = []
        
        for word in words:
            if word.lower() in self.technical_terms:
                technical_found.append(word)
            else:
                other_words.append(word)
        
        # Prioritize technical terms
        return technical_found + other_words
    
    def filter_answer_quality(self, answer: str) -> str:
        """Filter and clean the final answer"""
        if not answer:
            return "Unable to generate a comprehensive answer."
        
        # Remove excessive repetition
        words = answer.split()
        filtered_words = []
        word_count = defaultdict(int)
        
        for word in words:
            word_lower = word.lower().strip('.,!?;:')
            word_count[word_lower] += 1
            
            # Allow some repetition but not excessive
            if word_count[word_lower] <= self.max_repetition:
                filtered_words.append(word)
        
        # Reconstruct answer
        filtered_answer = ' '.join(filtered_words)
        
        # Remove excessive punctuation
        filtered_answer = re.sub(r'[.]{2,}', '.', filtered_answer)
        filtered_answer = re.sub(r'[,]{2,}', ',', filtered_answer)
        
        # Ensure proper sentence structure
        if not filtered_answer.endswith(('.', '!', '?')):
            filtered_answer += '.'
        
        # Capitalize first letter
        if filtered_answer:
            filtered_answer = filtered_answer[0].upper() + filtered_answer[1:]
        
        return filtered_answer
    
    def filter_sequence_quality(self, sequence: List[str]) -> List[str]:
        """Filter sequence for better quality"""
        if not sequence:
            return []
        
        filtered = []
        seen = set()
        
        for word in sequence:
            word_lower = word.lower()
            
            # Skip stop words and very short words
            if word_lower in self.stop_words or len(word) < self.min_word_length:
                continue
            
            # Skip repeated words
            if word_lower in seen:
                continue
            
            # Skip words with special characters
            if not re.match(r'^[a-zA-Z0-9\-]+$', word):
                continue
            
            filtered.append(word)
            seen.add(word_lower)
        
        return filtered[:10]  # Limit sequence length
    
    def filter_similarity_scores(self, scores: List[Tuple[str, float]], min_score: float = 0.5) -> List[Tuple[str, float]]:
        """Filter similarity scores for better quality"""
        return [(word, score) for word, score in scores if score >= min_score and word.lower() not in self.stop_words]

class CompleteHashWaveSystemWithFilters:
    """Complete system using ALL 15 hash-wave components with advanced filtering"""
    
    def __init__(self):
        print("🧠 INITIALIZING COMPLETE HASH-WAVE SYSTEM WITH FILTERS")
        print("=" * 60)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = build_hash_dataset(words)
        
        print("🔢 Loading mathematical processor...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        # Initialize filtering system
        print("🔍 Initializing advanced filtering system...")
        self.filtering = AdvancedFilteringSystem()
        
        # Initialize ALL components in optimal sequence
        print("🔧 Initializing ALL 15 hash-wave components...")
        
        # 1. HASHING - Foundation layer
        print("  1. Hashing (Word-to-Hash Conversion)")
        self.hash_dataset = hash_dataset
        self.words = words
        
        # 2. TOKENIZATION - Text processing
        print("  2. Tokenization (Text Processing)")
        self.tokenizer = tokenize
        
        # 3. STORAGE - Persistence layer
        print("  3. Storage (Question-Wave Persistence)")
        self.storage = {"save": save_question_wave, "load": load_question_wave}
        
        # 4. COMPARISON - Similarity functions
        print("  4. Comparison (Hash Similarity, Symbol Overlap)")
        self.comparison = {
            "hash_similarity": hash_similarity,
            "symbol_overlap": symbol_overlap,
            "compare_question_answer": compare_question_answer,
            "find_best_matches": find_best_matches
        }
        
        # 5. MATCHING - Question-dataset alignment
        print("  5. Matching (Question-Dataset Matching)")
        self.matcher = {"match_question": match_question, "string_similarity": string_similarity}
        
        # 6. FINE-TUNING - Context understanding
        print("  6. Fine-tuning (Context Boosts, Fine-tune Rules)")
        self.finetune = {
            "apply_fine_tuning": apply_fine_tuning,
            "apply_context_boosts": apply_context_boosts,
            "FINE_TUNE": FINE_TUNE,
            "CONTEXT_TRIGGERS": CONTEXT_TRIGGERS
        }
        
        # 7. GRAMMAR SUPPORT - Sentence structure
        print("  7. Grammar Support (Grammar Rules, Answer Structure Enhancement)")
        self.grammar_support = GrammarSupport(hash_dataset)
        
        # 8. PATTERN MATCHING - Topic understanding
        print("  8. Pattern Matching (Topic Patterns, Relevant Token Extraction)")
        essay_tokens = self._get_essay_tokens()
        self.pattern_matcher = PatternMatcher(essay_tokens)
        
        # 9. MEMORY - Persistent learning
        print("  9. Memory (Question-Answer Pairs, Semantic Matching)")
        self.memory = HashMemory()
        
        # 10. SEQUENCE PROCESSING - Text generation
        print("  10. Sequence Processing (Bigram Graphs, Sequence Streaming)")
        self.sequence_processor = {
            "build_bigram": build_bigram,
            "next_by_bigram": next_by_bigram,
            "sequence_stream": sequence_stream
        }
        
        # 11. SEQUENTIAL PROCESSING - Context awareness
        print("  11. Sequential Processing (Context-Aware Token Comparison)")
        self.sequential_processor = SequentialTokenProcessor(hash_dataset)
        
        # 12. BASIC STREAMING - Token streaming
        print("  12. Basic Streaming (Token Streaming)")
        self.basic_streaming = basic_neural_streaming
        
        # 13. NEURAL STREAMING - Advanced streaming
        print("  13. Neural Streaming (Word-by-Word Streaming, Neural Processing)")
        self.neural_streamer = NeuralTokenStreamer(hash_dataset, essay_tokens)
        
        # 14. BASIC TRANSFORMER TRAITS - Transformer behaviors
        print("  14. Basic Transformer Traits (Scaled Attention, Multi-Head Resonance)")
        self.basic_transformer = {
            "scaled_attention": scaled_attention,
            "multi_head_resonance": multi_head_resonance,
            "contextual_layer_weighting": contextual_layer_weighting,
            "attention_weighted_token_streaming": attention_weighted_token_streaming,
            "residual_skip_path_simulation": residual_skip_path_simulation
        }
        
        # 15. ENHANCED TRANSFORMER TRAITS - Advanced transformer behaviors
        print("  15. Enhanced Transformer Traits (Enhanced Attention, Multi-Head Resonance)")
        self.enhanced_transformer = {
            "enhanced_scaled_attention": enhanced_scaled_attention,
            "enhanced_multi_head_resonance": enhanced_multi_head_resonance,
            "enhanced_contextual_layer_weighting": enhanced_contextual_layer_weighting,
            "enhanced_attention_weighted_token_streaming": enhanced_attention_weighted_token_streaming,
            "enhanced_transformer_answer": enhanced_transformer_answer
        }
        
        print("✅ Complete Hash-Wave System with Filters initialized!")
    
    def _get_essay_tokens(self) -> List[str]:
        """Get essay tokens for pattern matching"""
        return ["artificial", "intelligence", "machine", "learning", "neural", "network", "deep", "algorithm", "data", "model", "system", "technology", "intelligent", "cognitive", "automation", "processing", "analysis", "pattern", "recognition", "computer", "vision", "natural", "language", "reinforcement", "supervised", "unsupervised", "transformer", "convolutional", "future", "history", "application", "optimization", "complexity", "theory", "entropy", "mutual", "information", "pac", "dimension", "vc", "convex", "stochastic", "distributed", "systems"]
    
    def generate_complete_answer_with_filters(self, question: str) -> Tuple[str, Dict[str, Any]]:
        """Generate answer using ALL 15 components with comprehensive filtering"""
        print(f"\n🎯 GENERATING FILTERED ANSWER FOR: '{question}'")
        print("=" * 60)
        
        # STEP 1: TOKENIZATION - Process the question
        print("🔤 Step 1: Tokenization (Text Processing)...")
        question_tokens = self.tokenizer(question)
        print(f"   Question tokens: {question_tokens}")
        
        # STEP 2: HASHING - Convert to hash waves
        print("🔗 Step 2: Hashing (Word-to-Hash Conversion)...")
        question_wave = question_to_wave(question, self.hash_dataset)
        print(f"   Question wave: {question_wave[:3]}...")
        
        # STEP 3: STORAGE - Save question-wave pair
        print("💾 Step 3: Storage (Question-Wave Persistence)...")
        try:
            self.storage["save"](question, question_wave)
            print("   Question-wave pair saved")
        except Exception as e:
            print(f"   Storage error: {e}")
        
        # STEP 4: MATCHING - Find relevant words
        print("🎯 Step 4: Matching (Question-Dataset Matching)...")
        matched_words = self.matcher["match_question"](question_wave, question_tokens, self.hash_dataset)
        print(f"   Matched words: {len(matched_words)} found")
        
        # STEP 5: FINE-TUNING - Apply context boosts
        print("⚙️ Step 5: Fine-tuning (Context Boosts, Fine-tune Rules)...")
        fine_tuned_words = self.finetune["apply_fine_tuning"](matched_words)
        context_boosted_words = self.finetune["apply_context_boosts"](fine_tuned_words, question_tokens)
        print(f"   Fine-tuned words: {len(context_boosted_words)}")
        
        # FILTER 1: Filter matched and fine-tuned words
        print("🔍 Filter 1: Filtering matched and fine-tuned words...")
        filtered_matched_words = self.filtering.filter_words(matched_words, min_score=0.4)
        filtered_context_words = self.filtering.filter_words(context_boosted_words, min_score=0.3)
        print(f"   Filtered matched words: {len(filtered_matched_words)}")
        print(f"   Filtered context words: {len(filtered_context_words)}")
        
        # STEP 6: PATTERN MATCHING - Extract relevant tokens
        print("🔍 Step 6: Pattern Matching (Topic Patterns, Relevant Token Extraction)...")
        relevant_tokens = self.pattern_matcher.get_relevant_essay_tokens(question_tokens, top_n=15)
        print(f"   Relevant tokens: {relevant_tokens[:5]}")
        
        # FILTER 2: Filter relevant tokens
        print("🔍 Filter 2: Filtering relevant tokens...")
        filtered_relevant_tokens = self.filtering.filter_technical_terms(relevant_tokens)
        print(f"   Filtered relevant tokens: {filtered_relevant_tokens[:5]}")
        
        # STEP 7: MEMORY - Search for similar questions
        print("🧠 Step 7: Memory (Question-Answer Pairs, Semantic Matching)...")
        try:
            # Add a sample memory first
            self.memory.add_memory(question, "Artificial intelligence is a field of computer science.", [], [])
            memories = self.memory.search_memories(question, top_k=3)
            print(f"   Found memories: {len(memories)}")
        except Exception as e:
            print(f"   Memory search error: {e}")
            memories = []
        
        # STEP 8: MATHEMATICAL PROCESSING - Core mathematical analysis
        print("🔢 Step 8: Mathematical Processing (Double Calculation + Keyword Chaining)...")
        math_answer = self.processor.generate_mathematical_answer(question)
        print(f"   Mathematical answer: {math_answer[:100]}...")
        
        # STEP 9: SEQUENCE PROCESSING - Generate text sequences
        print("📝 Step 9: Sequence Processing (Bigram Graphs, Sequence Streaming)...")
        bigram_graph = self.sequence_processor["build_bigram"](question_tokens + filtered_relevant_tokens)
        sequence = self.sequence_processor["sequence_stream"](question_tokens, bigram_graph, 10)
        print(f"   Generated sequence: {sequence[:5]}")
        
        # FILTER 3: Filter sequence
        print("🔍 Filter 3: Filtering sequence...")
        filtered_sequence = self.filtering.filter_sequence_quality(sequence)
        print(f"   Filtered sequence: {filtered_sequence[:5]}")
        
        # STEP 10: SEQUENTIAL PROCESSING - Context-aware comparison
        print("🔄 Step 10: Sequential Processing (Context-Aware Token Comparison)...")
        answer_tokens = math_answer.split()[:10]
        comparisons = self.sequential_processor.compare_sequential_tokens(question_tokens, answer_tokens)
        print(f"   Sequential comparisons: {len(comparisons)}")
        
        # STEP 11: BASIC TRANSFORMER TRAITS - Attention mechanisms
        print("🎭 Step 11: Basic Transformer Traits (Scaled Attention, Multi-Head Resonance)...")
        dataset_waves = list(self.hash_dataset.values())
        attention_weights = self.basic_transformer["scaled_attention"](question_wave, dataset_waves[:100])
        multi_head_output = self.basic_transformer["multi_head_resonance"](question_wave, dataset_waves[:100])
        print(f"   Attention weights: {len(attention_weights)}")
        
        # STEP 12: ENHANCED TRANSFORMER TRAITS - Advanced attention
        print("🚀 Step 12: Enhanced Transformer Traits (Enhanced Attention, Multi-Head Resonance)...")
        try:
            enhanced_attention = self.enhanced_transformer["enhanced_scaled_attention"](question_wave, dataset_waves[:100], None)
            enhanced_multi_head = self.enhanced_transformer["enhanced_multi_head_resonance"](question_wave, dataset_waves[:100], None)
            print(f"   Enhanced attention: {len(enhanced_attention)}")
        except Exception as e:
            print(f"   Enhanced transformer error: {e}")
            enhanced_attention = attention_weights
            enhanced_multi_head = multi_head_output
        
        # STEP 13: COMPARISON - Similarity analysis
        print("📊 Step 13: Comparison (Hash Similarity, Symbol Overlap)...")
        similarity_scores = []
        for word, score in filtered_context_words[:10]:
            if word in self.hash_dataset:
                word_hash = self.hash_dataset[word]
                for q_hash in question_wave:
                    sim = self.comparison["hash_similarity"](q_hash, word_hash)
                    similarity_scores.append((word, sim))
        print(f"   Similarity scores: {len(similarity_scores)}")
        
        # FILTER 4: Filter similarity scores
        print("🔍 Filter 4: Filtering similarity scores...")
        filtered_similarity_scores = self.filtering.filter_similarity_scores(similarity_scores, min_score=0.5)
        print(f"   Filtered similarity scores: {len(filtered_similarity_scores)}")
        
        # STEP 14: GRAMMAR SUPPORT - Structure enhancement
        print("📚 Step 14: Grammar Support (Grammar Rules, Answer Structure Enhancement)...")
        try:
            supporting_hashes = self.grammar_support.get_supporting_hashes(question_tokens, answer_tokens)
            enhanced_answer = self.grammar_support.enhance_answer_structure(math_answer, question_tokens)
            print(f"   Grammar enhanced answer: {enhanced_answer[:100]}...")
        except Exception as e:
            print(f"   Grammar support error: {e}")
            enhanced_answer = math_answer
        
        # STEP 15: NEURAL STREAMING - Final answer generation
        print("🧠 Step 15: Neural Streaming (Word-by-Word Streaming, Neural Processing)...")
        try:
            # Use neural streaming for final answer
            final_words = [word for word, _ in filtered_context_words[:20]]
            streamed_tokens = list(self.neural_streamer.stream_neural_tokens(question, final_words, self.memory))
            streamed_answer = " ".join([token["token"] for token in streamed_tokens[:15]])
            print(f"   Streamed answer: {streamed_answer}")
        except Exception as e:
            print(f"   Neural streaming error: {e}")
            # Fallback to basic streaming
            streamed_answer = self.basic_streaming(filtered_context_words[:20], max_tokens=25)
            print(f"   Basic streamed answer: {streamed_answer}")
        
        # FILTER 5: Final answer filtering
        print("🔍 Filter 5: Final answer filtering...")
        final_answer = self._combine_all_components_with_filters(
            question, math_answer, enhanced_answer, streamed_answer, 
            filtered_context_words, filtered_relevant_tokens, filtered_sequence, memories
        )
        
        # Apply final quality filter
        final_answer = self.filtering.filter_answer_quality(final_answer)
        print(f"   Final filtered answer: {final_answer}")
        
        # Quality assessment
        quality_metrics = self._assess_filtered_answer_quality(final_answer, question, {
            "matched_words": len(filtered_matched_words),
            "fine_tuned_words": len(filtered_context_words),
            "relevant_tokens": len(filtered_relevant_tokens),
            "memories": len(memories),
            "attention_weights": len(attention_weights),
            "similarity_scores": len(filtered_similarity_scores),
            "sequence_length": len(filtered_sequence)
        })
        
        return final_answer, {
            "question_tokens": question_tokens,
            "question_wave": question_wave,
            "filtered_matched_words": filtered_matched_words,
            "filtered_context_words": filtered_context_words,
            "filtered_relevant_tokens": filtered_relevant_tokens,
            "memories": memories,
            "math_answer": math_answer,
            "filtered_sequence": filtered_sequence,
            "attention_weights": attention_weights,
            "filtered_similarity_scores": filtered_similarity_scores,
            "enhanced_answer": enhanced_answer,
            "streamed_answer": streamed_answer,
            "quality_metrics": quality_metrics
        }
    
    def _combine_all_components_with_filters(self, question: str, math_answer: str, enhanced_answer: str, 
                                           streamed_answer: str, filtered_context_words: List, 
                                           filtered_relevant_tokens: List, filtered_sequence: List, memories: List) -> str:
        """Combine all components with filtering for the final answer"""
        question_lower = question.lower()
        
        # Use the best answer from different components
        if len(streamed_answer) > 30 and any(term in streamed_answer.lower() for term in ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network']):
            base_answer = streamed_answer
        elif len(enhanced_answer) > 30 and not enhanced_answer.startswith('['):
            base_answer = enhanced_answer
        else:
            base_answer = math_answer
        
        # Enhance with filtered relevant tokens and context
        if filtered_relevant_tokens and filtered_context_words:
            # Add relevant technical terms
            technical_terms = [word for word, _ in filtered_context_words[:5] if len(word) > 3 and word.lower() in self.filtering.technical_terms]
            if technical_terms:
                base_answer += f" This involves {', '.join(technical_terms[:3])} and related technologies."
        
        # Add filtered sequence-based enhancement
        if filtered_sequence and len(filtered_sequence) > 2:
            sequence_text = " ".join(filtered_sequence[:3])
            base_answer += f" The process includes {sequence_text} for comprehensive understanding."
        
        # Add memory-based enhancement
        if memories:
            base_answer += f" Based on previous knowledge, this technology continues to evolve."
        
        return base_answer
    
    def _assess_filtered_answer_quality(self, answer: str, question: str, metrics: Dict) -> Dict[str, Any]:
        """Assess the quality of the filtered answer"""
        word_count = len(answer.split())
        meaningful_words = len([w for w in answer.split() if len(w) > 3])
        
        # Technical terms assessment
        found_technical_terms = sum(1 for term in self.filtering.technical_terms if term in answer.lower())
        
        # Component usage assessment
        component_score = sum([
            min(1.0, metrics["matched_words"] / 10),
            min(1.0, metrics["fine_tuned_words"] / 10),
            min(1.0, metrics["relevant_tokens"] / 5),
            min(1.0, metrics["memories"] / 3),
            min(1.0, metrics["attention_weights"] / 50),
            min(1.0, metrics["similarity_scores"] / 10),
            min(1.0, metrics["sequence_length"] / 5)
        ]) / 7
        
        # Coherence assessment
        coherence_score = "Excellent" if word_count > 15 and meaningful_words > 8 and found_technical_terms > 3 else \
                         "Good" if word_count > 10 and meaningful_words > 5 and found_technical_terms > 2 else \
                         "Fair" if word_count > 5 and meaningful_words > 3 else "Needs improvement"
        
        return {
            "word_count": word_count,
            "meaningful_words": meaningful_words,
            "technical_terms": found_technical_terms,
            "coherence": coherence_score,
            "component_usage_score": component_score,
            "overall_quality": "Excellent" if component_score > 0.8 and coherence_score == "Excellent" else \
                             "Good" if component_score > 0.6 and coherence_score in ["Good", "Excellent"] else \
                             "Fair" if component_score > 0.4 else "Needs improvement"
        }
    
    def test_complete_system_with_filters(self):
        """Test the complete system with all 15 components and filtering"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING COMPLETE HASH-WAVE SYSTEM WITH FILTERS")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer, details = self.generate_complete_answer_with_filters(question)
            
            print(f"\n🎯 FINAL FILTERED ANSWER: {answer}")
            
            # Display quality metrics
            quality = details["quality_metrics"]
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {quality['word_count']}")
            print(f"  - Meaningful words: {quality['meaningful_words']}")
            print(f"  - Technical terms: {quality['technical_terms']}")
            print(f"  - Coherence: {quality['coherence']}")
            print(f"  - Component usage score: {quality['component_usage_score']:.2f}")
            print(f"  - Overall quality: {quality['overall_quality']}")
            
            # Display filtered component usage
            print(f"\n🔧 FILTERED COMPONENT USAGE:")
            print(f"  - Filtered matched words: {len(details['filtered_matched_words'])}")
            print(f"  - Filtered context words: {len(details['filtered_context_words'])}")
            print(f"  - Filtered relevant tokens: {len(details['filtered_relevant_tokens'])}")
            print(f"  - Memories: {len(details['memories'])}")
            print(f"  - Attention weights: {len(details['attention_weights'])}")
            print(f"  - Filtered similarity scores: {len(details['filtered_similarity_scores'])}")
            print(f"  - Filtered sequence length: {len(details['filtered_sequence'])}")

def main():
    """Main function to test the complete hash-wave system with filters"""
    system = CompleteHashWaveSystemWithFilters()
    system.test_complete_system_with_filters()

if __name__ == "__main__":
    main()








