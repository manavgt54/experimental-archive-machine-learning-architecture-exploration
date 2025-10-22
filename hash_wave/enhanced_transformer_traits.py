"""
Enhanced Transformer-like Traits with Advanced NLP Libraries

This module combines the original transformer traits with advanced NLP libraries
to significantly improve answer quality and semantic understanding.

Features:
- Advanced tokenization and language analysis (NLTK)
- Named entity recognition (spaCy)
- Semantic similarity using sentence transformers
- TF-IDF based document similarity
- Coherent answer generation with proper grammar
- Multi-modal similarity matching
"""

from __future__ import annotations

import random
import math
from typing import Dict, List, Tuple, Generator, Optional
from collections import defaultdict

from .transformer_traits import (
    scaled_attention,
    multi_head_resonance,
    contextual_layer_weighting,
    attention_weighted_token_streaming,
    residual_skip_path_simulation
)
from .advanced_nlp import (
    AdvancedNLPProcessor,
    enhanced_semantic_matching,
    advanced_transformer_enhanced_answer
)
from .hashing import word_to_hash
from .comparison import hash_similarity, symbol_overlap
from .finetune import FINE_TUNE, CONTEXT_TRIGGERS


def enhanced_scaled_attention(query_wave: List[str], dataset_waves: List[str], 
                            nlp_processor: AdvancedNLPProcessor,
                            temperature: float = 1.0) -> List[float]:
    """
    Enhanced scaled attention using advanced NLP capabilities.
    
    Combines hash-based attention with semantic similarity and TF-IDF scores.
    """
    if not query_wave or not dataset_waves:
        return []
    
    attention_scores = []
    
    for query_hash in query_wave:
        query_scores = []
        
        for dataset_hash in dataset_waves:
            # Original hash similarity
            base_similarity = hash_similarity(query_hash, dataset_hash)
            wave_correlation = symbol_overlap(query_hash, dataset_hash)
            
            # Enhanced semantic similarity
            semantic_bonus = 0.0
            if nlp_processor.sentence_transformers_available:
                # Find words corresponding to hashes
                query_word = None
                dataset_word = None
                
                for word, word_hash in nlp_processor.hash_dataset.items():
                    if word_hash == query_hash:
                        query_word = word
                    if word_hash == dataset_hash:
                        dataset_word = word
                
                if query_word and dataset_word:
                    semantic_sim = nlp_processor.get_semantic_similarity(query_word, dataset_word)
                    semantic_bonus = semantic_sim * 0.3
            
            # Combined attention score
            attention_score = (0.5 * base_similarity + 
                             0.3 * wave_correlation + 
                             0.2 * semantic_bonus)
            
            # Apply temperature scaling
            query_scores.append(attention_score / temperature)
        
        attention_scores.append(query_scores)
    
    # Normalize using softmax
    normalized_weights = []
    for scores in attention_scores:
        if not scores:
            normalized_weights.append([])
            continue
            
        # Softmax normalization
        exp_scores = [math.exp(score) for score in scores]
        total_exp = sum(exp_scores)
        
        if total_exp > 0:
            normalized = [exp_score / total_exp for exp_score in exp_scores]
        else:
            normalized = [1.0 / len(scores)] * len(scores)
        
        normalized_weights.append(normalized)
    
    return normalized_weights


def enhanced_multi_head_resonance(query_wave: List[str], dataset_waves: List[str], 
                                 nlp_processor: AdvancedNLPProcessor,
                                 heads: int = 4) -> List[float]:
    """
    Enhanced multi-head resonance with semantic diversity.
    
    Each head focuses on different aspects: hash similarity, semantic similarity,
    TF-IDF similarity, and entity-based similarity.
    """
    if not query_wave or not dataset_waves:
        return []
    
    head_outputs = []
    
    # Create specialized attention heads
    for head_idx in range(heads):
        head_scores = []
        
        for query_hash in query_wave:
            query_scores = []
            
            for dataset_hash in dataset_waves:
                if head_idx == 0:
                    # Head 1: Hash-based similarity
                    similarity = hash_similarity(query_hash, dataset_hash)
                    correlation = symbol_overlap(query_hash, dataset_hash)
                    attention_score = 0.7 * similarity + 0.3 * correlation
                    
                elif head_idx == 1 and nlp_processor.sentence_transformers_available:
                    # Head 2: Semantic similarity
                    query_word = None
                    dataset_word = None
                    
                    for word, word_hash in nlp_processor.hash_dataset.items():
                        if word_hash == query_hash:
                            query_word = word
                        if word_hash == dataset_hash:
                            dataset_word = word
                    
                    if query_word and dataset_word:
                        attention_score = nlp_processor.get_semantic_similarity(query_word, dataset_word)
                    else:
                        attention_score = 0.0
                        
                elif head_idx == 2 and nlp_processor.sklearn_available:
                    # Head 3: TF-IDF similarity
                    query_word = None
                    dataset_word = None
                    
                    for word, word_hash in nlp_processor.hash_dataset.items():
                        if word_hash == query_hash:
                            query_word = word
                        if word_hash == dataset_hash:
                            dataset_word = word
                    
                    if query_word and dataset_word:
                        tfidf_scores = nlp_processor.get_tfidf_similarity(query_word, [dataset_word])
                        attention_score = tfidf_scores[0][1] if tfidf_scores else 0.0
                    else:
                        attention_score = 0.0
                        
                else:
                    # Head 4: Entity and POS-based similarity
                    query_word = None
                    dataset_word = None
                    
                    for word, word_hash in nlp_processor.hash_dataset.items():
                        if word_hash == query_hash:
                            query_word = word
                        if word_hash == dataset_hash:
                            dataset_word = word
                    
                    if query_word and dataset_word and nlp_processor.nltk_available:
                        # Check if words have similar POS tags
                        query_info = nlp_processor.enhanced_vocab.get(query_word, {})
                        dataset_info = nlp_processor.enhanced_vocab.get(dataset_word, {})
                        
                        if query_info.get('pos') == dataset_info.get('pos'):
                            attention_score = 0.8
                        else:
                            attention_score = 0.3
                    else:
                        attention_score = 0.0
                
                # Apply head-specific temperature
                temperature = 0.5 + (head_idx * 0.2)
                query_scores.append(attention_score / temperature)
            
            head_scores.append(query_scores)
        
        head_outputs.append(head_scores)
    
    # Merge head outputs with adaptive weighting
    merged_context = []
    num_queries = len(query_wave)
    num_dataset = len(dataset_waves)
    
    for query_idx in range(num_queries):
        query_context = []
        
        for dataset_idx in range(num_dataset):
            # Adaptive weighting based on head performance
            head_values = [head_outputs[head_idx][query_idx][dataset_idx] 
                          for head_idx in range(heads)]
            
            # Weight heads based on their capabilities
            weights = [0.3, 0.3, 0.2, 0.2]  # Balanced weighting
            if not nlp_processor.sentence_transformers_available:
                weights = [0.5, 0.0, 0.3, 0.2]  # Reduce semantic head weight
            if not nlp_processor.sklearn_available:
                weights = [0.4, 0.4, 0.0, 0.2]  # Reduce TF-IDF head weight
            
            weighted_sum = sum(w * v for w, v in zip(weights, head_values))
            query_context.append(weighted_sum)
        
        merged_context.append(query_context)
    
    return merged_context


def enhanced_contextual_layer_weighting(ranked_words: List[Tuple[str, float]], 
                                      question_tokens: List[str],
                                      nlp_processor: AdvancedNLPProcessor) -> List[Tuple[str, float]]:
    """
    Enhanced contextual weighting using advanced NLP analysis.
    
    Incorporates POS tagging, named entity recognition, and sentiment analysis.
    """
    if not ranked_words:
        return ranked_words
    
    # Create word-to-score mapping
    score_map = dict(ranked_words)
    
    # Apply original fine-tune rules
    for (src, tgt), boost in FINE_TUNE.items():
        if src in score_map:
            current_score = score_map.get(tgt, 0.0)
            boost_amount = boost * 0.25
            score_map[tgt] = current_score + boost_amount
    
    # Apply contextual triggers
    for token in question_tokens:
        if token in CONTEXT_TRIGGERS:
            for target, boost in CONTEXT_TRIGGERS[token]:
                current_score = score_map.get(target, 0.0)
                score_map[target] = current_score + boost
    
    # Enhanced NLP-based weighting
    if nlp_processor.nltk_available:
        # Boost technical terms based on POS analysis
        for word, score in score_map.items():
            if word in nlp_processor.enhanced_vocab:
                word_info = nlp_processor.enhanced_vocab[word]
                
                # Boost nouns and technical terms
                if word_info['pos'] in ['NN', 'NNS', 'NNP', 'NNPS']:
                    score_map[word] = score * 1.2
                
                # Boost positive sentiment words
                if word_info['sentiment'] > 0.1:
                    score_map[word] = score * 1.1
    
    # Entity-based boosting
    if nlp_processor.spacy_available:
        question_text = " ".join(question_tokens)
        entities = nlp_processor.extract_entities(question_text)
        
        for entity in entities:
            entity_text = entity['text'].lower()
            for word in score_map.keys():
                if entity_text in word or word in entity_text:
                    score_map[word] = score_map[word] * 1.3
    
    # Semantic clustering bonus
    if nlp_processor.nltk_available:
        for word, score in score_map.items():
            if word in nlp_processor.semantic_clusters:
                # Find which cluster this word belongs to
                for cluster_words in nlp_processor.semantic_clusters.values():
                    if word in cluster_words:
                        # Boost other words in the same cluster
                        for cluster_word in cluster_words:
                            if cluster_word in score_map and cluster_word != word:
                                score_map[cluster_word] = score_map[cluster_word] * 1.05
                        break
    
    # Sort by new scores
    return sorted(score_map.items(), key=lambda x: x[1], reverse=True)


def enhanced_attention_weighted_token_streaming(ranked_words: List[Tuple[str, float]], 
                                              attention_weights: List[List[float]],
                                              nlp_processor: AdvancedNLPProcessor,
                                              max_tokens: int = 24,
                                              randomness: float = 0.1) -> Generator[str, None, None]:
    """
    Enhanced token streaming with advanced NLP-based selection.
    
    Uses semantic coherence and grammar rules for better token selection.
    """
    if not ranked_words or not attention_weights:
        return
    
    # Enhanced word selection with semantic coherence
    word_attention_scores = []
    
    # Filter out common words that don't add meaning
    stop_words = {'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 's', 'its', 'that', 'this', 'these', 'those'}
    
    for word, base_score in ranked_words:
        # Skip stop words and very short words
        if word.lower() in stop_words or len(word) < 3:
            continue
            
        # Find attention weight for this word
        attention_weight = 1.0
        
        for query_weights in attention_weights:
            if query_weights:
                attention_weight = sum(query_weights) / len(query_weights)
                break
        
        # Enhanced scoring with NLP features
        enhanced_score = base_score * (1.0 + attention_weight)
        
        # Add semantic coherence bonus
        if nlp_processor.nltk_available and word in nlp_processor.enhanced_vocab:
            word_info = nlp_processor.enhanced_vocab[word]
            
            # Boost coherent words
            if word_info['pos'] in ['NN', 'NNS']:  # Nouns
                enhanced_score *= 1.2
            elif word_info['pos'] in ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']:  # Verbs
                enhanced_score *= 1.1
            elif word_info['pos'] in ['JJ', 'JJR', 'JJS']:  # Adjectives
                enhanced_score *= 1.05
        
        word_attention_scores.append((word, enhanced_score))
    
    # Normalize scores to probabilities
    total_score = sum(score for _, score in word_attention_scores)
    if total_score == 0:
        total_score = 1.0
    
    probabilities = [(word, score / total_score) 
                    for word, score in word_attention_scores]
    
    # Stream tokens with enhanced selection
    tokens_streamed = 0
    selected_words = set()
    
    while tokens_streamed < max_tokens and probabilities:
        # Add randomness to probabilities
        noisy_probs = []
        for word, prob in probabilities:
            noise = random.uniform(-randomness, randomness) * prob
            noisy_prob = max(0.0, prob + noise)
            noisy_probs.append((word, noisy_prob))
        
        # Renormalize after adding noise
        total_noisy = sum(prob for _, prob in noisy_probs)
        if total_noisy > 0:
            noisy_probs = [(word, prob / total_noisy) 
                          for word, prob in noisy_probs]
        
        # Select token based on weighted random choice
        rand_val = random.random()
        cumulative = 0.0
        
        selected_word = None
        for word, prob in noisy_probs:
            cumulative += prob
            if rand_val <= cumulative:
                selected_word = word
                break
        
        if selected_word and selected_word not in selected_words:
            # Format word for output
            formatted_word = selected_word.replace("-", " ")
            yield formatted_word
            tokens_streamed += 1
            selected_words.add(selected_word)
            
            # Remove selected word to avoid repetition
            probabilities = [(w, p) for w, p in probabilities if w != selected_word]
            
            # Renormalize remaining probabilities
            if probabilities:
                total_remaining = sum(prob for _, prob in probabilities)
                if total_remaining > 0:
                    probabilities = [(w, p / total_remaining) 
                                   for w, p in probabilities]


def enhanced_transformer_answer(question: str, words: List[str], 
                              hash_dataset: Dict[str, str]) -> Tuple[str, Dict]:
    """
    Generate enhanced answer using all advanced transformer traits and NLP capabilities.
    
    This is the main function that orchestrates all enhanced transformer traits
    with advanced NLP processing for superior answer quality.
    """
    from .tokenize import tokenize, question_to_wave
    from .matching import match_question
    
    # Initialize advanced NLP processor
    nlp_processor = AdvancedNLPProcessor(hash_dataset)
    
    # Step 1: Get question wave and tokens
    question_wave = question_to_wave(question, hash_dataset)
    question_tokens = tokenize(question)
    
    # Step 2: Get dataset waves (hashes)
    dataset_waves = list(hash_dataset.values())
    
    # Step 3: Apply enhanced scaled attention
    attention_weights = enhanced_scaled_attention(question_wave, dataset_waves, nlp_processor)
    
    # Step 4: Apply enhanced multi-head resonance
    resonance_weights = enhanced_multi_head_resonance(question_wave, dataset_waves, nlp_processor, heads=4)
    
    # Step 5: Get original matching results
    original_ranked = match_question(question_wave, question_tokens, hash_dataset)
    
    # Step 6: Apply enhanced contextual layer weighting
    weighted_ranked = enhanced_contextual_layer_weighting(original_ranked, question_tokens, nlp_processor)
    
    # Step 7: Apply residual/skip path simulation
    final_ranked = residual_skip_path_simulation(original_ranked, weighted_ranked, residual_weight=0.3)
    
    # Step 8: Stream tokens with enhanced attention-weighted selection
    max_tokens = max(3, 4 * len(question_tokens))
    streamed_tokens = list(enhanced_attention_weighted_token_streaming(
        final_ranked, attention_weights, nlp_processor, max_tokens=max_tokens, randomness=0.1))
    
    # Step 9: Generate coherent answer using advanced NLP
    if streamed_tokens:
        # Use advanced NLP for coherent answer generation
        answer = nlp_processor.generate_coherent_answer(question, streamed_tokens)
    else:
        answer = "I need more context to provide a comprehensive answer."
    
    # Step 10: Extract entities and analyze question
    entities = nlp_processor.extract_entities(question)
    question_analysis = nlp_processor.advanced_tokenize(question)
    
    # Prepare enhanced processing information
    processing_info = {
        "question_wave": question_wave,
        "attention_weights": attention_weights,
        "resonance_weights": resonance_weights,
        "original_ranked": original_ranked[:10],
        "weighted_ranked": weighted_ranked[:10],
        "final_ranked": final_ranked[:10],
        "streamed_tokens": streamed_tokens,
        "max_tokens": max_tokens,
        "entities": entities,
        "question_analysis": question_analysis,
        "nlp_capabilities": {
            "nltk_available": nlp_processor.nltk_available,
            "spacy_available": nlp_processor.spacy_available,
            "sentence_transformers_available": nlp_processor.sentence_transformers_available,
            "sklearn_available": nlp_processor.sklearn_available
        }
    }
    
    return answer, processing_info


def compare_enhanced_vs_original(question: str, words: List[str], 
                               hash_dataset: Dict[str, str]) -> Dict:
    """
    Compare enhanced transformer output with original system output.
    
    Shows the significant improvements achieved with advanced NLP libraries.
    """
    from .answer import answer_question
    
    # Get original system output
    original_answer, original_wave, original_ranked = answer_question(
        question, words, hash_dataset)
    
    # Get enhanced transformer output
    enhanced_answer, processing_info = enhanced_transformer_answer(
        question, words, hash_dataset)
    
    # Calculate comparison metrics
    original_tokens = original_answer.split()
    enhanced_tokens = enhanced_answer.split()
    
    # Token overlap
    original_set = set(original_tokens)
    enhanced_set = set(enhanced_tokens)
    token_overlap = len(original_set & enhanced_set) / max(len(original_set | enhanced_set), 1)
    
    # Length comparison
    length_ratio = len(enhanced_tokens) / max(len(original_tokens), 1)
    
    # Quality metrics
    quality_metrics = {
        "coherence_score": len(enhanced_tokens) / max(len(original_tokens), 1),
        "entity_extraction": len(processing_info.get("entities", [])),
        "nlp_features_used": sum(processing_info["nlp_capabilities"].values()),
        "semantic_richness": len(processing_info.get("question_analysis", []))
    }
    
    return {
        "question": question,
        "original_answer": original_answer,
        "enhanced_answer": enhanced_answer,
        "original_wave": original_wave,
        "enhanced_processing": processing_info,
        "comparison_metrics": {
            "token_overlap": token_overlap,
            "length_ratio": length_ratio,
            "original_length": len(original_tokens),
            "enhanced_length": len(enhanced_tokens)
        },
        "quality_metrics": quality_metrics
    }
