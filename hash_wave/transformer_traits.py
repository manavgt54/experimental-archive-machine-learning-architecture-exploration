"""
Transformer-like traits for Hash-Wave Neural Intelligence System (HWNIS)

This module implements five key transformer behaviors on top of the existing
hash-wave system without changing the core architecture:

1. Scaled Attention - Compute attention weights for query-dataset matching
2. Multi-Head Resonance - Parallel processing with multiple attention heads
3. Contextual Layer Weighting - Re-weight outputs based on fine-tune rules
4. Token Streaming Output - Probabilistic word selection with attention weights
5. Residual/Skip Path Simulation - Combine original and fine-tuned outputs

The implementation maintains the existing word → hash → wave representation
while adding transformer-like attention mechanisms.
"""

from __future__ import annotations

import random
import math
from typing import Dict, List, Tuple, Generator, Optional
from collections import defaultdict

from .hashing import word_to_hash
from .comparison import hash_similarity, symbol_overlap
from .finetune import FINE_TUNE, CONTEXT_TRIGGERS


def scaled_attention(query_wave: List[str], dataset_waves: List[str], 
                    temperature: float = 1.0) -> List[float]:
    """
    Compute attention weights for each query word against dataset hash waves.
    
    Uses cosine similarity and wave correlation to determine importance
    for output construction, normalized like softmax.
    
    Args:
        query_wave: List of hash strings from question tokens
        dataset_waves: List of hash strings from dataset
        temperature: Controls attention sharpness (higher = more uniform)
    
    Returns:
        List of attention weights (sums to 1.0)
    """
    if not query_wave or not dataset_waves:
        return []
    
    attention_scores = []
    
    for query_hash in query_wave:
        query_scores = []
        
        for dataset_hash in dataset_waves:
            # Use existing hash similarity as base attention score
            base_similarity = hash_similarity(query_hash, dataset_hash)
            
            # Add wave correlation component (symbol overlap)
            wave_correlation = symbol_overlap(query_hash, dataset_hash)
            
            # Combine similarity and correlation with weights
            attention_score = 0.7 * base_similarity + 0.3 * wave_correlation
            
            # Apply temperature scaling
            query_scores.append(attention_score / temperature)
        
        attention_scores.append(query_scores)
    
    # Normalize using softmax-like function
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


def multi_head_resonance(query_wave: List[str], dataset_waves: List[str], 
                        heads: int = 4) -> List[float]:
    """
    Create multiple resonance heads for parallel attention processing.
    
    Each head independently computes hash-wave similarity with dataset words,
    then merges outputs using weighted averaging.
    
    Args:
        query_wave: List of hash strings from question tokens
        dataset_waves: List of hash strings from dataset
        heads: Number of attention heads (3-5 recommended)
    
    Returns:
        Merged context vector from all heads
    """
    if not query_wave or not dataset_waves:
        return []
    
    head_outputs = []
    
    # Create different attention heads with varying focus
    for head_idx in range(heads):
        # Vary temperature for each head to create diversity
        temperature = 0.5 + (head_idx * 0.3)  # 0.5, 0.8, 1.1, 1.4
        
        # Vary similarity weights for each head
        similarity_weight = 0.5 + (head_idx * 0.1)  # 0.5, 0.6, 0.7, 0.8
        correlation_weight = 1.0 - similarity_weight
        
        head_scores = []
        
        for query_hash in query_wave:
            query_scores = []
            
            for dataset_hash in dataset_waves:
                # Each head uses slightly different similarity computation
                base_similarity = hash_similarity(query_hash, dataset_hash)
                wave_correlation = symbol_overlap(query_hash, dataset_hash)
                
                # Head-specific weighting
                attention_score = (similarity_weight * base_similarity + 
                                 correlation_weight * wave_correlation)
                
                # Apply head-specific temperature
                query_scores.append(attention_score / temperature)
            
            head_scores.append(query_scores)
        
        head_outputs.append(head_scores)
    
    # Merge head outputs using weighted averaging
    merged_context = []
    num_queries = len(query_wave)
    num_dataset = len(dataset_waves)
    
    for query_idx in range(num_queries):
        query_context = []
        
        for dataset_idx in range(num_dataset):
            # Average across all heads
            head_values = [head_outputs[head_idx][query_idx][dataset_idx] 
                          for head_idx in range(heads)]
            
            # Weighted average (give more weight to middle heads)
            weights = [0.2, 0.3, 0.3, 0.2][:heads]  # Center-weighted
            weighted_sum = sum(w * v for w, v in zip(weights, head_values))
            
            query_context.append(weighted_sum)
        
        merged_context.append(query_context)
    
    return merged_context


def contextual_layer_weighting(ranked_words: List[Tuple[str, float]], 
                              question_tokens: List[str]) -> List[Tuple[str, float]]:
    """
    Re-weight Layer 2 outputs based on Layer 3 fine-tune hash rules.
    
    If hash matches AI-related rules, increase weight by 20-30%.
    Ensures weights are applied before neural streaming.
    
    Args:
        ranked_words: List of (word, score) tuples from matching
        question_tokens: Original question tokens for context
    
    Returns:
        Re-weighted list of (word, score) tuples
    """
    if not ranked_words:
        return ranked_words
    
    # Create word-to-score mapping
    score_map = dict(ranked_words)
    
    # Apply fine-tune rule boosts
    for (src, tgt), boost in FINE_TUNE.items():
        if src in score_map:
            # Boost target word if source is present
            current_score = score_map.get(tgt, 0.0)
            boost_amount = boost * 0.25  # 20-30% boost
            score_map[tgt] = current_score + boost_amount
    
    # Apply contextual triggers
    for token in question_tokens:
        if token in CONTEXT_TRIGGERS:
            for target, boost in CONTEXT_TRIGGERS[token]:
                current_score = score_map.get(target, 0.0)
                score_map[target] = current_score + boost
    
    # Apply attention-based weighting
    # Words that appear in multiple contexts get higher weights
    word_context_count = defaultdict(int)
    for token in question_tokens:
        for word, _ in ranked_words:
            if token in word or word in token:
                word_context_count[word] += 1
    
    # Boost words with higher context relevance
    for word, count in word_context_count.items():
        if word in score_map and count > 1:
            score_map[word] *= (1.0 + count * 0.1)  # 10% boost per context match
    
    # Sort by new scores
    return sorted(score_map.items(), key=lambda x: x[1], reverse=True)


def attention_weighted_token_streaming(ranked_words: List[Tuple[str, float]], 
                                     attention_weights: List[List[float]],
                                     max_tokens: int = 24,
                                     randomness: float = 0.1) -> Generator[str, None, None]:
    """
    Stream tokens with attention-weighted probabilistic selection.
    
    Each word is chosen probabilistically according to weighted attention scores.
    Includes slight variation for transformer-like decoding randomness.
    
    Args:
        ranked_words: List of (word, score) tuples
        attention_weights: Attention weights from scaled_attention
        max_tokens: Maximum number of tokens to stream
        randomness: Amount of randomness in selection (0.0-1.0)
    
    Yields:
        Selected tokens one by one
    """
    if not ranked_words or not attention_weights:
        return
    
    # Flatten attention weights for word selection
    word_attention_scores = []
    for word, base_score in ranked_words:
        # Find attention weight for this word
        attention_weight = 1.0  # Default weight
        
        # Try to find matching attention weight
        for query_weights in attention_weights:
            if query_weights:  # Non-empty weight list
                # Use average attention weight for this word
                attention_weight = sum(query_weights) / len(query_weights)
                break
        
        # Combine base score with attention weight
        combined_score = base_score * (1.0 + attention_weight)
        word_attention_scores.append((word, combined_score))
    
    # Normalize scores to probabilities
    total_score = sum(score for _, score in word_attention_scores)
    if total_score == 0:
        total_score = 1.0
    
    probabilities = [(word, score / total_score) 
                    for word, score in word_attention_scores]
    
    # Stream tokens with probabilistic selection
    tokens_streamed = 0
    while tokens_streamed < max_tokens and probabilities:
        # Add randomness to probabilities
        noisy_probs = []
        for word, prob in probabilities:
            # Add random noise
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
        
        if selected_word:
            yield selected_word.replace("-", " ")
            tokens_streamed += 1
            
            # Remove selected word to avoid repetition
            probabilities = [(w, p) for w, p in probabilities if w != selected_word]
            
            # Renormalize remaining probabilities
            if probabilities:
                total_remaining = sum(prob for _, prob in probabilities)
                if total_remaining > 0:
                    probabilities = [(w, p / total_remaining) 
                                   for w, p in probabilities]


def residual_skip_path_simulation(original_outputs: List[Tuple[str, float]], 
                                 fine_tuned_outputs: List[Tuple[str, float]],
                                 residual_weight: float = 0.3) -> List[Tuple[str, float]]:
    """
    Combine original and fine-tuned outputs to maintain base semantic meaning.
    
    Uses weighted addition to form final output sequence, preserving
    both original matched hash-wave outputs and fine-tuned Layer outputs.
    
    Args:
        original_outputs: Original matched hash-wave outputs
        fine_tuned_outputs: Fine-tuned Layer 3 outputs
        residual_weight: Weight for original outputs (0.0-1.0)
    
    Returns:
        Combined output sequence
    """
    if not original_outputs and not fine_tuned_outputs:
        return []
    
    if not original_outputs:
        return fine_tuned_outputs
    
    if not fine_tuned_outputs:
        return original_outputs
    
    # Create combined score map
    combined_scores = {}
    
    # Add original outputs with residual weight
    for word, score in original_outputs:
        combined_scores[word] = score * residual_weight
    
    # Add fine-tuned outputs with fine-tune weight
    fine_tune_weight = 1.0 - residual_weight
    for word, score in fine_tuned_outputs:
        if word in combined_scores:
            combined_scores[word] += score * fine_tune_weight
        else:
            combined_scores[word] = score * fine_tune_weight
    
    # Sort by combined scores
    return sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)


def transformer_enhanced_answer(question: str, words: List[str], 
                               hash_dataset: Dict[str, str]) -> Tuple[str, Dict]:
    """
    Generate answer using all transformer-like traits combined.
    
    This is the main function that orchestrates all five transformer traits
    to produce enhanced answers with better contextual understanding.
    
    Args:
        question: Input question string
        words: Dataset words
        hash_dataset: Word to hash mapping
    
    Returns:
        Tuple of (answer_text, processing_info)
    """
    from .tokenize import tokenize, question_to_wave
    from .matching import match_question
    
    # Step 1: Get question wave and tokens
    question_wave = question_to_wave(question, hash_dataset)
    question_tokens = tokenize(question)
    
    # Step 2: Get dataset waves (hashes)
    dataset_waves = list(hash_dataset.values())
    
    # Step 3: Apply scaled attention
    attention_weights = scaled_attention(question_wave, dataset_waves)
    
    # Step 4: Apply multi-head resonance
    resonance_weights = multi_head_resonance(question_wave, dataset_waves, heads=4)
    
    # Step 5: Get original matching results
    original_ranked = match_question(question_wave, question_tokens, hash_dataset)
    
    # Step 6: Apply contextual layer weighting
    weighted_ranked = contextual_layer_weighting(original_ranked, question_tokens)
    
    # Step 7: Apply residual/skip path simulation
    final_ranked = residual_skip_path_simulation(original_ranked, weighted_ranked, 
                                                residual_weight=0.3)
    
    # Step 8: Stream tokens with attention-weighted selection
    max_tokens = max(3, 4 * len(question_tokens))
    streamed_tokens = list(attention_weighted_token_streaming(
        final_ranked, attention_weights, max_tokens=max_tokens, randomness=0.1))
    
    # Step 9: Format final answer
    if streamed_tokens:
        # Create coherent sentences
        mid = max(2, len(streamed_tokens) // 3)
        end = max(4, 2 * len(streamed_tokens) // 3)
        
        sent_parts = [
            " ".join(streamed_tokens[:mid]).strip(),
            " ".join(streamed_tokens[mid:end]).strip(),
            " ".join(streamed_tokens[end:]).strip(),
        ]
        
        sentences = [p for p in sent_parts if p]
        if sentences:
            answer_text = ". ".join(s.capitalize() for s in sentences) + "."
        else:
            answer_text = " ".join(streamed_tokens)
    else:
        answer_text = "I need more context to provide a comprehensive answer."
    
    # Prepare processing information
    processing_info = {
        "question_wave": question_wave,
        "attention_weights": attention_weights,
        "resonance_weights": resonance_weights,
        "original_ranked": original_ranked[:10],  # Top 10 for brevity
        "weighted_ranked": weighted_ranked[:10],
        "final_ranked": final_ranked[:10],
        "streamed_tokens": streamed_tokens,
        "max_tokens": max_tokens
    }
    
    return answer_text, processing_info


def compare_transformer_vs_original(question: str, words: List[str], 
                                   hash_dataset: Dict[str, str]) -> Dict:
    """
    Compare transformer-enhanced output with original system output.
    
    Args:
        question: Input question
        words: Dataset words
        hash_dataset: Word to hash mapping
    
    Returns:
        Comparison dictionary with both outputs and metrics
    """
    from .answer import answer_question
    
    # Get original system output
    original_answer, original_wave, original_ranked = answer_question(
        question, words, hash_dataset)
    
    # Get transformer-enhanced output
    transformer_answer, processing_info = transformer_enhanced_answer(
        question, words, hash_dataset)
    
    # Calculate comparison metrics
    original_tokens = original_answer.split()
    transformer_tokens = transformer_answer.split()
    
    # Token overlap
    original_set = set(original_tokens)
    transformer_set = set(transformer_tokens)
    token_overlap = len(original_set & transformer_set) / max(len(original_set | transformer_set), 1)
    
    # Length comparison
    length_ratio = len(transformer_tokens) / max(len(original_tokens), 1)
    
    return {
        "question": question,
        "original_answer": original_answer,
        "transformer_answer": transformer_answer,
        "original_wave": original_wave,
        "transformer_processing": processing_info,
        "comparison_metrics": {
            "token_overlap": token_overlap,
            "length_ratio": length_ratio,
            "original_length": len(original_tokens),
            "transformer_length": len(transformer_tokens)
        }
    }
