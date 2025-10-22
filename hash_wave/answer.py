from __future__ import annotations

from typing import Dict, List, Tuple

from .dataset import build_ai_dataset, build_essay_tokens
from .hashing import build_hash_dataset
from .tokenize import tokenize, question_to_wave
from .matching import match_question
from .finetune import apply_fine_tuning, apply_context_boosts
from .streaming import neural_streaming, stream_tokens, stream_symbol_hashes, enhanced_neural_streaming
from .mathematical_processing import mathematical_answer_question, MathematicalProcessor
from .sequence import build_bigram, sequence_stream
from .comparison import compare_question_answer, find_best_matches
from .memory import HashMemory
from .grammar import GrammarSupport
from .pattern_matching import PatternMatcher
from .sequential import SequentialTokenProcessor
from .neural_streaming import NeuralTokenStreamer


def build_system(dataset_size: int = 500) -> tuple[list[str], dict[str, str]]:
	words = build_ai_dataset(size=dataset_size)
	hash_ds = build_hash_dataset(words)
	return words, hash_ds


def build_essay_bigram() -> tuple[list[str], dict[str, dict[str, int]]]:
	essay_tokens = build_essay_tokens()
	graph = build_bigram(essay_tokens)
	return essay_tokens, graph


def compute_token_limit(question_tokens: List[str]) -> int:
	return max(3, 4 * len(question_tokens))


def answer_question(question: str, words: List[str], hash_dataset: dict[str, str]) -> Tuple[str, List[str], list[tuple[str, float]]]:
	wave = question_to_wave(question, hash_dataset)
	tokens = tokenize(question)
	ranked = match_question(wave, tokens, hash_dataset)
	ranked_ctx = apply_context_boosts(ranked, tokens)
	ranked_ft = apply_fine_tuning(ranked_ctx)
	limit = compute_token_limit(tokens)
	answer = neural_streaming(ranked_ft, max_tokens=limit)
	return answer, wave, ranked_ft[:limit]


def enhanced_answer_question(question: str, words: List[str], hash_dataset: dict[str, str]) -> Tuple[str, List[str], list[tuple[str, float]]]:
	"""
	Enhanced version of answer_question that uses NLP improvements.
	Uses the same logic as the original but with better word filtering.
	"""
	wave = question_to_wave(question, hash_dataset)
	tokens = tokenize(question)
	ranked = match_question(wave, tokens, hash_dataset)
	ranked_ctx = apply_context_boosts(ranked, tokens)
	ranked_ft = apply_fine_tuning(ranked_ctx)
	limit = compute_token_limit(tokens)
	# Use enhanced neural streaming instead of original
	answer = enhanced_neural_streaming(ranked_ft, max_tokens=limit)
	return answer, wave, ranked_ft[:limit]


def mathematical_enhanced_answer(question: str, words: List[str], hash_dataset: dict[str, str]) -> Tuple[str, Dict[str, Any]]:
	"""
	Mathematical enhanced answer that converts questions to equations and generates
	coherent answers through mathematical operations and calculations.
	"""
	# Use mathematical processing to generate answer
	answer, analysis = mathematical_answer_question(question, words, hash_dataset)
	
	return answer, analysis


def thorough_mathematical_processing(question: str, words: List[str], hash_dataset: dict[str, str]) -> Dict[str, Any]:
	"""
	Thorough mathematical processing that processes ALL calculations,
	compares hashes to find most relevant words for each word,
	and processes word by word slowly.
	"""
	from .mathematical_processing import MathematicalProcessor
	
	processor = MathematicalProcessor(hash_dataset)
	results = processor.process_all_calculations(question)
	
	return results


def stream_answer(question: str, words: List[str], hash_dataset: dict[str, str], symbols: bool = False):
	wave = question_to_wave(question, hash_dataset)
	tokens = tokenize(question)
	ranked = match_question(wave, tokens, hash_dataset)
	ranked_ctx = apply_context_boosts(ranked, tokens)
	ranked_ft = apply_fine_tuning(ranked_ctx)
	limit = compute_token_limit(tokens)
	if symbols:
		for tok in stream_symbol_hashes(ranked_ft, hash_dataset, limit=limit):
			yield tok
	else:
		for tok in stream_tokens(ranked_ft, limit=limit):
			yield tok


def stream_sequenced_hashes(question: str, words: List[str], hash_dataset: dict[str, str]) -> str:
	essay_tokens, graph = build_essay_bigram()
	wave = question_to_wave(question, hash_dataset)
	tokens = tokenize(question)
	ranked = match_question(wave, tokens, hash_dataset)
	ranked_ctx = apply_context_boosts(ranked, tokens)
	ranked_ft = apply_fine_tuning(ranked_ctx)
	limit = compute_token_limit(tokens)
	seed_words = [w for w, _ in ranked_ft[:max(1, min(5, limit // 4))]]
	if not seed_words:
		return ""
	seq_words = sequence_stream(seed_words, graph, limit=limit)
	seq_hashes = [hash_dataset.get(w, "") for w in seq_words]
	seq_hashes = [h for h in seq_hashes if h and len(h) >= 3]
	return " ".join(seq_hashes)


def stream_sequenced_words(question: str, words: List[str], hash_dataset: dict[str, str]) -> str:
	essay_tokens, graph = build_essay_bigram()
	wave = question_to_wave(question, hash_dataset)
	tokens = tokenize(question)
	ranked = match_question(wave, tokens, hash_dataset)
	ranked_ctx = apply_context_boosts(ranked, tokens)
	ranked_ft = apply_fine_tuning(ranked_ctx)
	limit = compute_token_limit(tokens)
	seed_words = [w for w, _ in ranked_ft[:max(1, min(5, limit // 4))]]
	if not seed_words:
		return ""
	seq_words = sequence_stream(seed_words, graph, limit=limit)
	return " ".join(seq_words)


def compare_question_answer_hashes(question: str, words: List[str], hash_dataset: dict[str, str]) -> Dict[str, any]:
	"""Compare question hashes with answer hashes and return detailed comparison."""
	# Get question wave
	question_wave = question_to_wave(question, hash_dataset)
	
	# Generate answer sequence
	answer_text = stream_sequenced_words(question, words, hash_dataset)
	answer_tokens = tokenize(answer_text)
	answer_hashes = [hash_dataset.get(token, "") for token in answer_tokens]
	answer_hashes = [h for h in answer_hashes if h]  # Filter out empty hashes
	
	# Compare hashes
	comparison_metrics = compare_question_answer(question_wave, answer_hashes)
	best_matches = find_best_matches(question_wave, answer_hashes)
	
	return {
		"question_hashes": question_wave,
		"answer_hashes": answer_hashes,
		"metrics": comparison_metrics,
		"best_matches": best_matches,
		"answer_text": answer_text
	}


def stream_with_memory(question: str, words: List[str], hash_dataset: dict[str, str], 
					  memory: HashMemory, use_memory: bool = True) -> str:
	"""Generate answer with optional memory enhancement."""
	# Get question wave
	question_wave = question_to_wave(question, hash_dataset)
	
	# Generate base answer
	answer_text = stream_sequenced_words(question, words, hash_dataset)
	answer_tokens = tokenize(answer_text)
	answer_hashes = [hash_dataset.get(token, "") for token in answer_tokens]
	answer_hashes = [h for h in answer_hashes if h]
	
	# Store this interaction in memory
	comparison_metrics = compare_question_answer(question_wave, answer_hashes)
	memory.add_memory(question, question_wave, answer_text, answer_hashes, comparison_metrics)
	
	# If using memory, enhance with relevant past answers
	if use_memory:
		enhanced_hashes = memory.get_enhanced_answer_hashes(question_wave, answer_hashes)
		# Convert enhanced hashes back to words (if possible)
		enhanced_words = []
		for h in enhanced_hashes:
			# Find word that produces this hash
			for word, word_hash in hash_dataset.items():
				if word_hash == h:
					enhanced_words.append(word)
					break
		
		if enhanced_words:
			# Create enhanced answer by combining original and memory words
			enhanced_text = " ".join(enhanced_words[:len(answer_tokens) * 2])  # Limit length
			return enhanced_text
	
	return answer_text


def stream_grammar_enhanced(question: str, words: List[str], hash_dataset: dict[str, str], 
						   memory: HashMemory) -> str:
	"""Generate grammar-enhanced coherent answers using pattern matching."""
	# Initialize grammar and pattern matching
	grammar_support = GrammarSupport(hash_dataset)
	essay_tokens = build_essay_tokens()
	pattern_matcher = PatternMatcher(essay_tokens)
	
	# Get question tokens
	question_tokens = tokenize(question)
	question_wave = question_to_wave(question, hash_dataset)
	
	# Get relevant essay tokens based on topic matching
	relevant_tokens = pattern_matcher.get_relevant_essay_tokens(question_tokens, top_n=15)
	
	# Get contextual boosts
	contextual_boosts = pattern_matcher.get_contextual_boost(question_tokens)
	
	# Generate base answer using relevant tokens
	if relevant_tokens:
		# Use relevant tokens as seed for better coherence
		essay_tokens, graph = build_essay_bigram()
		# Override with relevant tokens for better topic alignment
		enhanced_graph = build_bigram(relevant_tokens)
		seq_words = sequence_stream(relevant_tokens[:5], enhanced_graph, limit=12)
	else:
		# Fallback to original method
		seq_words = stream_sequenced_words(question, words, hash_dataset).split()
	
	# Enhance with grammar structure
	enhanced_tokens = grammar_support.enhance_answer_structure(seq_words, question_tokens)
	
	# Get supporting grammar hashes
	supporting_hashes = grammar_support.get_supporting_hashes(question_tokens, enhanced_tokens)
	
	# Convert to hashes and store in memory
	enhanced_hashes = [hash_dataset.get(token, "") for token in enhanced_tokens]
	enhanced_hashes = [h for h in enhanced_hashes if h]
	enhanced_hashes.extend(supporting_hashes)
	
	# Store enhanced interaction
	comparison_metrics = compare_question_answer(question_wave, enhanced_hashes)
	memory.add_memory(question, question_wave, " ".join(enhanced_tokens), enhanced_hashes, comparison_metrics)
	
	return " ".join(enhanced_tokens)


def stream_neural_aware(question: str, words: List[str], hash_dataset: dict[str, str], 
					   memory: HashMemory, show_processing: bool = True) -> str:
	"""Stream tokens with neural awareness and sequential processing."""
	# Initialize neural streamer
	essay_tokens = build_essay_tokens()
	neural_streamer = NeuralTokenStreamer(hash_dataset, essay_tokens)
	
	# Stream with awareness
	answer = neural_streamer.stream_with_awareness(question, words, memory, show_processing)
	
	return answer


def get_sequential_awareness(question: str, words: List[str], hash_dataset: dict[str, str]) -> Dict:
	"""Get detailed sequential awareness analysis."""
	# Initialize processors
	essay_tokens = build_essay_tokens()
	sequential_processor = SequentialTokenProcessor(hash_dataset)
	pattern_matcher = PatternMatcher(essay_tokens)
	
	# Get question and answer tokens
	question_tokens = [t.lower() for t in question.split()]
	relevant_tokens = pattern_matcher.get_relevant_essay_tokens(question_tokens, top_n=15)
	
	# Generate base answer
	base_answer = " ".join(relevant_tokens[:10]) if relevant_tokens else "neural networks are important"
	answer_tokens = base_answer.split()
	
	# Get sequential comparisons
	comparisons = sequential_processor.compare_sequential_tokens(question_tokens, answer_tokens)
	awareness_scores = sequential_processor.get_awareness_score(question_tokens, answer_tokens)
	
	return {
		"question_tokens": question_tokens,
		"answer_tokens": answer_tokens,
		"sequential_comparisons": comparisons,
		"awareness_scores": awareness_scores,
		"relevant_tokens": relevant_tokens
	}


def get_memory_insights(question: str, words: List[str], hash_dataset: dict[str, str], 
					   memory: HashMemory) -> Dict[str, any]:
	"""Get insights about relevant memories for a question."""
	question_wave = question_to_wave(question, hash_dataset)
	relevant_memories = memory.search_relevant_memories(question_wave)
	
	# Calculate match quality metrics
	total_perfect_matches = sum(rm.get("perfect_matches", 0) for rm in relevant_memories)
	total_structural_matches = sum(rm.get("structural_matches", 0) for rm in relevant_memories)
	avg_similarity = sum(rm["similarity"] for rm in relevant_memories) / len(relevant_memories) if relevant_memories else 0.0
	
	return {
		"question": question,
		"question_hashes": question_wave,
		"relevant_memories": relevant_memories,
		"memory_stats": memory.get_memory_stats(),
		"enhanced_hashes": memory.get_enhanced_answer_hashes(question_wave, []),
		"match_quality": {
			"total_perfect_matches": total_perfect_matches,
			"total_structural_matches": total_structural_matches,
			"avg_similarity": avg_similarity,
			"high_confidence_matches": len([rm for rm in relevant_memories if rm["similarity"] >= 0.9])
		}
	}


def vector_enhanced_answer(question: str, words: List[str], hash_dataset: Dict[str, str], 
                         embedding_dim: int = 128) -> Tuple[str, Dict[str, Any]]:
    """
    Enhanced answer generation using vector embeddings and mathematical processing.
    Creates unique relationships between all words/tokens.
    """
    print(f"🔮 VECTOR ENHANCED ANSWER GENERATION")
    print(f"📊 Embedding Dimension: {embedding_dim}")
    print(f"📚 Dataset Size: {len(hash_dataset)} words")
    
    # Create enhanced processor with vector embeddings
    processor = MathematicalProcessor(hash_dataset, embedding_dim)
    
    # Generate mathematical answer with vector enhancement
    answer = processor.generate_mathematical_answer(question)
    
    # Get vector system statistics
    vector_stats = processor.get_vector_system_stats()
    
    # Get detailed analysis
    analysis = processor.get_equation_analysis(question)
    
    # Add vector information to analysis
    analysis['vector_embeddings'] = {
        'embedding_dimension': embedding_dim,
        'total_words': len(processor.word_embeddings),
        'relationship_stats': vector_stats
    }
    
    return answer, analysis


def find_word_relationships(word: str, words: List[str], hash_dataset: Dict[str, str], 
                          top_k: int = 10, similarity_type: str = 'combined') -> List[Tuple[str, float]]:
    """
    Find the most related words to a given word using vector embeddings.
    
    Args:
        word: The word to find relationships for
        words: List of all words in dataset
        hash_dataset: The hash dataset
        top_k: Number of top related words to return
        similarity_type: Type of similarity to use
        
    Returns:
        List of tuples (word, similarity_score) sorted by similarity
    """
    processor = MathematicalProcessor(hash_dataset, embedding_dim=64, load_from_file=True)
    return processor.find_most_related_words(word, top_k, similarity_type)


def get_semantic_clusters(words: List[str], hash_dataset: Dict[str, str], 
                         min_similarity: float = 0.7) -> Dict[str, List[str]]:
    """
    Find semantic clusters of related words using vector embeddings.
    
    Args:
        words: List of all words in dataset
        hash_dataset: The hash dataset
        min_similarity: Minimum similarity threshold for clustering
        
    Returns:
        Dictionary mapping cluster representatives to cluster members
    """
    processor = MathematicalProcessor(hash_dataset)
    return processor.find_semantic_clusters(min_similarity)


def analyze_word_relationship(word1: str, word2: str, words: List[str], 
                            hash_dataset: Dict[str, str]) -> Dict[str, Any]:
    """
    Get detailed relationship analysis between two words.
    
    Args:
        word1: First word
        word2: Second word
        words: List of all words in dataset
        hash_dataset: The hash dataset
        
    Returns:
        Detailed relationship analysis
    """
    processor = MathematicalProcessor(hash_dataset)
    return processor.get_relationship_analysis(word1, word2)


def get_vector_system_stats(words: List[str], hash_dataset: Dict[str, str]) -> Dict[str, Any]:
    """
    Get comprehensive vector system statistics.
    
    Args:
        words: List of all words in dataset
        hash_dataset: The hash dataset
        
    Returns:
        Dictionary containing system statistics
    """
    processor = MathematicalProcessor(hash_dataset)
    return processor.get_vector_system_stats()


def enhanced_mathematical_processing_with_vectors(question: str, words: List[str], 
                                                hash_dataset: Dict[str, str]) -> Dict[str, Any]:
    """
    Enhanced mathematical processing with vector embeddings integration.
    Combines mathematical processing with vector relationship analysis.
    """
    print(f"🧮 ENHANCED MATHEMATICAL PROCESSING WITH VECTORS")
    print(f"❓ Question: {question}")
    print("="*70)
    
    # Create enhanced processor
    processor = MathematicalProcessor(hash_dataset, embedding_dim=128)
    
    # Get mathematical analysis
    math_analysis = processor.process_all_calculations(question)
    
    # Get vector system stats
    vector_stats = processor.get_vector_system_stats()
    
    # Find semantic clusters
    clusters = processor.find_semantic_clusters(min_similarity=0.6)
    
    # Enhanced answer generation
    answer = processor.generate_mathematical_answer(question)
    
    return {
        "question": question,
        "mathematical_analysis": math_analysis,
        "vector_system_stats": vector_stats,
        "semantic_clusters": clusters,
        "final_answer": answer,
        "enhanced_features": {
            "vector_embeddings": True,
            "word_relationships": True,
            "semantic_clustering": True,
            "mathematical_processing": True
        }
    }
