import json
import numpy as np
from typing import List, Dict, Any, Set, Tuple
from tokenization_vectorization_system import TokenizationVectorizationSystem
from reasoning_system import ReasoningSystem

if __name__ == "__main__":
    print("\n--- Running Inference Test Script ---")
    # Initialize TokenizationVectorizationSystem
    tv_system = TokenizationVectorizationSystem(embedding_dim=64)
    # Attempt to load pre-processed data
    tv_system.load_processed_data("data/dataset_tokens_and_vectors.json")

    # If data wasn't loaded, print a warning (should not happen if training ran)
    if not tv_system.chains:
        print("Warning: Pre-processed token data not found or empty. Ensure training has run.")

    # Initialize ReasoningSystem
    reasoning_system = ReasoningSystem(tv_system) # Removed learning_rate
    reasoning_system.load_state("reasoning_system_state.json") # Load latest weights

    # Test Case 1: What are the consequences of Artificial Intelligence?
    print("\n--- Test Case 1: What are the consequences of Artificial Intelligence? ---")
    test_query_ai = "What are the consequences of Artificial Intelligence?"
    tokenized_query_words_ai = tv_system.handle_query(test_query_ai)
    test_query_classification_ai = reasoning_system._classify_query_tokens(tokenized_query_words_ai)
    all_chains_with_relevance_ai = reasoning_system.find_relevant_chains(test_query_ai, top_k=50)
    test_relevant_chains_ai = [chain["chain_id"] for chain in all_chains_with_relevance_ai[:5]] # Corrected extraction of chain_id
    test_generated_answer_ai = reasoning_system.generate_answer_from_chains(test_relevant_chains_ai, test_query_ai, test_query_classification_ai, max_sentences=200)
    print(f"Test Query: {test_query_ai}")
    print(f"Generated Answer: {test_generated_answer_ai}")
    print("--- End Test Case 1 ---")

    # Test Case 2: What is machine learning?
    print("\n--- Test Case 2: What is Machine Learning? ---")
    test_query_ml = "What is machine learning?"
    tokenized_query_words_ml = tv_system.handle_query(test_query_ml)
    test_query_classification_ml = reasoning_system._classify_query_tokens(tokenized_query_words_ml)
    all_chains_with_relevance_ml = reasoning_system.find_relevant_chains(test_query_ml, top_k=50)
    test_relevant_chains_ml = [chain["chain_id"] for chain in all_chains_with_relevance_ml[:5]] # Corrected extraction of chain_id
    test_generated_answer_ml = reasoning_system.generate_answer_from_chains(test_relevant_chains_ml, test_query_ml, test_query_classification_ml, max_sentences=200)
    print(f"Test Query: {test_query_ml}")
    print(f"Generated Answer: {test_generated_answer_ml}")
    print("--- End Test Case 2 ---")

    def direct_vector_lookup_answer(tv_system_local: TokenizationVectorizationSystem, reasoning_system_local: ReasoningSystem, query: str) -> str:
        print(f"\n--- Direct Vector Lookup for Query: '{query}' ---")
        query_vector = tv_system_local.combine_sub_token_vectors([tid for word_tokens in tv_system_local.tokenize_text(query) for _, tid in word_tokens])
        if not query_vector:
            return "Could not vectorize query for direct lookup."
        
        best_similarity = -1.0
        best_content = "No direct match found."
        best_chain_id = ""

        for chain_id, chain_data in tv_system_local.chains.items():
            content_vector = tv_system_local.combine_sub_token_vectors([tid for word_tokens in tv_system_local.tokenize_text(chain_data['original_content']) for _, tid in word_tokens])
            if content_vector:
                similarity = reasoning_system_local._cosine_similarity(query_vector, content_vector)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_content = chain_data['original_content']
                    best_chain_id = chain_id
        
        print(f"  Highest Direct Similarity: {best_similarity:.4f} (from Chain ID: {best_chain_id})")
        return best_content

    # Test Case 3: Direct Vector Lookup for What is Machine Learning?
    print("\n--- Test Case 3: Direct Vector Lookup: What is Machine Learning? ---")
    direct_ml_answer = direct_vector_lookup_answer(tv_system, reasoning_system, "What is machine learning?")
    print(f"Direct Lookup Answer: {direct_ml_answer}")
    print("--- End Test Case 3 ---")

    # Test Case 4: Direct Vector Lookup for Why is Deep Learning important?
    print("\n--- Test Case 4: Direct Vector Lookup: Why is Deep Learning important? ---")
    direct_dl_answer = direct_vector_lookup_answer(tv_system, reasoning_system, "Why is Deep Learning important?")
    print(f"Direct Lookup Answer: {direct_dl_answer}")
    print("--- End Test Case 4 ---")

    print("\n--- Inference Test Script Completed ---")
