import json
import os
import sys
import contextlib # New import
import io         # New import
from typing import List, Dict, Any

# Dynamically add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '.') # Project root is current directory
sys.path.append(project_root)

from tokenization_vectorization_system import TokenizationVectorizationSystem
from reasoning_system import ReasoningSystem

# Define a context manager to suppress stdout
@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as fnull:
        old_stdout = sys.stdout
        sys.stdout = fnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

if __name__ == "__main__":
    print("\n--- Running Mixed Queries Test Script ---")
    
    # Initialize TokenizationVectorizationSystem
    tv_system = TokenizationVectorizationSystem(embedding_dim=384)
    tv_system.load_processed_data("data/dataset_tokens_and_vectors.json")

    if not tv_system.chains:
        print("Error: Pre-processed token data not found or empty. Ensure training has run.")
        exit()
    if not tv_system.raw_dataset:
        print("Error: Raw dataset not loaded in TokenizationVectorizationSystem. Please ensure tv_system.process_dataset was called during training.")
        exit()

    # Initialize ReasoningSystem
    reasoning_system = ReasoningSystem(tv_system)
    reasoning_system.load_state("reasoning_system_state.json")

    # Define a single mixed-concept, mixed-axis question for focused testing
    test_questions = [
        "How does machine learning work and why is it important?",
    ]

    for i, query in enumerate(test_questions):
        print(f"\n--- Question {i+1} ---")
        print(f"Q: {query}")
        
        # Process the query with suppressed stdout
        with suppress_stdout():
            tokenized_query_words = tv_system.handle_query(query)
            query_classification = reasoning_system._classify_query_tokens(tokenized_query_words)

            candidates = reasoning_system.find_relevant_chains(query, top_k=10)
            final_answer = reasoning_system.generate_answer_from_chains(candidates, query, query_classification)
        
        print(f"A: {final_answer}")

    print("\n--- Mixed Queries Test Script Completed ---")
