import json
import os
import sys
from typing import List, Dict, Tuple, Any

# Dynamically add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..')) # Go up one level to the main project root
sys.path.append(project_root)

from tokenization_vectorization_system import TokenizationVectorizationSystem

def prepare_coherence_dataset(
    raw_dataset_path: str,
    output_path: str,
    tv_system: TokenizationVectorizationSystem,
    max_context_length: int = 5
):
    print(f"Loading raw dataset from {raw_dataset_path}...")
    with open(raw_dataset_path, 'r', encoding='utf-8') as f:
        raw_dataset = json.load(f)

    coherence_data: List[Dict[str, Any]] = []

    # Helper to recursively extract text content
    def extract_text_content(data):
        texts = []
        if isinstance(data, dict):
            for key, value in data.items():
                if key in ["description", "content"] and isinstance(value, str):
                    texts.append(value)
                elif isinstance(value, (dict, list)):
                    texts.extend(extract_text_content(value))
        elif isinstance(data, list):
            for item in data:
                texts.extend(extract_text_content(item))
        return texts

    all_raw_texts = extract_text_content(raw_dataset)
    print(f"Extracted {len(all_raw_texts)} text snippets.")

    # Process each text snippet into (context, next_token_id) pairs
    for text in all_raw_texts:
        # Use the tokenizer from tv_system to get sub-tokens and their IDs
        # tv_system.tokenize_text returns List[List[Tuple[str, str]]]
        # We need to convert it to a flat list of token IDs
        tokenized_words_with_ids = tv_system.tokenize_text(text)
        flat_token_ids: List[str] = []
        for word_tokens in tokenized_words_with_ids:
            for _, token_id in word_tokens:
                flat_token_ids.append(token_id)
        
        if not flat_token_ids: continue

        # Generate (context, next_token_id) pairs
        for i in range(len(flat_token_ids)):
            context = flat_token_ids[max(0, i - max_context_length):i] # Context up to current token
            next_token_id = flat_token_ids[i]
            coherence_data.append({
                "context_token_ids": context,
                "next_token_id": next_token_id
            })

    print(f"Generated {len(coherence_data)} contextual token pairs.")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(coherence_data, f, indent=2)
    print(f"✅ Saved contextual coherence data to {output_path}.")

if __name__ == "__main__":
    # Initialize TokenizationVectorizationSystem to get the tokenizer
    # We don't need chain data or embeddings initialized yet for just tokenization
    tv_system = TokenizationVectorizationSystem(embedding_dim=384) 

    # Paths
    raw_data_file = os.path.join(project_root, "data", "manual_quality_dataset.json")
    output_data_file = os.path.join(script_dir, "coherence_training_data.json")

    prepare_coherence_dataset(raw_data_file, output_data_file, tv_system)
