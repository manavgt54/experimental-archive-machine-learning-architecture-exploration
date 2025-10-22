import torch
import torch.nn as nn
import json
import os
import sys
import re # Added for text reconstruction
from typing import List, Dict, Tuple, Any

# Dynamically add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(project_root)

from tokenization_vectorization_system import TokenizationVectorizationSystem

# Re-define CoherenceModel (needs to be the same architecture as trained)
class CoherenceModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.5):
        super(CoherenceModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices: torch.Tensor):
        embedded = self.embedding(text_indices)
        embedded = self.dropout(embedded)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        last_hidden = lstm_out[:, -1, :]
        output = self.fc(last_hidden)
        return output

# --- 3. Text Generation Function ---
def generate_text(model: nn.Module, tv_system: TokenizationVectorizationSystem, start_text: str,
                  token_to_idx: Dict[str, int], idx_to_token: Dict[int, str],
                  token_id_to_subtoken_str: Dict[str, str], max_length: int = 50, temperature: float = 0.7,
                  max_context_length: int = 5):
    
    model.eval() # Set model to evaluation mode
    generated_token_ids: List[str] = []
    
    # Tokenize the starting text using tv_system's tokenizer
    initial_tokenized_words_with_ids = tv_system.tokenize_text(start_text)
    current_flat_token_ids: List[str] = []
    for word_tokens in initial_tokenized_words_with_ids:
        for _, token_id in word_tokens:
            current_flat_token_ids.append(token_id)
            generated_token_ids.append(token_id) # Add initial tokens to generated list
    
    # If no initial tokens, return empty string
    if not current_flat_token_ids:
        return ""

    print(f"[DEBUG GEN] Initial tokenized prompt: {current_flat_token_ids}")

    with torch.no_grad():
        for step in range(max_length):
            # Get the relevant context for prediction
            context_for_prediction = current_flat_token_ids[max(0, len(current_flat_token_ids) - max_context_length):]
            
            if step == 0:
                print(f"[DEBUG GEN] Context for first prediction: {context_for_prediction}")

            # Convert context token_ids to numerical indices and pad
            context_indices = [token_to_idx.get(tid, 0) for tid in context_for_prediction]
            padded_context = [0] * max_context_length # Fixed context length
            for i, idx_val in enumerate(context_indices):
                if i < max_context_length: # Ensure we don't go out of bounds for padded_context
                    padded_context[i] = idx_val

            input_tensor = torch.tensor(padded_context, dtype=torch.long).unsqueeze(0) # Add batch dimension
            print(f"[DEBUG GEN] Input tensor to model: {input_tensor}") # NEW DEBUG

            output_logits = model(input_tensor) # (1, vocab_size)
            print(f"[DEBUG GEN] Raw output logits (first 5): {output_logits[0, :5].tolist()}") # NEW DEBUG

            # Apply temperature for sampling (creativity vs. determinism)
            probabilities = torch.softmax(output_logits / temperature, dim=-1)
            print(f"[DEBUG GEN] Probabilities (top 5): {torch.topk(probabilities, 5).values.tolist()}, Indices: {torch.topk(probabilities, 5).indices.tolist()}") # NEW DEBUG

            next_idx = torch.multinomial(probabilities, num_samples=1).item() # Sample next token index

            # Convert numerical index back to token ID string
            next_token_id = idx_to_token.get(next_idx, "<PAD_UNK>")

            if step == 0:
                print(f"[DEBUG GEN] First predicted token ID: {idx_to_token.get(next_idx, '<PAD_UNK>')}")
            
            # Define punctuation token IDs based on the actual mapping
            period_token_id = tv_system.token_to_id.get(".", "")
            qmark_token_id = tv_system.token_to_id.get("?", "")
            emark_token_id = tv_system.token_to_id.get("!", "")
            
            # Stop if a punctuation mark indicating end of sentence is predicted, or unknown token
            if next_token_id == period_token_id or next_token_id == qmark_token_id or next_token_id == emark_token_id or next_token_id == "<PAD_UNK>":
                # Ensure we don't just stop on a comma, but a true sentence ender
                if next_token_id == period_token_id or next_token_id == qmark_token_id or next_token_id == emark_token_id:
                    generated_token_ids.append(next_token_id)
                    break
                elif next_token_id == "<PAD_UNK>":
                    break


            generated_token_ids.append(next_token_id)
            current_flat_token_ids.append(next_token_id)
            
            # Break if generated too long
            if len(generated_token_ids) > max_length:
                break

    # Reconstruct text from generated token IDs into readable words and sentences
    generated_subtokens: List[str] = []
    for t_id in generated_token_ids:
        subtoken_str = token_id_to_subtoken_str.get(t_id, "")
        if subtoken_str != "<PAD_UNK>": # Filter out padding/unknown during display
            generated_subtokens.append(subtoken_str)
    
    readable_parts: List[str] = []
    
    for i, subtoken_str_raw in enumerate(generated_subtokens):
        # Retrieve the actual sub-token string (e.g., "deep", "+learning")
        actual_subtoken = subtoken_str_raw # We assume token_id_to_subtoken_str already gives us the raw string

        # Handle punctuation first as it has specific spacing rules
        if actual_subtoken in [tv_system.id_to_token.get(tv_system.token_to_id.get(".")), 
                              tv_system.id_to_token.get(tv_system.token_to_id.get("?")), 
                              tv_system.id_to_token.get(tv_system.token_to_id.get("!")), 
                              tv_system.id_to_token.get(tv_system.token_to_id.get(",")), 
                              tv_system.id_to_token.get(tv_system.token_to_id.get(";")), 
                              tv_system.id_to_token.get(tv_system.token_to_id.get(":"))]:
            # If there's a previous part, attach punctuation without space
            if readable_parts and not readable_parts[-1].endswith(' '): # Check if last part needs direct attach
                readable_parts[-1] += actual_subtoken
            else: # Otherwise, add as a new part (unlikely at start, but for robustness)
                readable_parts.append(actual_subtoken)
        elif actual_subtoken.startswith(tv_system.sub_token_delimiter): # This is a continuation sub-token (e.g., "+ing")
            # Strip the delimiter and append to the last word part without a space
            if readable_parts:
                readable_parts[-1] += actual_subtoken.lstrip(tv_system.sub_token_delimiter)
            else: # Fallback if a continuation token appears first (shouldn't happen)
                readable_parts.append(actual_subtoken)
        else: # This is the start of a new word
            if readable_parts and not readable_parts[-1].endswith(' '): # Add space if not first word and previous was not space
                readable_parts.append(' ')
            readable_parts.append(actual_subtoken)

    # Join all parts. We might have extra spaces if generated_subtokens was sparse, so clean up.
    readable_text = "".join(readable_parts).strip()
    readable_text = re.sub(r'\s+', ' ', readable_text) # Consolidate multiple spaces

    return readable_text.capitalize() # Capitalize first letter


# --- Main Execution ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    model_save_path = os.path.join(script_dir, "coherence_model.pth")

    # Initialize TokenizationVectorizationSystem to get tokenizer and punctuation tokens
    tv_system = TokenizationVectorizationSystem(embedding_dim=384) 
    tv_system.load_processed_data(os.path.join(project_root, "data", "dataset_tokens_and_vectors.json")) # Load token mappings

    # Load the saved model and its metadata
    if not os.path.exists(model_save_path):
        print(f"Error: Trained model not found at {model_save_path}. Please run train_coherence_model.py first.")
        sys.exit(1)

    checkpoint = torch.load(model_save_path, map_location=device)
    
    vocab_size = checkpoint['vocab_size']
    embedding_dim = checkpoint['embedding_dim']
    hidden_dim = checkpoint['hidden_dim']
    num_layers = checkpoint['num_layers']
    dropout = checkpoint['dropout']

    # Reconstruct token_to_idx mapping (string "TKN_XXX" to int index) from checkpoint
    token_to_idx = checkpoint['token_to_idx']
    idx_to_token = checkpoint['idx_to_token']
    token_id_to_subtoken_str = checkpoint['token_id_to_subtoken_str']

    model = CoherenceModel(vocab_size, embedding_dim, hidden_dim, num_layers, dropout).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✅ Loaded trained model from {model_save_path}")

    print("[DEBUG TOKEN MAPPING] Sample from checkpoint's token_to_idx (first 5): ", {k: token_to_idx[k] for k in list(token_to_idx.keys())[1:6]})
    print("[DEBUG TOKEN MAPPING] Sample from tv_system's token_to_id (first 5): ", {k: tv_system.token_to_id[k] for k in list(tv_system.token_to_id.keys())[:5]})

    print("\n--- Start Coherence Model Text Generation (Type 'quit' to exit) ---")
    while True:
        prompt = input("Enter a starting phrase: ")
        if prompt.lower() == 'quit':
            break
        
        # We need TokenizationVectorizationSystem's tokenizer for consistent tokenization
        # and its knowledge of punctuation tokens.
        generated_answer = generate_text(model, tv_system, prompt, 
                                          token_to_idx, idx_to_token, 
                                          token_id_to_subtoken_str, max_length=50, temperature=0.7)
        print(f"Generated: {generated_answer}\n")
