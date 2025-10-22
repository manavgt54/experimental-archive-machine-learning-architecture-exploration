import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import sys
from typing import List, Dict, Tuple, Any
import random # Added for noise in dataset

# Dynamically add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(project_root)

# Assuming TokenizationVectorizationSystem handles token_to_id mapping
# and you have a way to get the vocab size.
# For this prototype, we'll load it directly from dataset_tokens_and_vectors.json
from tokenization_vectorization_system import TokenizationVectorizationSystem

# --- 1. Define the Coherence Dataset ---
class CoherenceDataset(Dataset):
    def __init__(self, data_path: str, token_to_idx: Dict[str, int]):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.token_to_idx = token_to_idx
        self.vocab_size = len(token_to_idx)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.data[idx]
        context_token_ids = item["context_token_ids"]
        next_token_id = item["next_token_id"]

        # Convert token_ids (strings like "TKN_00001") to numerical indices
        context_indices = [self.token_to_idx.get(tid, 0) for tid in context_token_ids]
        next_token_index = self.token_to_idx.get(next_token_id, 0) # Use 0 for unknown tokens

        # Optional: Add a small amount of noise to target labels for regularization
        noise_prob = 0.01 # 1% chance to replace the target token
        if random.random() < noise_prob:
            next_token_index = random.randint(1, self.vocab_size - 1) # Random non-PAD/UNK token

        # Pad context sequence to a fixed length for batching
        # max_context_length was 5 in prepare_coherence_data.py
        # If context_token_ids is shorter than 5, pad with 0s (index for unknown/padding)
        # If longer, it means prepare_coherence_data.py produced contexts > 5 (shouldn't happen with default max_context_length)
        padded_context = [0] * 5 # Fixed context length
        for i, idx_val in enumerate(context_indices):
            if i < 5: # Ensure we don't go out of bounds for padded_context
                padded_context[i] = idx_val

        return torch.tensor(padded_context, dtype=torch.long), torch.tensor(next_token_index, dtype=torch.long)

# --- 2. Define the Coherence Model (LSTM-based) ---
class CoherenceModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.5):
        super(CoherenceModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices: torch.Tensor):
        # text_indices: (batch_size, seq_len)
        embedded = self.embedding(text_indices) # (batch_size, seq_len, embedding_dim)
        embedded = self.dropout(embedded)
        
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # lstm_out: (batch_size, seq_len, hidden_dim)
        # We only care about the output from the last token in the sequence for prediction
        last_hidden = lstm_out[:, -1, :] # (batch_size, hidden_dim)

        output = self.fc(last_hidden) # (batch_size, vocab_size)
        return output

# --- 3. Training Function ---
def train_model(model: nn.Module, dataloader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module, device: torch.device):
    model.train()
    total_loss = 0
    for i, (context, next_token) in enumerate(dataloader):
        context, next_token = context.to(device), next_token.to(device)

        optimizer.zero_grad()
        output = model(context)
        loss = criterion(output, next_token) # CrossEntropyLoss expects raw scores (logits)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        if (i + 1) % 1000 == 0:
            print(f"  Batch {i+1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)

# --- Main Execution ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    coherence_data_file = os.path.join(script_dir, "coherence_training_data.json")
    tokens_vectors_file = os.path.join(project_root, "data", "dataset_tokens_and_vectors.json")
    model_save_path = os.path.join(script_dir, "coherence_model.pth")

    # Load token_to_id mapping to get vocab_size
    # We need to manually load this for the prototype's Dataset
    with open(tokens_vectors_file, 'r', encoding='utf-8') as f:
        tv_data = json.load(f)
    
    # Reconstruct token_to_idx mapping (string "TKN_XXX" to int index)
    # Ensure there's a consistent mapping. We'll use 0 for <PAD>/<UNK>
    token_to_idx = {"<PAD_UNK>": 0} # Placeholder for padding and unknown
    idx_counter = 1
    # Iterate through the TKN_ID strings which are the keys of id_to_token from tv_data
    for t_id_string in tv_data["id_to_token"].keys(): # Correctly iterates 'TKN_00000', 'TKN_00001', etc.
        if t_id_string not in token_to_idx:
            token_to_idx[t_id_string] = idx_counter
            idx_counter += 1
    
    # Also need idx_to_token for reverse mapping during generation
    idx_to_token = {v: k for k, v in token_to_idx.items()}
    # We also need the actual sub-token string for display during inference
    # This maps TKN_ID_STRING -> SUB_TOKEN_STRING
    token_id_to_subtoken_str = {t_id: tv_data["id_to_token"].get(t_id, "<UNK>") for t_id in token_to_idx if t_id != "<PAD_UNK>"}
    token_id_to_subtoken_str["<PAD_UNK>"] = "<PAD_UNK>" # Add padding token for completeness

    vocab_size = len(token_to_idx)
    print(f"Vocabulary size: {vocab_size}")

    # Hyperparameters for the model
    EMBEDDING_DIM = 128  # Can be tuned
    HIDDEN_DIM = 256     # Can be tuned
    NUM_LAYERS = 2       # Can be tuned
    DROPOUT = 0.5        # Increased from 0.5
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005 # Reduced learning rate slightly
    NUM_EPOCHS = 10     # Increased epochs to give more training time with regularization

    # Initialize dataset and dataloader
    dataset = CoherenceDataset(coherence_data_file, token_to_idx)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Initialize model, optimizer, and loss function
    model = CoherenceModel(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss() # Suitable for multi-class classification (predicting next token)

    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        epoch_loss = train_model(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Average Loss: {epoch_loss:.4f}")

    # Save the trained model
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'embedding_dim': EMBEDDING_DIM,
        'hidden_dim': HIDDEN_DIM,
        'num_layers': NUM_LAYERS,
        'dropout': DROPOUT,
        'token_to_idx': token_to_idx, # Save mapping for inference
        'idx_to_token': idx_to_token, # Save mapping for inference
        'token_id_to_subtoken_str': token_id_to_subtoken_str # Save for readability
    }, model_save_path)
    print(f"✅ Training complete. Model saved to {model_save_path}")
