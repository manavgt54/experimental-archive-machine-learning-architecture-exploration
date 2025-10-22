import torch
import torch.nn as nn
import json
from torch.utils.data import Dataset, DataLoader
import random
from transformers import BertModel, BertTokenizer

# Hyperparameters
EMBEDDING_DIM = 768 # BERT-base-uncased embedding dimension
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 0.00005 # Adjusted for BERT fine-tuning
NUM_EPOCHS = 20
BATCH_SIZE = 16 # Reduced batch size due to BERT memory requirements
SEQUENCE_LENGTH = 5 # Context window for prediction

MODEL_SAVE_PATH = 'NEW NEURALS EXP/word_coherence_model_bert.pth' # New model save path
VOCAB_SAVE_PATH = 'NEW NEURALS EXP/word_vocab_bert.json' # New vocab save path
BERT_MODEL_NAME = 'bert-base-uncased'

class WordCoherenceDataset(Dataset):
    def __init__(self, data_path, tokenizer, word_to_idx, sequence_length):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.word_to_idx = word_to_idx
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        context_words = entry["context_words"]
        next_word = entry["next_word"]

        # Tokenize context words using BERT tokenizer
        # We will get BERT's sub-token IDs for each word in the context
        # For each word, we'll take the first sub-token ID as its representation for simplicity for now
        # In a more advanced setup, we might average sub-token embeddings or use [CLS] token output.
        context_token_ids = []
        for word in context_words:
            # Encode the word, add [CLS] and [SEP] tokens
            encoded_word = self.tokenizer.encode(word, add_special_tokens=True, truncation=True, max_length=self.tokenizer.model_max_length)
            if len(encoded_word) > 1: # Skip [CLS] if word is just a special token
                # Use the first actual word token (after [CLS]) for simplicity
                context_token_ids.append(encoded_word[1]) 
            else: # Fallback for special tokens or very short words
                context_token_ids.append(self.tokenizer.unk_token_id)

        # Pad or truncate context words to SEQUENCE_LENGTH (BERT token IDs)
        if len(context_token_ids) < self.sequence_length:
            padded_context = [self.tokenizer.pad_token_id] * (self.sequence_length - len(context_token_ids)) + \
                             context_token_ids
        else:
            padded_context = context_token_ids[-self.sequence_length:]
        
        context_tensor = torch.tensor(padded_context, dtype=torch.long)
        
        # Create attention mask: 1 for actual tokens, 0 for padding tokens
        attention_mask = (context_tensor != self.tokenizer.pad_token_id).long()

        next_word_idx = self.word_to_idx.get(next_word, self.word_to_idx['<UNK>'])
        next_word_tensor = torch.tensor(next_word_idx, dtype=torch.long)

        return context_tensor, attention_mask, next_word_tensor

class WordCoherenceModel(nn.Module):
    def __init__(self, vocab_size, hidden_dim, num_layers, dropout, bert_model_name):
        super(WordCoherenceModel, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name) # BERT for embeddings
        # Freeze BERT layers for now to avoid extensive fine-tuning and resource usage
        # If we unfreeze, LEARNING_RATE should be very small.
        for param in self.bert.parameters():
            param.requires_grad = False
        
        self.lstm = nn.LSTM(EMBEDDING_DIM, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, attention_mask):
        # x here are BERT input IDs
        # Get embeddings from BERT. output.last_hidden_state has shape (batch_size, sequence_length, hidden_size)
        with torch.no_grad(): # Ensure BERT parameters are not updated if frozen
            bert_output = self.bert(x, attention_mask=attention_mask)
        embedded = bert_output.last_hidden_state
        
        lstm_out, _ = self.lstm(embedded)
        # Take the output of the last time step
        out = self.fc(lstm_out[:, -1, :])
        return out

def build_vocabulary(data_path):
    all_words = set()
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for entry in data:
        for word in entry["context_words"]:
            all_words.add(word)
        all_words.add(entry["next_word"])
    
    word_to_idx = {'<PAD>': 0, '<UNK>': 1}
    for word in sorted(list(all_words)): # Sort for consistent indexing
        if word not in word_to_idx:
            word_to_idx[word] = len(word_to_idx)

    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    return word_to_idx, idx_to_word

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize BERT tokenizer
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    data_path = 'NEW NEURALS EXP/word_coherence_training_data.json'
    word_to_idx, idx_to_word = build_vocabulary(data_path)

    vocab_size = len(word_to_idx)
    print(f"Vocabulary size for prediction: {vocab_size}")

    # Save vocabulary
    with open(VOCAB_SAVE_PATH, 'w', encoding='utf-8') as f:
        json.dump({'word_to_idx': word_to_idx, 'idx_to_word': idx_to_word}, f, indent=2)
    print(f"Vocabulary saved to {VOCAB_SAVE_PATH}")

    dataset = WordCoherenceDataset(data_path, tokenizer, word_to_idx, SEQUENCE_LENGTH)

    # Split dataset into training and validation
    total_size = len(dataset)
    train_size = int(0.8 * total_size) # 80% for training
    val_size = total_size - train_size # 20% for validation
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = WordCoherenceModel(vocab_size, HIDDEN_DIM, NUM_LAYERS, DROPOUT, BERT_MODEL_NAME).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_train_loss = 0
        for batch_idx, (context_tensors, attention_masks, next_word_tensors) in enumerate(dataloader):
            context_tensors, attention_masks, next_word_tensors = context_tensors.to(device), attention_masks.to(device), next_word_tensors.to(device)

            optimizer.zero_grad()
            outputs = model(context_tensors, attention_masks)
            loss = criterion(outputs, next_word_tensors)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}')
        
        avg_loss = total_train_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}] finished, Average Training Loss: {avg_loss:.4f}')

        # Validation phase
        model.eval() # Set model to evaluation mode
        total_val_loss = 0
        with torch.no_grad():
            for val_batch_idx, (context_tensors, attention_masks, next_word_tensors) in enumerate(val_dataloader):
                context_tensors, attention_masks, next_word_tensors = context_tensors.to(device), attention_masks.to(device), next_word_tensors.to(device)
                outputs = model(context_tensors, attention_masks)
                loss = criterion(outputs, next_word_tensors)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_dataloader)
        val_perplexity = torch.exp(torch.tensor(avg_val_loss)) # Calculate perplexity
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}] Validation Loss: {avg_val_loss:.4f}, Perplexity: {val_perplexity:.4f}')

    # Save the trained model
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model trained and saved to {MODEL_SAVE_PATH}")
