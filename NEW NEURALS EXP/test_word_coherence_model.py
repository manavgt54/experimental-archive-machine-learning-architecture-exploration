import torch
import torch.nn as nn
import json
import random
import re
from train_word_coherence_model import WordCoherenceModel, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, SEQUENCE_LENGTH, BERT_MODEL_NAME
from transformers import BertTokenizer

# Update model and vocab paths to reflect BERT integration
MODEL_SAVE_PATH = 'NEW NEURALS EXP/word_coherence_model_bert.pth'
VOCAB_SAVE_PATH = 'NEW NEURALS EXP/word_vocab_bert.json'

def generate_text(prompt, model, tokenizer, word_to_idx, idx_to_word, num_words_to_generate=20, temperature=1.0):
    model.eval()
    generated_words = prompt.lower().split()
    
    # Prepare initial context for BERT
    initial_context_words = generated_words[-SEQUENCE_LENGTH:]
    
    # Convert words to BERT sub-token IDs for the model input
    input_bert_token_ids = []
    for word in initial_context_words:
        encoded_word = tokenizer.encode(word, add_special_tokens=True, truncation=True, max_length=tokenizer.model_max_length)
        if len(encoded_word) > 1:
            input_bert_token_ids.append(encoded_word[1])
        else:
            input_bert_token_ids.append(tokenizer.unk_token_id)

    # Pad if the initial context is shorter than SEQUENCE_LENGTH
    if len(input_bert_token_ids) < SEQUENCE_LENGTH:
        input_bert_token_ids = [tokenizer.pad_token_id] * (SEQUENCE_LENGTH - len(input_bert_token_ids)) + input_bert_token_ids
    else:
        input_bert_token_ids = input_bert_token_ids[-SEQUENCE_LENGTH:]

    input_tensor = torch.tensor([input_bert_token_ids], dtype=torch.long).to(device)
    
    # Create attention mask for the initial input
    initial_attention_mask = (input_tensor != tokenizer.pad_token_id).long()

    with torch.no_grad():
        for _ in range(num_words_to_generate):
            output_logits = model(input_tensor, initial_attention_mask)
            probabilities = torch.softmax(output_logits / temperature, dim=-1).squeeze()
            
            if torch.sum(probabilities) == 0:
                predicted_idx = random.randint(0, len(idx_to_word) - 1)
            else:
                predicted_idx = torch.multinomial(probabilities, 1).item()

            predicted_word = idx_to_word.get(predicted_idx, '<UNK>')
            generated_words.append(predicted_word)
            
            # Update input_tensor for the next prediction using BERT token IDs
            # Convert the predicted word back to its BERT sub-token ID
            predicted_word_bert_token_id = tokenizer.encode(predicted_word, add_special_tokens=True, truncation=True, max_length=tokenizer.model_max_length)
            if len(predicted_word_bert_token_id) > 1:
                next_bert_token_id = predicted_word_bert_token_id[1]
            else:
                next_bert_token_id = tokenizer.unk_token_id

            input_bert_token_ids.pop(0)
            input_bert_token_ids.append(next_bert_token_id)
            input_tensor = torch.tensor([input_bert_token_ids], dtype=torch.long).to(device)
            
            # Update attention mask for the next iteration
            initial_attention_mask = (input_tensor != tokenizer.pad_token_id).long()
            
            if predicted_word == '.':
                break

    return ' '.join(generated_words)

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize BERT tokenizer
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    # Load vocabulary
    with open(VOCAB_SAVE_PATH, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    word_to_idx = vocab_data['word_to_idx']
    idx_to_word = {int(k): v for k, v in vocab_data['idx_to_word'].items()}
    
    vocab_size = len(word_to_idx)

    # Load the trained model
    model = WordCoherenceModel(vocab_size, HIDDEN_DIM, NUM_LAYERS, DROPOUT, BERT_MODEL_NAME).to(device)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.eval()

    print("Word Coherence Model (with BERT) loaded. Enter a prompt to generate text (type 'exit' to quit):")

    while True:
        user_prompt = input("Prompt: ")
        if user_prompt.lower() == 'exit':
            break
        
        generated_text = generate_text(user_prompt, model, tokenizer, word_to_idx, idx_to_word, num_words_to_generate=20, temperature=0.8)
        print(f"Generated: {generated_text}")
        print("\n" + "-"*50 + "\n")
