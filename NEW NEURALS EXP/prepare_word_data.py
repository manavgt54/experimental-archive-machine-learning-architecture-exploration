import json
import re

def prepare_word_data(dataset_path, output_path):
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    all_sentences = []

    # Access the universal_node and its contents
    universal_node_data = dataset.get('universal_node', {})
    
    if 'description' in universal_node_data and universal_node_data['description']:
        all_sentences.extend(re.split(r'[.!?]', universal_node_data['description']))
    if 'content' in universal_node_data and universal_node_data['content']:
        all_sentences.extend(re.split(r'[.!?]', universal_node_data['content']))

    for node in universal_node_data.get('nodes', []):
        if 'description' in node and node['description']:
            all_sentences.extend(re.split(r'[.!?]', node['description']))
        if 'content' in node and node['content']:
            all_sentences.extend(re.split(r'[.!?]', node['content']))
            for sub_node in node.get('sub_nodes', []):
                if 'description' in sub_node and sub_node['description']:
                    all_sentences.extend(re.split(r'[.!?]', sub_node['description']))
                if 'content' in sub_node and sub_node['content']:
                    all_sentences.extend(re.split(r'[.!?]', sub_node['content']))
                for axis_data in sub_node.get('axes', {}).values():
                    if 'content' in axis_data and axis_data['content']:
                        all_sentences.extend(re.split(r'[.!?]', axis_data['content']))

    # Filter out empty strings and clean up sentences
    sentences = [s.strip() for s in all_sentences if s.strip()]

    word_sequences = []
    # Tokenize sentences into words and create sequences
    for sentence in sentences:
        # Simple word tokenization: split by whitespace and remove non-alphanumeric chars (keeping some punctuation for context)
        words = re.findall(r"\b\w+\b|\S", sentence.lower()) # Matches words or single non-whitespace characters
        words = [word for word in words if word.strip()] # Remove empty strings

        if len(words) > 1:
            for i in range(len(words) - 1):
                context_words = words[:i+1] # All words up to the current one
                next_word = words[i+1]
                word_sequences.append({
                    "context_words": context_words,
                    "next_word": next_word
                })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(word_sequences, f, indent=2)

    print(f"Prepared {len(word_sequences)} word sequences from {len(sentences)} sentences.")

if __name__ == "__main__":
    dataset_path = 'data/manual_quality_dataset.json'
    output_path = 'NEW NEURALS EXP/word_coherence_training_data.json'
    prepare_word_data(dataset_path, output_path)
