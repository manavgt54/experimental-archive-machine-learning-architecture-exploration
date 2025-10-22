import re
import json
import numpy as np
from typing import Dict, List, Set, Tuple, Any
from sentence_transformers import SentenceTransformer
from sentence_transformers import util # Added for Transformer cosine similarity

class TokenizationVectorizationSystem:
    def __init__(self, embedding_dim: int = 384): # Changed from 64 to 384
        self.token_to_id: Dict[str, str] = {}
        self.id_to_token: Dict[str, str] = {}
        self.next_token_id: int = 0
        self.sub_token_delimiter: str = '+'
        self.embedding_dim: int = embedding_dim
        self.token_embeddings: Dict[str, List[float]] = {}
        self.token_positional_encodings: Dict[str, List[int]] = {} # Storing as list of ints for simplicity, can be more complex
        self.chains: Dict[str, Dict[str, Any]] = {} # To store chain metadata
        self.next_chain_id: int = 0 # For unique chain IDs
        self.path_component_to_id: Dict[str, int] = {}
        self.next_path_component_id: int = 0
        self.path_embeddings: Dict[str, List[float]] = {} # New: Stores embeddings for structural paths
        self.node_name_vectors: Dict[str, List[float]] = {} # New: Stores vectors for node names
        self.sub_node_name_vectors: Dict[str, List[float]] = {} # New: Stores vectors for sub-node names
        self.raw_dataset: Any = None # New: To store the raw loaded dataset for lookup
        self.all_concept_vectors: List[Tuple[str, List[float]]] = [] # New: Consolidated list of all concept names and their vectors
        self.model = SentenceTransformer('all-MiniLM-L6-v2') # Re-enabled Transformer model initialization

    def _get_unique_id(self, token: str) -> str:
        """Assigns a unique ID to a token if it doesn't already have one."""
        # Token here is the actual sub-token string, potentially with '+' for continuation
        if token not in self.token_to_id:
            token_id = f"TKN_{self.next_token_id:05d}"
            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token # Store the actual sub-token string (e.g., "deep", "+learning")
            self.next_token_id += 1
            # Revert to random initialization for new tokens
            self.token_embeddings[token_id] = np.random.rand(self.embedding_dim).tolist()
        return self.token_to_id[token]

    def _get_path_embedding(self, path_string: str) -> List[float]:
        """
        Generates or retrieves a unique embedding for a given structural path string.
        """
        if path_string not in self.path_embeddings:
            # Revert to random initialization for path embeddings
            self.path_embeddings[path_string] = np.random.rand(self.embedding_dim).tolist()
        return self.path_embeddings[path_string]

    def tokenize_word(self, word: str) -> List[Tuple[str, str]]:
        """
        Splits a word into sub-tokens based on a more general heuristic.
        Assigns unique IDs to each sub-token.
        """
        word = word.lower()
        sub_tokens_with_ids = []
        
        # More generalized heuristic for splitting based on common patterns
        # This can be further refined with a proper sub-word tokenization library
        parts = []
        # Handle common prefixes and suffixes
        # Example patterns (can be expanded)
        prefixes = ["un", "re", "de", "anti", "pre"]
        suffixes = ["ing", "ed", "s", "es", "ly", "ion", "tion", "ation", "able", "ible"]

        temp_word = word
        
        # Check for prefixes
        for p in prefixes:
            if temp_word.startswith(p) and len(temp_word) > len(p):
                parts.append(p)
                temp_word = temp_word[len(p):]
                break
        
        # Check for suffixes
        for s in suffixes:
            if temp_word.endswith(s) and len(temp_word) > len(s):
                # Add the root part before the suffix
                parts.append(temp_word[:-len(s)])
                parts.append(s)
                temp_word = "" # Mark as fully processed
                break
        
        # If not fully processed by prefix/suffix, or if it's a short word
        if temp_word:
            # Simple heuristic for splitting longer words that weren't caught by prefix/suffix
            if len(temp_word) > 5 and '-' not in temp_word: # Avoid splitting very short words or hyphenated words
                mid = len(temp_word) // 2
                parts.append(temp_word[:mid])
                parts.append(temp_word[mid:])
            else:
                parts.append(temp_word)
        
        # Fallback if parts list is empty for some reason (e.g., very short word with no prefix/suffix match)
        if not parts:
                parts = [word]

        # Now, modify parts to add the delimiter for continuation tokens
        final_parts = []
        for i, part in enumerate(parts):
            if part: # Ensure no empty strings are added as sub-tokens
                # Heuristic for continuation: if not the first part and not punctuation
                # Now we prepend the delimiter directly to the part string before getting its ID
                if i > 0 and not (part.startswith('TKN_P_') or part in ['.', ',', '!', '?', ';', ':'] or part in self.token_to_id.keys() and self.id_to_token.get(self.token_to_id[part], '').startswith(self.sub_token_delimiter)):
                    final_parts.append(self.sub_token_delimiter + part)
                else:
                    final_parts.append(part)

        for part in final_parts:
            if part: # Ensure no empty strings are added as sub-tokens
                sub_tokens_with_ids.append((part, self._get_unique_id(part)))
        return sub_tokens_with_ids

    def combine_sub_token_vectors(self, sub_token_ids: List[str]) -> List[float]:
        """
        Combines vectors of multiple sub-tokens (e.g., to form a word or phrase vector).
        Uses averaging for simplicity.
        """
        vectors = []
        for sub_token_id in sub_token_ids:
            if sub_token_id in self.token_embeddings:
                vectors.append(self.token_embeddings[sub_token_id])
            else:
                # Handle cases where a sub_token_id might not have an embedding (shouldn't happen if _get_unique_id works)
                vectors.append(np.zeros(self.embedding_dim).tolist())
        
        if not vectors:
            return np.zeros(self.embedding_dim).tolist()
            
        combined_vector = np.mean(vectors, axis=0)
        # Re-introduce normalization after averaging to ensure vector remains normalized
        norm = np.linalg.norm(combined_vector)
        if norm > 0: # Avoid division by zero
            combined_vector = combined_vector / norm
        return combined_vector.tolist()

    def _cosine_similarity_transformer(self, vec1, vec2) -> float:
        """Calculates the cosine similarity between two Transformer embeddings (PyTorch tensors)."""
        # Ensure inputs are tensors
        if not hasattr(vec1, 'shape') or not hasattr(vec2, 'shape'):
            raise TypeError("Inputs must be PyTorch tensors for _cosine_similarity_transformer.")

        # If single vector, unsqueeze to make it a batch of 1 for dot product
        if vec1.dim() == 1: # Check if it's a 1D tensor (single embedding)
            vec1 = vec1.unsqueeze(0)
        if vec2.dim() == 1:
            vec2 = vec2.unsqueeze(0)

        # Compute cosine similarity. util.cos_sim expects (A, B) where A is query embeddings, B is corpus embeddings
        cosine_scores = util.cos_sim(vec1, vec2)
        
        # cos_sim returns a tensor, often of shape (1, N) if one input was single. Extract scalar if needed.
        if cosine_scores.numel() == 1:
            return cosine_scores.item()
        else:
            # If comparing a single query to multiple candidates, return the tensor of scores
            return cosine_scores

    def generate_feedback_vector(self, query: str, generated_answer: str, metrics: Dict[str, float], is_correct: bool, feedback_tip_string: str) -> List[float]:
        """
        Generates a vector representation of the feedback given an evaluation outcome.
        This vector encapsulates the query, answer, metrics, and textual tip.
        """
        feedback_text_elements = [
            f"Query: {query}",
            f"Generated Answer: {generated_answer}",
            f"Evaluation Metrics: Semantically Present Concepts Sim: {metrics.get('semantically_present_concepts_sim', 0.0):.4f}, Axis Present Sim: {metrics.get('simplified_axis_present_sim', 0.0):.4f}, Overall Query-Answer Sim: {metrics.get('overall_query_answer_semantic_match_sim', 0.0):.4f}",
            f"Correct: {is_correct}",
            f"Feedback Tip: {feedback_tip_string}"
        ]
        combined_feedback_string = ". ".join(feedback_text_elements)
        
        # Encode the combined string into a vector using the SentenceTransformer model
        feedback_embedding = self.model.encode(combined_feedback_string, convert_to_tensor=False) # Get numpy array
        return feedback_embedding.tolist() # Convert to list for consistent storage

    def _is_functional_phrase(self, phrase: str) -> bool:
        """
        Determines if a phrase is purely functional (e.g., prepositions, conjunctions,
        common articles) and should not be considered a core concept.
        This list can be expanded.
        """
        functional_words = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'and', 'or', 'but',
                            'for', 'nor', 'yet', 'so', 'at', 'by', 'in', 'of', 'on', 'to',
                            'with', 'from', 'as', 'if', 'then', 'else', 'when', 'where', 'how',
                            'what', 'who', 'which', 'whom', 'whose', 'this', 'that', 'these', 'those',
                            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'me', 'him', 'us', 'them',
                            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'have', 'has', 'had', 'do',
                            'does', 'did', 'not', 'no', 'yes', 'up', 'down', 'left', 'right', 'here',
                            'there', 'when', 'why', 'where', 'how', 'about', 'above', 'across', 'after',
                            'against', 'along', 'among', 'around', 'before', 'behind', 'below', 'beneath',
                            'beside', 'between', 'beyond', 'during', 'except', 'inside', 'into', 'like',
                            'near', 'off', 'out', 'outside', 'over', 'past', 'per', 'plus', 'round',
                            'save', 'since', 'than', 'through', 'under', 'until', 'unto', 'upon',
                            'versus', 'via', 'within', 'without', 'will', 'would', 'can', 'could',
                            'should', 'may', 'might', 'must', 'shall', 'being', 'been', 'be', 'am', 'go', 'goes', 'went', 'going', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'}
        
        # Check if the phrase itself is a functional word
        if phrase in functional_words:
            return True
        
        # For multi-word phrases, check if all words are functional
        words = phrase.split()
        if len(words) > 1 and all(word in functional_words for word in words):
            return True
            
        return False

    def handle_query(self, query: str) -> List[List[Tuple[str, str]]]:
        """
        Tokenizes an incoming query (question) in the same way as dataset words.
        Returns a list of tokenized words, where each word is a list of (sub_token, sub_token_id) tuples.
        """
        tokenized_query_words = self.tokenize_text(query)
        return tokenized_query_words

    def get_query_vectors(self, query: str) -> List[List[float]]:
        """
        Tokenizes an incoming query and returns a list of vectors for each word in the query.
        Each word vector is a combination of its sub-token vectors.
        """
        tokenized_query_words = self.handle_query(query)
        query_vectors = []
        for word_tokens in tokenized_query_words:
            sub_token_ids = [token_id for _, token_id in word_tokens]
            combined_vector = self.combine_sub_token_vectors(sub_token_ids)
            query_vectors.append(combined_vector)
        return query_vectors

    def tokenize_text(self, text: str) -> List[List[Tuple[str, str]]]:
        """Tokenizes a given text into words and then into sub-tokens with IDs."""
        # Simple regex to split text into words, handling punctuation
        words = re.findall(r'\b\w+\b', text.lower())
        tokenized_sentences = []
        for word in words:
            tokenized_sentences.append(self.tokenize_word(word))
        return tokenized_sentences

    def _generate_positional_encoding(self, path: List[str]) -> List[int]:
        """Generates a simple positional encoding based on the path in the JSON structure."""
        # Here, we'll use a simple length-based encoding, which is a placeholder.
        # A more robust system would involve unique identifiers for each structural element.
        # return [len(path)] # Simple example: depth in the hierarchy
        encoded_path = []
        for component in path:
            if component not in self.path_component_to_id:
                self.path_component_to_id[component] = self.next_path_component_id
                self.next_path_component_id += 1
            encoded_path.append(self.path_component_to_id[component])
        return encoded_path

    def process_dataset(self, dataset_path: str = "data/manual_quality_dataset.json"):
        """Loads the dataset, tokenizes all content, generates positional encodings and vectors."""
        try:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            
            self.raw_dataset = dataset # Store the raw dataset

            self._traverse_and_tokenize(dataset, ["root"])
            # Print sample token information
            print(f"Total unique tokens: {self.next_token_id}")
            print(f"Sample token ID: ('{list(self.token_to_id.keys())[0]}', '{list(self.token_to_id.values())[0]}')")
            print(f"Sample token embedding for '{list(self.id_to_token.values())[0]}' ('{list(self.id_to_token.keys())[0]}'): {self.token_embeddings[list(self.id_to_token.keys())[0]][:5]}...") # Print first 5 elements
            print(f"Sample token positional encoding for '{list(self.id_to_token.values())[0]}' ('{list(self.id_to_token.keys())[0]}'): {self.token_positional_encodings[list(self.id_to_token.keys())[0]]}")

            # Print sample node name vectors
            print("\n--- Sample Node Name Vectors ---")
            for i, (node_id, vector) in enumerate(self.node_name_vectors.items()):
                if i >= 2: break # Print first 2
                # Get original node name from dataset if possible, for better context
                node_name = "Unknown Node"
                for node_data in dataset.get("universal_node", {}).get("nodes", []):
                    if node_data.get("node_id") == node_id:
                        node_name = node_data.get("node_name", "Unknown Node")
                        break
                print(f"Node: {node_name} ({node_id})")
                print(f"  Vector (first 5 elements): {vector[:5]}...")

            # Print sample sub-node name vectors
            print("\n--- Sample Sub-Node Name Vectors ---")
            for i, (sub_node_id, vector) in enumerate(self.sub_node_name_vectors.items()):
                if i >= 2: break # Print first 2
                sub_node_name = "Unknown Sub-Node"
                # This is more complex, need to traverse the nested structure to find original sub_node_name
                # For now, we'll just use the ID as a placeholder or a simpler lookup if available
                for node_data in dataset.get("universal_node", {}).get("nodes", []):
                    for sn_data in node_data.get("sub_nodes", []) + [ssn for sn in node_data.get("sub_nodes", []) for ssn in sn.get("sub_nodes", []) if sn]: # Very basic traversal
                        if sn_data and sn_data.get("sub_node_id") == sub_node_id:
                            sub_node_name = sn_data.get("sub_node_name", "Unknown Sub-Node")
                            break
                    if sub_node_name != "Unknown Sub-Node": break
                print(f"Sub-Node: {sub_node_name} ({sub_node_id})")
                print(f"  Vector (first 5 elements): {vector[:5]}...")

            # Print sample original content and its tokenized form with positional encoding
            print("\n--- Sample Tokenized Content and Positional Encoding ---")
            sample_chain_id = next(iter(self.chains)) # Get first chain ID
            sample_chain = self.chains[sample_chain_id]
            print(f"Chain ID: {sample_chain_id}")
            original_content_snippet = sample_chain["original_content"][:100]
            print(f"Original Content: {original_content_snippet}...") # First 100 chars
            path_snippet = sample_chain["path"]
            print(f"Path: {path_snippet}")
            pos_encoding_snippet = sample_chain["positional_encoding"]
            print(f"Positional Encoding: {pos_encoding_snippet}")
            token_ids_snippet = sample_chain["token_ids"][:10]
            print(f"Token IDs (first 10): {token_ids_snippet}...")
            sample_token_words = []
            for token_id in sample_chain["token_ids"][:10]:
                sample_token_words.append(self.id_to_token.get(token_id, "UNKNOWN"))
            print(f"Tokens (first 10 words): {sample_token_words}...")

            print(f"✅ Processed dataset from {dataset_path}.")
        except FileNotFoundError:
            print(f"❌ Dataset file {dataset_path} not found.")
        except json.JSONDecodeError:
            print(f"❌ Error decoding JSON from {dataset_path}.")

    def _traverse_and_tokenize(self, node: Any, path: List[str]):
        """Recursively traverses the dataset, tokenizes text, and assigns positional encodings."""
        if isinstance(node, dict):
            for key, value in node.items():
                current_path = path + [key]
                if key in ["description", "content"]:
                    tokenized_word_lists = self.tokenize_text(value)
                    pos_encoding = self._generate_positional_encoding(current_path)
                    
                    # Get path embedding for the current content block
                    path_string_for_embedding = ".".join(current_path)
                    # Revert to using internal path embedding (randomly initialized)
                    current_path_embedding = np.array(self._get_path_embedding(path_string_for_embedding))

                    # For each sub-token, store its positional encoding and update its embedding with path context
                    all_token_ids_in_content = []
                    for word_tokens in tokenized_word_lists:
                        for token, token_id in word_tokens:
                            self.token_positional_encodings[token_id] = pos_encoding
                            all_token_ids_in_content.append(token_id)
                            
                            # Revert to using token's original random embedding
                            original_token_embedding = np.array(self.token_embeddings[token_id]) # Get original random embedding for token

                            # Ensure current_path_embedding is also normalized or handled if it's a zero vector
                            if np.linalg.norm(current_path_embedding) == 0:
                                contextual_token_embedding = original_token_embedding
                            else:
                                # Simple average for now, can be more complex (e.g., learned transformation)
                                contextual_token_embedding = (original_token_embedding + current_path_embedding) / 2.0
                            
                            # Normalize the contextual token embedding
                            norm = np.linalg.norm(contextual_token_embedding)
                            if norm > 0: # Avoid division by zero
                                contextual_token_embedding = contextual_token_embedding / norm
                            else: # Fallback for zero-norm vectors
                                contextual_token_embedding = np.random.rand(self.embedding_dim)
                                norm = np.linalg.norm(contextual_token_embedding)
                                if norm > 0: contextual_token_embedding = contextual_token_embedding / norm

                            self.token_embeddings[token_id] = contextual_token_embedding.tolist()

                    # Create a chain for this content
                    chain_id = f"CHN_{self.next_chain_id:05d}"
                    self.next_chain_id += 1
                    self.chains[chain_id] = {
                        "chain_id": chain_id,
                        "token_ids": all_token_ids_in_content,
                        "positional_encoding": pos_encoding, # This is the positional encoding of the *content block*
                        "path": path_string_for_embedding,
                        "original_content": value # Store original content for reference
                    }
                    
                    words = re.findall(r'\b\w+\b', value.lower())
                    
                    potential_phrases = []
                    
                    # Add single words
                    for i, word in enumerate(words):
                        if not self._is_functional_phrase(word):
                            potential_phrases.append((word, (i, i), 1)) # (phrase, (start_idx, end_idx), length)

                    # Add 2-word phrases
                    for i in range(len(words) - 1):
                        phrase = " ".join(words[i:i+2])
                        if not self._is_functional_phrase(phrase):
                            potential_phrases.append((phrase, (i, i+1), 2))

                    # Add 3-word phrases
                    for i in range(len(words) - 2):
                        phrase = " ".join(words[i:i+3])
                        if not self._is_functional_phrase(phrase):
                            potential_phrases.append((phrase, (i, i+2), 3))

                    # Sort by length (descending) to prioritize longer phrases for concept addition
                    potential_phrases.sort(key=lambda x: x[2], reverse=True)

                    covered_indices = set()
                    for phrase, (start_idx, end_idx), length in potential_phrases:
                        # If any part of this phrase's token indices are already covered by a longer, higher-priority phrase, skip
                        if any(idx in covered_indices for idx in range(start_idx, end_idx + 1)):
                            continue

                        # Only add to all_concept_vectors if it's not a duplicate AND not a functional phrase
                        # Ensure no duplicate concept strings with potentially different vectors are added
                        # Re-calculate vector to ensure freshness and normalization
                        phrase_sub_token_ids = [self._get_unique_id(w) for w in phrase.split()]
                        phrase_vector = self.combine_sub_token_vectors(phrase_sub_token_ids)

                        if not any(phrase == existing_concept[0] for existing_concept in self.all_concept_vectors):
                            self.all_concept_vectors.append((phrase, phrase_vector)) # Add to consolidated list
                            
                        # Mark all token indices covered by this phrase
                        for idx in range(start_idx, end_idx + 1):
                            covered_indices.add(idx)
                elif key == "node_name":
                    node_id = node.get("node_id")
                    if node_id:
                        tokenized_name = self.tokenize_text(value)
                        # Flatten list of lists of (token, token_id) to list of token_id
                        flat_token_ids = [token_id for word_tokens in tokenized_name for _, token_id in word_tokens]
                        # Revert to using internal combine_sub_token_vectors for node name embedding
                        node_name_vec = self.combine_sub_token_vectors(flat_token_ids)
                        self.node_name_vectors[node_id] = node_name_vec

                        if not any(value.lower() == existing_concept[0] for existing_concept in self.all_concept_vectors):
                             self.all_concept_vectors.append((value.lower(), node_name_vec)) # Add to consolidated list
                elif key == "sub_node_name":
                    sub_node_id = node.get("sub_node_id")
                    if sub_node_id:
                        tokenized_name = self.tokenize_text(value)
                        flat_token_ids = [token_id for word_tokens in tokenized_name for _, token_id in word_tokens]
                        # Revert to using internal combine_sub_token_vectors for sub-node name embedding
                        sub_node_name_vec = self.combine_sub_token_vectors(flat_token_ids)
                        self.sub_node_name_vectors[sub_node_id] = sub_node_name_vec

                        if not any(value.lower() == existing_concept[0] for existing_concept in self.all_concept_vectors):
                             self.all_concept_vectors.append((value.lower(), sub_node_name_vec)) # Add to consolidated list
                else:
                    self._traverse_and_tokenize(value, current_path)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                if isinstance(item, dict):
                    # Prioritize node_id, then sub_node_id for path construction
                    item_id = item.get("node_id") or item.get("sub_node_id")
                    if item_id:
                        current_path = path + [item_id.lower()] # Use the actual ID
                    else:
                        # Fallback to index if no ID is found (should not happen with our dataset)
                        current_path = path + [str(i)]
                else:
                    # For non-dict items in a list, fallback to index
                    current_path = path + [str(i)]
                self._traverse_and_tokenize(item, current_path)


    def save_processed_data(self, filename: str = "data/dataset_tokens_and_vectors.json"):
        """Saves the token to ID mapping, embeddings, and positional encodings to a JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "token_to_id": self.token_to_id,
                "id_to_token": self.id_to_token,
                "next_token_id": self.next_token_id,
                "embedding_dim": self.embedding_dim,
                "token_embeddings": self.token_embeddings,
                "token_positional_encodings": self.token_positional_encodings,
                "chains": self.chains,
                "next_chain_id": self.next_chain_id,
                "path_component_to_id": self.path_component_to_id,
                "next_path_component_id": self.next_path_component_id,
                "path_embeddings": self.path_embeddings, # New: Save path embeddings
                "node_name_vectors": self.node_name_vectors, # New: Save node name vectors
                "sub_node_name_vectors": self.sub_node_name_vectors, # New: Save sub-node name vectors
                "raw_dataset": self.raw_dataset, # New: Save raw dataset
                "all_concept_vectors": self.all_concept_vectors # New: Save all concept vectors
            }, f, indent=2, default=str) # Add default=str to handle numpy arrays and other non-JSON serializable types

    def load_processed_data(self, filename: str = "data/dataset_tokens_and_vectors.json"):
        """Loads the token to ID mapping, embeddings, and positional encodings from a JSON file."""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                embedding_dim_from_file = data.get("embedding_dim")
                if embedding_dim_from_file is None or embedding_dim_from_file != self.embedding_dim:
                    print(f"⚠️ Incompatible embedding_dim found in {filename}. Expected {self.embedding_dim}, got {embedding_dim_from_file}. Re-initializing embeddings.")
                    # Reset all embedding-related data to force re-processing
                    self.token_embeddings = {}
                    self.path_embeddings = {}
                    self.node_name_vectors = {}
                    self.sub_node_name_vectors = {}
                    self.all_concept_vectors = []
                    self.chains = {} # Reset chains to force full re-processing
                    self.next_chain_id = 0
                    self.token_to_id = {}
                    self.id_to_token = {}
                    self.next_token_id = 0
                    self.path_component_to_id = {}
                    self.next_path_component_id = 0
                    self.raw_dataset = None
                    return # Do not load old incompatible data

                self.token_to_id = data.get("token_to_id", {})
                self.id_to_token = data.get("id_to_token", {})
                self.next_token_id = data.get("next_token_id", 0)
                self.embedding_dim = data.get("embedding_dim", self.embedding_dim) # Ensure it's set from file if compatible
                self.token_embeddings = data.get("token_embeddings", {})
                self.token_positional_encodings = data.get("token_positional_encodings", {})
                self.chains = data.get("chains", {})
                self.next_chain_id = data.get("next_chain_id", 0)
                self.path_component_to_id = data.get("path_component_to_id", {})
                self.next_path_component_id = data.get("next_path_component_id", 0)
                self.path_embeddings = data.get("path_embeddings", {}) # Load path embeddings
                self.node_name_vectors = data.get("node_name_vectors", {}) # Load node name vectors
                self.sub_node_name_vectors = data.get("sub_node_name_vectors", {}) # Load sub-node name vectors
                self.raw_dataset = data.get("raw_dataset") # Load raw dataset
                self.all_concept_vectors = data.get("all_concept_vectors", []) # Load all concept vectors
            print(f"✅ Loaded processed data from {filename}.")
        except FileNotFoundError:
            print(f"⚠️ Processed data file {filename} not found. Starting with empty data.")
        except json.JSONDecodeError:
            print(f"❌ Error decoding JSON from {filename}. Starting with empty data.")

# Example Usage
if __name__ == "__main__":
    # IMPORTANT: Increase embedding_dim significantly for learning from scratch
    system = TokenizationVectorizationSystem(embedding_dim=128) # Increased embedding_dim
    system.load_processed_data("data/dataset_tokens_and_vectors.json") # Load any previously saved data

    # Process the manual dataset ONLY if no data was loaded
    if not system.chains: # Check if chains were loaded, indicating successful data load
        print("Pre-processed data not found or empty. Processing raw dataset...")
        system.process_dataset("data/manual_quality_dataset.json")
    
    # Save the updated token map, embeddings, and positional encodings
    system.save_processed_data("data/dataset_tokens_and_vectors.json")

    print(f"\nTotal unique tokens: {len(system.token_to_id)}")
    print(f"Sample token ID: {list(system.token_to_id.items())[0] if system.token_to_id else 'N/A'}")
    if system.token_to_id:
        sample_token = list(system.token_to_id.keys())[0]
        sample_token_id = system.token_to_id[sample_token]
        print(f"Sample token embedding for '{sample_token}' ({sample_token_id}): {system.token_embeddings.get(sample_token_id)}")
        print(f"Sample token positional encoding for '{sample_token}' ({sample_token_id}): {system.token_positional_encodings.get(sample_token_id)}")

    # Demonstrate phrase-level vector combination
    # Assuming 'artificial' -> 'art', 'ific', 'ial' and 'intelligence' -> 'intel', 'lig', 'ence'
    # And these have corresponding IDs
    
    # Example: Combine "artificial"
    art_id = system.token_to_id.get("art")
    ific_id = system.token_to_id.get("ific")
    ial_id = system.token_to_id.get("ial")
    
    if all([art_id, ific_id, ial_id]):
        artificial_sub_token_ids = [art_id, ific_id, ial_id]
        artificial_vector = system.combine_sub_token_vectors(artificial_sub_token_ids)
        print(f"\nCombined vector for 'artificial': {artificial_vector[:5]}...") # Print first 5 elements
    else:
        print("\nCould not find all sub-token IDs for 'artificial' to demonstrate combination.")

    # Example: Combine "intelligence"
    intel_id = system.token_to_id.get("intel")
    lig_id = system.token_to_id.get("lig")
    ence_id = system.token_to_id.get("ence")

    if all([intel_id, lig_id, ence_id]):
        intelligence_sub_token_ids = [intel_id, lig_id, ence_id]
        intelligence_vector = system.combine_sub_token_vectors(intelligence_sub_token_ids)
        print(f"Combined vector for 'intelligence': {intelligence_vector[:5]}...") # Print first 5 elements
    else:
        print("Could not find all sub-token IDs for 'intelligence' to demonstrate combination.")

    # Demonstrate query handling and vector generation
    sample_query = "What is artificial intelligence?"
    tokenized_query = system.handle_query(sample_query)
    print(f"\nTokenized query for '{sample_query}': {tokenized_query}")

    query_vectors = system.get_query_vectors(sample_query)
    print(f"Query vectors (first 5 elements of each word vector):")
    for vec in query_vectors:
        print(f"  {vec[:5]}...")
