import numpy as np
from typing import List, Dict, Any, Tuple
from tokenization_vectorization_system import TokenizationVectorizationSystem
import json
import re # Added for sentence splitting
from typing import Set # Added for Set type hint
import os # Added for file existence check
import torch # Added for PyTorch tensor operations
import torch.nn as nn # Added for neural network modules

# Define the ChainPredictor as a PyTorch Module
class ChainPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(ChainPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

class ReasoningSystem:
    def __init__(self, token_vector_system: TokenizationVectorizationSystem):
        self.tv_system = token_vector_system
        self.chain_weights: Dict[str, float] = {}
        self.chain_validation_scores: Dict[str, List[bool]] = {}
        self.relevance_scaling_factor: float = 2.0 # Reduced from 5.0 to 2.0
        self._initialize_chain_weights()
        self.pure_diverging_words = {"what", "is", "are", "how", "why", "when", "where", "who", "which", "the", "of"}
        self.potential_axis_keywords = {"what", "why", "how", "when", "where", "who", "effect_consequence", "effects", "connections_context", "purpose", "motivation", "reasoning", "process", "mechanisms", "methods", "historical", "temporal", "locations", "domains", "environments", "results", "impact", "links", "definition", "explanation", "description", "applications", "use", "developed", "used", "explain"}
        
        # New: For dynamic top_k adjustment based on performance
        self.query_outcome_history: List[bool] = [] # Stores True for correct, False for incorrect
        self.recent_performance_window_size: int = 20 # Look at the last 20 queries
        self.incorrect_threshold_for_nudge: float = 0.6 # If >60% are incorrect in window, nudge
        self.nudge_top_k_multiplier: float = 2.0 # Double top_k when nudging
        
        # Initialize ChainPredictor
        self.num_chains = len(self.tv_system.chains)
        # Ensure embedding_dim is 384 for sentence-transformers
        input_dim = self.tv_system.embedding_dim # This should be 384
        hidden_dim = self.num_chains * 2 if self.num_chains > 0 else 10 # Heuristic, ensure at least some hidden dim
        output_dim = self.num_chains # Predict a score for each chain
        self.chain_predictor = ChainPredictor(input_dim, hidden_dim, output_dim)
        self.chain_id_to_idx = {chain_id: i for i, chain_id in enumerate(self.tv_system.chains.keys())}
        self.chain_idx_to_id = {i: chain_id for i, chain_id in enumerate(self.tv_system.chains.keys())}

    def _initialize_chain_weights(self):
        """Initializes all chain weights to a default value (e.g., 1.0)."""
        for chain_id in self.tv_system.chains.keys():
            self.chain_weights[chain_id] = 1.0 # Reverted to 1.0
            self.chain_validation_scores[chain_id] = [] # Initialize with empty list for tracking

    def save_state(self, filename: str = "reasoning_system_state.json"):
        """Saves the current state of the ReasoningSystem to a JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "chain_weights": self.chain_weights,
                "chain_validation_scores": self.chain_validation_scores,
                "query_outcome_history": self.query_outcome_history, # Save the new history
                "chain_predictor_state": {k: v.cpu().tolist() for k, v in self.chain_predictor.state_dict().items()} # Save predictor state
            }, f, indent=2)
        print(f"✅ Saved ReasoningSystem state to {filename}.")

    def load_state(self, filename: str = "reasoning_system_state.json"):
        """Loads the state of the ReasoningSystem from a JSON file."""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.chain_weights = data.get("chain_weights", {})
                self.chain_validation_scores = data.get("chain_validation_scores", {})
                self.query_outcome_history = data.get("query_outcome_history", []) # Load the new history
                
                # Load ChainPredictor state
                predictor_state_dict = data.get("chain_predictor_state", {})
                if predictor_state_dict:
                    # Convert lists back to tensors
                    for k, v in predictor_state_dict.items():
                        predictor_state_dict[k] = torch.tensor(v)
                    self.chain_predictor.load_state_dict(predictor_state_dict)
                    print("✅ Loaded ChainPredictor state.")

            print(f"✅ Loaded ReasoningSystem state from {filename}.")
        except FileNotFoundError:
            print(f"⚠️ ReasoningSystem state file {filename} not found. Starting with default.")
        except json.JSONDecodeError:
            print(f"❌ Error decoding JSON from {filename}. Starting with default.")

    def train_on_query(self, query: str, is_correct: bool, is_generic_answer: bool, contributing_chain_ids: List[str], query_classification: Dict[str, Any], learning_rate: float = 0.1, feedback_tip: str = "", feedback_vector: List[float] = None):
        """
        Trains the system based on a query and whether the generated answer was correct.
        Updates chain weights based on feedback.
        """
        for chain_id in contributing_chain_ids:
            chain = self.tv_system.chains.get(chain_id)
            if not chain: continue # Skip if chain data is missing

            current_weight = self.chain_weights.get(chain_id, 1.0)
            
            query_vectors = self.tv_system.get_query_vectors(query)
            tokenized_query_words = self.tv_system.handle_query(query)
            
            intrinsic_relevance = self.calculate_chain_relevance(query_vectors, chain_id, tokenized_query_words, query_classification)

            print(f"  [TRAIN] Processing Chain ID: {chain_id}, Initial Weight: {current_weight:.4f}, Intrinsic Relevance: {intrinsic_relevance:.4f}")

            if is_correct:
                # Always apply a baseline boost for correct answers
                # This ensures chains contributing to a correct answer are always rewarded.
                # The magnitude of the boost can still be influenced by intrinsic_relevance
                # if it's positive, but there's a guaranteed minimum.
                base_boost = learning_rate * 10.0 # A configurable baseline boost, e.g., 10.0 * learning_rate
                
                if intrinsic_relevance > 0:
                    # If intrinsic_relevance is positive, add it to the base boost
                    self.chain_weights[chain_id] = current_weight + base_boost + (learning_rate * intrinsic_relevance)
                else:
                    # If intrinsic_relevance is zero/negative, just apply the base boost
                    self.chain_weights[chain_id] = current_weight + base_boost
                    print(f"  [TRAIN]  -> CORRECT with ZERO/NEGATIVE Intrinsic Relevance for Chain {chain_id}. Applying baseline boost.")
                    
                self.chain_validation_scores[chain_id].append(True)
                print(f"  [TRAIN]  -> CORRECT: New Weight: {self.chain_weights[chain_id]:.4f}")
            else:
                # Use intrinsic_relevance for penalty calculation
                penalty_factor = learning_rate * abs(intrinsic_relevance) # Use absolute value for penalty factor
                if is_generic_answer:
                    generic_penalty_multiplier = 3.0
                    penalty_factor *= generic_penalty_multiplier
                    print(f"  [TRAIN]  -> INCORRECT & GENERIC: Applying stronger penalty (x{generic_penalty_multiplier:.1f})")

                self.chain_weights[chain_id] = max(0.0, current_weight - penalty_factor)
                self.chain_validation_scores[chain_id].append(False)
                print(f"  [TRAIN]  -> INCORRECT: New Weight: {self.chain_weights[chain_id]:.4f}")
            
            query_word_vectors = self.tv_system.get_query_vectors(query)
            if query_word_vectors:
                query_vec_avg = np.mean([np.array(qv) for qv in query_word_vectors], axis=0)
                norm = np.linalg.norm(query_vec_avg)
                if norm > 0:
                    query_vec_avg = query_vec_avg / norm

                for token_id in chain["token_ids"]:
                    current_token_vec = np.array(self.tv_system.token_embeddings.get(token_id, np.zeros(self.tv_system.embedding_dim)))
                    
                    if is_correct:
                        if intrinsic_relevance > 0:
                            self.tv_system.token_embeddings[token_id] = (current_token_vec + (learning_rate * intrinsic_relevance) * (query_vec_avg - current_token_vec))
                        else:
                            pass
                        updated_vec = np.array(self.tv_system.token_embeddings[token_id])
                        norm = np.linalg.norm(updated_vec)
                        if norm > 0:
                            self.tv_system.token_embeddings[token_id] = (updated_vec / norm).tolist()
                        else:
                            self.tv_system.token_embeddings[token_id] = np.zeros(self.tv_system.embedding_dim).tolist()
                    else:
                        token_adjustment_factor = learning_rate * abs(intrinsic_relevance)
                        if is_generic_answer:
                            token_adjustment_factor *= generic_penalty_multiplier
                        self.tv_system.token_embeddings[token_id] = (current_token_vec - token_adjustment_factor * (query_vec_avg - current_token_vec))
                        updated_vec = np.array(self.tv_system.token_embeddings[token_id])
                        norm = np.linalg.norm(updated_vec)
                        if norm > 0:
                            self.tv_system.token_embeddings[token_id] = (updated_vec / norm).tolist()
                        else:
                            self.tv_system.token_embeddings[token_id] = np.zeros(self.tv_system.embedding_dim).tolist()

        self.query_outcome_history.append(is_correct)
        if len(self.query_outcome_history) > self.recent_performance_window_size:
            self.query_outcome_history.pop(0)

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculates the cosine similarity between two vectors."""
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        dot_product = np.dot(vec1_np, vec2_np)
        norm_a = np.linalg.norm(vec1_np)
        norm_b = np.linalg.norm(vec2_np)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def _is_functional_phrase(self, phrase_words: List[str]) -> bool:
        """
        Checks if a phrase is predominantly composed of functional words (diverging or axis).
        """
        if not phrase_words: return False
        
        functional_word_count = 0
        for word in phrase_words:
            if word in self.pure_diverging_words or word in self.potential_axis_keywords:
                functional_word_count += 1
        
        return functional_word_count / len(phrase_words) > 0.5 # More than half are functional

    def _extract_concept_name_from_chain_path(self, chain_path: str) -> str:
        """
        Extracts the conceptual node or sub-node name from a full chain path string.
        Example: "root.universal_node.nodes.AI_NODE_001.sub_nodes.ML_SN_001.axes.what.content" -> "Machine Learning"
        Prioritizes the most specific conceptual name found.
        """
        path_parts = chain_path.lower().split('.')
        current_data_pointer = self.tv_system.raw_dataset
        last_conceptual_name = ""

        for part in path_parts:
            if part == "root":
                continue
            elif part == "universal_node":
                if isinstance(current_data_pointer, dict) and "universal_node" in current_data_pointer:
                    current_data_pointer = current_data_pointer["universal_node"]
                else:
                    break
            elif part == "nodes":
                if isinstance(current_data_pointer, dict) and "nodes" in current_data_pointer:
                    current_data_pointer = current_data_pointer["nodes"]
                else:
                    break
            elif part.startswith("ai_node_") or part.startswith("ml_node_") or part.startswith("ds_node_") or part.startswith("et_node_") or part.startswith("qc_node_") or part.startswith("bio_node_"):
                if isinstance(current_data_pointer, list):
                    found_node = False
                    for node in current_data_pointer:
                        if node.get("node_id", "").lower() == part:
                            current_data_pointer = node
                            last_conceptual_name = node.get("name", last_conceptual_name)
                            found_node = True
                            break
                    if not found_node: break
                else:
                    node_id_key = next((k for k in current_data_pointer.keys() if part in k.lower()), None)
                    if node_id_key and isinstance(current_data_pointer, dict) and node_id_key in current_data_pointer:
                        current_data_pointer = current_data_pointer[node_id_key]
                        last_conceptual_name = current_data_pointer.get("name", last_conceptual_name)
                    else:
                        break
            elif part == "sub_nodes":
                if isinstance(current_data_pointer, dict) and "sub_nodes" in current_data_pointer:
                    current_data_pointer = current_data_pointer["sub_nodes"]
                else:
                    break
            elif part.startswith("ml_sn_") or part.startswith("dl_sn_") or part.startswith("cv_sn_") or part.startswith("nlp_sn_") or part.startswith("gan_sn_") or part.startswith("bio_sn_") or part.startswith("qa_sn_"):
                if isinstance(current_data_pointer, list):
                    found_sub_node = False
                    for sub_node in current_data_pointer:
                        if sub_node.get("sub_node_id", "").lower() == part:
                            current_data_pointer = sub_node
                            last_conceptual_name = sub_node.get("sub_node_name", last_conceptual_name)
                            found_sub_node = True
                            break
                    if not found_sub_node: break
                else:
                    sub_node_id_key = next((k for k in current_data_pointer.keys() if part in k.lower()), None)
                    if sub_node_id_key and isinstance(current_data_pointer, dict) and sub_node_id_key in current_data_pointer:
                        current_data_pointer = current_data_pointer[sub_node_id_key]
                        last_conceptual_name = current_data_pointer.get("sub_node_name", last_conceptual_name)
                    else:
                        break
            elif part == "axes":
                if isinstance(current_data_pointer, dict) and "axes" in current_data_pointer:
                    current_data_pointer = current_data_pointer["axes"]
                else:
                    break
            elif part in ["what", "why", "how", "when", "where", "who", "effect_consequence", "connections_context"]:
                if isinstance(current_data_pointer, dict) and part in current_data_pointer:
                    current_data_pointer = current_data_pointer[part]
                else:
                    break
            elif part in ["description", "content", "token_hints"]:
                if isinstance(current_data_pointer, dict) and part in current_data_pointer:
                    current_data_pointer = current_data_pointer[part]
                else:
                    break
            else:
                if part.isdigit() and isinstance(current_data_pointer, list) and int(part) < len(current_data_pointer):
                    current_data_pointer = current_data_pointer[int(part)]
                    if "sub_node_name" in current_data_pointer:
                        last_conceptual_name = current_data_pointer["sub_node_name"]
                    elif "node_name" in current_data_pointer:
                        last_conceptual_name = current_data_pointer["node_name"]
                else:
                    break

        return last_conceptual_name if last_conceptual_name else "generic_concept"

    def _is_relational_phrase(self, phrase_words: List[str]) -> bool:
        """
        Checks if a phrase is predominantly relational (describing connections, comparisons, etc.).
        This helps filter out phrases like "related to other concepts" from being core concepts.
        """
        relational_keywords = {"related to", "connected to", "compared to", "similar to", "different from", "has an impact on", "influences", "depends on", "is a part of", "is an example of"}
        phrase_str = " ".join(phrase_words).lower()
        
        # Check for exact or strong partial matches with known relational phrases
        for r_kw in relational_keywords:
            if r_kw in phrase_str:
                return True
        
        return False

    def _get_path_component_ids_for_query(self, tokenized_query_words: List[List[Tuple[str, str]]]) -> List[int]:
        """
        Derives a list of path component IDs from the tokenized query words.
        This is a simplified approach for demonstration.
        """
        query_path_components = set()
        for word_tokens in tokenized_query_words:
            for token, _ in word_tokens:
                for component, component_id in self.tv_system.path_component_to_id.items():
                    if token in component.lower(): # Case-insensitive partial match
                        query_path_components.add(component_id)
        
        return sorted(list(query_path_components))

    def calculate_chain_relevance(self, query_vectors: List[List[float]], chain_id: str, tokenized_query_words: List[List[Tuple[str, str]]], query_classification: Dict[str, Any]) -> float:
        """ 
        Calculates the relevance of a specific chain to the query based on token vector similarity,
        positional encoding, and a customized softmax-like formula. Weights are incorporated here.
        """
        chain = self.tv_system.chains.get(chain_id)
        if not chain or not query_vectors:
            return 0.0

        chain_token_ids = chain["token_ids"]
        chain_pos_encoding = chain["positional_encoding"]
        
        path_components = chain["path"].split('.')
        potential_core_concept = ""
        for i in reversed(range(len(path_components))):
            component = path_components[i].replace("_", " ")
            if component not in ["description", "content", "what", "why", "how", "related_to", "axes", "nodes", "sub nodes", "sub_nodes"]:
                potential_core_concept = component
                break
        
        core_concept_from_path = self._extract_concept_name_from_chain_path(chain["path"])
        
        core_concept_from_path_vector = self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(core_concept_from_path) for _, tid in word_tokens])

        converging_tokens_vectors = []
        for conv_token in query_classification["converging_tokens"]:
            conv_token_vector = self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(conv_token) for _, tid in word_tokens])
            if conv_token_vector:
                converging_tokens_vectors.append(conv_token_vector)
        
        core_concept_similarity = 0.0
        if core_concept_from_path_vector and converging_tokens_vectors:
            avg_converging_token_vector = np.mean([np.array(vec) for vec in converging_tokens_vectors], axis=0).tolist()
            core_concept_similarity = self._cosine_similarity(avg_converging_token_vector, core_concept_from_path_vector)

        total_similarity_score = core_concept_similarity * self.tv_system.embedding_dim
        
        query_pos_encoding_sum = sum([sum(self.tv_system.token_positional_encodings.get(token_id, [0])) for word_tokens in tokenized_query_words for token, token_id in word_tokens])
        chain_pos_encoding_sum = sum(chain_pos_encoding)
        pos_encoding_score = 1.0 - (abs(query_pos_encoding_sum - chain_pos_encoding_sum) / max(1, query_pos_encoding_sum + chain_pos_encoding_sum))
        pos_encoding_score = max(0.0, pos_encoding_score)

        query_path_component_ids = self._get_path_component_ids_for_query(tokenized_query_words)
        matching_path_components = len(set(query_path_component_ids).intersection(set(chain_pos_encoding)))
        path_alignment_score = matching_path_components / max(1, len(set(query_path_component_ids).union(set(chain_pos_encoding))))
        path_alignment_score = max(0.0, path_alignment_score)
        
        combined_score = total_similarity_score + \
                         (pos_encoding_score * self.tv_system.embedding_dim * 0.1) + \
                         (path_alignment_score * self.tv_system.embedding_dim * 0.5) 
        
        combined_score = np.clip(combined_score, -100.0, 100.0)
        
        axis_indicators = query_classification["axis_indicators"]
        converging_tokens = query_classification["converging_tokens"]
        
        firing_boost = 1.0
        chain_path_str = chain["path"].lower()
        chain_content_lower = chain["original_content"].lower()

        for axis_ind in axis_indicators:
            if f"axes.{axis_ind}" in chain_path_str:
                firing_boost *= 1.5
            elif axis_ind in chain_content_lower and "description" in chain_path_str:
                firing_boost *= 1.1

        for conv_token in converging_tokens:
            is_direct_concept_description = False
            direct_definition_content = ""
            what_axis_content = ""

            core_concept = conv_token.lower()
            for div_word in self.pure_diverging_words:
                core_concept = core_concept.replace(div_word, "").strip()
            core_concept = " ".join(core_concept.split())

            if self.tv_system.raw_dataset and "universal_node" in self.tv_system.raw_dataset:
                all_concepts_data = []
                for node_data in self.tv_system.raw_dataset["universal_node"].get("nodes", []):
                    all_concepts_data.append(node_data)
                    all_concepts_data.extend(node_data.get("sub_nodes", []))
                    for sub_node_item in node_data.get("sub_nodes", []):
                        all_concepts_data.extend(sub_node_item.get("sub_nodes", []))

                core_concept_vector = self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(core_concept) for _, tid in word_tokens])
                if not core_concept_vector: continue

                for concept_data in all_concepts_data:
                    kg_concept_name = concept_data.get("node_name", concept_data.get("sub_node_name", "")).lower()
                    
                    kg_concept_vector = self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(kg_concept_name) for _, tid in word_tokens])
                    if not kg_concept_vector: continue

                    if self._cosine_similarity(core_concept_vector, kg_concept_vector) > 0.70:
                        direct_definition_content = concept_data.get("description", "")
                        if "axes" in concept_data and "what" in concept_data["axes"]:
                            what_axis_content = concept_data["axes"]["what"].get("content", "")
                        break

            if direct_definition_content and self._cosine_similarity(self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(chain_content_lower) for _, tid in word_tokens]), 
                                                                  self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(direct_definition_content) for _, tid in word_tokens])) > 0.65:
                is_direct_concept_description = True
            elif what_axis_content and self._cosine_similarity(self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(chain_content_lower) for _, tid in word_tokens]), 
                                                              self.tv_system.combine_sub_token_vectors([tid for word_tokens in self.tv_system.tokenize_text(what_axis_content) for _, tid in word_tokens])) > 0.65 and ".axes.what" in chain_path_str:
                is_direct_concept_description = True

            if is_direct_concept_description:
                firing_boost *= 2.0
            elif conv_token in chain_path_str or conv_token in chain_content_lower:
                firing_boost *= 1.2
        
        combined_score *= firing_boost
        
        return combined_score

    def find_relevant_chains(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Finds and ranks relevant chains based on the query.
        Returns the top_k chains after direct relevance scoring (no softmax).
        """
        query_vectors = self.tv_system.get_query_vectors(query)
        if not query_vectors:
            return []

        tokenized_query_words = self.tv_system.handle_query(query)
        query_classification = self._classify_query_tokens(tokenized_query_words)

        current_top_k = top_k
        if len(self.query_outcome_history) >= self.recent_performance_window_size:
            num_incorrect = self.query_outcome_history.count(False)
            incorrect_ratio = num_incorrect / self.recent_performance_window_size

            if incorrect_ratio >= self.incorrect_threshold_for_nudge:
                current_top_k = int(top_k * self.nudge_top_k_multiplier)
                print(f"  [NUDGE] Recent performance is low (incorrect ratio: {incorrect_ratio:.2f}). Increasing top_k from {top_k} to {current_top_k}.")
        else:
            print(f"  [NUDGE] Not enough history for dynamic top_k adjustment ({len(self.query_outcome_history)}/{self.recent_performance_window_size}). Using default top_k: {top_k}.")

        query_embedding_tensor = self.tv_system.model.encode(query, convert_to_tensor=True)
        predicted_scores = None
        if query_embedding_tensor is not None:
            self.chain_predictor.eval()
            with torch.no_grad():
                predicted_scores = self.chain_predictor(query_embedding_tensor.unsqueeze(0)).squeeze(0)
            self.chain_predictor.train()

        chain_relevance_scores = []
        for chain_id in self.tv_system.chains.keys():
            raw_relevance = self.calculate_chain_relevance(query_vectors, chain_id, tokenized_query_words, query_classification)
            
            combined_relevance = raw_relevance
            if predicted_scores is not None and chain_id in self.chain_id_to_idx:
                predictor_score = predicted_scores[self.chain_id_to_idx[chain_id]].item()
                combined_relevance += predictor_score

            chain_relevance_scores.append({
                "chain_id": chain_id,
                "relevance_score": combined_relevance,
                "path": self.tv_system.chains[chain_id]["path"],
                "token_ids": self.tv_system.chains[chain_id]["token_ids"],
                "original_content": self.tv_system.chains[chain_id]["original_content"]
            })
        
        sorted_chains = sorted(chain_relevance_scores, key=lambda x: x["relevance_score"], reverse=True)

        print(f"  [DEBUG_CHAINS] Number of chains returned by find_relevant_chains: {len(sorted_chains[:current_top_k])}")
        if sorted_chains:
            print(f"  [DEBUG_CHAINS] Top 3 chains: {[c['chain_id'] for c in sorted_chains[:3]]}")
            print(f'  [DEBUG_CHAINS] Scores: {["{:.2f}".format(c["relevance_score"]) for c in sorted_chains[:3]]}')
        else:
            print("  [DEBUG_CHAINS] No relevant chains found.")
        
        return sorted_chains[:current_top_k] 

    def _get_query_type(self, query: str) -> str:
        """
        Heuristic to determine the type of query (e.g., 'definition', 'why', 'how', 'related_to').
        This will be used to prioritize sentences from specific axes in answer synthesis.
        """
        query_lower = query.lower()
        
        if any(keyword in query_lower for keyword in ["what is", "what are", "define", "definition of", "explain", "description of"]):
            return "definition"
        elif any(keyword in query_lower for keyword in ["why is", "why are", "reasons for", "importance of", "significance of"]):
            return "why"
        elif any(keyword in query_lower for keyword in ["how does", "how do", "how to", "process of", "mechanism of"]):
            return "how"
        elif any(keyword in query_lower for keyword in ["related to", "relationship between", "compare", "difference between", "similarities between"]):
            return "related_to"
        elif any(keyword in query_lower for keyword in ["what are the consequences of", "what is the effect of", "impact of", "effects of", "consequences of", "outcomes of"]):
            return "effect_consequence"

        return "general"

    def _score_sentence(self, sentence: str, query_token_ids: Set[str], chain_relevance: float, query_density: float, related_concept_density: float, positional_factor: float, query_vectors: List[List[float]], query_classification: Dict[str, Any], query: str) -> float:
        """
        Scores an individual sentence based on its relevance to the query and its parent chain's relevance.
        Incorporates sentence density, positional encoding factor, length penalty, query type specific boosts, and semantic similarity to the query.
        """
        sentence_tokens_with_ids = [sub_token_id for word_tokens in self.tv_system.tokenize_text(sentence) for _, sub_token_id in word_tokens]
        sentence_vector = self.tv_system.combine_sub_token_vectors(sentence_tokens_with_ids)

        avg_query_vector = np.mean([np.array(qv) for qv in query_vectors], axis=0).tolist()
        query_sentence_semantic_similarity = self._cosine_similarity(avg_query_vector, sentence_vector)
        
        length_score = 1.0
        if len(sentence.split()) < 5 or len(sentence.split()) > 30:
            length_score = 0.5
        
        query_type_boost = 1.0
        query_type = self._get_query_type(query)
        
        if query_type == "definition":
            if any(k in sentence.lower() for k in ["is a", "are a", "refers to", "can be defined as"]):
                query_type_boost *= 1.8
        elif query_type == "why":
            if any(k in sentence.lower() for k in ["due to", "because", "reason is", "importance"]):
                query_type_boost *= 1.8
        elif query_type == "how":
            if any(k in sentence.lower() for k in ["by using", "through", "involves", "process"]):
                query_type_boost *= 1.8
        elif query_type == "related_to":
            if any(k in sentence.lower() for k in ["related to", "similar to", "differs from", "connects with"]):
                query_type_boost *= 1.8
        elif query_type == "effect_consequence":
            if any(k in sentence.lower() for k in ["consequence", "effect", "impact", "outcome"]):
                query_type_boost *= 1.8

        for conv_token in query_classification["converging_tokens"]:
            if conv_token.lower() in sentence.lower():
                query_type_boost *= 1.5
        for axis_ind in query_classification["axis_indicators"]:
            if axis_ind.lower() in sentence.lower():
                query_type_boost *= 1.3

        factuality_boost = 1.0
        factual_keywords = ["developed by", "founded in", "first introduced", "number of", "consists of", "includes", "examples include", "such as", "specifically", "e.g.", "i.e.", "defined as"]
        
        proper_noun_count = 0
        words_in_sentence = sentence.split()
        if words_in_sentence:
            for i, word in enumerate(words_in_sentence):
                if word[0].isupper() and (i > 0 or (i == 0 and not sentence[0].islower())) and word.lower() not in ["the", "a", "an", "in", "on", "at", "for", "with", "as", "by", "of", "is", "are", "was", "were"]:
                    proper_noun_count += 1
            
        if any(keyword in sentence.lower() for keyword in factual_keywords) or (proper_noun_count > 0 and len(words_in_sentence) > 5):
            factuality_boost *= 1.5
        
        if len(words_in_sentence) < 10 and query_density < 0.2:
            factuality_boost *= 0.7
        
        score = (query_sentence_semantic_similarity * 0.7) + \
                (chain_relevance * 0.3) * self.relevance_scaling_factor + \
                (related_concept_density * 0.05) + \
                (positional_factor * 0.05) * query_type_boost * factuality_boost
        return score

    def _get_related_chains_from_path(self, base_chain_path: str, all_chains: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Identifies and returns chains related to a given base_chain_path within the same conceptual node/sub-node.
        Focuses on expanding to different axes (what, why, how) for broader context.
        """
        related_chains = []
        path_components = base_chain_path.split('.')
        if len(path_components) < 2:
            return []
        
        conceptual_parent_path = ".".join(path_components[:-2])
        if not conceptual_parent_path:
            return []

        for chain_id, chain_data in all_chains.items():
            current_chain_path = chain_data["path"]
            if current_chain_path.startswith(conceptual_parent_path) and current_chain_path != base_chain_path:
                current_chain_path_components = current_chain_path.split('.')
                base_chain_axis = path_components[-2] if len(path_components) >= 2 else ""
                current_chain_axis = current_chain_path_components[-2] if len(current_chain_path_components) >= 2 else ""
                
                if base_chain_axis != current_chain_axis:
                    related_chains.append(chain_data)
        return related_chains

    def generate_answer_from_chains(self, relevant_chains: List[Dict[str, Any]], query: str, query_classification: Dict[str, Any], max_sentences: int = 200) -> str:
        """
        Combines content from relevant chains to form a cohesive answer.
        Extracts key sentences/phrases and scores them.
        """
        if not relevant_chains:
            return "I could not find relevant information for your query."

        all_candidate_sentences = []
        query_vectors = self.tv_system.get_query_vectors(query)
        if not query_vectors:
            return "I could not vectorize your query."

        tokenized_query_words = self.tv_system.handle_query(query)
        query_token_ids_set = set([sub_token_id for word_tokens in tokenized_query_words for _, sub_token_id in word_tokens])

        all_relevant_chain_token_ids = set()
        for chain in relevant_chains:
            all_relevant_chain_token_ids.update(chain["token_ids"])

        chains_to_process = []
        processed_chain_ids = set()

        for chain in relevant_chains:
            chains_to_process.append(chain)
            processed_chain_ids.add(chain["chain_id"])
            
            related_chains_for_this_path = self._get_related_chains_from_path(chain["path"], self.tv_system.chains)
            for related_chain_data in related_chains_for_this_path:
                if related_chain_data["chain_id"] not in processed_chain_ids:
                    related_chain_data["relevance_score"] = chain["relevance_score"] * 0.7
                    chains_to_process.append(related_chain_data)
                    processed_chain_ids.add(related_chain_data["chain_id"])

        for chain in chains_to_process:
            chain_id = chain["chain_id"]
            chain_relevance = chain["relevance_score"]
            original_content = self.tv_system.chains[chain_id]["original_content"]
            
            sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s', original_content)
            
            for sentence in sentences:
                if sentence.strip():
                    sentence_tokens_with_ids = [sub_token_id for word_tokens in self.tv_system.tokenize_text(sentence) for _, sub_token_id in word_tokens]
                    sentence_token_ids_set = set(sentence_tokens_with_ids)
                    
                    query_density = len(query_token_ids_set.intersection(sentence_token_ids_set)) / max(1, len(sentence_token_ids_set))
                    related_concept_density = len(all_relevant_chain_token_ids.intersection(sentence_token_ids_set)) / max(1, len(sentence_token_ids_set))
                    
                    chain_path = chain["path"]
                    positional_factor = 1.0
                    if "description" in chain_path.lower() or "what" in chain_path.lower():
                        positional_factor = 1.2

                    sentence_score = self._score_sentence(sentence.strip(), query_token_ids_set, chain_relevance, query_density, related_concept_density, positional_factor, query_vectors, query_classification, query)
                    
                    sentence_vector = self.tv_system.combine_sub_token_vectors(sentence_tokens_with_ids)

                    all_candidate_sentences.append({
                        "sentence": sentence.strip(),
                        "score": sentence_score,
                        "chain_id": chain_id,
                        "path": chain["path"],
                        "vector": sentence_vector
                    })
        
        sorted_sentences = sorted(all_candidate_sentences, key=lambda x: x["score"], reverse=True)
        selected_sentences_data = []
        selected_sentence_vectors = []

        for sentence_data in sorted_sentences:
            sentence_text = sentence_data["sentence"]
            sentence_vector = sentence_data["vector"]
            
            is_redundant = False
            for selected_vec in selected_sentence_vectors:
                if self._cosine_similarity(sentence_vector, selected_vec) > 0.6:
                    is_redundant = True
                    break
            
            if not is_redundant:
                selected_sentences_data.append(sentence_data)
                selected_sentence_vectors.append(sentence_vector)
            
            if len(selected_sentences_data) >= max_sentences:
                break

        synthesized_answer = self._synthesize_answer_with_axis_prioritization(selected_sentences_data, query_vectors, self._get_query_type(query), query_token_ids_set, all_relevant_chain_token_ids, query, query_classification)
        
        return synthesized_answer

    def _synthesize_answer_with_axis_prioritization(self, candidate_sentences_data: List[Dict[str, Any]], query_vectors: List[List[float]], query_type: str, query_token_ids_set: Set[str], all_relevant_chain_token_ids: Set[str], original_query: str, query_classification: Dict[str, Any], max_words: int = 500) -> str:
        """
        Synthesizes an answer from selected sentences, prioritizing based on query type and axis.
        """
        final_answer_sentences = []
        current_word_count = 0
        
        axis_keyword_map = {
            "definition": "What",
            "why": "Why",
            "how": "How",
            "related_to": "Related",
            "effect_consequence": "Consequence"
        }
        primary_axis_indicator = next(iter(query_classification["axis_indicators"]), None)
        
        if primary_axis_indicator and query_type != "general":
            axis_specific_sentences = [s for s in candidate_sentences_data if f".axes.{primary_axis_indicator}" in s["path"].lower()]
            axis_specific_sentences = sorted(axis_specific_sentences, key=lambda x: x["score"], reverse=True)
            
            for sentence_data in axis_specific_sentences:
                sentence = sentence_data["sentence"]
                tag = axis_keyword_map.get(primary_axis_indicator, "Content")
                formatted_sentence = f"({tag}) {sentence}"
                if current_word_count + len(sentence.split()) <= max_words:
                    final_answer_sentences.append(formatted_sentence)
                    current_word_count += len(sentence.split())
                else: break
        
        for sentence_data in candidate_sentences_data:
            if current_word_count >= max_words: break
            
            sentence = sentence_data["sentence"]
            if any(sentence in fa for fa in final_answer_sentences): continue
            
            tag = "Content"
            if "description" in sentence_data["path"].lower():
                tag = "Description"
            path_parts = sentence_data["path"].lower().split('.')
            for p_idx, part in enumerate(path_parts):
                if part == "axes" and p_idx + 1 < len(path_parts):
                    axis_from_path = path_parts[p_idx + 1]
                    tag = axis_keyword_map.get(axis_from_path, tag)
                    break
            
            formatted_sentence = f"({tag}) {sentence}"
            if current_word_count + len(sentence.split()) <= max_words:
                final_answer_sentences.append(formatted_sentence)
                current_word_count += len(sentence.split())

        if not final_answer_sentences:
            return "I could not find relevant information to form a comprehensive answer."
        
        return "\n\n".join(final_answer_sentences)

    def _classify_query_tokens(self, tokenized_query_words: List[List[Tuple[str, str]]]) -> Dict[str, Any]:
        """
        Classifies query tokens into 'diverging' (general question words) and 'converging' (specific concepts).
        Also identifies potential 'axis' indicators (what, why, how, etc.) with nuance,
        and now explicitly handles multi-word concepts using semantic similarity.
        """
        diverging_tokens = set()
        converging_tokens = set()
        axis_indicators = set()
        query_token_vectors: List[List[float]] = []
        identified_converging_concepts = set()

        def get_full_token_string(word_tokens_list):
            return "".join([t for t, _ in word_tokens_list]).lower()

        full_query_string = " ".join([get_full_token_string(w) for w in tokenized_query_words])
        print(f"\n--- _classify_query_tokens Debug for Query: \"{full_query_string}\" ---")
        print(f"Raw tokenized query words: {[[t for t, _ in w] for w in tokenized_query_words]}")

        definitive_functional_indices = set()
        word_to_full_token_string = [get_full_token_string(w) for w in tokenized_query_words]

        for i, full_word in enumerate(word_to_full_token_string):
            if full_word in self.pure_diverging_words:
                diverging_tokens.add(full_word)
                definitive_functional_indices.add(i)
                print(f"  [CLASSIFIED_FINAL] Diverging Token: '{full_word}' (Index: {i})")
                
                if full_word in self.potential_axis_keywords:
                    if full_word in self.pure_diverging_words and full_word in {"what", "how", "why", "when", "where", "who"}:
                        axis_indicators.add(full_word)
                        definitive_functional_indices.add(i)
                        print(f"  [CLASSIFIED_FINAL] Interrogative Axis Indicator: '{full_word}' (Index: {i})")
                    elif full_word in self.potential_axis_keywords and full_word not in self.pure_diverging_words:
                        axis_indicators.add(full_word)
                        definitive_functional_indices.add(i)
                        print(f"  [CLASSIFIED_FINAL] Semantic Axis Indicator: '{full_word}' (Index: {i})")

                word_token_ids = [token_id for _, token_id in tokenized_query_words[i]]
                word_vector = self.tv_system.combine_sub_token_vectors(word_token_ids)
                if word_vector:
                    query_token_vectors.append(word_vector)

        print(f"Diverging Tokens (after First Pass - Final): {list(diverging_tokens)}")
        print(f"Axis Indicators (after First Pass - Final): {list(axis_indicators)}")
        print(f"Definitively Functional Indices: {definitive_functional_indices}")

        potential_converging_matches = []

        if self.tv_system.all_concept_vectors:
            max_concept_phrase_length = 5
            dynamic_phrases_for_concepts = []

            for i in range(len(tokenized_query_words)):
                if i in definitive_functional_indices: 
                    continue

                for j in range(i, min(len(tokenized_query_words), i + max_concept_phrase_length)):
                    if any(idx in definitive_functional_indices for idx in range(i, j+1)): 
                        continue

                    phrase_word_tokens = [token for word_list in tokenized_query_words[i:j+1] for token in word_list]
                    if not phrase_word_tokens: continue

                    phrase = " ".join(word_to_full_token_string[i:j+1])
                    original_indices = list(range(i, j+1))
                    phrase_words_list = [t for t, _ in phrase_word_tokens]

                    if self._is_relational_phrase(phrase_words_list):
                        print(f"  [Skipping Phrase for Concept Match (Dynamic)] '{phrase}' (Indices: {original_indices}) because it is a relational phrase.")
                        continue

                    dynamic_phrases_for_concepts.append((phrase, phrase_word_tokens, i, j, original_indices))

            print(f"Dynamic Generated Phrases for Concepts (after initial functional/relational filtering): {[ (p, s, e) for p,_,s,e, _ in dynamic_phrases_for_concepts ]}")

            for phrase, phrase_word_tokens, start_idx, end_idx, original_indices in dynamic_phrases_for_concepts:
                phrase_vector = self.tv_system.combine_sub_token_vectors([token_id for _, token_id in phrase_word_tokens])
                if not phrase_vector: continue

                for concept_name, concept_vec in self.tv_system.all_concept_vectors:
                    if phrase == concept_name:
                        if len(phrase.split()) > 1:
                            priority = 100.0
                            print(f"  [Temp Match] EXACT MULTI-WORD MATCHED as Concept: '{phrase}' (Indices: {original_indices}, Priority: {priority})")
                        else:
                            priority = 10.0
                            print(f"  [Temp Match] EXACT SINGLE-WORD MATCHED as Concept: '{phrase}' (Indices: {original_indices}, Priority: {priority})")
                        potential_converging_matches.append((phrase, original_indices, priority))
                        break
                    else:
                        sim = self._cosine_similarity(phrase_vector, concept_vec)
                        if sim > 0.8:
                            if not any(match[0] == phrase for match in potential_converging_matches if match[2] == 10.0):
                                potential_converging_matches.append((phrase, original_indices, sim * 5.0))
                                print(f"  [Temp Match] MATCHED as Concept (Semantic): '{phrase}' (Sim: {sim:.4f}, Indices: {original_indices})")

            print(f"  Potential Converging Matches (After Semantic Pass, Before Sorting - top 5): {potential_converging_matches[:5]}...")
            potential_converging_matches.sort(key=lambda x: (len(x[0].split()), x[2]), reverse=True)
            print(f"  Potential Converging Matches (After Sorting for Overlap Resolution - top 5): {potential_converging_matches[:5]}...")
            
            used_word_indices_for_concepts = set()
            for phrase, original_indices, priority_score in potential_converging_matches:
                print(f"\n  [OVERLAP_DEBUG] Processing phrase: '{phrase}' (Indices: {original_indices}, Priority: {priority_score})")
                print(f"    Current used_word_indices_for_concepts: {used_word_indices_for_concepts}")
                print(f"    Definitive functional indices: {definitive_functional_indices}")
                
                overlaps_with_used_concepts = any(idx in used_word_indices_for_concepts for idx in original_indices)
                overlaps_with_functional = any(idx in definitive_functional_indices for idx in original_indices)
                
                print(f"    Condition 1 (No overlap with used concepts): {not overlaps_with_used_concepts}")
                print(f"    Condition 2 (No overlap with functional words): {not overlaps_with_functional}")
                
                if not overlaps_with_used_concepts and \
                   not overlaps_with_functional:
                    identified_converging_concepts.add(phrase)
                    for idx in original_indices:
                        used_word_indices_for_concepts.add(idx)
                    print(f"  SELECTED Converging Concept: '{phrase}' (Indices: {original_indices})")
                else:
                    print(f"  SKIPPING phrase '{phrase}' due to overlap conditions.")

            print(f"Identified Multi-word Converging Concepts (after Consolidation): {identified_converging_concepts}")
            print(f"Used Word Indices (Concepts): {used_word_indices_for_concepts}")

            for i, word_tokens in enumerate(tokenized_query_words):
                if i not in definitive_functional_indices and i not in used_word_indices_for_concepts: 
                    full_word = get_full_token_string(word_tokens)
                    identified_converging_concepts.add(full_word)
                    print(f"  DEFAULT CLASSIFIED as Converging (Individual Word - Fallback): '{full_word}' (Index: {i})")

            for concept in identified_converging_concepts:
                if concept not in diverging_tokens and concept not in axis_indicators:
                    converging_tokens.add(concept)
                else:
                    print(f"  [FILTERED] '{concept}' was a potential converging concept but is also a Diverging/Axis token.")

        query_str_lower = " ".join(word_to_full_token_string)
        if "what is" in query_str_lower or "what are" in query_str_lower:
            print(f"Special handling for 'what is'/ 'what are' phrase detected.")
            if "what" in word_to_full_token_string: 
                axis_indicators.add("what")
                print(f"  Explicitly added 'what' to Axis Indicators.")
            if "is" in diverging_tokens: 
                pass
            else:
                diverging_tokens.add("is")
                print(f"  Explicitly added 'is' to Diverging Tokens.")
            if "are" in diverging_tokens: 
                pass
            else:
                diverging_tokens.add("are")
                print(f"  Explicitly added 'are' to Diverging Tokens.")
            
            if "is" in converging_tokens: 
                converging_tokens.remove("is")
                print(f"  Removed 'is' from Converging Tokens due to 'what is' phrase.")
            if "are" in converging_tokens: 
                converging_tokens.remove("are")
                print(f"  Removed 'are' from Converging Tokens due to 'what are' phrase.")

        print(f"\nFinal Diverging Tokens: {list(diverging_tokens)}")
        print(f"Final Converging Tokens: {list(converging_tokens)}")
        print(f"Final Axis Indicators: {list(axis_indicators)}")
        print(f"  [DEBUG_CLASSIFY] Returning: {{'diverging_tokens': {list(diverging_tokens)}, 'converging_tokens': {list(converging_tokens)}, 'axis_indicators': {list(axis_indicators)}}})")

        return {
            "diverging_tokens": list(diverging_tokens),
            "converging_tokens": list(converging_tokens),
            "axis_indicators": list(axis_indicators),
            "query_token_vectors": query_token_vectors
        }
