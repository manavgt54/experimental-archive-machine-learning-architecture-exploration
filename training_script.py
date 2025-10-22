import json
import random
import numpy as np
from typing import List, Dict, Any, Set, Tuple
from tokenization_vectorization_system import TokenizationVectorizationSystem
from reasoning_system import ReasoningSystem
import re
from itertools import combinations
import time
import torch
import torch.nn as nn
import torch.optim as optim
from reasoning_system import ChainPredictor # Import ChainPredictor

class TrainingScript:
    def __init__(self, tv_system: TokenizationVectorizationSystem, reasoning_system: ReasoningSystem):
        self.tv_system = tv_system
        self.reasoning_system = reasoning_system
        self.training_dataset: List[Dict[str, Any]] = []
        self.predictor_training_data: List[Tuple[torch.Tensor, torch.Tensor]] = [] # New: Stores (query_embedding, target_vector_for_chains)
        self.predictor_learning_rate: float = 0.001
        self.predictor_epochs: int = 5
        self.criterion = nn.BCEWithLogitsLoss() # For multi-label classification
        # self.optimizer will be initialized in the train method

    def _generate_synthetic_dataset(self, num_questions: int = 500):
        """
        Generates a synthetic dataset of questions based on the structure of the manual_quality_dataset.
        This focuses on 'what', 'how', 'why' questions for various concepts, and mixed questions.
        """
        print(f"Generating synthetic dataset with {num_questions} questions...")
        dataset = self.tv_system.raw_dataset  # Access the raw dataset stored in tv_system
        if not dataset:
            print("Error: Raw dataset not loaded in TokenizationVectorizationSystem.")
            return

        all_concepts_with_paths = []

        # Traverse the dataset to find all concepts and their paths
        if "universal_node" in dataset:
            for node_data in dataset["universal_node"].get("nodes", []):
                node_name = node_data.get("node_name", "")
                node_id = node_data.get('node_id', f"NODE_{random.randint(0, 999):03d}")  # Ensure node_id exists, fallback if not
                node_path = f"root.universal_node.nodes.{node_id}"
                if node_name:
                    all_concepts_with_paths.append({"name": node_name, "path": node_path, "type": "node"})

                for sn_idx, sub_node_data in enumerate(node_data.get("sub_nodes", [])):
                    sub_node_name = sub_node_data.get("sub_node_name", "")
                    sub_node_id = sub_node_data.get('sub_node_id', f"SN_{random.randint(0, 999):03d}")  # Ensure sub_node_id exists, fallback
                    sub_node_path = f"{node_path}.sub_nodes.{sub_node_id}"  # Use sub_node_id
                    if sub_node_name:
                        all_concepts_with_paths.append({"name": sub_node_name, "path": sub_node_path, "type": "sub_node"})

                    # Handle nested sub_nodes if applicable, adjust path as needed
                    for ssn_idx, nested_sub_node_data in enumerate(sub_node_data.get("sub_nodes", [])):
                        nested_sub_node_name = nested_sub_node_data.get("sub_node_name", "")
                        nested_sub_node_id = nested_sub_node_data.get('sub_node_id', f"SSN_{random.randint(0, 999):03d}")  # Ensure nested_sub_node_id exists, fallback
                        nested_sub_node_path = f"{sub_node_path}.sub_nodes.{nested_sub_node_id}"  # Use nested_sub_node_id
                        if nested_sub_node_name:
                            all_concepts_with_paths.append({"name": nested_sub_node_name, "path": nested_sub_node_path, "type": "nested_sub_node"})

        # Define question templates and corresponding expected axes
        question_templates = {
            "what": ["What is {}?", "Define {}?"],
            "how": ["How does {} work?", "Explain the process of {}?"],
            "why": ["Why is {} important?", "What is the importance of {}?"],
            "how_and_why_mixed": ["How does {} work and why is {} important?", "Explain the process of {} and its its importance."]
        }

        generated_count = 0
        while generated_count < num_questions:
            if not all_concepts_with_paths:
                print("Not enough concepts found in the dataset to generate questions.")
                break

            # Randomly decide whether to generate a single-concept or mixed-concept question
            # Ensure there are at least two concepts for mixed questions
            if len(all_concepts_with_paths) >= 2 and random.random() < 0.5:  # 50% chance for mixed questions if possible
                # Generate a mixed-concept question
                concept1 = random.choice(all_concepts_with_paths)
                concept2 = random.choice(all_concepts_with_paths)
                while concept1 == concept2:
                    concept2 = random.choice(all_concepts_with_paths)

                concept1_name = concept1["name"]
                concept2_name = concept2["name"]
                concept1_path = concept1["path"]
                concept2_path = concept2["path"]

                chosen_axis_type = "how_and_why_mixed"
                if chosen_axis_type in question_templates:
                    question_template = random.choice(question_templates[chosen_axis_type])
                    query = question_template.format(concept1_name, concept2_name)

                    expected_concepts = [concept1_name, concept2_name]
                    expected_axes = ["how", "why"]

                    self.training_dataset.append({
                        "query": query,
                        "expected_concepts": expected_concepts,
                        "expected_axes": expected_axes,
                        "concept_path": [concept1_path, concept2_path]
                    })
                    generated_count += 1
                else:
                    print(f"Warning: Mixed question template '{chosen_axis_type}' not found.")
                    break
            else:
                # Generate a single-concept question
                concept = random.choice(all_concepts_with_paths)
                concept_name = concept["name"]
                concept_path = concept["path"]

                # Choose from the single-concept question types
                single_concept_axis_types = ["what", "how", "why"]
                chosen_axis_type = random.choice(single_concept_axis_types)

                if chosen_axis_type in question_templates:
                    question_template = random.choice(question_templates[chosen_axis_type])
                    query = question_template.format(concept_name)

                    expected_concepts = [concept_name]
                    expected_axes = [chosen_axis_type]  # The axis is the chosen type

                    self.training_dataset.append({
                        "query": query,
                        "expected_concepts": expected_concepts,
                        "expected_axes": expected_axes,
                        "concept_path": [concept_path]
                    })
                    generated_count += 1
                else:
                    print(f"Warning: Single-concept question template '{chosen_axis_type}' not found.")
                    break
        print(f"✅ Generated {len(self.training_dataset)} synthetic questions.")


    def _evaluate_answer_heuristic(self, query: str, generated_answer: str, expected_concepts: List[str], expected_axes: List[str]) -> Tuple[bool, bool, Dict[str, float], str, List[float]]:
        """
        Heuristically evaluates if the generated answer is 'correct' for the prototype.
        This will check for the presence of expected concepts and alignment with expected axes.
        Returns correctness status, generic status, a dictionary of detailed scores, a feedback tip, and a feedback vector.
        """
        generated_answer_lower = generated_answer.lower()
        is_generic_answer = False
        feedback_tips: List[str] = []  # Initialize list to store feedback tips
        
        # Metrics to return
        metrics = {
            "semantically_present_concepts_sim": 0.0,
            "simplified_axis_present_sim": 0.0,
            "overall_query_answer_semantic_match_sim": 0.0,
        }

        # New: Check for presence of concepts using semantic similarity
        semantically_present_concepts = False
        if generated_answer:
            # Re-encode if not provided (for standalone calls)
            query_embedding_for_concepts = self.tv_system.model.encode(query, convert_to_tensor=True)
            answer_embedding_for_concepts = self.tv_system.model.encode(generated_answer, convert_to_tensor=True)
            
            if query_embedding_for_concepts is not None and answer_embedding_for_concepts is not None:
                # We want to check if the *concepts* are present in the answer.
                # So, we encode each expected concept and compare with the answer embedding.
                for concept in expected_concepts:
                    concept_embedding = self.tv_system.model.encode(concept, convert_to_tensor=True)
                    if concept_embedding is not None:
                        sim = self.tv_system._cosine_similarity_transformer(answer_embedding_for_concepts, concept_embedding)  # Compare answer to concept
                        # Ensure sim is a float before comparison. If it's a tensor with one element, extract it.
                        if hasattr(sim, 'item'):
                            sim_value = sim.item()
                        else:
                            sim_value = float(sim)  # Already a float

                        if sim_value > 0.325:  # Previously 0.25, increased by 30% (0.25 * 1.3 = 0.325)
                            semantically_present_concepts = True
                            metrics["semantically_present_concepts_sim"] = max(metrics["semantically_present_concepts_sim"], sim_value)
                            # Keep iterating to find the best semantic match for concepts, do not break early.
        if semantically_present_concepts and metrics["semantically_present_concepts_sim"] > 0.75:  # High bar for strong concept presence
            pass  # Concept is strongly present, good.
        else:
            semantically_present_concepts = False  # Reconfirm if not strongly present

        # New: Semantic similarity check for axis presence, extracting axis-indicating phrases from answer
        simplified_axis_present_sim = False
        best_axis_sim = 0.0

        if generated_answer:
            # 1. Try to extract structural tags from the generated answer (e.g., == What: ==)
            structural_tags = re.findall(r'\((.*?)\)', generated_answer)
            potential_axis_phrases = [tag.lower() for tag in structural_tags]
            
            # 2. Add general axis-related words for broader coverage
            general_axis_indicators = ["what", "how", "why", "when", "where", "who", "process", "definition", "importance", "reason", "context", "impact", "effects", "consequences", "role", "function", "explain", "describes", "describing", "description", "content", "summary", "overview", "details"]
            for word in generated_answer_lower.split():
                if word in general_axis_indicators:
                    potential_axis_phrases.append(word)

            # Remove duplicates
            potential_axis_phrases = list(set(potential_axis_phrases))

            # 3. Perform semantic similarity for each potential axis phrase against expected axes
            for expected_axis in expected_axes:
                expected_axis_embedding = self.tv_system.model.encode(expected_axis, convert_to_tensor=True)
                if expected_axis_embedding is None: continue

                for phrase in potential_axis_phrases:
                    phrase_embedding = self.tv_system.model.encode(phrase, convert_to_tensor=True)
                    if phrase_embedding is None: continue

                    axis_sim = self.tv_system._cosine_similarity_transformer(expected_axis_embedding, phrase_embedding)
                    if hasattr(axis_sim, 'item'):
                        axis_sim_value = axis_sim.item()
                    else:
                        axis_sim_value = float(axis_sim)

                    if axis_sim_value > 0.52:  # Previously 0.40, increased by 30% (0.40 * 1.3 = 0.52)
                        simplified_axis_present_sim = True
                        best_axis_sim = max(best_axis_sim, axis_sim_value)

                # Also check overall semantic similarity of the generated answer to the expected axis
                if answer_embedding_for_concepts is not None and expected_axis_embedding is not None:
                    overall_answer_axis_sim = self.tv_system._cosine_similarity_transformer(answer_embedding_for_concepts, expected_axis_embedding)
                    if hasattr(overall_answer_axis_sim, 'item'):
                        overall_answer_axis_sim_value = overall_answer_axis_sim.item()
                    else:
                        overall_answer_axis_sim_value = float(overall_answer_axis_sim)

                    if overall_answer_axis_sim_value > 0.455:  # Previously 0.35, increased by 30% (0.35 * 1.3 = 0.455)
                        simplified_axis_present_sim = True
                        best_axis_sim = max(best_axis_sim, overall_answer_axis_sim_value)

                # Add a check for definitional keywords if the expected axis is 'what' or 'define'
                if "what" in expected_axis.lower() or "define" in expected_axis.lower():
                    definitional_keywords = ["is a", "refers to", "can be defined as", "encompasses", "involves", "the study of", "the application of", "a form of"]
                    if any(keyword in generated_answer_lower for keyword in definitional_keywords):
                        if overall_answer_axis_sim_value > 0.26:  # Previously 0.20, increased by 30% (0.20 * 1.3 = 0.26)
                            simplified_axis_present_sim = True
                            best_axis_sim = max(best_axis_sim, 0.78)  # Previously 0.60, increased by 30% (0.60 * 1.3 = 0.78)

        metrics["simplified_axis_present_sim"] = best_axis_sim

        # Overall semantic similarity between query and generated answer
        overall_semantic_match = False
        if generated_answer:
            query_embedding_overall = self.tv_system.model.encode(query, convert_to_tensor=True)
            answer_embedding_overall = self.tv_system.model.encode(generated_answer, convert_to_tensor=True)

            if query_embedding_overall is not None and answer_embedding_overall is not None:
                overall_sim = self.tv_system._cosine_similarity_transformer(query_embedding_overall, answer_embedding_overall)
                if hasattr(overall_sim, 'item'):
                    overall_sim_value = overall_sim.item()
                else:
                    overall_sim_value = float(overall_sim)
                
                if overall_sim_value > 0.30:  # Moderate threshold for overall semantic match
                    overall_semantic_match = True
                metrics["overall_query_answer_semantic_match_sim"] = overall_sim_value

        # Combined correctness criteria
        is_correct = (
            metrics["semantically_present_concepts_sim"] > 0.26 and  # Previously 0.20, increased by 30% (0.20 * 1.3 = 0.26)
            metrics["simplified_axis_present_sim"] > 0.26 and       # Previously 0.20, increased by 30% (0.20 * 1.3 = 0.26)
            metrics["overall_query_answer_semantic_match_sim"] > 0.39  # Previously 0.30, increased by 30% (0.30 * 1.3 = 0.39)
        )

        # Generate feedback tips if not correct
        if not is_correct:
            if metrics["semantically_present_concepts_sim"] <= 0.26:  # Adjusted threshold
                feedback_tips.append("Concepts not semantically present enough.")
            if metrics["simplified_axis_present_sim"] <= 0.26:  # Adjusted threshold
                feedback_tips.append("Axis alignment insufficient.")
            if metrics["overall_query_answer_semantic_match_sim"] <= 0.39:  # Adjusted threshold
                feedback_tips.append("Overall query-answer semantic match too low.")

        # Determine if the answer is generic
        if not generated_answer or len(generated_answer.split()) < 5:
            is_generic_answer = True
            feedback_tips.append("Answer was too short/empty (generic).")
        elif not overall_semantic_match and metrics["overall_query_answer_semantic_match_sim"] < 0.234:  # Previously 0.18, increased by 30% (0.18 * 1.3 = 0.234)
            is_generic_answer = True
            feedback_tips.append("Answer's overall semantic match was too low (generic).")

        # Generate feedback vector
        feedback_tip_string = " | ".join(feedback_tips)
        feedback_vector = self.tv_system.generate_feedback_vector(query, generated_answer, metrics, is_correct, feedback_tip_string)

        return is_correct, is_generic_answer, metrics, feedback_tip_string, feedback_vector

    def _evaluate_and_boost_chain_combinations(self, query: str, initial_relevant_chains: List[Dict[str, Any]], expected_concepts: List[str], expected_axes: List[str], query_classification: Dict[str, Any], learning_rate: float = 0.1) -> bool:
        """
        Generates combinations of initial_relevant_chains, evaluates them, and boosts all chains
        that contribute to a 'strictly true' answer.
        Returns True if at least one combination results in a 'correct' answer, False otherwise.
        """
        found_correct_combination = False
        
        # Sort initial chains by relevance to prioritize more promising combinations
        sorted_initial_chains = sorted(initial_relevant_chains, key=lambda x: x["relevance_score"], reverse=True)

        # Dynamically determine max_combination_length based on number of converging tokens AND axis indicators
        num_converging_tokens = len(query_classification["converging_tokens"])
        num_axis_indicators = len(query_classification["axis_indicators"])
        
        # The core idea is that each converging token and each distinct axis indicator represents a "conceptual unit"
        # that might require a separate chain (or a combination of chains).
        # We'll use the total number of these units to determine the max combination length.
        total_conceptual_units = num_converging_tokens + num_axis_indicators

        # Cap the dynamic_max_combination_length at a reasonable number (e.g., 4) to avoid combinatorial explosion
        # and ensure it's at least 1 if there are any conceptual units.
        dynamic_max_combination_length = min(max(1, total_conceptual_units), 4) # Ensure at least 1, cap at 4

        print(f"    [EXPLORE_DEBUG] Dynamically set max_combination_length: {dynamic_max_combination_length} based on {num_converging_tokens} converging tokens and {num_axis_indicators} axis indicators.")
        print(f"    [DEBUG_COMBOS] Length of sorted_initial_chains: {len(sorted_initial_chains)}. Max combination length: {dynamic_max_combination_length}") # NEW DEBUG PRINT
        print(f"    [DEBUG_COMBOS] First 5 elements of sorted_initial_chains: {sorted_initial_chains[:5]}") # NEW DEBUG PRINT

        # Generate combinations
        for L in range(1, dynamic_max_combination_length + 1):
            print(f"      [DEBUG_COMBOS] --- Trying combinations of length L={L} ---") # NEW DEBUG PRINT
            for combo in combinations(sorted_initial_chains, L):
                current_combo_chains = list(combo)
                combo_chain_ids = [c["chain_id"] for c in current_combo_chains]
                print(f"        [DEBUG_COMBOS] Generated combo: {combo_chain_ids}") # NEW DEBUG PRINT

                print(f"    [EXPLORE] Evaluating combination of chains: {combo_chain_ids}")

                # Generate answer from the current combination
                tokenized_query_words = self.tv_system.handle_query(query) # Recalculate to ensure consistency, though could be passed if optimized
                generated_answer = self.reasoning_system.generate_answer_from_chains(current_combo_chains, query, query_classification, max_sentences=200)
                
                # Print the generated answer for verbosity control
                print(f"    [GENERATED] Answer: {generated_answer[:150]}...")  # Truncate for brevity

                is_correct, is_generic_answer, metrics, feedback_tip, feedback_vector = self._evaluate_answer_heuristic(query, generated_answer, expected_concepts, expected_axes)
                print(f"    [EVAL] Semantically Present Concepts Sim: {metrics['semantically_present_concepts_sim']:.4f}, Axis Present Sim: {metrics['simplified_axis_present_sim']:.4f}, Overall Query-Answer Sim: {metrics['overall_query_answer_semantic_match_sim']:.4f}, Correct: {is_correct}, Generic: {is_generic_answer}, Feedback: {feedback_tip}, Feedback_Vector (truncated): {feedback_vector[:5]}...")

                # Train the reasoning system on the current query and outcome
                # Pass is_generic_answer, query_classification, and feedback_vector
                self.reasoning_system.train_on_query(query, is_correct, is_generic_answer, combo_chain_ids, query_classification, learning_rate, feedback_tip, feedback_vector)

                if is_correct:
                    found_correct_combination = True
                    print(f"    [BOOST] Correct combination found. Boosting chains: {combo_chain_ids}")
                    # Boost ALL chains in this correct combination
                    self.reasoning_system.train_on_query(query, True, False, combo_chain_ids, query_classification, learning_rate, "Correct answer, boosting.", feedback_vector)  # Also pass feedback_vector for positive feedback
                    
                    # NEW: Collect data for ChainPredictor training
                    query_embedding = self.tv_system.model.encode(query, convert_to_tensor=True)
                    if query_embedding is not None:
                        target_vector = torch.zeros(self.reasoning_system.num_chains)
                        for c_id in combo_chain_ids:
                            if c_id in self.reasoning_system.chain_id_to_idx:
                                target_vector[self.reasoning_system.chain_id_to_idx[c_id]] = 1.0
                        self.predictor_training_data.append((query_embedding, target_vector))
        return found_correct_combination

    def _train_chain_predictor(self):
        """
        Trains the ChainPredictor model using the collected predictor_training_data.
        """
        if not self.predictor_training_data:
            print("  Skipping ChainPredictor training: No training data collected.")
            return
        
        print(f"  Training ChainPredictor with {len(self.predictor_training_data)} samples for {self.predictor_epochs} epochs.")
        
        self.reasoning_system.chain_predictor.train()  # Set model to training mode
        
        for epoch in range(self.predictor_epochs):
            total_loss = 0
            random.shuffle(self.predictor_training_data)  # Shuffle data each epoch
            for query_embedding, target_vector in self.predictor_training_data:
                self.optimizer.zero_grad()
                
                # Ensure query_embedding is on the correct device (e.g., CPU, or GPU if available)
                output = self.reasoning_system.chain_predictor(query_embedding.unsqueeze(0))  # Add batch dimension
                loss = self.criterion(output, target_vector.unsqueeze(0))  # Add batch dimension for target
                
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            print(f"    Predictor Epoch {epoch+1}/{self.predictor_epochs}, Loss: {total_loss / len(self.predictor_training_data):.4f}")
        
        self.reasoning_system.chain_predictor.eval()  # Set model back to evaluation mode
        print("  ChainPredictor training complete.")

    def train(self, num_epochs: int = 5):
        """
        Main training loop for the system.
        """
        # Initialize optimizer here to ensure chain_predictor exists
        self.optimizer = optim.Adam(self.reasoning_system.chain_predictor.parameters(), lr=self.predictor_learning_rate)

        if not self.training_dataset:
            self._generate_synthetic_dataset()
            if not self.training_dataset:
                print("Training skipped: No dataset generated.")
                return

        print(f"Starting training for {num_epochs} epochs over {len(self.training_dataset)} questions.")  # Removed max_retries_per_question from print

        last_save_time = time.time()  # Initialize last save time

        try:
            for epoch in range(num_epochs):
                print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
                random.shuffle(self.training_dataset)  # Shuffle questions each epoch

                for i, question_data in enumerate(self.training_dataset):
                    query = question_data["query"]
                    expected_concepts = question_data["expected_concepts"]
                    expected_axes = question_data["expected_axes"]

                    print(f"  Processing Question {i+1}/{len(self.training_dataset)}: '{query}'")

                    # Find a larger pool of relevant chains for exhaustive exploration
                    initial_relevant_chains = self.reasoning_system.find_relevant_chains(query, top_k=100)  # Increased top_k from 50 to 100

                    # New logic: Explore chain combinations, evaluate, and boost all contributing chains
                    # Pass query_classification here
                    tokenized_query_words = self.tv_system.handle_query(query)
                    query_classification = self.reasoning_system._classify_query_tokens(tokenized_query_words)
                    
                    has_any_correct_combination = self._evaluate_and_boost_chain_combinations(query, initial_relevant_chains, expected_concepts, expected_axes, query_classification, learning_rate=0.1)

                    # The predictor training data is now collected directly within _evaluate_and_boost_chain_combinations
                    # so we don't need to do it here based on has_any_correct_combination.

                    # Auto-save every 30 minutes
                    if time.time() - last_save_time >= 1800:  # 1800 seconds = 30 minutes
                        print("\n--- Auto-saving system state ---")
                        self.reasoning_system.save_state()
                        self.tv_system.save_processed_data()
                        last_save_time = time.time()
                        print("--- Auto-save complete ---\n")

                    if i % 50 == 0 and i != 0:  # Print progress every 50 questions
                        print(f"  Processed {i} questions in this epoch.")
                
                # Train the ChainPredictor after each epoch
                self._train_chain_predictor()
                
                # Save system state after each epoch
                self.reasoning_system.save_state()
                self.tv_system.save_processed_data()  # Save updated token embeddings

            print("\n--- Training Completed ---")

        except KeyboardInterrupt:
            print("\n--- Training Interrupted by User --- ")
            print("Attempting to save current state before exiting.")
            self.reasoning_system.save_state()
            self.tv_system.save_processed_data()
            print("State saved. Exiting training.")
        finally:
            # Ensure the model is saved even if other exceptions occur
            print("\n--- Ensuring final save of system state ---")
            self.reasoning_system.save_state()
            self.tv_system.save_processed_data()
            print("Final state save complete.")

if __name__ == "__main__":
    # Initialize TokenizationVectorizationSystem
    tv_system = TokenizationVectorizationSystem(embedding_dim=384) # CRITICAL FIX: Changed from 64 to 384
    # Attempt to load pre-processed data
    tv_system.load_processed_data("data/dataset_tokens_and_vectors.json")

    # If data wasn't loaded, process the raw dataset
    if not tv_system.chains:
        print("Pre-processed data not found or empty. Processing raw dataset...")
        tv_system.process_dataset("data/manual_quality_dataset.json")
        tv_system.save_processed_data("data/dataset_tokens_and_vectors.json")

    # Now, initialize the ReasoningSystem (ensuring tv_system.chains is populated)
    reasoning_system = ReasoningSystem(tv_system)
    reasoning_system.load_state()

    # Initialize and run the TrainingScript
    training_script = TrainingScript(tv_system, reasoning_system)
    training_script.train(num_epochs=5)

