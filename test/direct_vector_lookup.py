import json
import numpy as np
import sys
import os
from typing import List, Dict, Any, Tuple
import re
import random

print(f"Python Version: {sys.version}")
print(f"Sys Path: {sys.path}")
# Dynamically add the project root to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..')
sys.path.append(project_root)

from tokenization_vectorization_system import TokenizationVectorizationSystem
from reasoning_system import ReasoningSystem

# Define question templates and corresponding expected axes (copied from training_script.py)
question_templates = {
    "what": ["What is {}?", "Define {}."],
    "how": ["How does {} work?", "Explain the process of {}."],
    "why": ["Why is {} important?", "What is the importance of {}?"],
    "when": ["When was {} developed?", "What is the history of {}?"],
    "where": ["Where is {} applied?", "In what domains is {} used?"],
    "who": ["Who developed {}?", "Who are the key figures in {}?"],
    "effect_consequence": ["What are the effects of {}?", "What are the consequences of {}?"],
    "connections_context": ["How is {} related to other concepts?", "What is the context of {}?"],
    "how_and_why_mixed": ["How does {} work and why is {} important?", "Explain the process of {} and its importance."]
}

def _generate_test_questions(tv_system_local: TokenizationVectorizationSystem, num_questions: int = 20) -> List[Dict[str, Any]]:
    # print(f"Generating {num_questions} test questions...") # Commented out for reduced verbosity
    dataset = tv_system_local.raw_dataset
    if not dataset:
        print("Error: Raw dataset not loaded in TokenizationVectorizationSystem. Cannot generate questions.")
        return []

    all_concepts_with_paths = []
    if "universal_node" in dataset:
        for node_data in dataset["universal_node"].get("nodes", []):
            node_name = node_data.get("node_name", "")
            node_id = node_data.get('node_id', f"NODE_{random.randint(0, 999):03d}")
            node_path = f"root.universal_node.nodes.{node_id}"
            if node_name:
                all_concepts_with_paths.append({"name": node_name, "path": node_path, "type": "node"})

            for sn_idx, sub_node_data in enumerate(node_data.get("sub_nodes", [])):
                sub_node_name = sub_node_data.get("sub_node_name", "")
                sub_node_id = sub_node_data.get('sub_node_id', f"SN_{random.randint(0, 999):03d}")
                sub_node_path = f"{node_path}.sub_nodes.{sub_node_id}"
                if sub_node_name:
                    all_concepts_with_paths.append({"name": sub_node_name, "path": sub_node_path, "type": "sub_node"})
                
                for ssn_idx, nested_sub_node_data in enumerate(sub_node_data.get("sub_nodes", [])):
                    nested_sub_node_name = nested_sub_node_data.get("sub_node_name", "")
                    nested_sub_node_id = nested_sub_node_data.get('sub_node_id', f"SSN_{random.randint(0, 999):03d}")
                    nested_sub_node_path = f"{sub_node_path}.sub_nodes.{nested_sub_node_id}"
                    if nested_sub_node_name:
                        all_concepts_with_paths.append({"name": nested_sub_node_name, "path": nested_sub_node_path, "type": "nested_sub_node"})

    generated_questions = []
    while len(generated_questions) < num_questions:
        if not all_concepts_with_paths:
            print("No concepts found in the dataset to generate questions.")
            break

        # Only generate mixed questions
        if len(all_concepts_with_paths) >= 2:
            concept1 = random.choice(all_concepts_with_paths)
            concept2 = random.choice(all_concepts_with_paths)
            # Ensure concepts are not the exact same object
            while concept1 == concept2:
                concept2 = random.choice(all_concepts_with_paths)

            concept1_name = concept1["name"]
            concept2_name = concept2["name"]

            chosen_axis = "how_and_why_mixed"
            question_template = random.choice(question_templates[chosen_axis])
            query = question_template.format(concept1_name, concept2_name)

            expected_concepts = [concept1_name, concept2_name]
            expected_axes = ["how", "why"] # Expecting both axes to be addressed

            generated_questions.append({
                "query": query,
                "expected_concepts": expected_concepts,
                "expected_axes": expected_axes,
                "concept_path": [concept1["path"], concept2["path"]] # Store both paths
            })
        else:
            print("Not enough concepts to generate mixed questions. Skipping.")
            break
    # print(f"✅ Generated {len(generated_questions)} test questions.") # Commented out for reduced verbosity
    return generated_questions

def _evaluate_answer_heuristic(tv_system_local: TokenizationVectorizationSystem, reasoning_system_local: ReasoningSystem, query: str, generated_answer: str, expected_concepts: List[str], expected_axes: List[str]) -> Tuple[bool, bool, Dict[str, float]]:
    """
    Heuristically evaluates if the generated answer is 'correct' for the prototype.
    This will check for the presence of expected concepts and alignment with expected axes.
    Returns correctness status, generic status, and a dictionary of detailed scores.
    """
    generated_answer_lower = generated_answer.lower()
    is_generic_answer = False
    
    # Metrics to return
    metrics = {
        "semantically_present_concepts_sim": 0.0,
        "simplified_axis_present_sim": 0.0,
        "overall_query_answer_semantic_match_sim": 0.0,
    }

    # New: Check for presence of concepts using semantic similarity
    semantically_present_concepts = False
    if generated_answer:
        # Use Transformer for concept presence for better accuracy
        query_embedding_for_concepts = tv_system_local.model.encode(query, convert_to_tensor=True)
        answer_embedding_for_concepts = tv_system_local.model.encode(generated_answer, convert_to_tensor=True)
        
        if query_embedding_for_concepts is not None and answer_embedding_for_concepts is not None:
            # We want to check if the *concepts* are present in the answer.
            # So, we encode each expected concept and compare with the answer embedding.
            for concept in expected_concepts:
                concept_embedding = tv_system_local.model.encode(concept, convert_to_tensor=True)
                if concept_embedding is not None:
                    sim = tv_system_local._cosine_similarity_transformer(answer_embedding_for_concepts, concept_embedding) # Compare answer to concept
                    # Ensure sim is a float before comparison. If it's a tensor with one element, extract it.
                    if hasattr(sim, 'item'):
                        sim_value = sim.item()
                    else:
                        sim_value = float(sim) # Already a float

                    if sim_value > 0.52: # Previously 0.40, increased by 30% (0.40 * 1.3 = 0.52)
                        semantically_present_concepts = True
                        metrics["semantically_present_concepts_sim"] = max(metrics["semantically_present_concepts_sim"], sim_value)
                        break

    # New: Semantic similarity check for axis presence, extracting axis-indicating phrases from answer
    simplified_axis_present_sim = False
    best_axis_sim = 0.0

    if generated_answer:
        # 1. Try to extract parenthetical axis indicators (e.g., (Description))
        parenthetical_matches = re.findall(r'\((.*?)\)', generated_answer)
        potential_axis_phrases = [match.lower() for match in parenthetical_matches]
        
        # NEW: Explicitly extract the tag at the beginning of each sentence
        # The synthesis function adds tags like == What: ==, == How: ==
        sentence_tags = re.findall(r'==\s*(.*?):\s*==', generated_answer) # Corrected regex for new header format
        potential_axis_phrases.extend([tag.lower() for tag in sentence_tags])

        # 2. Add some general axis-related words if no parenthetical matches or for additional coverage
        general_axis_indicators = ["what", "how", "why", "when", "where", "who", "process", "definition", "importance", "reason", "context", "impact", "effects", "consequences", "role", "function"]
        for word in generated_answer_lower.split():
            if word in general_axis_indicators:
                potential_axis_phrases.append(word)

        # Remove duplicates from potential_axis_phrases
        potential_axis_phrases = list(set(potential_axis_phrases))

        # 3. Perform semantic similarity for each potential axis phrase against expected axes using Transformer
        for expected_axis in expected_axes:
            expected_axis_embedding = tv_system_local.model.encode(expected_axis, convert_to_tensor=True)
            if expected_axis_embedding is None: continue

            for phrase in potential_axis_phrases:
                phrase_embedding = tv_system_local.model.encode(phrase, convert_to_tensor=True)
                if phrase_embedding is None: continue

                axis_sim = tv_system_local._cosine_similarity_transformer(expected_axis_embedding, phrase_embedding)
                # Ensure axis_sim is a float before comparison. If it's a tensor with one element, extract it.
                if hasattr(axis_sim, 'item'):
                    axis_sim_value = axis_sim.item()
                else:
                    axis_sim_value = float(axis_sim)

                if axis_sim_value > 0.52: # Previously 0.40, increased by 30% (0.40 * 1.3 = 0.52)
                    simplified_axis_present_sim = True
                    best_axis_sim = max(best_axis_sim, axis_sim_value)
            
            # NEW: Also check overall semantic similarity of the generated answer to the expected axis
            if answer_embedding_for_concepts is not None and expected_axis_embedding is not None:
                overall_answer_axis_sim = tv_system_local._cosine_similarity_transformer(answer_embedding_for_concepts, expected_axis_embedding)
                if hasattr(overall_answer_axis_sim, 'item'):
                    overall_answer_axis_sim_value = overall_answer_axis_sim.item()
                else:
                    overall_answer_axis_sim_value = float(overall_answer_axis_sim)

                if overall_answer_axis_sim_value > 0.585: # Previously 0.45, increased by 30% (0.45 * 1.3 = 0.585)
                    simplified_axis_present_sim = True
                    best_axis_sim = max(best_axis_sim, overall_answer_axis_sim_value)
            
            # NEW: Add a check for definitional keywords if the expected axis is 'what'
            if "what" in expected_axis.lower() or "define" in expected_axis.lower():
                definitional_keywords = ["is a", "refers to", "can be defined as", "encompasses", "involves", "the study of", "the application of", "a form of"]
                if any(keyword in generated_answer_lower for keyword in definitional_keywords):
                    # If definitional keywords are present and there's a reasonable overall semantic match, consider it aligned
                    if overall_answer_axis_sim_value > 0.39: # Previously 0.30, increased by 30% (0.30 * 1.3 = 0.39)
                        simplified_axis_present_sim = True
                        best_axis_sim = max(best_axis_sim, 0.975) # Previously 0.75, increased by 30% (0.75 * 1.3 = 0.975)
            
            # Do not break here if simplified_axis_present_sim, continue to check all expected axes to find the highest match
        
        metrics["simplified_axis_present_sim"] = best_axis_sim

    # New: Overall semantic similarity between query and generated answer
    overall_semantic_match = False
    if generated_answer:
        query_embedding_overall = tv_system_local.model.encode(query, convert_to_tensor=True)
        answer_embedding_overall = tv_system_local.model.encode(generated_answer, convert_to_tensor=True)

        if query_embedding_overall is not None and answer_embedding_overall is not None:
            overall_sim = tv_system_local._cosine_similarity_transformer(query_embedding_overall, answer_embedding_overall)
            # Ensure overall_sim is a float. If it's a tensor with one element, extract it.
            if hasattr(overall_sim, 'item'):
                overall_sim_value = overall_sim.item()
            else:
                overall_sim_value = float(overall_sim)
            
            if overall_sim_value > 0.39: # Previously 0.30, increased by 30% (0.30 * 1.3 = 0.39)
                overall_semantic_match = True
            metrics["overall_query_answer_semantic_match_sim"] = overall_sim_value

    # Consider it correct based on a more balanced combination of all three metrics
    is_correct = (metrics["semantically_present_concepts_sim"] > 0.325 and # Previously 0.25, increased by 30% (0.25 * 1.3 = 0.325)
                  metrics["simplified_axis_present_sim"] > 0.325 and      # Previously 0.25, increased by 30% (0.25 * 1.3 = 0.325)
                  metrics["overall_query_answer_semantic_match_sim"] > 0.455) # Previously 0.35, increased by 30% (0.35 * 1.3 = 0.455)

    # Determine if the answer is generic (made more forgiving)
    if not generated_answer or len(generated_answer.split()) < 5: # Very short answers are often generic (retains 5 words)
        is_generic_answer = True
        # print(f"    [EVAL] Identified as Generic: Answer is too short.") # Commented out
    elif not overall_semantic_match and metrics["overall_query_answer_semantic_match_sim"] < 0.26: # Previously 0.20, increased by 30% (0.20 * 1.3 = 0.26)
        is_generic_answer = True
        # print(f"    [EVAL] Identified as Generic: Low overall semantic match ({metrics['overall_query_answer_semantic_match_sim']:.4f}).") # Commented out
    
    # print(f"    [EVAL] Overall Correctness: {is_correct}, Is Generic: {is_generic_answer}") # Commented out
    return is_correct, is_generic_answer, metrics

def direct_vector_lookup_answer(tv_system_local: TokenizationVectorizationSystem, reasoning_system_local: ReasoningSystem, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    # print(f"\n--- Direct Vector Lookup for Query: '{query}' (Retrieving Top {top_k} Candidates) ---") # Commented out
    query_vector = tv_system_local.combine_sub_token_vectors([tid for word_tokens in tv_system_local.tokenize_text(query) for _, tid in word_tokens])
    if not query_vector:
        return []
    
    candidate_answers = []

    # Iterate through all chains and their content to find semantic matches
    for chain_id, chain_data in tv_system_local.chains.items():
        if "original_content" in chain_data and chain_data["original_content"]:
            content_vector = tv_system_local.combine_sub_token_vectors([tid for word_tokens in tv_system_local.tokenize_text(chain_data["original_content"]) for _, tid in word_tokens])
            
            if content_vector:
                sim = reasoning_system_local._cosine_similarity(query_vector, content_vector)
                candidate_answers.append({"content": chain_data["original_content"], "similarity": sim, "chain_id": chain_id})
    
    # Sort by similarity in descending order and take the top_k
    candidate_answers.sort(key=lambda x: x["similarity"], reverse=True)
    
    top_candidates = candidate_answers[:top_k]
    
    # print(f"Retrieved {len(top_candidates)} candidates.") # Commented out
    # for i, candidate in enumerate(top_candidates):
    #     print(f'  Candidate {i+1}: Chain ID: {candidate["chain_id"]}, Similarity: {candidate["similarity"]:.4f}, Content: {candidate["content"][:100]}...') # Commented out

    return top_candidates

def _synthesize_multi_axis_answer(tv_system_local: TokenizationVectorizationSystem, reasoning_system_local: ReasoningSystem, query: str, query_classification: Dict[str, Any], candidate_chains_data: List[Dict[str, Any]], max_words: int = 500) -> str:
    final_answer_sentences = []
    current_word_count = 0
    selected_sentence_vectors = [] # To prevent redundancy

    axis_keyword_map = {
        "what": "What", "why": "Why", "how": "How", "when": "When", "where": "Where", "who": "Who",
        "effect_consequence": "Consequence", "connections_context": "Context", "definition": "Definition",
        "importance": "Importance", "reasoning": "Reasoning", "process": "Process", "mechanisms": "Mechanisms",
        "methods": "Methods", "historical": "Historical", "temporal": "Temporal", "locations": "Locations",
        "domains": "Domains", "environments": "Environments", "results": "Results", "impact": "Impact",
        "links": "Links", "explanation": "Explanation", "description": "Description",
        "applications": "Applications", "use": "Use", "developed": "Developed", "used": "Used", "explain": "Explain"
    }

    # Group candidate sentences by the most specific axis they relate to (if any)
    # Also keep track of sentences that don't clearly align with a specific axis in their path
    axis_grouped_sentences: Dict[str, List[Dict[str, Any]]] = {"general_content": []}
    for axis_key in axis_keyword_map.keys(): # Initialize for all possible axis keys
        axis_grouped_sentences[axis_key] = []

    all_candidate_sentences = []
    query_token_ids_set = set([sub_token_id for word_tokens in tv_system_local.handle_query(query) for _, sub_token_id in word_tokens])
    query_vectors = tv_system_local.get_query_vectors(query)
    if not query_vectors:
        return "I could not vectorize your query for synthesis."

    # First, extract all sentences from the candidate chains and score them
    for chain_data in candidate_chains_data:
        chain_id = chain_data["chain_id"]
        chain_relevance = chain_data["relevance_score"] # Use relevance_score from the new structure
        original_content = chain_data["original_content"] # Use original_content directly from candidate

        sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s', original_content)

        for sentence in sentences:
            if sentence.strip():
                sentence_tokens_with_ids = [sub_token_id for word_tokens in tv_system_local.tokenize_text(sentence) for _, sub_token_id in word_tokens]
                sentence_token_ids_set = set(sentence_tokens_with_ids)

                query_density = len(query_token_ids_set.intersection(sentence_token_ids_set)) / max(1, len(sentence_token_ids_set))
                # Note: related_concept_density is harder to calculate here without full reasoning_system context, simplify for now
                related_concept_density = 0.0 # Placeholder
                positional_factor = 1.0 # Placeholder, more complex if we want to infer from chain path

                sentence_score = reasoning_system_local._score_sentence(
                    sentence.strip(), query_token_ids_set, chain_relevance,
                    query_density, related_concept_density, positional_factor,
                    query_vectors, query_classification, query
                )
                sentence_vector = tv_system_local.combine_sub_token_vectors(sentence_tokens_with_ids)

                all_candidate_sentences.append({
                    "sentence": sentence.strip(),
                    "score": sentence_score,
                    "chain_id": chain_id,
                    "path": tv_system_local.chains[chain_id]["path"] if chain_id in tv_system_local.chains else "unknown.path",
                    "vector": sentence_vector
                })

    # Sort all candidate sentences by score
    all_candidate_sentences.sort(key=lambda x: x["score"], reverse=True)

    # Now group the *scored* sentences by axis
    for sentence_data in all_candidate_sentences:
        assigned_to_axis = False
        path_parts = sentence_data["path"].lower().split('.')
        for p_idx, part in enumerate(path_parts):
            if part == "axes" and p_idx + 1 < len(path_parts):
                axis_from_path = path_parts[p_idx + 1]
                if axis_from_path in axis_grouped_sentences:
                    axis_grouped_sentences[axis_from_path].append(sentence_data)
                    assigned_to_axis = True
                    break
        if not assigned_to_axis:
            axis_grouped_sentences["general_content"].append(sentence_data)

    # Assemble the answer, prioritizing based on query's axis_indicators
    for query_axis in query_classification["axis_indicators"]:
        if query_axis in axis_grouped_sentences and axis_grouped_sentences[query_axis]:
            current_axis_sentences = sorted(axis_grouped_sentences[query_axis], key=lambda x: x["score"], reverse=True)

            axis_tag_display = axis_keyword_map.get(query_axis, query_axis.capitalize())
            if final_answer_sentences: final_answer_sentences.append("") # Add newline between sections
            final_answer_sentences.append(f"== {axis_tag_display}: ==")
            
            for sentence_data in current_axis_sentences:
                sentence_text = sentence_data["sentence"]
                sentence_vector = sentence_data["vector"]

                is_redundant = False
                for selected_vec in selected_sentence_vectors:
                    if reasoning_system_local._cosine_similarity(sentence_vector, selected_vec) > 0.6:
                        is_redundant = True
                        break

                if not is_redundant and current_word_count + len(sentence_text.split()) <= max_words:
                    final_answer_sentences.append(sentence_text)
                    selected_sentence_vectors.append(sentence_vector)
                    current_word_count += len(sentence_text.split())
                elif current_word_count + len(sentence_text.split()) > max_words:
                    break # Stop if max words reached for this axis

    # Add general content if space remains and it hasn't been covered
    if axis_grouped_sentences["general_content"] and current_word_count < max_words:
        if final_answer_sentences: final_answer_sentences.append("") # Add newline between sections
        final_answer_sentences.append("== General Information: ==")
        general_sentences = sorted(axis_grouped_sentences["general_content"], key=lambda x: x["score"], reverse=True)
        for sentence_data in general_sentences:
            sentence_text = sentence_data["sentence"]
            sentence_vector = sentence_data["vector"]

            is_redundant = False
            for selected_vec in selected_sentence_vectors:
                if reasoning_system_local._cosine_similarity(sentence_vector, selected_vec) > 0.6:
                    is_redundant = True
                    break

            if not is_redundant and current_word_count + len(sentence_text.split()) <= max_words:
                final_answer_sentences.append(sentence_text)
                selected_sentence_vectors.append(sentence_vector)
                current_word_count += len(sentence_text.split())
            elif current_word_count + len(sentence_text.split()) > max_words:
                break

    if not final_answer_sentences:
        return "I could not find relevant information to form a comprehensive answer."

    return "\n\n".join(final_answer_sentences)


def transformer_refined_answer(tv_system_local: TokenizationVectorizationSystem, reasoning_system_local: ReasoningSystem, query: str, top_k_candidates: List[Dict[str, Any]]) -> str:
    # print(f"\n--- Transformer Refining for Query: '{query}' ---") # Commented out
    if not top_k_candidates:
        return "No candidates for Transformer refinement."

    # Use the Sentence Transformer model to get embeddings for the query and candidates
    query_embedding = tv_system_local.model.encode(query, convert_to_tensor=True)
    candidate_contents = [candidate["original_content"] for candidate in top_k_candidates]
    candidate_embeddings = tv_system_local.model.encode(candidate_contents, convert_to_tensor=True)

    # Calculate cosine similarities using Transformer embeddings
    cosine_scores = tv_system_local._cosine_similarity_transformer(query_embedding, candidate_embeddings)

    # Select the best candidate based on Transformer scores
    best_transformer_sim = -1.0
    best_refined_content = "No refined answer found."
    best_refined_chain_id = ""

    # Iterate over the individual scores in the cosine_scores tensor
    for i, score_item in enumerate(cosine_scores[0]): # Access the first (and only) row of scores
        if score_item.item() > best_transformer_sim: # Convert tensor item to float for comparison
            best_transformer_sim = score_item.item()
            best_refined_content = top_k_candidates[i]["original_content"]
            best_refined_chain_id = top_k_candidates[i]["chain_id"]
    
    # print(f"Highest Transformer Similarity: {best_transformer_sim:.4f} with Chain ID: {best_refined_chain_id}") # Commented out

    # NEW: Implement "I don't know" mechanism based on confidence threshold
    CONFIDENCE_THRESHOLD = 0.10 # Drastically lowered to force answers for testing purposes
    if best_transformer_sim < CONFIDENCE_THRESHOLD:
        return f"I could not find a confident answer for '{query}' (Confidence: {best_transformer_sim:.4f})."

    # Get query classification for synthesis
    tokenized_query_words = tv_system_local.handle_query(query)
    query_classification = reasoning_system_local._classify_query_tokens(tokenized_query_words)

    # Now, synthesize the answer using the new helper function
    synthesized_answer = _synthesize_multi_axis_answer(tv_system_local, reasoning_system_local, query, query_classification, top_k_candidates)

    return synthesized_answer

if __name__ == "__main__":
    print("\n--- Running Direct Vector Lookup & Transformer Refinement Test Script ---")
    
    tv_system = TokenizationVectorizationSystem(embedding_dim=384)
    tv_system.load_processed_data("data/dataset_tokens_and_vectors.json")

    if not tv_system.chains:
        print("Error: Pre-processed token data not found or empty. Ensure training has run.")
        exit()
    if not tv_system.raw_dataset:
        print("Error: Raw dataset not loaded in TokenizationVectorizationSystem. Please ensure tv_system.process_dataset was called during training.")
        exit()

    reasoning_system = ReasoningSystem(tv_system)
    reasoning_system.load_state("reasoning_system_state.json")

    test_questions = _generate_test_questions(tv_system, num_questions=20)

    correct_answers = 0
    total_questions = len(test_questions)
    results = []

    for i, question_data in enumerate(test_questions):
        query = question_data["query"]
        expected_concepts = question_data["expected_concepts"]
        expected_axes = question_data["expected_axes"]

        # print(f"\n--- Processing Test Question {i+1}/{total_questions}: '{query}' ---") # Commented out
        
        candidates = reasoning_system.find_relevant_chains(query, top_k=10)
        
        refined_answer = transformer_refined_answer(tv_system, reasoning_system, query, candidates)
        
        print(f"Q: {query}") # Modified to print Q: <query>
        print(f"A: {refined_answer}\n") # Modified to print A: <answer> with newline

        # 3. Evaluate the refined answer
        is_correct, is_generic, metrics = _evaluate_answer_heuristic(tv_system, reasoning_system, query, refined_answer, expected_concepts, expected_axes)
        
        if is_correct:
            correct_answers += 1
        
        results.append({
            "query": query,
            "generated_answer": refined_answer,
            "expected_concepts": expected_concepts,
            "expected_axes": expected_axes,
            "is_correct": is_correct,
            "is_generic": is_generic,
            "metrics": metrics
        })

    print("\n--- Test Summary ---")
    print(f"Total Questions: {total_questions}")
    print(f"Correct Answers: {correct_answers}")
    print(f"Incorrect Answers: {total_questions - correct_answers}")
    print(f"Accuracy: {correct_answers / total_questions:.2%}")

    print("\n--- Detailed Results ---")
    for i, res in enumerate(results):
        print(f"\nQuestion {i+1}:")
        print(f"  Query: {res['query']}")
        print(f"  Expected Concepts: {res['expected_concepts']}")
        print(f"  Expected Axes: {res['expected_axes']}")
        print(f"  Generated Answer: {res['generated_answer']}")
        print(f"  Correct: {res['is_correct']}")
        print(f"  Generic: {res['is_generic']}")
        print(f"  Metrics:")
        for metric, value in res['metrics'].items():
            print(f"    - {metric}: {value:.4f}")
        
        if not res['is_correct']:
            print(f"  Observation: The answer was deemed incorrect. This could be due to insufficient concept presence (< 0.25 sim), poor axis alignment (< 0.25 sim), or low overall semantic match (< 0.35 sim).")
        elif res['is_generic']:
            print(f"  Observation: The answer was correct but potentially generic. This might indicate that the model needs to provide more specific details (Overall Sim < 0.20 for generic).")

    print("\n--- Direct Vector Lookup & Transformer Refinement Test Script Completed ---")
