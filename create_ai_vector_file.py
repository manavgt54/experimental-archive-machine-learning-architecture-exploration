#!/usr/bin/env python3
"""
Create vector embeddings from AI mathematical understanding file.
This generates semantic vectors based on the AI's mathematical relationships and deduction chains.
"""

import json
import numpy as np
import os
from typing import Dict, List, Any
from collections import defaultdict

def load_ai_mathematical_understanding(file_path: str = "ai_mathematical_understanding.json") -> Dict[str, Any]:
    """Load AI mathematical understanding from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"❌ AI mathematical understanding file not found: {file_path}")
        return {}
    except Exception as e:
        print(f"❌ Error loading AI understanding: {e}")
        return {}

def create_concept_vectors(ai_understanding: Dict[str, Any], embedding_dim: int = 64) -> Dict[str, List[float]]:
    """Create concept vectors from AI mathematical understanding."""
    concept_vectors = {}
    
    if not ai_understanding:
        return concept_vectors
    
    # Get all concepts from mathematical relationships
    concepts = list(ai_understanding.get('mathematical_relationships', {}).keys())
    
    print(f"🧠 Creating vectors for {len(concepts)} concepts...")
    
    for concept in concepts:
        # Get mathematical properties for this concept
        math_props = ai_understanding['mathematical_relationships'].get(concept, {})
        
        # Create vector based on mathematical properties
        vector = []
        
        # Add mathematical properties as vector components
        vector.append(math_props.get('concept_id', 0) / 1000.0)  # Normalize concept ID
        vector.append(math_props.get('length_factor', 0.5))
        vector.append(math_props.get('complexity_score', 0.5))
        vector.append(math_props.get('equality_strength', 0.5))
        vector.append(math_props.get('causality_strength', 0.5))
        vector.append(math_props.get('grammar_diversity', 0.5))
        vector.append(math_props.get('semantic_density', 0.5))
        
        # Handle mathematical_signature (it's a list)
        math_signature = math_props.get('mathematical_signature', [])
        if isinstance(math_signature, list):
            # Add first few elements of the signature
            for i in range(min(5, len(math_signature))):
                vector.append(math_signature[i])
        else:
            vector.append(math_signature)
        
        # Add deduction chain information
        deduction_chains = ai_understanding.get('deduction_chains', {})
        concept_chains = deduction_chains.get(concept, [])
        
        # Add chain-based features
        causality_count = len([c for c in concept_chains if c.get('type') == 'causality'])
        equality_count = len([c for c in concept_chains if c.get('type') == 'equality'])
        grammar_count = len([c for c in concept_chains if c.get('type') == 'grammar'])
        
        vector.extend([
            min(causality_count / 10.0, 1.0),  # Normalize causality count
            min(equality_count / 10.0, 1.0),   # Normalize equality count
            min(grammar_count / 10.0, 1.0),    # Normalize grammar count
        ])
        
        # Add average strength of relationships
        if concept_chains:
            avg_strength = sum(c.get('strength', 0) for c in concept_chains) / len(concept_chains)
            vector.append(avg_strength)
        else:
            vector.append(0.0)
        
        # Pad or truncate to embedding_dim
        while len(vector) < embedding_dim:
            # Add concept-specific features
            concept_hash = hash(concept) % 1000 / 1000.0
            vector.append(concept_hash)
        
        # Truncate if too long
        vector = vector[:embedding_dim]
        
        # Normalize vector
        vector = np.array(vector)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        concept_vectors[concept] = vector.tolist()
    
    return concept_vectors

def create_relationship_matrix(ai_understanding: Dict[str, Any], concept_vectors: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """Create relationship matrix between concepts."""
    relationship_matrix = defaultdict(dict)
    
    if not ai_understanding:
        return relationship_matrix
    
    concepts = list(concept_vectors.keys())
    
    print(f"🔗 Creating relationship matrix for {len(concepts)} concepts...")
    
    # Calculate cosine similarity between all concept pairs
    for i, concept1 in enumerate(concepts):
        for j, concept2 in enumerate(concepts):
            if i != j:
                vector1 = np.array(concept_vectors[concept1])
                vector2 = np.array(concept_vectors[concept2])
                
                # Calculate cosine similarity
                dot_product = np.dot(vector1, vector2)
                norm1 = np.linalg.norm(vector1)
                norm2 = np.linalg.norm(vector2)
                
                if norm1 > 0 and norm2 > 0:
                    similarity = dot_product / (norm1 * norm2)
                    relationship_matrix[concept1][concept2] = float(similarity)
    
    return dict(relationship_matrix)

def create_semantic_clusters(concept_vectors: Dict[str, List[float]], num_clusters: int = 20) -> Dict[str, int]:
    """Create semantic clusters of concepts using simple clustering."""
    if not concept_vectors:
        return {}
    
    concepts = list(concept_vectors.keys())
    vectors = np.array([concept_vectors[c] for c in concepts])
    
    print(f"🎯 Creating {num_clusters} semantic clusters...")
    
    # Simple k-means-like clustering
    from sklearn.cluster import KMeans
    
    try:
        kmeans = KMeans(n_clusters=min(num_clusters, len(concepts)), random_state=42)
        cluster_labels = kmeans.fit_predict(vectors)
        
        clusters = {}
        for concept, label in zip(concepts, cluster_labels):
            clusters[concept] = int(label)
        
        return clusters
    except ImportError:
        print("⚠️ sklearn not available, using simple clustering...")
        # Fallback to simple clustering
        clusters = {}
        for i, concept in enumerate(concepts):
            clusters[concept] = i % num_clusters
        return clusters

def save_vector_data(concept_vectors: Dict[str, List[float]], 
                    relationship_matrix: Dict[str, Dict[str, float]],
                    semantic_clusters: Dict[str, int],
                    output_file: str = "ai_semantic_vectors.json"):
    """Save vector data to JSON file."""
    
    vector_data = {
        "metadata": {
            "embedding_dim": len(list(concept_vectors.values())[0]) if concept_vectors else 64,
            "num_concepts": len(concept_vectors),
            "num_relationships": sum(len(rels) for rels in relationship_matrix.values()),
            "num_clusters": len(set(semantic_clusters.values())) if semantic_clusters else 0,
            "description": "Semantic vectors generated from AI mathematical understanding"
        },
        "concept_vectors": concept_vectors,
        "relationship_matrix": relationship_matrix,
        "semantic_clusters": semantic_clusters
    }
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(vector_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Vector data saved to {output_file}")
    
    # Print statistics
    print(f"📊 Statistics:")
    print(f"   - Concepts: {len(concept_vectors)}")
    print(f"   - Embedding dimension: {vector_data['metadata']['embedding_dim']}")
    print(f"   - Relationships: {vector_data['metadata']['num_relationships']}")
    print(f"   - Clusters: {vector_data['metadata']['num_clusters']}")

def main():
    """Main function to create vector file from AI mathematical understanding."""
    print("🚀 Creating Vector File from AI Mathematical Understanding")
    print("=" * 60)
    
    # Load AI mathematical understanding
    ai_understanding = load_ai_mathematical_understanding()
    
    if not ai_understanding:
        print("❌ No AI mathematical understanding found. Exiting.")
        return
    
    print(f"✅ Loaded AI understanding with {len(ai_understanding.get('mathematical_relationships', {}))} concepts")
    
    # Create concept vectors
    concept_vectors = create_concept_vectors(ai_understanding, embedding_dim=64)
    
    if not concept_vectors:
        print("❌ No concept vectors created. Exiting.")
        return
    
    # Create relationship matrix
    relationship_matrix = create_relationship_matrix(ai_understanding, concept_vectors)
    
    # Create semantic clusters
    semantic_clusters = create_semantic_clusters(concept_vectors, num_clusters=20)
    
    # Save vector data
    save_vector_data(concept_vectors, relationship_matrix, semantic_clusters)
    
    print("\n🎉 Vector file creation completed successfully!")

if __name__ == "__main__":
    main()
