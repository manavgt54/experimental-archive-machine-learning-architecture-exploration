import json
import os

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor


def main():
    print("=== Relation Chains Test ===")

    # Build a minimal hash dataset (word -> pseudo hash); processor will fall back to string hashing
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)

    # Prefer loading existing compact vectors to avoid recomputation
    loaded = False
    if os.path.exists("vector_embeddings.json"):
        loaded = processor.load_vector_data("vector_embeddings.json")
    elif os.path.exists("vector_embeddings_temp.json"):
        loaded = processor.load_vector_data("vector_embeddings_temp.json")

    if not loaded:
        print("No existing vector data found. Please run the main build to generate embeddings first.")
        return

    # Build relation graph and chains from existing relationships
    processor.build_relation_graph(max_neighbors=10)
    processor.generate_relation_chains(max_depth=3, branching=3, max_chains_per_root=10)
    processor.save_relation_chains("relation_chains.json")

    # Quick summary
    stats = processor.get_vector_system_stats()
    print("Stats:")
    print(json.dumps({
        'total_words': stats.get('total_words'),
        'embedding_dimension': stats.get('embedding_dimension'),
    }, indent=2))

    # Show sample chains for a few words
    sample_words = list(processor.word_embeddings.keys())[:5]
    print("\nSample chains:")
    try:
        with open("relation_chains.json", "r") as f:
            chains_data = json.load(f)
        chains = chains_data.get('chains', {})
    except Exception:
        chains = {}

    for w in sample_words:
        if w in chains:
            print(f"- {w}:")
            for c in chains[w][:3]:
                print(f"   path={c['path']} score={c['score']}")
        else:
            print(f"- {w}: (no chains)")


if __name__ == "__main__":
    main()


