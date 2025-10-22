"""
Compact vector embeddings test (32D PCA + float16 + sparsify, top-K relationships)
"""

from hash_wave.answer import build_system
from hash_wave.mathematical_processing import MathematicalProcessor


def run_compact_vector_test():
    print("🔧 COMPACT VECTOR TEST (32D, float16, sparsified, top-K)")
    print("=" * 70)

    # Build dataset
    words, hash_dataset = build_system(1000)

    # Create processor (load if exists, else build + save)
    print("\n🛠️ Initializing processor (will load or build+save)...")
    processor = MathematicalProcessor(hash_dataset, embedding_dim=32, load_from_file=True, top_k_relationships=50)

    # Ask a deeper AI question
    question = (
        "How do attention mechanisms enable in-context learning and compositional "
        "generalization in large transformer models?"
    )
    print("\n❓ Question:", question)
    answer = processor.generate_mathematical_answer(question)
    print("\n🧠 Answer:", answer)

    # Show vector stats
    stats = processor.get_vector_system_stats()
    print("\n📊 Vector System Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    run_compact_vector_test()





