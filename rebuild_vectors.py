#!/usr/bin/env python3
"""
Rebuild vector embeddings with top K=100 to keep file size manageable
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

def rebuild_vectors():
    print("🔧 REBUILDING VECTOR EMBEDDINGS WITH TOP K=100")
    print("=" * 60)
    
    # Build dataset
    print("📚 Building AI dataset...")
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    print(f"✅ Dataset built with {len(words)} words")
    
    # Create processor with top K=100
    print("🧠 Creating MathematicalProcessor with top K=100...")
    processor = MathematicalProcessor(
        hash_dataset=hash_dataset, 
        embedding_dim=32, 
        load_from_file=False,  # Force rebuild
        top_k_relationships=100
    )
    
    print("✅ Vector embeddings rebuilt successfully!")
    print(f"📊 Final stats:")
    print(f"  - Words: {len(processor.word_embeddings)}")
    print(f"  - Embedding dimension: {processor.embedding_dim}")
    print(f"  - Top K relationships: {processor.top_k_relationships}")
    
    # Check file size
    import os
    if os.path.exists("vector_embeddings.json"):
        size_mb = os.path.getsize("vector_embeddings.json") / (1024 * 1024)
        print(f"  - File size: {size_mb:.2f}MB")
    
    return processor

if __name__ == "__main__":
    processor = rebuild_vectors()
    print("\n🎉 Vector embeddings rebuilt with manageable file size!")


