#!/usr/bin/env python3
"""
Rebuild the system with English-only dataset (removed German words)
"""

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor
import os

def rebuild_english_only():
    print("🔧 REBUILDING SYSTEM WITH ENGLISH-ONLY DATASET")
    print("=" * 60)
    
    # Remove old files to force rebuild
    files_to_remove = [
        "vector_embeddings.json",
        "relation_chains.json"
    ]
    
    for file in files_to_remove:
        if os.path.exists(file):
            os.remove(file)
            print(f"🗑️  Removed {file}")
    
    # Build dataset
    print("📚 Building English-only AI dataset...")
    words = build_ai_dataset(size=500)
    hash_dataset = {w: w for w in words}
    print(f"✅ Dataset built with {len(words)} words")
    
    # Check for any remaining German words
    german_words = [w for w in words if any(char in w for char in 'äöüß') or 'ki-' in w.lower() or 'nchen' in w.lower()]
    if german_words:
        print(f"⚠️  Found {len(german_words)} potential German words: {german_words[:10]}")
    else:
        print("✅ No German words detected in dataset")
    
    # Create processor with top K=100
    print("🧠 Creating MathematicalProcessor with English-only data...")
    processor = MathematicalProcessor(
        hash_dataset=hash_dataset, 
        embedding_dim=32, 
        load_from_file=False,  # Force rebuild
        top_k_relationships=100
    )
    
    print("✅ System rebuilt with English-only dataset!")
    print(f"📊 Final stats:")
    print(f"  - Words: {len(processor.word_embeddings)}")
    print(f"  - Embedding dimension: {processor.embedding_dim}")
    print(f"  - Top K relationships: {processor.top_k_relationships}")
    
    # Check file size
    if os.path.exists("vector_embeddings.json"):
        size_mb = os.path.getsize("vector_embeddings.json") / (1024 * 1024)
        print(f"  - File size: {size_mb:.2f}MB")
    
    return processor

if __name__ == "__main__":
    processor = rebuild_english_only()
    print("\n🎉 English-only system rebuilt successfully!")
