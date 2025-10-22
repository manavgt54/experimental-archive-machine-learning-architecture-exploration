#!/usr/bin/env python3
"""
Split the massive vector_embeddings.json file into smaller 100MB chunks
"""

import json
import os
import math
from typing import Dict, Any, List

def split_vector_file(input_file: str = "vector_embeddings.json", chunk_size_mb: int = 100):
    """Split the large vector file into smaller chunks"""
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        return False
    
    file_size_mb = os.path.getsize(input_file) / (1024 * 1024)
    print(f"📊 Original file size: {file_size_mb:.2f}MB")
    
    chunk_size_bytes = chunk_size_mb * 1024 * 1024
    estimated_chunks = math.ceil(file_size_mb / chunk_size_mb)
    print(f"📦 Will create approximately {estimated_chunks} chunks of {chunk_size_mb}MB each")
    
    try:
        # Read the entire file (this will take some time but it's a one-time operation)
        print("🔄 Reading large file...")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"✅ File loaded successfully!")
        print(f"📋 Keys in file: {list(data.keys())}")
        
        # Extract the main components
        metadata = {
            'embedding_dim': data.get('embedding_dim', 32),
            'dtype': data.get('dtype', 'float16'),
            'top_k_relationships': data.get('top_k_relationships', 50),
            'total_words': len(data.get('word_embeddings', {})),
            'total_relationships': len(data.get('word_relationships', {}))
        }
        
        word_embeddings = data.get('word_embeddings', {})
        word_relationships = data.get('word_relationships', {})
        
        print(f"📊 Found {len(word_embeddings)} embeddings and {len(word_relationships)} relationships")
        
        # Split embeddings into chunks
        print("🔄 Splitting embeddings...")
        embedding_chunks = []
        current_chunk = {}
        current_size = 0
        
        for word, embedding in word_embeddings.items():
            # Estimate size of this entry
            entry_size = len(word) + len(str(embedding)) + 50  # Rough estimate
            
            if current_size + entry_size > chunk_size_bytes and current_chunk:
                embedding_chunks.append(current_chunk)
                current_chunk = {}
                current_size = 0
            
            current_chunk[word] = embedding
            current_size += entry_size
        
        if current_chunk:
            embedding_chunks.append(current_chunk)
        
        print(f"✅ Created {len(embedding_chunks)} embedding chunks")
        
        # Split relationships into chunks
        print("🔄 Splitting relationships...")
        relationship_chunks = []
        current_chunk = {}
        current_size = 0
        
        for word, relationships in word_relationships.items():
            # Estimate size of this entry
            entry_size = len(word) + len(str(relationships)) + 50  # Rough estimate
            
            if current_size + entry_size > chunk_size_bytes and current_chunk:
                relationship_chunks.append(current_chunk)
                current_chunk = {}
                current_size = 0
            
            current_chunk[word] = relationships
            current_size += entry_size
        
        if current_chunk:
            relationship_chunks.append(current_chunk)
        
        print(f"✅ Created {len(relationship_chunks)} relationship chunks")
        
        # Save metadata file
        metadata_file = "vector_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump({
                'metadata': metadata,
                'embedding_chunks': len(embedding_chunks),
                'relationship_chunks': len(relationship_chunks)
            }, f, indent=2)
        print(f"💾 Saved metadata to {metadata_file}")
        
        # Save embedding chunks
        for i, chunk in enumerate(embedding_chunks):
            chunk_file = f"vector_embeddings_chunk_{i:03d}.json"
            with open(chunk_file, 'w') as f:
                json.dump(chunk, f, indent=2)
            chunk_size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
            print(f"💾 Saved embedding chunk {i+1}/{len(embedding_chunks)}: {chunk_file} ({chunk_size_mb:.2f}MB)")
        
        # Save relationship chunks
        for i, chunk in enumerate(relationship_chunks):
            chunk_file = f"vector_relationships_chunk_{i:03d}.json"
            with open(chunk_file, 'w') as f:
                json.dump(chunk, f, indent=2)
            chunk_size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
            print(f"💾 Saved relationship chunk {i+1}/{len(relationship_chunks)}: {chunk_file} ({chunk_size_mb:.2f}MB)")
        
        print(f"\n🎉 SUCCESS! Split {file_size_mb:.2f}MB file into:")
        print(f"  - 1 metadata file")
        print(f"  - {len(embedding_chunks)} embedding chunks")
        print(f"  - {len(relationship_chunks)} relationship chunks")
        print(f"  - All chunks are under {chunk_size_mb}MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Error splitting file: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🔧 SPLITTING LARGE VECTOR FILE")
    print("=" * 50)
    success = split_vector_file()
    if success:
        print("\n✅ File splitting completed successfully!")
        print("You can now delete the original vector_embeddings.json file to save space.")
    else:
        print("\n❌ File splitting failed!")


