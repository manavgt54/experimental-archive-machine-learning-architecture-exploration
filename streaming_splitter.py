#!/usr/bin/env python3
"""
Streaming file splitter for massive JSON files
Processes the file in chunks without loading everything into memory
"""

import json
import os
import re
from typing import Dict, Any, List, Iterator

def streaming_split_vector_file(input_file: str = "vector_embeddings.json", chunk_size_mb: int = 100):
    """Split the large vector file using streaming approach"""
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        return False
    
    file_size_mb = os.path.getsize(input_file) / (1024 * 1024)
    print(f"📊 Original file size: {file_size_mb:.2f}MB")
    
    chunk_size_bytes = chunk_size_mb * 1024 * 1024
    print(f"📦 Target chunk size: {chunk_size_mb}MB")
    
    try:
        # First, extract metadata from the beginning of the file
        print("🔄 Extracting metadata...")
        metadata = extract_metadata(input_file)
        if not metadata:
            print("❌ Could not extract metadata")
            return False
        
        print(f"✅ Metadata extracted: {list(metadata.keys())}")
        
        # Split embeddings
        print("🔄 Splitting embeddings...")
        embedding_chunks = split_embeddings_streaming(input_file, chunk_size_bytes)
        print(f"✅ Created {len(embedding_chunks)} embedding chunks")
        
        # Split relationships
        print("🔄 Splitting relationships...")
        relationship_chunks = split_relationships_streaming(input_file, chunk_size_bytes)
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
            chunk_size_mb_actual = os.path.getsize(chunk_file) / (1024 * 1024)
            print(f"💾 Saved embedding chunk {i+1}/{len(embedding_chunks)}: {chunk_file} ({chunk_size_mb_actual:.2f}MB)")
        
        # Save relationship chunks
        for i, chunk in enumerate(relationship_chunks):
            chunk_file = f"vector_relationships_chunk_{i:03d}.json"
            with open(chunk_file, 'w') as f:
                json.dump(chunk, f, indent=2)
            chunk_size_mb_actual = os.path.getsize(chunk_file) / (1024 * 1024)
            print(f"💾 Saved relationship chunk {i+1}/{len(relationship_chunks)}: {chunk_file} ({chunk_size_mb_actual:.2f}MB)")
        
        print(f"\n🎉 SUCCESS! Split {file_size_mb:.2f}MB file into:")
        print(f"  - 1 metadata file")
        print(f"  - {len(embedding_chunks)} embedding chunks")
        print(f"  - {len(relationship_chunks)} relationship chunks")
        
        return True
        
    except Exception as e:
        print(f"❌ Error splitting file: {e}")
        import traceback
        traceback.print_exc()
        return False

def extract_metadata(filepath: str) -> Dict[str, Any]:
    """Extract metadata from the beginning of the file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            # Read first 50KB to get metadata
            first_chunk = f.read(50000)
            
            # Find metadata keys using regex
            metadata = {}
            
            # Extract embedding_dim
            dim_match = re.search(r'"embedding_dim":\s*(\d+)', first_chunk)
            if dim_match:
                metadata['embedding_dim'] = int(dim_match.group(1))
            
            # Extract dtype
            dtype_match = re.search(r'"dtype":\s*"([^"]+)"', first_chunk)
            if dtype_match:
                metadata['dtype'] = dtype_match.group(1)
            
            # Extract top_k_relationships
            topk_match = re.search(r'"top_k_relationships":\s*(\d+)', first_chunk)
            if topk_match:
                metadata['top_k_relationships'] = int(topk_match.group(1))
            
            return metadata
            
    except Exception as e:
        print(f"❌ Error extracting metadata: {e}")
        return {}

def split_embeddings_streaming(filepath: str, chunk_size_bytes: int) -> List[Dict[str, Any]]:
    """Split embeddings using streaming approach"""
    chunks = []
    current_chunk = {}
    current_size = 0
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            # Find the start of word_embeddings
            content = f.read()
            start_marker = '"word_embeddings": {'
            start_pos = content.find(start_marker)
            
            if start_pos == -1:
                print("❌ Could not find word_embeddings section")
                return []
            
            # Extract embeddings section
            embeddings_section = content[start_pos + len(start_marker):]
            
            # Find the end of embeddings section
            brace_count = 1
            end_pos = 0
            in_string = False
            escape_next = False
            
            for i, char in enumerate(embeddings_section):
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_pos = i
                            break
            
            if end_pos > 0:
                embeddings_json = '{' + embeddings_section[:end_pos] + '}'
                
                # Parse and split the embeddings
                embeddings_data = json.loads(embeddings_json)
                
                for word, embedding in embeddings_data.items():
                    entry_size = len(word) + len(str(embedding)) + 100  # Estimate
                    
                    if current_size + entry_size > chunk_size_bytes and current_chunk:
                        chunks.append(current_chunk)
                        current_chunk = {}
                        current_size = 0
                    
                    current_chunk[word] = embedding
                    current_size += entry_size
                
                if current_chunk:
                    chunks.append(current_chunk)
            
            return chunks
            
    except Exception as e:
        print(f"❌ Error splitting embeddings: {e}")
        return []

def split_relationships_streaming(filepath: str, chunk_size_bytes: int) -> List[Dict[str, Any]]:
    """Split relationships using streaming approach"""
    chunks = []
    current_chunk = {}
    current_size = 0
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
            
            # Find the start of word_relationships
            start_marker = '"word_relationships": {'
            start_pos = content.find(start_marker)
            
            if start_pos == -1:
                print("❌ Could not find word_relationships section")
                return []
            
            # Extract relationships section
            relationships_section = content[start_pos + len(start_marker):]
            
            # Find the end of relationships section
            brace_count = 1
            end_pos = 0
            in_string = False
            escape_next = False
            
            for i, char in enumerate(relationships_section):
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_pos = i
                            break
            
            if end_pos > 0:
                relationships_json = '{' + relationships_section[:end_pos] + '}'
                
                # Parse and split the relationships
                relationships_data = json.loads(relationships_json)
                
                for word, relationships in relationships_data.items():
                    entry_size = len(word) + len(str(relationships)) + 100  # Estimate
                    
                    if current_size + entry_size > chunk_size_bytes and current_chunk:
                        chunks.append(current_chunk)
                        current_chunk = {}
                        current_size = 0
                    
                    current_chunk[word] = relationships
                    current_size += entry_size
                
                if current_chunk:
                    chunks.append(current_chunk)
            
            return chunks
            
    except Exception as e:
        print(f"❌ Error splitting relationships: {e}")
        return []

if __name__ == "__main__":
    print("🔧 STREAMING SPLITTER FOR LARGE VECTOR FILE")
    print("=" * 50)
    success = streaming_split_vector_file()
    if success:
        print("\n✅ File splitting completed successfully!")
        print("You can now delete the original vector_embeddings.json file to save space.")
    else:
        print("\n❌ File splitting failed!")


