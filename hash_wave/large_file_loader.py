#!/usr/bin/env python3
"""
Large file loader for handling massive JSON files
"""

import json
import os
import numpy as np
from typing import Dict, Any, Optional

class LargeFileLoader:
    """Load large JSON files efficiently"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file_size_mb = os.path.getsize(filepath) / (1024 * 1024) if os.path.exists(filepath) else 0
    
    def load_metadata_only(self) -> Dict[str, Any]:
        """Load only the metadata from the beginning of the file"""
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                # Read first 10KB to get metadata
                first_chunk = f.read(10240)
                
                # Find the end of the first few keys
                brace_count = 0
                in_string = False
                escape_next = False
                metadata_end = 0
                
                for i, char in enumerate(first_chunk):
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
                        elif char == ',' and brace_count == 1:
                            # We're at the top level, check if we have enough metadata
                            if i > 1000:  # We have enough metadata
                                metadata_end = i
                                break
                
                if metadata_end > 0:
                    # Parse just the metadata part
                    metadata_json = first_chunk[:metadata_end] + '}'
                    return json.loads(metadata_json)
                else:
                    # Fallback: try to parse the whole first chunk
                    return json.loads(first_chunk)
                    
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            return {}
    
    def load_embeddings_chunked(self, chunk_size: int = 100) -> Dict[str, np.ndarray]:
        """Load embeddings in chunks to avoid memory issues"""
        embeddings = {}
        
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                # Skip to word_embeddings section
                content = f.read()
                
                # Find the word_embeddings section
                start_marker = '"word_embeddings": {'
                start_pos = content.find(start_marker)
                if start_pos == -1:
                    print("❌ Could not find word_embeddings section")
                    return {}
                
                # Extract the embeddings section
                embeddings_section = content[start_pos + len(start_marker):]
                
                # Find the end of the embeddings section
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
                    embeddings_data = json.loads(embeddings_json)
                    
                    # Convert to numpy arrays
                    dtype = np.float16  # Use float16 to save memory
                    for word, embedding in embeddings_data.items():
                        embeddings[word] = np.array(embedding, dtype=dtype)
                        
                        # Progress indicator
                        if len(embeddings) % 500 == 0:
                            print(f"  Loaded {len(embeddings)} embeddings...")
                    
                    print(f"✅ Loaded {len(embeddings)} embeddings total")
                    return embeddings
                else:
                    print("❌ Could not find end of embeddings section")
                    return {}
                    
        except Exception as e:
            print(f"❌ Error loading embeddings: {e}")
            return {}
    
    def load_relationships_chunked(self, chunk_size: int = 50) -> Dict[str, Dict]:
        """Load relationships in chunks"""
        relationships = {}
        
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
                # Find the word_relationships section
                start_marker = '"word_relationships": {'
                start_pos = content.find(start_marker)
                if start_pos == -1:
                    print("❌ Could not find word_relationships section")
                    return {}
                
                # Extract the relationships section
                relationships_section = content[start_pos + len(start_marker):]
                
                # Find the end of the relationships section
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
                    relationships = json.loads(relationships_json)
                    
                    print(f"✅ Loaded relationships for {len(relationships)} words")
                    return relationships
                else:
                    print("❌ Could not find end of relationships section")
                    return {}
                    
        except Exception as e:
            print(f"❌ Error loading relationships: {e}")
            return {}

def load_large_vector_file(filepath: str) -> Optional[Dict[str, Any]]:
    """Load a large vector file efficiently"""
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    
    loader = LargeFileLoader(filepath)
    print(f"📊 Loading large file: {loader.file_size_mb:.2f}MB")
    
    # Load metadata first
    metadata = loader.load_metadata_only()
    print(f"📋 Metadata loaded: {list(metadata.keys())}")
    
    # Load embeddings
    print("🔄 Loading embeddings...")
    embeddings = loader.load_embeddings_chunked()
    
    # Load relationships
    print("🔄 Loading relationships...")
    relationships = loader.load_relationships_chunked()
    
    return {
        'metadata': metadata,
        'embeddings': embeddings,
        'relationships': relationships
    }

if __name__ == "__main__":
    # Test the loader
    result = load_large_vector_file("vector_embeddings.json")
    if result:
        print(f"✅ Successfully loaded:")
        print(f"  - Metadata keys: {list(result['metadata'].keys())}")
        print(f"  - Embeddings: {len(result['embeddings'])}")
        print(f"  - Relationships: {len(result['relationships'])}")
    else:
        print("❌ Failed to load file")


