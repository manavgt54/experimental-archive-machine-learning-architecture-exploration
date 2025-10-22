#!/usr/bin/env python3
"""
Streaming JSON loader for large files
Handles files that are too large to load into memory at once
"""

import json
import os
import gzip
from typing import Dict, Any, Iterator, Optional, Union
import ijson  # For streaming JSON parsing

class StreamingJSONLoader:
    """Streaming JSON loader for large files"""
    
    def __init__(self, filepath: str, chunk_size: int = 1024 * 1024):  # 1MB chunks
        self.filepath = filepath
        self.chunk_size = chunk_size
        self.file_size = os.path.getsize(filepath) if os.path.exists(filepath) else 0
    
    def load_metadata(self) -> Dict[str, Any]:
        """Load only the metadata (first few keys) from the JSON file"""
        try:
            with open(self.filepath, 'rb') as f:
                # Parse only the first few keys
                parser = ijson.parse(f)
                metadata = {}
                current_key = None
                
                for prefix, event, value in parser:
                    if event == 'map_key':
                        current_key = value
                    elif event in ['string', 'number', 'boolean'] and current_key:
                        metadata[current_key] = value
                        # Stop after getting basic metadata
                        if len(metadata) >= 5:  # Get first 5 keys
                            break
                
                return metadata
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            return {}
    
    def load_embeddings_streaming(self) -> Iterator[tuple]:
        """Stream embeddings one by one"""
        try:
            with open(self.filepath, 'rb') as f:
                # Parse word_embeddings array
                embeddings = ijson.items(f, 'word_embeddings.item')
                for embedding_data in embeddings:
                    if isinstance(embedding_data, dict) and 'word' in embedding_data:
                        yield (embedding_data['word'], embedding_data['embedding'])
        except Exception as e:
            print(f"❌ Error streaming embeddings: {e}")
            return iter([])
    
    def load_relationships_streaming(self) -> Iterator[tuple]:
        """Stream relationships one by one"""
        try:
            with open(self.filepath, 'rb') as f:
                # Parse word_relationships object
                relationships = ijson.kvitems(f, 'word_relationships')
                for word, rels in relationships:
                    yield (word, rels)
        except Exception as e:
            print(f"❌ Error streaming relationships: {e}")
            return iter([])
    
    def load_relation_chains_streaming(self) -> Iterator[tuple]:
        """Stream relation chains one by one"""
        try:
            with open(self.filepath, 'rb') as f:
                # Parse relation_chains object
                chains = ijson.kvitems(f, 'relation_chains')
                for word, chain_list in chains:
                    yield (word, chain_list)
        except Exception as e:
            print(f"❌ Error streaming relation chains: {e}")
            return iter([])
    
    def get_file_info(self) -> Dict[str, Any]:
        """Get information about the file"""
        if not os.path.exists(self.filepath):
            return {"exists": False}
        
        size_mb = self.file_size / (1024 * 1024)
        return {
            "exists": True,
            "size_bytes": self.file_size,
            "size_mb": round(size_mb, 2),
            "readable": size_mb < 200  # Our limit
        }
    
    def load_safe(self) -> Optional[Dict[str, Any]]:
        """Load the file safely, using streaming if too large"""
        file_info = self.get_file_info()
        
        if not file_info["exists"]:
            return None
        
        if file_info["readable"]:
            # File is small enough to load normally
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"❌ Error loading file normally: {e}")
                return None
        else:
            # File is too large, return metadata only
            print(f"⚠️  File too large ({file_info['size_mb']}MB), loading metadata only")
            return self.load_metadata()

def load_large_json_streaming(filepath: str) -> StreamingJSONLoader:
    """Create a streaming loader for a large JSON file"""
    return StreamingJSONLoader(filepath)

def check_json_files() -> Dict[str, Any]:
    """Check the status of our JSON files"""
    files_to_check = [
        "vector_embeddings.json",
        "relation_chains.json"
    ]
    
    results = {}
    for filename in files_to_check:
        if os.path.exists(filename):
            loader = StreamingJSONLoader(filename)
            results[filename] = loader.get_file_info()
        else:
            results[filename] = {"exists": False}
    
    return results

if __name__ == "__main__":
    # Test the streaming loader
    print("🔍 CHECKING JSON FILES...")
    results = check_json_files()
    
    for filename, info in results.items():
        print(f"\n📄 {filename}:")
        if info["exists"]:
            print(f"  ✅ Exists: {info['size_mb']}MB")
            if info["readable"]:
                print("  ✅ Readable normally")
            else:
                print("  ⚠️  Too large, needs streaming")
        else:
            print("  ❌ File not found")


