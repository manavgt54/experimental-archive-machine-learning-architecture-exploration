#!/usr/bin/env python3
"""
Test loading the vector_embeddings.json file
"""

import json
import sys

def test_load():
    print("Testing vector_embeddings.json load...")
    
    try:
        with open("vector_embeddings.json", 'r') as f:
            print("File opened successfully")
            data = json.load(f)
            print("JSON parsed successfully")
            print(f"Keys: {list(data.keys())}")
            print(f"Embedding dim: {data.get('embedding_dim')}")
            print(f"Number of embeddings: {len(data.get('word_embeddings', {}))}")
            print(f"Number of relationships: {len(data.get('word_relationships', {}))}")
            
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {e}")
    except MemoryError as e:
        print(f"Memory error: {e}")
    except Exception as e:
        print(f"Other error: {e}")

if __name__ == "__main__":
    test_load()



