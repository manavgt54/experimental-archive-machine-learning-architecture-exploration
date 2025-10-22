#!/usr/bin/env python3
"""
Extract cause-effect pairs from both manual_cause_effect_dataset.json and structured_manual_dataset.json
and update the extracted_cause_effect_dataset.json file directly.
"""

import json
from typing import List, Dict, Tuple

def extract_from_manual_cause_effect() -> List[Dict]:
    """Extract cause-effect pairs from manual_cause_effect_dataset.json"""
    try:
        with open('manual_cause_effect_dataset.json', 'r') as f:
            data = json.load(f)
        
        pairs = []
        for word, connections in data.items():
            if 'causes' in connections:
                for effect in connections['causes']:
                    pairs.append({
                        "cause": word,
                        "effect": effect,
                        "trigger_type": "manual_cause",
                        "strength": 0.8,  # Default strength for manual data
                        "mathematical_rule": f"{word[:3].upper()} → {effect[:3].upper()}",
                        "complexity_score": 0.6
                    })
        return pairs
    except FileNotFoundError:
        print("manual_cause_effect_dataset.json not found")
        return []

def extract_from_structured_manual() -> List[Dict]:
    """Extract cause-effect pairs from structured_manual_dataset.json"""
    try:
        with open('structured_manual_dataset.json', 'r') as f:
            data = json.load(f)
        
        pairs = []
        word_connections = data.get('word_connections', {})
        
        for word, info in word_connections.items():
            if 'connections' in info and 'causes' in info['connections']:
                for effect, details in info['connections']['causes'].items():
                    pairs.append({
                        "cause": word,
                        "effect": effect,
                        "trigger_type": details.get('type', 'structured_cause'),
                        "strength": details.get('strength', 0.7),
                        "mathematical_rule": details.get('math_rule', f"{word[:3].upper()} → {effect[:3].upper()}"),
                        "complexity_score": info.get('complexity_score', 0.5)
                    })
        return pairs
    except FileNotFoundError:
        print("structured_manual_dataset.json not found")
        return []

def update_extracted_dataset():
    """Extract from both files and update extracted_cause_effect_dataset.json"""
    print("🔍 Extracting cause-effect pairs from both datasets...")
    
    # Extract from both sources
    manual_pairs = extract_from_manual_cause_effect()
    structured_pairs = extract_from_structured_manual()
    
    print(f"📊 Found {len(manual_pairs)} pairs from manual_cause_effect_dataset.json")
    print(f"📊 Found {len(structured_pairs)} pairs from structured_manual_dataset.json")
    
    # Combine and deduplicate
    all_pairs = manual_pairs + structured_pairs
    seen_pairs = set()
    unique_pairs = []
    
    for pair in all_pairs:
        pair_key = (pair['cause'].lower(), pair['effect'].lower())
        if pair_key not in seen_pairs:
            seen_pairs.add(pair_key)
            unique_pairs.append(pair)
    
    print(f"✅ Total unique pairs: {len(unique_pairs)}")
    
    # Update the extracted dataset file
    updated_dataset = {
        "metadata": {
            "total_pairs": len(unique_pairs),
            "extraction_method": "comprehensive_extraction_from_manual_and_structured",
            "trigger_types": list(set(pair["trigger_type"] for pair in unique_pairs)),
            "sources": ["manual_cause_effect_dataset.json", "structured_manual_dataset.json"]
        },
        "cause_effect_pairs": unique_pairs
    }
    
    with open('extracted_cause_effect_dataset.json', 'w') as f:
        json.dump(updated_dataset, f, indent=2)
    
    print(f"💾 Updated extracted_cause_effect_dataset.json with {len(unique_pairs)} pairs")
    
    # Show sample pairs
    print("\n📝 Sample extracted pairs:")
    for i, pair in enumerate(unique_pairs[:10], 1):
        print(f"{i:2d}. {pair['cause']} → {pair['effect']} (strength: {pair['strength']})")
    
    return len(unique_pairs)

if __name__ == "__main__":
    total_pairs = update_extracted_dataset()
    print(f"\n🎯 Extraction complete! Total pairs: {total_pairs}")





