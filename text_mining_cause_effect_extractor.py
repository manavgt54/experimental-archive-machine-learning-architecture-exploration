#!/usr/bin/env python3
"""
TEXT MINING CAUSE-EFFECT EXTRACTOR
Automatically extracts cause-effect pairs from text using trigger words
and regex patterns to expand the dataset systematically.
"""

import re
import json
import requests
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import random

class CauseEffectExtractor:
    def __init__(self):
        """Initialize the cause-effect extractor with trigger patterns."""
        self.trigger_patterns = self._load_trigger_patterns()
        self.extracted_pairs = []
        self.pair_frequencies = defaultdict(int)
    
    def _load_trigger_patterns(self) -> Dict[str, List[str]]:
        """Load trigger words and patterns for cause-effect extraction."""
        return {
            "causal_triggers": [
                "because", "since", "due to", "as a result of", "owing to",
                "caused by", "leads to", "results in", "brings about",
                "triggers", "produces", "generates", "creates", "induces"
            ],
            "effect_triggers": [
                "therefore", "thus", "consequently", "as a result", "hence",
                "so", "accordingly", "for this reason", "because of this"
            ],
            "conditional_triggers": [
                "if", "when", "whenever", "provided that", "assuming that",
                "in case", "should", "unless", "except when"
            ],
            "comparison_triggers": [
                "compared to", "in contrast to", "unlike", "versus", "against",
                "relative to", "in relation to", "with respect to"
            ]
        }
    
    def extract_from_sentence(self, sentence: str) -> List[Tuple[str, str, str]]:
        """Extract cause-effect pairs from a single sentence."""
        pairs = []
        sentence = sentence.strip()
        
        # Pattern 1: "X because Y" or "X due to Y"
        pattern1 = r'([^.!?]+?)\s+(?:because|due to|as a result of|owing to)\s+([^.!?]+?)[.!?]'
        matches1 = re.findall(pattern1, sentence, re.IGNORECASE)
        for match in matches1:
            effect = match[0].strip()
            cause = match[1].strip()
            pairs.append((cause, effect, "because"))
        
        # Pattern 2: "X causes Y" or "X leads to Y"
        pattern2 = r'([^.!?]+?)\s+(?:causes?|leads? to|results? in|brings? about|triggers?|produces?|generates?|creates?|induces?)\s+([^.!?]+?)[.!?]'
        matches2 = re.findall(pattern2, sentence, re.IGNORECASE)
        for match in matches2:
            cause = match[0].strip()
            effect = match[1].strip()
            pairs.append((cause, effect, "causes"))
        
        # Pattern 3: "If X, then Y" or "When X, Y"
        pattern3 = r'(?:if|when|whenever)\s+([^.!?]+?)(?:,?\s+then)?\s+([^.!?]+?)[.!?]'
        matches3 = re.findall(pattern3, sentence, re.IGNORECASE)
        for match in matches3:
            cause = match[0].strip()
            effect = match[1].strip()
            pairs.append((cause, effect, "conditional"))
        
        # Pattern 4: "X therefore Y" or "X as a result Y"
        pattern4 = r'([^.!?]+?)\s+(?:therefore|thus|consequently|as a result|hence|so)\s+([^.!?]+?)[.!?]'
        matches4 = re.findall(pattern4, sentence, re.IGNORECASE)
        for match in matches4:
            cause = match[0].strip()
            effect = match[1].strip()
            pairs.append((cause, effect, "therefore"))
        
        return pairs
    
    def clean_extracted_pair(self, cause: str, effect: str) -> Tuple[str, str]:
        """Clean and normalize extracted cause-effect pairs."""
        # Remove common noise words
        noise_words = ['the', 'a', 'an', 'this', 'that', 'these', 'those']
        
        def clean_text(text: str) -> str:
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text.strip())
            # Remove leading/trailing noise words
            words = text.split()
            if words and words[0].lower() in noise_words:
                words = words[1:]
            if words and words[-1].lower() in noise_words:
                words = words[:-1]
            return ' '.join(words)
        
        return clean_text(cause), clean_text(effect)
    
    def extract_from_text(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract cause-effect pairs from a block of text."""
        all_pairs = []
        
        # Split text into sentences
        sentences = re.split(r'[.!?]+', text)
        
        for sentence in sentences:
            if len(sentence.strip()) > 10:  # Skip very short sentences
                pairs = self.extract_from_sentence(sentence)
                all_pairs.extend(pairs)
        
        return all_pairs
    
    def generate_sample_texts(self) -> List[str]:
        """Generate sample texts for testing and initial dataset building."""
        return [
            "Heavy rain causes flooding in urban areas. Because of the flooding, traffic jams occur. Traffic jams lead to late arrivals at work.",
            "Machine learning algorithms process large datasets. When data is processed, patterns emerge. Pattern recognition leads to better predictions.",
            "Neural networks learn from examples. As a result of learning, they can make decisions. Decision-making improves with more training data.",
            "Artificial intelligence systems analyze information. Due to analysis, insights are generated. Insights help solve complex problems.",
            "Deep learning models require computational power. Because of high computational needs, specialized hardware is used. Specialized hardware enables faster processing.",
            "Data privacy regulations restrict data usage. As a result, algorithms must be designed carefully. Careful design leads to better privacy protection.",
            "Algorithmic bias can cause unfair decisions. Therefore, fairness measures are implemented. Fairness measures improve system reliability.",
            "Natural language processing enables text understanding. When text is understood, information can be extracted. Information extraction supports decision-making.",
            "Computer vision systems analyze images. Due to image analysis, objects can be recognized. Object recognition enables automation.",
            "Reinforcement learning agents learn through interaction. As a result of interaction, they develop strategies. Strategy development leads to optimal behavior."
        ]
    
    def create_structured_dataset_entry(self, cause: str, effect: str, trigger_type: str) -> Dict:
        """Create a structured dataset entry for a cause-effect pair."""
        # Calculate strength based on trigger type
        strength_map = {
            "causes": 0.9,
            "because": 0.8,
            "conditional": 0.7,
            "therefore": 0.8
        }
        
        strength = strength_map.get(trigger_type, 0.6)
        
        return {
            "cause": cause,
            "effect": effect,
            "trigger_type": trigger_type,
            "strength": strength,
            "mathematical_rule": f"{cause[:3].upper()} → {effect[:3].upper()}",
            "complexity_score": min(0.9, len(cause.split()) * 0.1 + len(effect.split()) * 0.1)
        }
    
    def build_initial_dataset(self, target_size: int = 100) -> List[Dict]:
        """Build initial dataset from sample texts and extracted pairs."""
        print(f"🔍 Building initial dataset with target size: {target_size}")
        
        # Extract from sample texts
        sample_texts = self.generate_sample_texts()
        all_pairs = []
        
        for text in sample_texts:
            pairs = self.extract_from_text(text)
            all_pairs.extend(pairs)
        
        # Clean and structure pairs
        structured_pairs = []
        seen_pairs = set()
        
        for cause, effect, trigger_type in all_pairs:
            clean_cause, clean_effect = self.clean_extracted_pair(cause, effect)
            
            # Skip if too short or already seen
            if len(clean_cause) < 3 or len(clean_effect) < 3:
                continue
            
            pair_key = (clean_cause.lower(), clean_effect.lower())
            if pair_key in seen_pairs:
                continue
            
            seen_pairs.add(pair_key)
            structured_pairs.append(self.create_structured_dataset_entry(
                clean_cause, clean_effect, trigger_type
            ))
        
        # Add some manual high-quality pairs
        manual_pairs = [
            ("artificial intelligence", "automated decision making", "causes"),
            ("machine learning", "pattern recognition", "causes"),
            ("neural networks", "feature extraction", "causes"),
            ("deep learning", "complex representation learning", "causes"),
            ("data processing", "information extraction", "causes"),
            ("algorithm optimization", "improved performance", "causes"),
            ("training data", "model accuracy", "causes"),
            ("computational power", "faster processing", "causes"),
            ("privacy constraints", "limited data access", "causes"),
            ("bias in data", "unfair predictions", "causes")
        ]
        
        for cause, effect, trigger_type in manual_pairs:
            structured_pairs.append(self.create_structured_dataset_entry(
                cause, effect, trigger_type
            ))
        
        # Limit to target size
        final_pairs = structured_pairs[:target_size]
        
        print(f"✅ Built dataset with {len(final_pairs)} cause-effect pairs")
        return final_pairs
    
    def save_dataset(self, pairs: List[Dict], filename: str = "extracted_cause_effect_dataset.json"):
        """Save extracted pairs to JSON file."""
        dataset = {
            "metadata": {
                "total_pairs": len(pairs),
                "extraction_method": "text_mining_with_triggers",
                "trigger_types": list(set(pair["trigger_type"] for pair in pairs))
            },
            "cause_effect_pairs": pairs
        }
        
        with open(filename, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        print(f"💾 Saved {len(pairs)} pairs to {filename}")

def test_extractor():
    """Test the cause-effect extractor."""
    print("🔍 TESTING CAUSE-EFFECT EXTRACTOR")
    print("=" * 50)
    
    extractor = CauseEffectExtractor()
    
    # Test with sample sentences
    test_sentences = [
        "Heavy rain causes flooding in the city.",
        "Machine learning leads to better predictions because it processes large datasets.",
        "If you train a neural network, then it can recognize patterns.",
        "Data privacy regulations restrict data usage, therefore algorithms must be designed carefully.",
        "Artificial intelligence systems analyze information and as a result generate insights."
    ]
    
    print("\n📝 Testing sentence extraction:")
    for i, sentence in enumerate(test_sentences, 1):
        print(f"\n{i}. {sentence}")
        pairs = extractor.extract_from_sentence(sentence)
        for cause, effect, trigger in pairs:
            clean_cause, clean_effect = extractor.clean_extracted_pair(cause, effect)
            print(f"   → {clean_cause} → {clean_effect} ({trigger})")
    
    # Build initial dataset
    print(f"\n🏗️  Building initial dataset...")
    dataset = extractor.build_initial_dataset(target_size=50)
    
    # Show sample entries
    print(f"\n📊 Sample dataset entries:")
    for i, entry in enumerate(dataset[:5], 1):
        print(f"{i}. {entry['cause']} → {entry['effect']} (strength: {entry['strength']})")
    
    # Save dataset
    extractor.save_dataset(dataset)
    
    return dataset

if __name__ == "__main__":
    test_extractor()





