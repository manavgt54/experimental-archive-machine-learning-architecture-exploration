#!/usr/bin/env python3
"""
Cause-Effect Dataset Analyzer
Analyzes the original dataset to discover:
- Cause → Effect relationships (fire → destruction)
- Same Meaning relationships (hot = warm) 
- Grammar relationships (for AI understanding)
"""

import re
import json
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set
from hash_wave.dataset import build_ai_dataset

class CauseEffectAnalyzer:
    """Analyzes dataset content to discover semantic relationships"""
    
    def __init__(self):
        self.cause_effect_pairs = defaultdict(list)  # word → [effects]
        self.same_meaning_pairs = defaultdict(list)   # word → [synonyms]
        self.grammar_patterns = defaultdict(list)     # word → [grammar_roles]
        self.word_contexts = defaultdict(list)        # word → [contexts]
        self.word_frequencies = Counter()
        
    def analyze_dataset(self, words: List[str]) -> Dict:
        """Analyze the dataset to discover relationships"""
        print("🔍 ANALYZING DATASET FOR CAUSE-EFFECT RELATIONSHIPS")
        print("=" * 60)
        
        # Load the original essay content
        from hash_wave.dataset import BASE_ESSAY
        essay_text = BASE_ESSAY.lower()
        
        print(f"📊 Analyzing {len(words)} words in essay context...")
        
        # 1. Analyze word contexts and co-occurrences
        self._analyze_word_contexts(essay_text, words)
        
        # 2. Discover cause-effect relationships
        self._discover_cause_effect_relationships(essay_text, words)
        
        # 3. Discover same meaning relationships
        self._discover_same_meaning_relationships(essay_text, words)
        
        # 4. Discover grammar patterns
        self._discover_grammar_patterns(essay_text, words)
        
        # 5. Calculate word frequencies
        self._calculate_word_frequencies(essay_text, words)
        
        return self._compile_results()
    
    def _analyze_word_contexts(self, text: str, words: List[str]):
        """Analyze the context around each word"""
        print("📝 Analyzing word contexts...")
        
        for word in words:
            if word.lower() in text:
                # Find all occurrences of the word
                pattern = r'\b' + re.escape(word.lower()) + r'\b'
                matches = list(re.finditer(pattern, text))
                
                contexts = []
                for match in matches:
                    start = max(0, match.start() - 50)
                    end = min(len(text), match.end() + 50)
                    context = text[start:end]
                    contexts.append(context.strip())
                
                self.word_contexts[word.lower()] = contexts[:10]  # Keep top 10 contexts
    
    def _discover_cause_effect_relationships(self, text: str, words: List[str]):
        """Discover cause-effect relationships using linguistic patterns"""
        print("🔥 Discovering cause-effect relationships...")
        
        # Define cause-effect patterns
        cause_effect_patterns = [
            r'(\w+)\s+(?:causes?|leads?\s+to|results?\s+in|produces?|creates?|generates?)\s+(\w+)',
            r'(\w+)\s+(?:enables?|allows?|permits?|facilitates?)\s+(\w+)',
            r'(\w+)\s+(?:triggers?|initiates?|starts?|begins?)\s+(\w+)',
            r'(\w+)\s+(?:influences?|affects?|impacts?|shapes?)\s+(\w+)',
            r'(\w+)\s+(?:requires?|needs?|demands?)\s+(\w+)',
            r'(\w+)\s+(?:prevents?|stops?|blocks?|inhibits?)\s+(\w+)',
            r'(\w+)\s+(?:improves?|enhances?|boosts?|strengthens?)\s+(\w+)',
            r'(\w+)\s+(?:reduces?|decreases?|lowers?|minimizes?)\s+(\w+)'
        ]
        
        for pattern in cause_effect_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                cause = match.group(1).lower()
                effect = match.group(2).lower()
                
                if cause in words and effect in words and cause != effect:
                    self.cause_effect_pairs[cause].append(effect)
    
    def _discover_same_meaning_relationships(self, text: str, words: List[str]):
        """Discover same meaning relationships using linguistic patterns"""
        print("🔄 Discovering same meaning relationships...")
        
        # Define same meaning patterns
        same_meaning_patterns = [
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:called|known\s+as|referred\s+to\s+as)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a|an)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:the\s+same\s+as|equivalent\s+to)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:similar\s+to|like)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+type\s+of|a\s+form\s+of)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+subset\s+of|part\s+of)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+branch\s+of|field\s+of)\s+(\w+)',
            r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+method\s+of|approach\s+to)\s+(\w+)'
        ]
        
        for pattern in same_meaning_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                word1 = match.group(1).lower()
                word2 = match.group(2).lower()
                
                if word1 in words and word2 in words and word1 != word2:
                    self.same_meaning_pairs[word1].append(word2)
                    self.same_meaning_pairs[word2].append(word1)  # Bidirectional
    
    def _discover_grammar_patterns(self, text: str, words: List[str]):
        """Discover grammar patterns for each word"""
        print("📚 Discovering grammar patterns...")
        
        # Define grammar patterns
        grammar_patterns = {
            'noun': [r'\b(a|an|the)\s+(\w+)\b', r'\b(\w+)\s+(?:is|are|was|were)\b'],
            'verb': [r'\b(\w+)\s+(?:the|a|an)\b', r'\b(\w+)\s+(?:can|will|should|must)\b'],
            'adjective': [r'\b(\w+)\s+(?:is|are|was|were)\s+(\w+)\b', r'\b(?:very|quite|rather)\s+(\w+)\b'],
            'adverb': [r'\b(\w+)\s+(?:quickly|slowly|easily|hardly)\b', r'\b(?:very|quite|rather)\s+(\w+)\s+(\w+)\b']
        }
        
        for word in words:
            word_lower = word.lower()
            if word_lower in text:
                patterns = []
                
                for grammar_type, patterns_list in grammar_patterns.items():
                    for pattern in patterns_list:
                        matches = re.finditer(pattern, text)
                        for match in matches:
                            if word_lower in match.group(0).lower():
                                patterns.append(grammar_type)
                                break
                
                if patterns:
                    self.grammar_patterns[word_lower] = list(set(patterns))
    
    def _calculate_word_frequencies(self, text: str, words: List[str]):
        """Calculate word frequencies in the essay"""
        print("📊 Calculating word frequencies...")
        
        for word in words:
            word_lower = word.lower()
            if word_lower in text:
                pattern = r'\b' + re.escape(word_lower) + r'\b'
                matches = re.findall(pattern, text)
                self.word_frequencies[word_lower] = len(matches)
    
    def _compile_results(self) -> Dict:
        """Compile all discovered relationships into a structured format"""
        print("📋 Compiling results...")
        
        results = {
            'cause_effect_relationships': dict(self.cause_effect_pairs),
            'same_meaning_relationships': dict(self.same_meaning_pairs),
            'grammar_patterns': dict(self.grammar_patterns),
            'word_contexts': dict(self.word_contexts),
            'word_frequencies': dict(self.word_frequencies),
            'statistics': {
                'total_words_analyzed': len(self.word_contexts),
                'total_cause_effect_pairs': sum(len(effects) for effects in self.cause_effect_pairs.values()),
                'total_same_meaning_pairs': sum(len(synonyms) for synonyms in self.same_meaning_pairs.values()),
                'total_grammar_patterns': sum(len(patterns) for patterns in self.grammar_patterns.values()),
                'total_word_frequencies': sum(self.word_frequencies.values())
            }
        }
        
        return results
    
    def save_results(self, filename: str = 'cause_effect_dataset.json'):
        """Save the discovered relationships to a file"""
        results = self._compile_results()
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Results saved to {filename}")
        return results

def main():
    """Main function to analyze the dataset"""
    print("🚀 CAUSE-EFFECT DATASET ANALYZER")
    print("=" * 50)
    
    # Load the dataset
    words = build_ai_dataset(size=500)
    print(f"📚 Loaded {len(words)} words from dataset")
    
    # Create analyzer
    analyzer = CauseEffectAnalyzer()
    
    # Analyze the dataset
    results = analyzer.analyze_dataset(words)
    
    # Save results
    analyzer.save_results()
    
    # Print summary
    print("\n📊 ANALYSIS SUMMARY:")
    print("=" * 30)
    stats = results['statistics']
    print(f"Words analyzed: {stats['total_words_analyzed']}")
    print(f"Cause-effect pairs: {stats['total_cause_effect_pairs']}")
    print(f"Same meaning pairs: {stats['total_same_meaning_pairs']}")
    print(f"Grammar patterns: {stats['total_grammar_patterns']}")
    print(f"Total word frequencies: {stats['total_word_frequencies']}")
    
    # Show some examples
    print("\n🔥 CAUSE-EFFECT EXAMPLES:")
    for word, effects in list(results['cause_effect_relationships'].items())[:5]:
        if effects:
            print(f"  {word} → {effects[:3]}")
    
    print("\n🔄 SAME MEANING EXAMPLES:")
    for word, synonyms in list(results['same_meaning_relationships'].items())[:5]:
        if synonyms:
            print(f"  {word} = {synonyms[:3]}")
    
    print("\n📚 GRAMMAR PATTERN EXAMPLES:")
    for word, patterns in list(results['grammar_patterns'].items())[:5]:
        if patterns:
            print(f"  {word}: {patterns}")

if __name__ == "__main__":
    main()






