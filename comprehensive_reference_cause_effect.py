#!/usr/bin/env python3
"""
Comprehensive Reference Cause-Effect File Creator
Analyzes the complete dataset content sentence by sentence and creates meaningful relationships:
- = for same meaning (hot = warm)
- ---- for cause-effect (fire ---- destruction) 
- ____ for grammar relationships (for AI understanding)
"""

import re
import json
from typing import Dict, List, Set, Tuple
from collections import defaultdict

class ComprehensiveCauseEffectAnalyzer:
    """Creates comprehensive cause-effect relationships from the complete dataset"""
    
    def __init__(self):
        self.cause_effect_relationships = defaultdict(list)  # word ---- [effects]
        self.same_meaning_relationships = defaultdict(list)   # word = [synonyms]
        self.grammar_relationships = defaultdict(list)        # word ____ [grammar_roles]
        self.context_relationships = defaultdict(list)       # word -> [contexts]
        
    def analyze_complete_dataset(self) -> Dict:
        """Analyze the complete dataset content for meaningful relationships"""
        print("🔍 COMPREHENSIVE CAUSE-EFFECT ANALYSIS")
        print("=" * 60)
        
        # Load the complete dataset
        from hash_wave.dataset import BASE_ESSAY
        essay_text = BASE_ESSAY
        
        print(f"📚 Analyzing complete dataset ({len(essay_text)} characters)...")
        
        # Split into sentences for analysis
        sentences = self._split_into_sentences(essay_text)
        print(f"📝 Found {len(sentences)} sentences to analyze")
        
        # Analyze each sentence for relationships
        for i, sentence in enumerate(sentences):
            if i % 100 == 0:
                print(f"   Processing sentence {i+1}/{len(sentences)}...")
            self._analyze_sentence(sentence)
        
        return self._compile_comprehensive_results()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences for analysis"""
        # Remove markdown headers and clean text
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\*\*.*?\*\*$', '', text, flags=re.MULTILINE)
        
        # Split by sentence endings
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _analyze_sentence(self, sentence: str):
        """Analyze a single sentence for relationships"""
        sentence_lower = sentence.lower()
        
        # 1. CAUSE-EFFECT RELATIONSHIPS (----)
        self._find_cause_effect_patterns(sentence_lower)
        
        # 2. SAME MEANING RELATIONSHIPS (=)
        self._find_same_meaning_patterns(sentence_lower)
        
        # 3. GRAMMAR RELATIONSHIPS (____)
        self._find_grammar_patterns(sentence_lower)
        
        # 4. CONTEXT RELATIONSHIPS
        self._find_context_relationships(sentence_lower)
    
    def _find_cause_effect_patterns(self, sentence: str):
        """Find cause-effect relationships using linguistic patterns"""
        # Define cause-effect patterns
        cause_effect_patterns = [
            # Direct causation
            (r'(\w+)\s+(?:causes?|leads?\s+to|results?\s+in|produces?|creates?|generates?|triggers?|initiates?|starts?|begins?)\s+(\w+)', 'direct_cause'),
            (r'(\w+)\s+(?:enables?|allows?|permits?|facilitates?|supports?|helps?)\s+(\w+)', 'enables'),
            (r'(\w+)\s+(?:influences?|affects?|impacts?|shapes?|modifies?|changes?)\s+(\w+)', 'influences'),
            (r'(\w+)\s+(?:requires?|needs?|demands?|necessitates?)\s+(\w+)', 'requires'),
            (r'(\w+)\s+(?:prevents?|stops?|blocks?|inhibits?|reduces?|decreases?)\s+(\w+)', 'prevents'),
            (r'(\w+)\s+(?:improves?|enhances?|boosts?|strengthens?|increases?)\s+(\w+)', 'improves'),
            
            # AI-specific patterns
            (r'(\w+)\s+(?:algorithms?|systems?|models?|networks?)\s+(?:can|could|will|would)\s+(\w+)', 'ai_capability'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:used\s+for|applied\s+to|employed\s+in)\s+(\w+)', 'application'),
            (r'(\w+)\s+(?:enables?|allows?)\s+(\w+)\s+(?:to|for)\s+(\w+)', 'enables_action'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:based\s+on|built\s+on|founded\s+on)\s+(\w+)', 'based_on'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:inspired\s+by|derived\s+from|evolved\s+from)\s+(\w+)', 'inspired_by'),
        ]
        
        for pattern, relationship_type in cause_effect_patterns:
            matches = re.finditer(pattern, sentence)
            for match in matches:
                if len(match.groups()) >= 2:
                    cause = match.group(1).lower()
                    effect = match.group(2).lower()
                    
                    # Filter out common words and ensure meaningful relationships
                    if (len(cause) > 2 and len(effect) > 2 and 
                        cause not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'} and
                        effect not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'} and
                        cause != effect):
                        
                        self.cause_effect_relationships[cause].append({
                            'effect': effect,
                            'type': relationship_type,
                            'sentence': sentence[:100] + '...' if len(sentence) > 100 else sentence
                        })
    
    def _find_same_meaning_patterns(self, sentence: str):
        """Find same meaning relationships using linguistic patterns"""
        same_meaning_patterns = [
            # Direct equivalence
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:called|known\s+as|referred\s+to\s+as|termed)\s+(\w+)', 'direct_equivalent'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a|an)\s+(\w+)', 'is_a'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:the\s+same\s+as|equivalent\s+to|identical\s+to)\s+(\w+)', 'identical'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:similar\s+to|like|comparable\s+to)\s+(\w+)', 'similar'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+type\s+of|a\s+form\s+of|a\s+kind\s+of)\s+(\w+)', 'type_of'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+subset\s+of|part\s+of|component\s+of)\s+(\w+)', 'subset_of'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+branch\s+of|field\s+of|area\s+of)\s+(\w+)', 'branch_of'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:a\s+method\s+of|approach\s+to|technique\s+for)\s+(\w+)', 'method_of'),
            
            # AI-specific patterns
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:used\s+for|applied\s+to|employed\s+in)\s+(\w+)', 'used_for'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:based\s+on|built\s+on|founded\s+on)\s+(\w+)', 'based_on'),
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:inspired\s+by|derived\s+from|evolved\s+from)\s+(\w+)', 'inspired_by'),
        ]
        
        for pattern, relationship_type in same_meaning_patterns:
            matches = re.finditer(pattern, sentence)
            for match in matches:
                if len(match.groups()) >= 2:
                    word1 = match.group(1).lower()
                    word2 = match.group(2).lower()
                    
                    # Filter out common words and ensure meaningful relationships
                    if (len(word1) > 2 and len(word2) > 2 and 
                        word1 not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'} and
                        word2 not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'} and
                        word1 != word2):
                        
                        # Add bidirectional relationships
                        self.same_meaning_relationships[word1].append({
                            'synonym': word2,
                            'type': relationship_type,
                            'sentence': sentence[:100] + '...' if len(sentence) > 100 else sentence
                        })
                        self.same_meaning_relationships[word2].append({
                            'synonym': word1,
                            'type': relationship_type,
                            'sentence': sentence[:100] + '...' if len(sentence) > 100 else sentence
                        })
    
    def _find_grammar_patterns(self, sentence: str):
        """Find grammar relationships for AI understanding"""
        grammar_patterns = {
            'noun': [
                r'\b(a|an|the)\s+(\w+)\b',
                r'\b(\w+)\s+(?:is|are|was|were)\b',
                r'\b(\w+)\s+(?:can|could|will|would|should|must)\b',
                r'\b(\w+)\s+(?:has|have|had)\b',
                r'\b(\w+)\s+(?:does|do|did)\b'
            ],
            'verb': [
                r'\b(\w+)\s+(?:the|a|an)\b',
                r'\b(\w+)\s+(?:can|could|will|would|should|must)\b',
                r'\b(\w+)\s+(?:is|are|was|were)\s+(\w+)\b',
                r'\b(\w+)\s+(?:has|have|had)\s+(\w+)\b',
                r'\b(\w+)\s+(?:does|do|did)\s+(\w+)\b'
            ],
            'adjective': [
                r'\b(\w+)\s+(?:is|are|was|were)\s+(\w+)\b',
                r'\b(?:very|quite|rather|extremely|highly)\s+(\w+)\b',
                r'\b(\w+)\s+(?:system|method|approach|technique|algorithm|model|network|data|information)\b'
            ],
            'adverb': [
                r'\b(\w+)\s+(?:quickly|slowly|easily|hardly|effectively|efficiently|accurately|precisely)\b',
                r'\b(?:very|quite|rather|extremely|highly)\s+(\w+)\s+(\w+)\b',
                r'\b(\w+)\s+(?:can|could|will|would|should|must)\s+(\w+)\b'
            ]
        }
        
        for grammar_type, patterns in grammar_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, sentence)
                for match in matches:
                    word = match.group(1).lower()
                    if len(word) > 2 and word not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'}:
                        self.grammar_relationships[word].append({
                            'role': grammar_type,
                            'context': sentence[:100] + '...' if len(sentence) > 100 else sentence
                        })
    
    def _find_context_relationships(self, sentence: str):
        """Find contextual relationships between words"""
        # Extract all meaningful words from sentence
        words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
        
        # Create context relationships between nearby words
        for i, word1 in enumerate(words):
            if word1 not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'}:
                # Look at nearby words (within 3 words)
                for j in range(max(0, i-3), min(len(words), i+4)):
                    if i != j:
                        word2 = words[j]
                        if (len(word2) > 2 and 
                            word2 not in {'the', 'and', 'or', 'but', 'for', 'with', 'by', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were'}):
                            
                            self.context_relationships[word1].append({
                                'related_word': word2,
                                'distance': abs(i - j),
                                'context': sentence[:100] + '...' if len(sentence) > 100 else sentence
                            })
    
    def _compile_comprehensive_results(self) -> Dict:
        """Compile all discovered relationships into a comprehensive format"""
        print("📋 Compiling comprehensive results...")
        
        # Clean up and deduplicate relationships
        self._clean_relationships()
        
        results = {
            'cause_effect_relationships': dict(self.cause_effect_relationships),
            'same_meaning_relationships': dict(self.same_meaning_relationships),
            'grammar_relationships': dict(self.grammar_relationships),
            'context_relationships': dict(self.context_relationships),
            'statistics': {
                'total_cause_effect_pairs': sum(len(effects) for effects in self.cause_effect_relationships.values()),
                'total_same_meaning_pairs': sum(len(synonyms) for synonyms in self.same_meaning_relationships.values()),
                'total_grammar_patterns': sum(len(patterns) for patterns in self.grammar_relationships.values()),
                'total_context_relationships': sum(len(contexts) for contexts in self.context_relationships.values()),
                'unique_words_with_relationships': len(set(list(self.cause_effect_relationships.keys()) + 
                                                          list(self.same_meaning_relationships.keys()) + 
                                                          list(self.grammar_relationships.keys()) + 
                                                          list(self.context_relationships.keys())))
            }
        }
        
        return results
    
    def _clean_relationships(self):
        """Clean up and deduplicate relationships"""
        # Remove duplicates and keep only the best relationships
        for word in self.cause_effect_relationships:
            unique_effects = []
            seen = set()
            for effect_info in self.cause_effect_relationships[word]:
                effect = effect_info['effect']
                if effect not in seen:
                    unique_effects.append(effect_info)
                    seen.add(effect)
            self.cause_effect_relationships[word] = unique_effects[:10]  # Keep top 10
        
        for word in self.same_meaning_relationships:
            unique_synonyms = []
            seen = set()
            for synonym_info in self.same_meaning_relationships[word]:
                synonym = synonym_info['synonym']
                if synonym not in seen:
                    unique_synonyms.append(synonym_info)
                    seen.add(synonym)
            self.same_meaning_relationships[word] = unique_synonyms[:10]  # Keep top 10
        
        for word in self.grammar_relationships:
            unique_roles = []
            seen = set()
            for role_info in self.grammar_relationships[word]:
                role = role_info['role']
                if role not in seen:
                    unique_roles.append(role_info)
                    seen.add(role)
            self.grammar_relationships[word] = unique_roles[:5]  # Keep top 5
    
    def save_comprehensive_results(self, filename: str = 'comprehensive_reference_cause_effect.json'):
        """Save the comprehensive relationships to a file"""
        results = self._compile_comprehensive_results()
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Comprehensive results saved to {filename}")
        return results

def main():
    """Main function to create comprehensive reference cause-effect file"""
    print("🚀 COMPREHENSIVE REFERENCE CAUSE-EFFECT FILE CREATOR")
    print("=" * 70)
    
    # Create analyzer
    analyzer = ComprehensiveCauseEffectAnalyzer()
    
    # Analyze the complete dataset
    results = analyzer.analyze_complete_dataset()
    
    # Save results
    analyzer.save_comprehensive_results()
    
    # Print summary
    print("\n📊 COMPREHENSIVE ANALYSIS SUMMARY:")
    print("=" * 40)
    stats = results['statistics']
    print(f"Unique words with relationships: {stats['unique_words_with_relationships']}")
    print(f"Cause-effect pairs: {stats['total_cause_effect_pairs']}")
    print(f"Same meaning pairs: {stats['total_same_meaning_pairs']}")
    print(f"Grammar patterns: {stats['total_grammar_patterns']}")
    print(f"Context relationships: {stats['total_context_relationships']}")
    
    # Show some examples
    print("\n🔥 CAUSE-EFFECT EXAMPLES:")
    for word, effects in list(results['cause_effect_relationships'].items())[:5]:
        if effects:
            print(f"  {word} ---- {[e['effect'] for e in effects[:3]]}")
    
    print("\n🔄 SAME MEANING EXAMPLES:")
    for word, synonyms in list(results['same_meaning_relationships'].items())[:5]:
        if synonyms:
            print(f"  {word} = {[s['synonym'] for s in synonyms[:3]]}")
    
    print("\n📚 GRAMMAR PATTERN EXAMPLES:")
    for word, patterns in list(results['grammar_relationships'].items())[:5]:
        if patterns:
            print(f"  {word} ____ {[p['role'] for p in patterns[:3]]}")

if __name__ == "__main__":
    main()






