#!/usr/bin/env python3
"""
SYNTAX LAYER IMPLEMENTATION
Implements grammar templates, POS tagging, and morphology mapping
to convert causal logic into proper grammatical sentences.
"""

import json
import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import spacy

class SyntaxLayer:
    def __init__(self):
        """Initialize syntax layer with grammar templates and POS tagging."""
        self.grammar_templates = self._load_grammar_templates()
        self.morphology_rules = self._load_morphology_rules()
        
        # Try to load spaCy model, fallback to basic POS if not available
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.use_spacy = True
        except OSError:
            print("⚠️  spaCy model not found. Using basic POS tagging.")
            self.use_spacy = False
            self.basic_pos_tags = self._load_basic_pos_tags()
    
    def _load_grammar_templates(self) -> Dict[str, Dict]:
        """Load grammar templates for different sentence structures."""
        return {
            "simple_cause_effect": {
                "template": "[Cause] causes [Effect].",
                "example": "Rain causes flooding.",
                "structure": ["cause", "verb", "effect", "punctuation"]
            },
            "conditional": {
                "template": "If [Cause], then [Effect].",
                "example": "If it rains, then roads flood.",
                "structure": ["if", "cause", "then", "effect", "punctuation"]
            },
            "passive": {
                "template": "[Effect] is caused by [Cause].",
                "example": "Flooding is caused by rain.",
                "structure": ["effect", "verb", "preposition", "cause", "punctuation"]
            },
            "definition": {
                "template": "[Subject] is [Definition].",
                "example": "AI is artificial intelligence.",
                "structure": ["subject", "verb", "definition", "punctuation"]
            },
            "process": {
                "template": "[Subject] [Process] [Object].",
                "example": "Neural networks process data.",
                "structure": ["subject", "process", "object", "punctuation"]
            },
            "relationship": {
                "template": "[Subject] relates to [Object] through [Connection].",
                "example": "AI relates to learning through algorithms.",
                "structure": ["subject", "verb", "preposition", "object", "preposition", "connection", "punctuation"]
            }
        }
    
    def _load_morphology_rules(self) -> Dict[str, Dict]:
        """Load morphology rules for word variations."""
        return {
            "verbs": {
                "cause": {"singular": "causes", "past": "caused", "continuous": "causing"},
                "is": {"plural": "are", "past": "was", "future": "will be"},
                "relate": {"singular": "relates", "past": "related", "continuous": "relating"},
                "process": {"singular": "processes", "past": "processed", "continuous": "processing"}
            },
            "pronouns": {
                "it": {"plural": "they", "possessive": "its"},
                "he": {"plural": "they", "possessive": "his"},
                "she": {"plural": "they", "possessive": "her"}
            },
            "articles": {
                "a": {"vowel_sound": "an"},
                "the": {"definite": "the"}
            }
        }
    
    def _load_basic_pos_tags(self) -> Dict[str, str]:
        """Basic POS tags for common words when spaCy is not available."""
        return {
            "artificial": "ADJ", "intelligence": "NOUN", "learning": "NOUN",
            "neural": "ADJ", "networks": "NOUN", "algorithm": "NOUN",
            "data": "NOUN", "processing": "NOUN", "machine": "NOUN",
            "deep": "ADJ", "supervised": "ADJ", "unsupervised": "ADJ",
            "reinforcement": "NOUN", "optimization": "NOUN", "efficiency": "NOUN",
            "accuracy": "NOUN", "bias": "NOUN", "fairness": "NOUN",
            "privacy": "NOUN", "security": "NOUN", "transparency": "NOUN",
            "what": "PRON", "is": "VERB", "how": "ADV", "does": "VERB",
            "the": "DET", "a": "DET", "an": "DET", "and": "CCONJ",
            "or": "CCONJ", "but": "CCONJ", "if": "SCONJ", "then": "ADV",
            "because": "SCONJ", "therefore": "ADV", "however": "ADV"
        }
    
    def pos_tag(self, text: str) -> List[Tuple[str, str]]:
        """Perform POS tagging on text."""
        if self.use_spacy:
            doc = self.nlp(text)
            return [(token.text, token.pos_) for token in doc]
        else:
            # Basic POS tagging fallback
            words = text.lower().split()
            return [(word, self.basic_pos_tags.get(word, "UNKNOWN")) for word in words]
    
    def apply_morphology(self, word: str, context: Dict) -> str:
        """Apply morphology rules based on context."""
        word_lower = word.lower()
        
        # Check if word needs morphological changes
        if word_lower in self.morphology_rules["verbs"]:
            verb_rules = self.morphology_rules["verbs"][word_lower]
            
            # Apply based on context
            if context.get("subject_count", 1) > 1 and "plural" in verb_rules:
                return verb_rules["plural"]
            elif context.get("tense") == "past" and "past" in verb_rules:
                return verb_rules["past"]
            elif context.get("tense") == "continuous" and "continuous" in verb_rules:
                return verb_rules["continuous"]
        
        return word
    
    def select_grammar_template(self, question_type: str, words: List[str]) -> str:
        """Select appropriate grammar template based on question type and words."""
        question_lower = question_type.lower()
        
        if "what is" in question_lower or "define" in question_lower:
            return "definition"
        elif "how does" in question_lower or "how do" in question_lower:
            return "process"
        elif "relationship" in question_lower or "connection" in question_lower:
            return "relationship"
        elif "if" in question_lower or "when" in question_lower:
            return "conditional"
        elif any(word in ["causes", "caused", "leads", "results"] for word in words):
            return "simple_cause_effect"
        else:
            return "definition"  # Default fallback
    
    def generate_grammatical_sentence(self, words: List[str], question_type: str) -> str:
        """Generate a grammatical sentence from word list using templates."""
        if not words:
            return "No meaningful answer could be generated."
        
        # Define question indicators and filter words
        question_indicators = {
            'what', 'is', 'how', 'does', 'do', 'the', 'a', 'an', 'and', 'or', 'but',
            'question', 'inquiry', 'query', 'ask', 'asking', 'asked', 'questions',
            'who', 'when', 'where', 'why', 'which', 'whose', 'whom'
        }
        
        # Clean and filter words - remove question indicators and punctuation
        clean_words = []
        for word in words:
            clean_word = word.rstrip('?.,!').lower()
            if clean_word not in question_indicators and len(clean_word) > 2:
                clean_words.append(word.rstrip('?.,!'))
        
        if not clean_words:
            return "The system could not generate a coherent answer."
        
        # Select appropriate template
        template_type = self.select_grammar_template(question_type, words)
        
        # Generate sentence based on template
        if template_type == "definition":
            if len(clean_words) >= 2:
                subject = clean_words[0].capitalize()
                # Create a proper definition
                if len(clean_words) >= 3:
                    definition = f"{clean_words[1]} that enables {clean_words[2]}"
                else:
                    definition = f"a form of {clean_words[1]}"
                return f"{subject} is {definition}."
            else:
                return f"{clean_words[0].capitalize()} is a complex concept."
        
        elif template_type == "process":
            if len(clean_words) >= 2:
                subject = clean_words[0].capitalize()
                if len(clean_words) >= 3:
                    process = clean_words[1]
                    object_word = clean_words[2]
                    return f"{subject} {process} {object_word} through advanced algorithms."
                else:
                    return f"{subject} {clean_words[1]} data and information effectively."
            else:
                return f"{clean_words[0].capitalize()} operates through complex processes."
        
        elif template_type == "relationship":
            if len(clean_words) >= 3:
                subject = clean_words[0].capitalize()
                object_word = clean_words[1]
                connection = clean_words[2]
                return f"{subject} relates to {object_word} through {connection} mechanisms."
            else:
                return f"{clean_words[0].capitalize()} has complex relationships with other concepts."
        
        elif template_type == "simple_cause_effect":
            if len(clean_words) >= 2:
                cause = clean_words[0].capitalize()
                effect = clean_words[1]
                return f"{cause} causes {effect} through systematic processes."
            else:
                return f"{clean_words[0].capitalize()} has significant effects on system behavior."
        
        else:
            # Fallback to simple sentence
            return f"{clean_words[0].capitalize()} is an important concept in this domain."

def test_syntax_layer():
    """Test the syntax layer implementation."""
    print("🧠 TESTING SYNTAX LAYER IMPLEMENTATION")
    print("=" * 60)
    
    syntax = SyntaxLayer()
    
    # Test cases from the current system
    test_cases = [
        {
            "words": ["intelligence", "learning", "decision-making"],
            "question": "What is artificial intelligence?",
            "expected_type": "definition"
        },
        {
            "words": ["algorithmic", "trading", "optimization", "efficiency"],
            "question": "How does algorithmic trading affect fairness?",
            "expected_type": "process"
        },
        {
            "words": ["neural", "networks", "privacy"],
            "question": "What is the relationship between neural networks and privacy?",
            "expected_type": "relationship"
        },
        {
            "words": ["machine", "learning", "healthcare"],
            "question": "How do machine learning models impact healthcare?",
            "expected_type": "process"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 TEST {i}: {test_case['question']}")
        print("-" * 40)
        
        # Generate grammatical sentence
        sentence = syntax.generate_grammatical_sentence(
            test_case["words"], 
            test_case["question"]
        )
        
        print(f"Input words: {test_case['words']}")
        print(f"Generated sentence: {sentence}")
        print(f"Template type: {syntax.select_grammar_template(test_case['question'], test_case['words'])}")

if __name__ == "__main__":
    test_syntax_layer()
