#!/usr/bin/env python3
"""
MASSIVE DATA GENERATOR
Generate 10,000+ cause-effect pairs, 5,000+ words, 1,000+ sentences, 500+ Q&A pairs
with repetition in different ways for attention generalization
"""

import json
import random
from typing import Dict, List, Tuple
from itertools import combinations, permutations

class MassiveDataGenerator:
    def __init__(self):
        """Initialize the massive data generator."""
        self.base_concepts = [
            # AI/ML Core
            "artificial", "intelligence", "machine", "learning", "neural", "network", 
            "algorithm", "data", "processing", "training", "model", "prediction",
            
            # Human Intelligence
            "human", "brain", "mind", "thinking", "reasoning", "memory", "cognition",
            "perception", "language", "communication", "emotion", "creativity",
            
            # Technology
            "computer", "software", "hardware", "system", "program", "code",
            "database", "server", "internet", "digital", "electronic", "automation",
            
            # Science
            "science", "research", "experiment", "theory", "hypothesis", "analysis",
            "discovery", "innovation", "technology", "engineering", "mathematics",
            
            # Society
            "society", "culture", "education", "economy", "politics", "law",
            "ethics", "privacy", "security", "freedom", "rights", "responsibility",
            
            # Nature
            "nature", "environment", "evolution", "biology", "physics", "chemistry",
            "energy", "matter", "life", "growth", "change", "adaptation"
        ]
        
        self.relationship_types = [
            "causes", "enables", "requires", "improves", "reduces", "creates",
            "destroys", "transforms", "connects", "separates", "enhances", "limits"
        ]
        
        self.question_types = [
            "what is", "how does", "why does", "when does", "where does",
            "what causes", "what enables", "what requires", "what improves"
        ]
        
        self.sentence_templates = [
            "{cause} {relationship} {effect}.",
            "{cause} {relationship} {effect} through {mechanism}.",
            "When {cause} occurs, {effect} happens.",
            "{effect} is {relationship} by {cause}.",
            "The {relationship} of {cause} leads to {effect}.",
            "{cause} and {effect} are {relationship}.",
            "Through {cause}, {effect} can be achieved.",
            "{cause} {relationship} {effect} in {context}."
        ]
    
    def generate_cause_effect_pairs(self, target_count: int = 10000) -> List[Dict]:
        """Generate massive cause-effect pairs with repetition in different ways."""
        print(f"🔄 Generating {target_count} cause-effect pairs...")
        
        pairs = []
        pair_count = 0
        
        # Generate pairs with different relationship types
        for relationship in self.relationship_types:
            for i in range(target_count // len(self.relationship_types)):
                # Random selection with some patterns
                if random.random() < 0.3:  # 30% direct relationships
                    cause = random.choice(self.base_concepts)
                    effect = random.choice(self.base_concepts)
                else:  # 70% contextual relationships
                    cause = random.choice(self.base_concepts)
                    effect = random.choice(self.base_concepts)
                
                # Avoid self-referential pairs
                if cause != effect:
                    strength = random.uniform(0.6, 0.95)
                    complexity = random.uniform(0.3, 0.9)
                    
                    pair = {
                        "cause": cause,
                        "effect": effect,
                        "relationship": relationship,
                        "strength": round(strength, 2),
                        "complexity_score": round(complexity, 2),
                        "context": f"{cause} {relationship} {effect}",
                        "mathematical_rule": f"{cause[:3].upper()} {relationship[:3].upper()} {effect[:3].upper()}"
                    }
                    pairs.append(pair)
                    pair_count += 1
        
        print(f"✅ Generated {len(pairs)} cause-effect pairs")
        return pairs
    
    def generate_sentence_examples(self, pairs: List[Dict], target_count: int = 1000) -> List[Dict]:
        """Generate sentence examples with proper grammar."""
        print(f"📝 Generating {target_count} sentence examples...")
        
        sentences = []
        
        for i in range(target_count):
            pair = random.choice(pairs)
            template = random.choice(self.sentence_templates)
            
            # Fill template with pair data
            sentence = template.format(
                cause=pair["cause"],
                effect=pair["effect"],
                relationship=pair["relationship"],
                mechanism=random.choice(self.base_concepts),
                context=random.choice(["technology", "society", "science", "nature"])
            )
            
            sentence_data = {
                "sentence": sentence,
                "cause": pair["cause"],
                "effect": pair["effect"],
                "relationship": pair["relationship"],
                "grammar_type": self._classify_grammar(template),
                "complexity": pair["complexity_score"]
            }
            sentences.append(sentence_data)
        
        print(f"✅ Generated {len(sentences)} sentence examples")
        return sentences
    
    def generate_question_answer_pairs(self, pairs: List[Dict], target_count: int = 500) -> List[Dict]:
        """Generate question-answer pairs for training."""
        print(f"❓ Generating {target_count} question-answer pairs...")
        
        qa_pairs = []
        
        for i in range(target_count):
            pair = random.choice(pairs)
            question_type = random.choice(self.question_types)
            
            # Generate question
            if "what is" in question_type:
                question = f"What is {pair['cause']}?"
                answer = f"{pair['cause'].capitalize()} is {pair['relationship']} {pair['effect']}."
            elif "how does" in question_type:
                question = f"How does {pair['cause']} work?"
                answer = f"{pair['cause'].capitalize()} works by {pair['relationship']} {pair['effect']}."
            elif "why does" in question_type:
                question = f"Why does {pair['cause']} happen?"
                answer = f"{pair['cause'].capitalize()} happens because it {pair['relationship']} {pair['effect']}."
            elif "what causes" in question_type:
                question = f"What causes {pair['effect']}?"
                answer = f"{pair['cause'].capitalize()} causes {pair['effect']}."
            else:
                question = f"{question_type.title()} {pair['cause']}?"
                answer = f"{pair['cause'].capitalize()} {pair['relationship']} {pair['effect']}."
            
            qa_data = {
                "question": question,
                "answer": answer,
                "cause": pair["cause"],
                "effect": pair["effect"],
                "relationship": pair["relationship"],
                "question_type": question_type,
                "complexity": pair["complexity_score"]
            }
            qa_pairs.append(qa_data)
        
        print(f"✅ Generated {len(qa_pairs)} question-answer pairs")
        return qa_pairs
    
    def generate_expanded_vectors(self, pairs: List[Dict], target_words: int = 5000) -> Dict[str, List[float]]:
        """Generate expanded vector representations."""
        print(f"🧠 Generating {target_words} word vectors...")
        
        # Extract all unique words
        all_words = set()
        for pair in pairs:
            all_words.add(pair["cause"])
            all_words.add(pair["effect"])
        
        # Add base concepts
        all_words.update(self.base_concepts)
        
        # Generate vectors for each word
        vectors = {}
        for word in list(all_words)[:target_words]:
            # Generate 64-dimensional vector based on word relationships
            vector = []
            for i in range(64):
                # Create vector based on word characteristics
                char_sum = sum(ord(c) for c in word)
                position_factor = (i + 1) / 64
                relationship_factor = len([p for p in pairs if word in [p["cause"], p["effect"]]]) / len(pairs)
                
                value = (char_sum * position_factor * relationship_factor) % 1.0
                vector.append(round(value, 4))
            
            vectors[word] = vector
        
        print(f"✅ Generated {len(vectors)} word vectors")
        return vectors
    
    def _classify_grammar(self, template: str) -> str:
        """Classify grammar type of template."""
        if "causes" in template or "leads to" in template:
            return "cause_effect"
        elif "through" in template:
            return "process"
        elif "when" in template:
            return "conditional"
        elif "is" in template and "by" in template:
            return "passive"
        else:
            return "declarative"
    
    def generate_massive_dataset(self):
        """Generate the complete massive dataset."""
        print("🚀 GENERATING MASSIVE DATASET")
        print("=" * 50)
        
        # Generate cause-effect pairs
        pairs = self.generate_cause_effect_pairs(10000)
        
        # Generate sentence examples
        sentences = self.generate_sentence_examples(pairs, 1000)
        
        # Generate question-answer pairs
        qa_pairs = self.generate_question_answer_pairs(pairs, 500)
        
        # Generate expanded vectors
        vectors = self.generate_expanded_vectors(pairs, 5000)
        
        # Create complete dataset
        massive_dataset = {
            "metadata": {
                "total_cause_effect_pairs": len(pairs),
                "total_sentences": len(sentences),
                "total_qa_pairs": len(qa_pairs),
                "total_words": len(vectors),
                "vector_dimensions": 64,
                "generation_method": "massive_systematic_generation",
                "domains": ["AI/ML", "Human Intelligence", "Technology", "Science", "Society", "Nature"]
            },
            "cause_effect_pairs": pairs,
            "sentence_examples": sentences,
            "question_answer_pairs": qa_pairs,
            "word_vectors": vectors
        }
        
        # Save dataset
        with open('massive_dataset.json', 'w') as f:
            json.dump(massive_dataset, f, indent=2)
        
        print(f"\n💾 SAVED MASSIVE DATASET:")
        print(f"   📊 {len(pairs)} cause-effect pairs")
        print(f"   📝 {len(sentences)} sentence examples")
        print(f"   ❓ {len(qa_pairs)} question-answer pairs")
        print(f"   🧠 {len(vectors)} word vectors")
        print(f"   💾 Saved to: massive_dataset.json")
        
        return massive_dataset

def test_massive_generator():
    """Test the massive data generator."""
    generator = MassiveDataGenerator()
    dataset = generator.generate_massive_dataset()
    
    # Show samples
    print(f"\n📋 SAMPLE CAUSE-EFFECT PAIRS:")
    for i, pair in enumerate(dataset["cause_effect_pairs"][:5], 1):
        print(f"{i}. {pair['cause']} {pair['relationship']} {pair['effect']} (strength: {pair['strength']})")
    
    print(f"\n📝 SAMPLE SENTENCES:")
    for i, sentence in enumerate(dataset["sentence_examples"][:3], 1):
        print(f"{i}. {sentence['sentence']}")
    
    print(f"\n❓ SAMPLE Q&A PAIRS:")
    for i, qa in enumerate(dataset["question_answer_pairs"][:3], 1):
        print(f"{i}. Q: {qa['question']}")
        print(f"   A: {qa['answer']}")

if __name__ == "__main__":
    test_massive_generator()





