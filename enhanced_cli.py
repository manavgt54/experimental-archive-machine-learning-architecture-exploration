#!/usr/bin/env python3
"""
Enhanced CLI for Advanced Hash-Wave Neural Intelligence System

This CLI uses advanced Python libraries (NLTK, spaCy, Sentence Transformers, etc.)
to provide significantly improved answer quality and semantic understanding.

Features:
- Advanced NLP processing with multiple libraries
- Semantic similarity using sentence transformers
- Named entity recognition
- Coherent answer generation
- Grammar-aware responses
- Multi-modal similarity matching
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question
from hash_wave.enhanced_transformer_traits import (
    enhanced_transformer_answer,
    compare_enhanced_vs_original
)
from hash_wave.advanced_nlp import AdvancedNLPProcessor
from hash_wave.memory import HashMemory


class EnhancedCLI:
    """Enhanced CLI with advanced NLP capabilities."""
    
    def __init__(self):
        print("Initializing Enhanced Hash-Wave Neural Intelligence System...")
        print("Loading advanced NLP libraries...")
        
        self.words, self.hash_dataset = build_system(dataset_size=500)
        self.memory = HashMemory()
        
        # Initialize advanced NLP processor
        print("Initializing Advanced NLP Processor...")
        self.nlp_processor = AdvancedNLPProcessor(self.hash_dataset)
        
        # Show available capabilities
        capabilities = self.nlp_processor.nlp_capabilities
        print(f"✓ System initialized with {len(self.words)} words and {len(self.hash_dataset)} hash mappings")
        print("✓ Advanced NLP capabilities:")
        print(f"  - NLTK: {'✓' if capabilities['nltk_available'] else '✗'}")
        print(f"  - spaCy: {'✓' if capabilities['spacy_available'] else '✗'}")
        print(f"  - Sentence Transformers: {'✓' if capabilities['sentence_transformers_available'] else '✗'}")
        print(f"  - Scikit-learn: {'✓' if capabilities['sklearn_available'] else '✗'}")
        print("✓ Enhanced transformer traits loaded")
    
    def show_help(self):
        """Show available commands."""
        print("\n" + "="*70)
        print("ENHANCED HASH-WAVE NEURAL INTELLIGENCE SYSTEM")
        print("="*70)
        print("Available commands:")
        print("  ask <question>        - Ask a question using enhanced system")
        print("  compare <question>    - Compare enhanced vs original system")
        print("  analyze <question>    - Detailed NLP analysis of question")
        print("  entities <question>   - Extract named entities")
        print("  similarity <text1> <text2> - Calculate semantic similarity")
        print("  memory               - Show memory statistics")
        print("  clear                - Clear memory")
        print("  capabilities         - Show NLP capabilities")
        print("  help                 - Show this help message")
        print("  quit/exit            - Exit the system")
        print("\nExample questions:")
        print("  ask What is artificial intelligence?")
        print("  ask How do neural networks learn?")
        print("  ask Explain transformer architecture")
        print("  compare What is machine learning?")
        print("  analyze What are the applications of AI?")
        print("  entities Who developed the transformer model?")
        print("  similarity neural networks deep learning")
    
    def ask_question(self, question: str):
        """Ask a question using enhanced system."""
        print(f"\n{'='*70}")
        print(f"ENHANCED QUESTION: {question}")
        print('='*70)
        
        try:
            # Get enhanced answer
            answer, processing_info = enhanced_transformer_answer(
                question, self.words, self.hash_dataset)
            
            print(f"\nENHANCED ANSWER:")
            print(f"{answer}")
            
            # Show processing details
            print(f"\nPROCESSING DETAILS:")
            print(f"- Question wave: {len(processing_info['question_wave'])} hash tokens")
            print(f"- Attention weights: {len(processing_info['attention_weights'])} query contexts")
            print(f"- Multi-head resonance: {len(processing_info['resonance_weights'])} heads")
            print(f"- Streamed tokens: {len(processing_info['streamed_tokens'])} words")
            print(f"- Entities found: {len(processing_info['entities'])}")
            print(f"- NLP analysis tokens: {len(processing_info['question_analysis'])}")
            
            # Show entities if found
            if processing_info['entities']:
                print(f"\nNAMED ENTITIES:")
                for entity in processing_info['entities']:
                    print(f"  - {entity['text']} ({entity['label']}): {entity['description']}")
            
            # Show top ranked words
            print(f"\nTOP RANKED WORDS:")
            for i, (word, score) in enumerate(processing_info['final_ranked'][:5], 1):
                print(f"  {i}. {word} (score: {score:.3f})")
            
            # Store in memory
            from hash_wave.tokenize import question_to_wave, tokenize
            from hash_wave.comparison import compare_question_answer
            
            question_wave = question_to_wave(question, self.hash_dataset)
            answer_tokens = tokenize(answer)
            answer_hashes = [self.hash_dataset.get(token, "") for token in answer_tokens]
            answer_hashes = [h for h in answer_hashes if h]
            
            comparison_metrics = compare_question_answer(question_wave, answer_hashes)
            self.memory.add_memory(question, question_wave, answer, answer_hashes, comparison_metrics)
            
            print(f"- Stored in memory with {len(answer_hashes)} answer hashes")
            
        except Exception as e:
            print(f"Error processing question: {e}")
            import traceback
            traceback.print_exc()
    
    def compare_systems(self, question: str):
        """Compare enhanced vs original system."""
        print(f"\n{'='*70}")
        print(f"SYSTEM COMPARISON: {question}")
        print('='*70)
        
        try:
            # Get comparison
            comparison = compare_enhanced_vs_original(question, self.words, self.hash_dataset)
            
            print(f"\nORIGINAL SYSTEM ANSWER:")
            print(f"{comparison['original_answer']}")
            
            print(f"\nENHANCED SYSTEM ANSWER:")
            print(f"{comparison['enhanced_answer']}")
            
            # Show metrics
            metrics = comparison['comparison_metrics']
            quality = comparison['quality_metrics']
            
            print(f"\nCOMPARISON METRICS:")
            print(f"- Token overlap: {metrics['token_overlap']:.3f}")
            print(f"- Length ratio: {metrics['length_ratio']:.3f}")
            print(f"- Original length: {metrics['original_length']} tokens")
            print(f"- Enhanced length: {metrics['enhanced_length']} tokens")
            
            print(f"\nQUALITY IMPROVEMENTS:")
            print(f"- Coherence score: {quality['coherence_score']:.3f}")
            print(f"- Entities extracted: {quality['entity_extraction']}")
            print(f"- NLP features used: {quality['nlp_features_used']}/4")
            print(f"- Semantic richness: {quality['semantic_richness']}")
            
            # Analyze improvements
            print(f"\nANALYSIS:")
            if quality['coherence_score'] > 1.0:
                print("✓ Enhanced system provides more coherent responses")
            if quality['entity_extraction'] > 0:
                print("✓ Enhanced system extracts named entities")
            if quality['nlp_features_used'] >= 2:
                print("✓ Enhanced system uses multiple NLP libraries")
            if quality['semantic_richness'] > 0:
                print("✓ Enhanced system provides richer semantic analysis")
            
        except Exception as e:
            print(f"Error comparing systems: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_question(self, question: str):
        """Perform detailed NLP analysis of question."""
        print(f"\n{'='*70}")
        print(f"NLP ANALYSIS: {question}")
        print('='*70)
        
        try:
            # Advanced tokenization
            tokens = self.nlp_processor.advanced_tokenize(question)
            
            print(f"\nADVANCED TOKENIZATION:")
            for i, token in enumerate(tokens, 1):
                print(f"  {i}. {token['text']} (POS: {token['pos']}, Stem: {token['stem']}, Lemma: {token['lemma']}, Sentiment: {token['sentiment']:.3f})")
            
            # Entity extraction
            entities = self.nlp_processor.extract_entities(question)
            if entities:
                print(f"\nNAMED ENTITIES:")
                for entity in entities:
                    print(f"  - {entity['text']} ({entity['label']}): {entity['description']}")
            else:
                print(f"\nNAMED ENTITIES: None found")
            
            # Semantic analysis
            if self.nlp_processor.sentence_transformers_available:
                print(f"\nSEMANTIC ANALYSIS:")
                # Find most similar words in dataset
                similarities = []
                for word in self.words[:20]:  # Sample for speed
                    sim = self.nlp_processor.get_semantic_similarity(question, word)
                    similarities.append((word, sim))
                
                similarities.sort(key=lambda x: x[1], reverse=True)
                print("  Most semantically similar words:")
                for word, sim in similarities[:5]:
                    print(f"    - {word}: {sim:.3f}")
            
            # Sentiment analysis
            if self.nlp_processor.nltk_available:
                sentiment = self.nlp_processor.sentiment_analyzer.polarity_scores(question)
                print(f"\nSENTIMENT ANALYSIS:")
                print(f"  - Positive: {sentiment['pos']:.3f}")
                print(f"  - Negative: {sentiment['neg']:.3f}")
                print(f"  - Neutral: {sentiment['neu']:.3f}")
                print(f"  - Compound: {sentiment['compound']:.3f}")
            
        except Exception as e:
            print(f"Error analyzing question: {e}")
            import traceback
            traceback.print_exc()
    
    def extract_entities(self, question: str):
        """Extract named entities from question."""
        print(f"\n{'='*70}")
        print(f"ENTITY EXTRACTION: {question}")
        print('='*70)
        
        try:
            entities = self.nlp_processor.extract_entities(question)
            
            if entities:
                print(f"\nFOUND ENTITIES:")
                for entity in entities:
                    print(f"  - Text: {entity['text']}")
                    print(f"    Label: {entity['label']}")
                    print(f"    Description: {entity['description']}")
                    print(f"    Position: {entity['start']}-{entity['end']}")
                    print()
            else:
                print(f"\nNo named entities found in the question.")
                
        except Exception as e:
            print(f"Error extracting entities: {e}")
    
    def calculate_similarity(self, text1: str, text2: str):
        """Calculate semantic similarity between two texts."""
        print(f"\n{'='*70}")
        print(f"SEMANTIC SIMILARITY")
        print('='*70)
        print(f"Text 1: {text1}")
        print(f"Text 2: {text2}")
        
        try:
            similarity = self.nlp_processor.get_semantic_similarity(text1, text2)
            print(f"\nSemantic Similarity: {similarity:.3f}")
            
            if similarity > 0.8:
                print("✓ Very high similarity")
            elif similarity > 0.6:
                print("✓ High similarity")
            elif similarity > 0.4:
                print("✓ Moderate similarity")
            elif similarity > 0.2:
                print("✓ Low similarity")
            else:
                print("✗ Very low similarity")
                
        except Exception as e:
            print(f"Error calculating similarity: {e}")
    
    def show_capabilities(self):
        """Show NLP capabilities."""
        print(f"\n{'='*70}")
        print("NLP CAPABILITIES")
        print('='*70)
        
        capabilities = {
            "NLTK": self.nlp_processor.nltk_available,
            "spaCy": self.nlp_processor.spacy_available,
            "Sentence Transformers": self.nlp_processor.sentence_transformers_available,
            "Scikit-learn": self.nlp_processor.sklearn_available,
            "NumPy": self.nlp_processor.numpy_available
        }
        
        for lib, available in capabilities.items():
            status = "✓ Available" if available else "✗ Not available"
            print(f"  {lib}: {status}")
        
        print(f"\nTotal capabilities: {sum(capabilities.values())}/{len(capabilities)}")
    
    def show_memory(self):
        """Show memory statistics."""
        print(f"\n{'='*70}")
        print("MEMORY STATISTICS")
        print('='*70)
        
        stats = self.memory.get_memory_stats()
        print(f"Total memories: {stats['total_memories']}")
        print(f"Total question hashes: {stats['total_question_hashes']}")
        print(f"Total answer hashes: {stats['total_answer_hashes']}")
        
        # Show recent memories
        recent = self.memory.list_memories(limit=5)
        if recent:
            print(f"\nRecent memories:")
            for i, memory in enumerate(recent, 1):
                print(f"{i}. Q: {memory['question'][:50]}...")
                print(f"   A: {memory['answer_text'][:50]}...")
    
    def clear_memory(self):
        """Clear all memories."""
        self.memory.memories = []
        self.memory.save_memories()
        print("✓ Memory cleared")
    
    def run(self):
        """Run the enhanced interactive CLI."""
        self.show_help()
        
        while True:
            try:
                command = input("\n> ").strip()
                
                if not command:
                    continue
                
                parts = command.split(' ', 1)
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) > 1 else ""
                
                if cmd in ['quit', 'exit']:
                    print("Goodbye!")
                    break
                elif cmd == 'help':
                    self.show_help()
                elif cmd == 'ask':
                    if arg:
                        self.ask_question(arg)
                    else:
                        print("Please provide a question. Example: ask What is AI?")
                elif cmd == 'compare':
                    if arg:
                        self.compare_systems(arg)
                    else:
                        print("Please provide a question. Example: compare What is AI?")
                elif cmd == 'analyze':
                    if arg:
                        self.analyze_question(arg)
                    else:
                        print("Please provide a question. Example: analyze What is AI?")
                elif cmd == 'entities':
                    if arg:
                        self.extract_entities(arg)
                    else:
                        print("Please provide a question. Example: entities What is AI?")
                elif cmd == 'similarity':
                    if arg:
                        texts = arg.split(' ', 1)
                        if len(texts) == 2:
                            self.calculate_similarity(texts[0], texts[1])
                        else:
                            print("Please provide two texts. Example: similarity neural networks deep learning")
                    else:
                        print("Please provide two texts. Example: similarity neural networks deep learning")
                elif cmd == 'capabilities':
                    self.show_capabilities()
                elif cmd == 'memory':
                    self.show_memory()
                elif cmd == 'clear':
                    self.clear_memory()
                else:
                    print(f"Unknown command: {cmd}. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    """Main entry point."""
    print("ENHANCED HASH-WAVE NEURAL INTELLIGENCE SYSTEM")
    print("="*70)
    print("Advanced NLP libraries integrated:")
    print("- NLTK: Text processing and language analysis")
    print("- spaCy: Named entity recognition and advanced NLP")
    print("- Sentence Transformers: Semantic similarity and embeddings")
    print("- Scikit-learn: Machine learning for better matching")
    print("- Enhanced transformer traits with semantic understanding")
    print("="*70)
    
    try:
        cli = EnhancedCLI()
        cli.run()
    except Exception as e:
        print(f"Failed to initialize enhanced system: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()




