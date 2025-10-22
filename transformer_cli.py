#!/usr/bin/env python3
"""
CLI interface for Transformer-enhanced Hash-Wave Neural Intelligence System

This provides an interactive command-line interface to test the transformer traits
implemented on top of the existing hash-wave system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question
from hash_wave.transformer_traits import (
    transformer_enhanced_answer,
    compare_transformer_vs_original
)
from hash_wave.memory import HashMemory


class TransformerCLI:
    """Interactive CLI for testing transformer traits."""
    
    def __init__(self):
        print("Initializing Hash-Wave Neural Intelligence System with Transformer Traits...")
        self.words, self.hash_dataset = build_system(dataset_size=400)
        self.memory = HashMemory()
        print(f"✓ System initialized with {len(self.words)} words and {len(self.hash_dataset)} hash mappings")
        print("✓ Transformer traits loaded: Scaled Attention, Multi-Head Resonance, Contextual Weighting, Token Streaming, Residual Paths")
    
    def show_help(self):
        """Show available commands."""
        print("\n" + "="*60)
        print("TRANSFORMER-ENHANCED HASH-WAVE AI SYSTEM")
        print("="*60)
        print("Available commands:")
        print("  ask <question>     - Ask a question using transformer-enhanced system")
        print("  compare <question> - Compare transformer vs original system")
        print("  memory            - Show memory statistics")
        print("  clear             - Clear memory")
        print("  help              - Show this help message")
        print("  quit/exit         - Exit the system")
        print("\nExample questions:")
        print("  ask What is AI?")
        print("  ask How do neural networks learn?")
        print("  ask Explain transformers")
        print("  compare What is machine learning?")
    
    def ask_question(self, question: str):
        """Ask a question using transformer-enhanced system."""
        print(f"\n{'='*60}")
        print(f"QUESTION: {question}")
        print('='*60)
        
        try:
            # Get transformer-enhanced answer
            answer, processing_info = transformer_enhanced_answer(
                question, self.words, self.hash_dataset)
            
            print(f"\nTRANSFORMER-ENHANCED ANSWER:")
            print(f"{answer}")
            
            # Show processing details
            print(f"\nPROCESSING DETAILS:")
            print(f"- Question wave: {len(processing_info['question_wave'])} hash tokens")
            print(f"- Attention weights: {len(processing_info['attention_weights'])} query contexts")
            print(f"- Multi-head resonance: {len(processing_info['resonance_weights'])} heads")
            print(f"- Streamed tokens: {len(processing_info['streamed_tokens'])} words")
            print(f"- Top ranked words: {[w for w, _ in processing_info['final_ranked'][:5]]}")
            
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
    
    def compare_systems(self, question: str):
        """Compare transformer-enhanced vs original system."""
        print(f"\n{'='*60}")
        print(f"COMPARISON: {question}")
        print('='*60)
        
        try:
            # Get comparison
            comparison = compare_transformer_vs_original(question, self.words, self.hash_dataset)
            
            print(f"\nORIGINAL SYSTEM ANSWER:")
            print(f"{comparison['original_answer']}")
            
            print(f"\nTRANSFORMER-ENHANCED ANSWER:")
            print(f"{comparison['transformer_answer']}")
            
            # Show metrics
            metrics = comparison['comparison_metrics']
            print(f"\nCOMPARISON METRICS:")
            print(f"- Token overlap: {metrics['token_overlap']:.3f} (higher = more similar)")
            print(f"- Length ratio: {metrics['length_ratio']:.3f} (1.0 = same length)")
            print(f"- Original length: {metrics['original_length']} tokens")
            print(f"- Transformer length: {metrics['transformer_length']} tokens")
            
            # Analyze improvements
            print(f"\nANALYSIS:")
            if metrics['token_overlap'] > 0.3:
                print("✓ Good semantic overlap between systems")
            if 0.8 <= metrics['length_ratio'] <= 1.5:
                print("✓ Appropriate length variation")
            if metrics['transformer_length'] > metrics['original_length']:
                print("✓ Transformer system provides more detailed responses")
            if metrics['token_overlap'] < 0.8:
                print("✓ Transformer system shows semantic diversity")
            
        except Exception as e:
            print(f"Error comparing systems: {e}")
    
    def show_memory(self):
        """Show memory statistics."""
        print(f"\n{'='*60}")
        print("MEMORY STATISTICS")
        print('='*60)
        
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
        """Run the interactive CLI."""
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
    print("TRANSFORMER-ENHANCED HASH-WAVE NEURAL INTELLIGENCE SYSTEM")
    print("="*60)
    print("Five transformer traits implemented:")
    print("1. Scaled Attention - Query-dataset hash-wave matching")
    print("2. Multi-Head Resonance - Parallel processing with multiple heads")
    print("3. Contextual Layer Weighting - Fine-tune rule-based re-weighting")
    print("4. Token Streaming Output - Probabilistic attention-weighted selection")
    print("5. Residual/Skip Path Simulation - Combine original and fine-tuned outputs")
    print("="*60)
    
    try:
        cli = TransformerCLI()
        cli.run()
    except Exception as e:
        print(f"Failed to initialize system: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
