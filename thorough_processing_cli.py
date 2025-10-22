#!/usr/bin/env python3
"""
Thorough Processing CLI - Shows ALL calculations and word-by-word processing
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, thorough_mathematical_processing


def main():
    """Thorough processing CLI that shows all calculations step by step."""
    print("🧮 THOROUGH MATHEMATICAL PROCESSING CLI")
    print("="*70)
    print("Processes ALL calculations and compares hashes word by word")
    print("="*70)
    
    # Initialize system
    words, hash_dataset = build_system(1000)
    print(f"✓ System initialized with {len(words)} words and {len(hash_dataset)} hash mappings")
    print("✓ Thorough processing shows ALL calculations step by step")
    print("="*70)
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\nAvailable commands:")
                print("  process <question>     - Process question with ALL calculations")
                print("  help                   - Show this help")
                print("  quit/exit              - Exit the system")
                print("\nExample: process What is artificial intelligence?")
            elif user_input.startswith('process '):
                question = user_input[8:].strip()
                if question:
                    print(f"\n🧮 THOROUGH PROCESSING:")
                    results = thorough_mathematical_processing(question, words, hash_dataset)
                    
                    print(f"\n📊 FINAL RESULTS:")
                    print(f"• Question: {results['question']}")
                    print(f"• Equation: {results['equation']['equation_string']}")
                    print(f"• Total similarities calculated: {len(results['all_similarities'])}")
                    print(f"• Words processed individually: {len(results['detailed_results'])}")
                    print(f"• Final answer: {results['final_answer']}")
                else:
                    print("Please provide a question after 'process'")
            else:
                print("Unknown command. Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()


