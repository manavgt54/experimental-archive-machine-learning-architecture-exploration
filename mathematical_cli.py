#!/usr/bin/env python3
"""
Mathematical Enhanced CLI - Uses equation-based processing for coherent answers
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question, enhanced_answer_question, mathematical_enhanced_answer


def main():
    """Mathematical enhanced CLI that converts questions to equations."""
    print("🧮 MATHEMATICAL ENHANCED HASH-WAVE AI SYSTEM")
    print("="*70)
    print("Converts questions to equations and generates coherent answers")
    print("="*70)
    
    # Initialize system
    words, hash_dataset = build_system(5000)
    print(f"✓ System initialized with {len(words)} words and {len(hash_dataset)} hash mappings")
    print("✓ Mathematical processing converts questions to equations")
    print("✓ All dataset words mapped to unique numbers")
    print("="*70)
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\nAvailable commands:")
                print("  ask <question>        - Ask a question (mathematical)")
                print("  compare <question>    - Compare all three methods")
                print("  analyze <question>    - Show detailed mathematical analysis")
                print("  help                  - Show this help")
                print("  quit/exit             - Exit the system")
                print("\nExample: ask What is artificial intelligence?")
            elif user_input.startswith('ask '):
                question = user_input[4:].strip()
                if question:
                    print(f"\n🧮 MATHEMATICAL ANSWER:")
                    mathematical_answer, analysis = mathematical_enhanced_answer(question, words, hash_dataset)
                    print(f"{mathematical_answer}")
                    
                    print(f"\n🔢 EQUATION: {analysis['mathematical_properties']['equation_string']}")
                    print(f"📊 Sum: {analysis['mathematical_properties']['sum']}")
                    print(f"📈 Average: {analysis['mathematical_properties']['average']:.2f}")
                else:
                    print("Please provide a question after 'ask'")
            elif user_input.startswith('compare '):
                question = user_input[8:].strip()
                if question:
                    print(f"\n📝 ORIGINAL:")
                    original_answer, _, _ = answer_question(question, words, hash_dataset)
                    print(f"{original_answer}")
                    
                    print(f"\n✨ ENHANCED (NLP filtered):")
                    enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
                    print(f"{enhanced_answer}")
                    
                    print(f"\n🧮 MATHEMATICAL (Equation-based):")
                    mathematical_answer, analysis = mathematical_enhanced_answer(question, words, hash_dataset)
                    print(f"{mathematical_answer}")
                    
                    print(f"\n💡 COMPARISON:")
                    print(f"• Original: {len(original_answer.split())} words")
                    print(f"• Enhanced: {len(enhanced_answer.split())} words")
                    print(f"• Mathematical: {len(mathematical_answer.split())} words")
                    print(f"• Mathematical approach uses equations for coherence")
                else:
                    print("Please provide a question after 'compare'")
            elif user_input.startswith('analyze '):
                question = user_input[8:].strip()
                if question:
                    print(f"\n🔍 DETAILED MATHEMATICAL ANALYSIS:")
                    mathematical_answer, analysis = mathematical_enhanced_answer(question, words, hash_dataset)
                    
                    print(f"\n📊 MATHEMATICAL PROPERTIES:")
                    props = analysis['mathematical_properties']
                    print(f"• Equation: {props['equation_string']}")
                    print(f"• Sum: {props['sum']}")
                    print(f"• Average: {props['average']:.2f}")
                    print(f"• Variance: {props['variance']:.2f}")
                    print(f"• Product: {props['product']}")
                    
                    print(f"\n📈 QUESTION ANALYSIS:")
                    print(f"• Word count: {analysis['word_count']}")
                    print(f"• Unique numbers: {analysis['unique_numbers']}")
                    
                    print(f"\n🎯 TOP 10 MATHEMATICAL SIMILARITIES:")
                    for i, (word, score) in enumerate(analysis['top_similarities'][:10], 1):
                        print(f"  {i:2d}. {word:<30} (score: {score:.4f})")
                    
                    print(f"\n🧮 MATHEMATICAL ANSWER:")
                    print(f"{mathematical_answer}")
                else:
                    print("Please provide a question after 'analyze'")
            else:
                print("Unknown command. Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()


