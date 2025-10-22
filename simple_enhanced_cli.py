#!/usr/bin/env python3
"""
Simple Enhanced CLI - Uses existing working functions with NLP improvements
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.answer import build_system, answer_question, enhanced_answer_question


def main():
    """Simple enhanced CLI that uses existing working functions with NLP improvements."""
    print("🔧 SIMPLE ENHANCED HASH-WAVE AI SYSTEM")
    print("="*60)
    print("Uses existing working functions + NLP stop word filtering")
    print("="*60)
    
    # Initialize system
    words, hash_dataset = build_system(dataset_size=500)
    print(f"✓ System initialized with {len(words)} words and {len(hash_dataset)} hash mappings")
    print("✓ Enhanced with NLP stop word filtering")
    print("="*60)
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\nAvailable commands:")
                print("  ask <question>     - Ask a question (enhanced)")
                print("  compare <question> - Compare original vs enhanced")
                print("  help               - Show this help")
                print("  quit/exit          - Exit the system")
                print("\nExample: ask What is artificial intelligence?")
            elif user_input.startswith('ask '):
                question = user_input[4:].strip()
                if question:
                    print(f"\n🤖 ENHANCED ANSWER:")
                    enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
                    print(f"{enhanced_answer}")
                else:
                    print("Please provide a question after 'ask'")
            elif user_input.startswith('compare '):
                question = user_input[8:].strip()
                if question:
                    print(f"\n📝 ORIGINAL:")
                    original_answer, _, _ = answer_question(question, words, hash_dataset)
                    print(f"{original_answer}")
                    
                    print(f"\n✨ ENHANCED:")
                    enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
                    print(f"{enhanced_answer}")
                    
                    print(f"\n💡 IMPROVEMENT: Enhanced version filters stop words for better coherence")
                else:
                    print("Please provide a question after 'compare'")
            else:
                print("Unknown command. Type 'help' for available commands.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()


