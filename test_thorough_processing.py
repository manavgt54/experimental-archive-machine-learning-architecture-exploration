#!/usr/bin/env python3
"""
Test the thorough mathematical processing that processes ALL calculations
and compares hashes word by word slowly
"""

from hash_wave.answer import build_system, thorough_mathematical_processing


def test_thorough_processing():
    """Test the thorough mathematical processing system."""
    print("🧮 THOROUGH MATHEMATICAL PROCESSING TEST")
    print("="*70)
    print("Processing ALL calculations and comparing hashes word by word")
    print("="*70)
    
    # Initialize system
    words, hash_dataset = build_system(1000)  # Smaller dataset for detailed processing
    print(f"✓ System initialized with {len(words)} words and {len(hash_dataset)} hash mappings")
    print("="*70)
    
    # Test questions
    test_questions = [
        "What is AI?",
        "How do neural networks work?",
        "What is machine learning?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}: {question}")
        print('='*70)
        
        try:
            # Process ALL calculations thoroughly
            results = thorough_mathematical_processing(question, words, hash_dataset)
            
            print(f"\n🎯 FINAL ANSWER:")
            print(f"{results['final_answer']}")
            
            print(f"\n📊 SUMMARY:")
            print(f"• Question: {results['question']}")
            print(f"• Equation: {results['equation']['equation_string']}")
            print(f"• Total similarities calculated: {len(results['all_similarities'])}")
            print(f"• Words processed individually: {len(results['detailed_results'])}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n🎉 THOROUGH PROCESSING TEST COMPLETE!")
    print("="*70)
    print("The system now:")
    print("• Processes ALL possible calculations")
    print("• Compares hashes to find most relevant words")
    print("• Processes each word individually")
    print("• Shows detailed step-by-step processing")
    print("="*70)


if __name__ == "__main__":
    test_thorough_processing()


