#!/usr/bin/env python3
"""
Test Proper Mathematical Processing - Use the complete mathematical system correctly
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

class ProperMathematicalSystem:
    """System using mathematical processing correctly"""
    
    def __init__(self):
        print("🧠 INITIALIZING PROPER MATHEMATICAL SYSTEM")
        print("=" * 60)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = {w: w for w in words}
        
        print("🔢 Loading mathematical processor...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        print("✅ Proper Mathematical System initialized!")
    
    def generate_answer(self, question: str) -> str:
        """Generate answer using proper mathematical processing"""
        print(f"\n🎯 GENERATING ANSWER FOR: '{question}'")
        print("=" * 60)
        
        # Use the complete mathematical processing system
        print("🔢 Using complete mathematical processing system...")
        answer = self.processor.generate_mathematical_answer(question)
        
        return answer
    
    def test_proper_mathematical_system(self):
        """Test the proper mathematical system"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING PROPER MATHEMATICAL SYSTEM")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer = self.generate_answer(question)
            
            print(f"\n🎯 FINAL ANSWER: {answer}")
            
            # Evaluate answer quality
            word_count = len(answer.split())
            meaningful_words = len([w for w in answer.split() if len(w) > 3])
            technical_terms = len([w for w in answer.split() if w.lower() in 
                                 ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai', 'deep', 'algorithm', 'data', 'model', 'system']])
            
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {word_count}")
            print(f"  - Meaningful words: {meaningful_words}")
            print(f"  - Technical terms: {technical_terms}")
            print(f"  - Coherence: {'Excellent' if word_count > 15 and meaningful_words > 8 and technical_terms > 3 else 'Good' if word_count > 10 and meaningful_words > 5 else 'Needs improvement'}")

def main():
    """Main function to test the proper mathematical system"""
    system = ProperMathematicalSystem()
    system.test_proper_mathematical_system()

if __name__ == "__main__":
    main()








