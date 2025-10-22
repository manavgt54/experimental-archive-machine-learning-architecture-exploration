#!/usr/bin/env python3
"""
Test to check if answers are purely generated from mathematical process or using templates
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

def test_answer_generation_methods():
    """Test all answer generation methods to check for templates vs pure process."""
    
    print("🔍 TESTING ANSWER GENERATION METHODS FOR TEMPLATES")
    print("=" * 80)
    
    # Build dataset
    print("📊 Building dataset...")
    words = build_ai_dataset()
    print(f"✅ Dataset built: {len(words)} words")
    
    # Create hash dataset
    hash_dataset = {word: str(hash(word)) for word in words}
    
    # Initialize processor
    print("🧠 Initializing Mathematical Processor...")
    processor = MathematicalProcessor(hash_dataset)
    print("✅ Mathematical Processor initialized")
    
    # Test questions
    test_questions = [
        "What is optimization?",
        "How does machine learning work?", 
        "What is artificial intelligence?",
        "What is data?",
        "What is learning?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} questions for template detection...")
    print("=" * 80)
    
    template_patterns = [
        "is a technology that",
        "is a method that", 
        "is a technique that",
        "works by",
        "is important because",
        "involves complex processes",
        "enables advanced capabilities",
        "through advanced methods",
        "using sophisticated techniques"
    ]
    
    pure_process_indicators = [
        "mathematical strength",
        "causality strength", 
        "leads to",
        "mathematical equation",
        "confidence",
        "reasoning",
        "analysis shows"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        # Generate answer
        answer = processor.generate_mathematical_answer(question)
        
        # Check for template patterns
        template_found = False
        found_templates = []
        for pattern in template_patterns:
            if pattern in answer.lower():
                template_found = True
                found_templates.append(pattern)
        
        # Check for pure process indicators
        process_found = False
        found_processes = []
        for indicator in pure_process_indicators:
            if indicator in answer.lower():
                process_found = True
                found_processes.append(indicator)
        
        # Analyze answer
        print(f"📝 Answer: {answer}")
        print(f"📏 Length: {len(answer.split())} words")
        
        if template_found:
            print(f"⚠️  TEMPLATE DETECTED: {found_templates}")
        else:
            print("✅ NO TEMPLATES FOUND")
            
        if process_found:
            print(f"🧮 PURE PROCESS INDICATORS: {found_processes}")
        else:
            print("❌ NO PROCESS INDICATORS")
        
        # Determine answer type
        if template_found and not process_found:
            answer_type = "TEMPLATE-BASED"
        elif process_found and not template_found:
            answer_type = "PURE PROCESS"
        elif template_found and process_found:
            answer_type = "MIXED (TEMPLATE + PROCESS)"
        else:
            answer_type = "UNKNOWN"
        
        print(f"🎯 ANSWER TYPE: {answer_type}")
        print("-" * 60)
    
    print(f"\n🎯 SUMMARY")
    print("=" * 80)
    print("This test checks if answers are:")
    print("1. TEMPLATE-BASED: Using hardcoded sentence structures")
    print("2. PURE PROCESS: Generated from mathematical reasoning only")
    print("3. MIXED: Combination of both approaches")
    print("4. UNKNOWN: Neither template nor process indicators found")

if __name__ == "__main__":
    test_answer_generation_methods()
