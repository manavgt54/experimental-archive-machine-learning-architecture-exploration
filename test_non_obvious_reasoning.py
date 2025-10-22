#!/usr/bin/env python3
"""
Test non-obvious questions that mix concepts from both AI mathematical understanding and original dataset
to see if the system reasons or just lists information
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

def test_non_obvious_reasoning():
    """Test non-obvious questions that require reasoning across multiple concepts."""
    
    print("🧠 TESTING NON-OBVIOUS REASONING QUESTIONS")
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
    
    # Non-obvious questions that mix concepts from both datasets
    test_questions = [
        # Mix AI concepts with processing concepts
        "How does optimization relate to machine learning effectiveness?",
        
        # Mix intelligence concepts with data concepts  
        "What happens when artificial intelligence processes large datasets?",
        
        # Mix learning concepts with mathematical concepts
        "Why does learning require mathematical processing?",
        
        # Mix causality concepts with technical concepts
        "How do neural networks enable better data analysis?",
        
        # Mix abstract concepts with concrete applications
        "What is the relationship between intelligence and optimization algorithms?",
        
        # Mix historical concepts with modern applications
        "How has machine learning evolved from simple algorithms to complex systems?",
        
        # Mix theoretical concepts with practical implementations
        "Why do deep learning models need mathematical foundations?",
        
        # Mix cause-effect concepts with technical details
        "What causes neural networks to improve over time?"
    ]
    
    print(f"\n🧪 Testing {len(test_questions)} non-obvious reasoning questions...")
    print("=" * 80)
    
    reasoning_indicators = [
        "because", "therefore", "thus", "hence", "consequently", "as a result",
        "leads to", "enables", "causes", "results in", "facilitates",
        "relationship", "connection", "correlation", "interaction",
        "mathematical strength", "causality strength", "reasoning"
    ]
    
    listing_indicators = [
        "first", "second", "third", "additionally", "furthermore", "moreover",
        "also", "and", "or", "but", "however", "in addition",
        "list", "include", "contains", "has", "are", "is"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}] ❓ Question: {question}")
        print("=" * 60)
        
        # Generate answer
        answer = processor.generate_mathematical_answer(question)
        
        # Analyze for reasoning vs listing
        reasoning_count = 0
        listing_count = 0
        
        answer_lower = answer.lower()
        for indicator in reasoning_indicators:
            if indicator in answer_lower:
                reasoning_count += answer_lower.count(indicator)
        
        for indicator in listing_indicators:
            if indicator in answer_lower:
                listing_count += answer_lower.count(indicator)
        
        # Check for mathematical reasoning
        has_mathematical_reasoning = any(x in answer_lower for x in [
            "mathematical strength", "causality strength", "leads to", 
            "mathematical equation", "confidence", "reasoning"
        ])
        
        # Check for causal relationships
        has_causal_relationships = any(x in answer_lower for x in [
            "leads to", "enables", "causes", "results in", "facilitates"
        ])
        
        # Check for explanations
        has_explanations = any(x in answer_lower for x in [
            "because", "therefore", "thus", "hence", "consequently"
        ])
        
        # Determine answer type
        if has_mathematical_reasoning and has_causal_relationships:
            answer_type = "MATHEMATICAL REASONING"
        elif has_explanations and reasoning_count > listing_count:
            answer_type = "LOGICAL REASONING"
        elif listing_count > reasoning_count:
            answer_type = "INFORMATION LISTING"
        else:
            answer_type = "MIXED APPROACH"
        
        print(f"📝 Answer: {answer}")
        print(f"📏 Length: {len(answer.split())} words")
        print(f"🧮 Reasoning indicators: {reasoning_count}")
        print(f"📋 Listing indicators: {listing_count}")
        print(f"🔗 Mathematical reasoning: {'Yes' if has_mathematical_reasoning else 'No'}")
        print(f"⚡ Causal relationships: {'Yes' if has_causal_relationships else 'No'}")
        print(f"💡 Explanations: {'Yes' if has_explanations else 'No'}")
        print(f"🎯 ANSWER TYPE: {answer_type}")
        print("-" * 60)
    
    print(f"\n🎯 SUMMARY")
    print("=" * 80)
    print("This test checks if the system:")
    print("1. REASONS: Makes logical connections and explanations")
    print("2. LISTS: Just provides information without connections")
    print("3. MATHEMATICAL REASONING: Uses mathematical analysis for explanations")
    print("4. MIXED: Combines reasoning with information listing")

if __name__ == "__main__":
    test_non_obvious_reasoning()














