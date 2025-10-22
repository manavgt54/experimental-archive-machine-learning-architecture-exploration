#!/usr/bin/env python3
"""
Simple test of the enhanced system
"""

from hash_wave.answer import build_system, answer_question, enhanced_answer_question

# Initialize system
words, hash_dataset = build_system(500)

# Test question
question = "What is AI?"

print("🔧 SIMPLE ENHANCED SYSTEM TEST")
print("="*50)
print(f"Question: {question}")
print()

# Original answer
original_answer, _, _ = answer_question(question, words, hash_dataset)
print("📝 ORIGINAL:")
print(original_answer)
print()

# Enhanced answer
enhanced_answer, _, _ = enhanced_answer_question(question, words, hash_dataset)
print("✨ ENHANCED:")
print(enhanced_answer)
print()

print("💡 The enhanced version filters stop words for better coherence!")


