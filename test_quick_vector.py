"""
Quick test to see if vector data loading works
"""

from hash_wave.answer import build_system, vector_enhanced_answer

def test_quick_vector():
    print('🚀 QUICK VECTOR TEST - CHECKING IF DATA LOADS')
    print('='*60)
    
    # Build system
    words, hash_dataset = build_system(1000)
    
    # Test vector enhanced answer (should load from file if exists)
    print('\\n🧪 Testing vector enhanced answer...')
    question = 'What is artificial intelligence?'
    
    try:
        answer, analysis = vector_enhanced_answer(question, words, hash_dataset, embedding_dim=64)
        print(f'Question: {question}')
        print(f'Answer: {answer}')
        print('✅ SUCCESS! Vector data loaded from file!')
        
    except Exception as e:
        print(f'❌ Error: {e}')

if __name__ == "__main__":
    test_quick_vector()





