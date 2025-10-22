"""
Save vector data after first calculation
"""

from hash_wave.answer import build_system, vector_enhanced_answer

def save_vector_data():
    print('💾 SAVING VECTOR DATA')
    print('='*50)
    
    # Build system
    words, hash_dataset = build_system(1000)
    
    # This will calculate and save the vector data
    print('🔨 Calculating vector embeddings...')
    question = 'What is artificial intelligence?'
    answer, analysis = vector_enhanced_answer(question, words, hash_dataset, embedding_dim=64)
    
    print(f'\\n✅ Answer: {answer}')
    print('\\n💾 Vector data should now be saved to vector_embeddings.json')
    print('\\n🚀 Next time you run tests, it will load from file!')

if __name__ == "__main__":
    save_vector_data()





