"""
Test incremental saving system
"""

from hash_wave.answer import build_system, vector_enhanced_answer

def test_incremental_save():
    print('💾 TESTING INCREMENTAL SAVE SYSTEM')
    print('='*60)
    print('This will save data every 100 words processed')
    print('='*60)
    
    # Build system
    words, hash_dataset = build_system(1000)
    
    # This will now save incrementally
    print('\\n🔨 Starting vector calculation with incremental saving...')
    question = 'What is artificial intelligence?'
    
    try:
        answer, analysis = vector_enhanced_answer(question, words, hash_dataset, embedding_dim=64)
        print(f'\\n✅ Answer: {answer}')
        print('\\n💾 Check for vector_embeddings_temp_*.json files!')
        
    except KeyboardInterrupt:
        print('\\n⏹️ Process interrupted, but data should be saved!')
        print('\\n📁 Check for temporary files: vector_embeddings_temp_*.json')
        print('\\n🚀 Next time you run, it will load from the latest temp file!')

if __name__ == "__main__":
    test_incremental_save()





