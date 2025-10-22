"""
Test vector-enhanced system with 10 previously asked questions
"""

from hash_wave.answer import build_system, vector_enhanced_answer

def test_vector_comparison():
    print('🔮 VECTOR-ENHANCED SYSTEM: 10 PREVIOUS QUESTIONS')
    print('='*80)
    print('Testing the same questions with vector embeddings + mathematical processing')
    print('='*80)
    
    # Build system
    words, hash_dataset = build_system(1000)
    
    # 10 previously asked questions
    test_questions = [
        'What is artificial intelligence and how does it work?',
        'How do neural networks process information?',
        'What is deep learning?',
        'How does machine learning work?',
        'What is reinforcement learning?',
        'How does computer vision work?',
        'What is natural language processing?',
        'How do transformers work?',
        'What is PAC learning?',
        'How does convex optimization work?'
    ]
    
    results = []
    
    for i, question in enumerate(test_questions, 1):
        print(f'\\n🧪 QUESTION {i}: {question}')
        print('-' * 70)
        
        try:
            # Get vector-enhanced answer
            answer, analysis = vector_enhanced_answer(question, words, hash_dataset, embedding_dim=64)
            
            results.append({
                'question': question,
                'answer': answer,
                'status': 'success'
            })
            
            print(f'ANSWER: {answer}')
            
            # Show vector stats
            if 'vector_embeddings' in analysis:
                vector_stats = analysis['vector_embeddings']
                print(f'Vector Stats: {vector_stats}')
            
        except Exception as e:
            results.append({
                'question': question,
                'answer': f'Error: {e}',
                'status': 'error'
            })
            print(f'❌ Error: {e}')
    
    # Summary
    print(f'\\n🎯 VECTOR-ENHANCED RESULTS SUMMARY')
    print('='*80)
    successful = len([r for r in results if r['status'] == 'success'])
    print(f'✅ Successful: {successful}/10')
    print(f'❌ Errors: {10 - successful}/10')
    
    print(f'\\n📊 ALL RESULTS:')
    print('='*80)
    for i, result in enumerate(results, 1):
        status_icon = '✅' if result['status'] == 'success' else '❌'
        print(f'{i:2d}. {status_icon} {result["question"]}')
        print(f'    Answer: {result["answer"]}')
        print()
    
    print('🎉 VECTOR-ENHANCED COMPARISON TEST COMPLETE!')
    print('='*80)

if __name__ == "__main__":
    test_vector_comparison()





