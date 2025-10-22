"""
Test with shared processor to avoid recalculation
"""

from hash_wave.answer import build_system
from hash_wave.mathematical_processing import MathematicalProcessor

def test_shared_processor():
    print('🚀 TESTING WITH SHARED PROCESSOR')
    print('='*60)
    
    # Build system once
    words, hash_dataset = build_system(1000)
    
    # Create ONE processor that all functions will use
    print('🔨 Creating shared processor...')
    processor = MathematicalProcessor(hash_dataset, embedding_dim=64, load_from_file=True)
    
    # Test 1: Vector Enhanced Answer
    print('\\n🧪 TEST 1: VECTOR ENHANCED ANSWER')
    print('-' * 50)
    question = 'What is artificial intelligence?'
    answer = processor.generate_mathematical_answer(question)
    print(f'Question: {question}')
    print(f'Answer: {answer}')
    
    # Test 2: Word Relationships (using SAME processor)
    print('\\n🧪 TEST 2: WORD RELATIONSHIPS')
    print('-' * 50)
    test_word = 'artificial'
    related = processor.find_most_related_words(test_word, top_k=5)
    print(f'Most related words to "{test_word}":')
    for word, score in related:
        print(f'  {word}: {score:.4f}')
    
    # Test 3: Semantic Clusters (using SAME processor)
    print('\\n🧪 TEST 3: SEMANTIC CLUSTERS')
    print('-' * 50)
    clusters = processor.find_semantic_clusters(min_similarity=0.5)
    print(f'Found {len(clusters)} semantic clusters:')
    for rep, cluster in list(clusters.items())[:3]:
        print(f'  Cluster "{rep}": {cluster}')
    
    # Test 4: Multiple questions (using SAME processor)
    print('\\n🧪 TEST 4: MULTIPLE QUESTIONS')
    print('-' * 50)
    questions = [
        'How does machine learning work?',
        'What is deep learning?',
        'How do neural networks work?'
    ]
    
    for i, q in enumerate(questions, 1):
        answer = processor.generate_mathematical_answer(q)
        print(f'{i}. {q}')
        print(f'   Answer: {answer}')
        print()
    
    print('🎉 SHARED PROCESSOR TEST COMPLETE!')
    print('='*60)

if __name__ == "__main__":
    test_shared_processor()





