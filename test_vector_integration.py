"""
Test script for integrated vector embedding system
"""

from hash_wave.answer import (
    build_system, 
    vector_enhanced_answer, 
    find_word_relationships, 
    get_semantic_clusters, 
    enhanced_mathematical_processing_with_vectors
)

def test_vector_integration():
    print('🔮 TESTING INTEGRATED VECTOR EMBEDDING SYSTEM')
    print('='*70)
    print('Testing vector embeddings integrated with existing mathematical processing')
    print('='*70)
    
    # Build system
    words, hash_dataset = build_system(1000)
    
    # Test 1: Vector Enhanced Answer
    print('\n🧪 TEST 1: VECTOR ENHANCED ANSWER')
    print('-' * 50)
    question = 'What is artificial intelligence?'
    answer, analysis = vector_enhanced_answer(question, words, hash_dataset, embedding_dim=64)
    print(f'Question: {question}')
    print(f'Answer: {answer}')
    print(f'Vector Stats: {analysis["vector_embeddings"]}')
    
    # Test 2: Word Relationships
    print('\n🧪 TEST 2: WORD RELATIONSHIPS')
    print('-' * 50)
    test_word = 'artificial'
    related = find_word_relationships(test_word, words, hash_dataset, top_k=5)
    print(f'Most related words to "{test_word}":')
    for word, score in related:
        print(f'  {word}: {score:.4f}')
    
    # Test 3: Semantic Clusters
    print('\n🧪 TEST 3: SEMANTIC CLUSTERS')
    print('-' * 50)
    clusters = get_semantic_clusters(words, hash_dataset, min_similarity=0.5)
    print(f'Found {len(clusters)} semantic clusters:')
    for rep, cluster in list(clusters.items())[:3]:  # Show first 3 clusters
        print(f'  Cluster "{rep}": {cluster}')
    
    # Test 4: Enhanced Processing
    print('\n🧪 TEST 4: ENHANCED MATHEMATICAL PROCESSING WITH VECTORS')
    print('-' * 50)
    enhanced_result = enhanced_mathematical_processing_with_vectors('How does machine learning work?', words, hash_dataset)
    print(f'Question: {enhanced_result["question"]}')
    print(f'Answer: {enhanced_result["final_answer"]}')
    print(f'Vector System Stats: {enhanced_result["vector_system_stats"]}')
    
    print('\n🎉 VECTOR EMBEDDING INTEGRATION TEST COMPLETE!')
    print('='*70)

if __name__ == "__main__":
    test_vector_integration()
