"""
Advanced NLP enhancements for Hash-Wave Neural Intelligence System

This module integrates advanced Python libraries to significantly improve
answer quality and semantic understanding:

- NLTK: Text processing, tokenization, and language analysis
- spaCy: Named entity recognition and advanced NLP
- Sentence Transformers: Semantic similarity and embeddings
- Scikit-learn: Machine learning for better matching
- Word embeddings: Semantic understanding beyond hash similarity
"""

from __future__ import annotations

import re
import math
import random
from typing import Dict, List, Tuple, Optional, Generator
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# Advanced NLP libraries
try:
    import nltk
    from nltk.corpus import stopwords, wordnet
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import WordNetLemmatizer, PorterStemmer
    from nltk.tag import pos_tag
    from nltk.chunk import ne_chunk
    from nltk.sentiment import SentimentIntensityAnalyzer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    import torch
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from .hashing import word_to_hash
from .comparison import hash_similarity, symbol_overlap
from .finetune import FINE_TUNE, CONTEXT_TRIGGERS


class AdvancedNLPProcessor:
    """Advanced NLP processing with multiple library integrations."""
    
    def __init__(self, hash_dataset: Dict[str, str]):
        self.hash_dataset = hash_dataset
        self._initialize_libraries()
        self._build_enhanced_vocabulary()
    
    def _initialize_libraries(self):
        """Initialize available NLP libraries."""
        self.nltk_available = NLTK_AVAILABLE
        self.spacy_available = SPACY_AVAILABLE
        self.sentence_transformers_available = SENTENCE_TRANSFORMERS_AVAILABLE
        self.sklearn_available = SKLEARN_AVAILABLE
        self.numpy_available = NUMPY_AVAILABLE
        
        # Create capabilities dictionary for easy access
        self.nlp_capabilities = {
            'nltk_available': self.nltk_available,
            'spacy_available': self.spacy_available,
            'sentence_transformers_available': self.sentence_transformers_available,
            'sklearn_available': self.sklearn_available,
            'numpy_available': self.numpy_available
        }
        
        # Initialize NLTK components
        if self.nltk_available:
            try:
                # Download required NLTK data
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                nltk.download('wordnet', quiet=True)
                nltk.download('averaged_perceptron_tagger', quiet=True)
                nltk.download('vader_lexicon', quiet=True)
                
                self.lemmatizer = WordNetLemmatizer()
                self.stemmer = PorterStemmer()
                self.stop_words = set(stopwords.words('english'))
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
            except Exception as e:
                print(f"NLTK initialization warning: {e}")
                self.nltk_available = False
        
        # Initialize spaCy
        if self.spacy_available:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                try:
                    self.nlp = spacy.load("en_core_web_md")
                except OSError:
                    print("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
                    self.spacy_available = False
        
        # Initialize Sentence Transformers
        if self.sentence_transformers_available:
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"Sentence Transformers initialization warning: {e}")
                self.sentence_transformers_available = False
        
        # Initialize TF-IDF
        if self.sklearn_available:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
    
    def _build_enhanced_vocabulary(self):
        """Build enhanced vocabulary with semantic relationships."""
        self.enhanced_vocab = {}
        self.semantic_clusters = defaultdict(list)
        
        # Build vocabulary with multiple representations
        for word in self.hash_dataset.keys():
            self.enhanced_vocab[word] = {
                'hash': self.hash_dataset[word],
                'stem': self._get_stem(word) if self.nltk_available else word,
                'lemma': self._get_lemma(word) if self.nltk_available else word,
                'pos': self._get_pos(word) if self.nltk_available else 'NOUN',
                'sentiment': self._get_sentiment(word) if self.nltk_available else 0.0
            }
            
            # Group by semantic similarity
            if self.nltk_available:
                synsets = wordnet.synsets(word)
                if synsets:
                    # Use first synset for clustering
                    synset = synsets[0]
                    cluster_key = f"{synset.pos()}_{synset.lexname()}"
                    self.semantic_clusters[cluster_key].append(word)
    
    def _get_stem(self, word: str) -> str:
        """Get stem of word using Porter Stemmer."""
        try:
            return self.stemmer.stem(word)
        except:
            return word
    
    def _get_lemma(self, word: str) -> str:
        """Get lemma of word using WordNet Lemmatizer."""
        try:
            return self.lemmatizer.lemmatize(word)
        except:
            return word
    
    def _get_pos(self, word: str) -> str:
        """Get part-of-speech tag."""
        try:
            pos_tags = pos_tag([word])
            return pos_tags[0][1] if pos_tags else 'NOUN'
        except:
            return 'NOUN'
    
    def _get_sentiment(self, word: str) -> float:
        """Get sentiment score for word."""
        try:
            scores = self.sentiment_analyzer.polarity_scores(word)
            return scores['compound']
        except:
            return 0.0
    
    def advanced_tokenize(self, text: str) -> List[Dict]:
        """Advanced tokenization with multiple representations."""
        tokens = []
        
        if self.nltk_available:
            # Use NLTK tokenization
            nltk_tokens = word_tokenize(text.lower())
            pos_tags = pos_tag(nltk_tokens)
            
            for token, pos in pos_tags:
                if token.isalpha() and token not in self.stop_words:
                    tokens.append({
                        'text': token,
                        'pos': pos,
                        'stem': self._get_stem(token),
                        'lemma': self._get_lemma(token),
                        'sentiment': self._get_sentiment(token),
                        'hash': self.hash_dataset.get(token, word_to_hash(token))
                    })
        else:
            # Fallback to simple tokenization
            simple_tokens = re.findall(r'\b[a-zA-Z]+\b', text.lower())
            for token in simple_tokens:
                tokens.append({
                    'text': token,
                    'pos': 'NOUN',
                    'stem': token,
                    'lemma': token,
                    'sentiment': 0.0,
                    'hash': self.hash_dataset.get(token, word_to_hash(token))
                })
        
        return tokens
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities using spaCy."""
        entities = []
        
        if self.spacy_available:
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'description': spacy.explain(ent.label_)
                })
        
        return entities
    
    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Get semantic similarity using sentence transformers."""
        if self.sentence_transformers_available:
            try:
                embeddings = self.sentence_model.encode([text1, text2])
                similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
                return float(similarity)
            except Exception as e:
                print(f"Semantic similarity error: {e}")
                return 0.0
        
        # Fallback to hash similarity
        tokens1 = [t['hash'] for t in self.advanced_tokenize(text1)]
        tokens2 = [t['hash'] for t in self.advanced_tokenize(text2)]
        
        if not tokens1 or not tokens2:
            return 0.0
        
        similarities = []
        for h1 in tokens1:
            for h2 in tokens2:
                similarities.append(hash_similarity(h1, h2))
        
        return max(similarities) if similarities else 0.0
    
    def get_tfidf_similarity(self, query: str, documents: List[str]) -> List[Tuple[str, float]]:
        """Get TF-IDF based similarity scores."""
        if not self.sklearn_available or not documents:
            return []
        
        try:
            # Add query to documents for vectorization
            all_texts = [query] + documents
            
            # Fit TF-IDF vectorizer
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(all_texts)
            
            # Calculate similarities
            query_vector = tfidf_matrix[0:1]
            doc_vectors = tfidf_matrix[1:]
            
            similarities = cosine_similarity(query_vector, doc_vectors)[0]
            
            # Return document-similarity pairs
            return list(zip(documents, similarities))
        except Exception as e:
            print(f"TF-IDF similarity error: {e}")
            return []
    
    def cluster_semantically_similar(self, words: List[str], n_clusters: int = 5) -> Dict[int, List[str]]:
        """Cluster words by semantic similarity."""
        if not self.sklearn_available or len(words) < n_clusters:
            return {0: words}
        
        try:
            # Create embeddings for words
            if self.sentence_transformers_available:
                embeddings = self.sentence_model.encode(words)
            else:
                # Fallback to TF-IDF
                tfidf_matrix = self.tfidf_vectorizer.fit_transform(words)
                embeddings = tfidf_matrix.toarray()
            
            # Perform clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Group words by cluster
            clusters = defaultdict(list)
            for word, label in zip(words, cluster_labels):
                clusters[label].append(word)
            
            return dict(clusters)
        except Exception as e:
            print(f"Clustering error: {e}")
            return {0: words}
    
    def generate_coherent_answer(self, question: str, relevant_words: List[str], 
                               max_length: int = 50) -> str:
        """Generate coherent answer using advanced NLP techniques."""
        if not relevant_words:
            return "I need more context to provide a comprehensive answer."
        
        # Extract question entities and intent
        question_tokens = self.advanced_tokenize(question)
        entities = self.extract_entities(question)
        
        # Determine question type and intent
        question_type = self._classify_question_type(question_tokens)
        intent = self._extract_intent(question_tokens, entities)
        
        # Generate answer based on question type
        if question_type == "definition":
            return self._generate_definition_answer(relevant_words, intent)
        elif question_type == "how":
            return self._generate_process_answer(relevant_words, intent)
        elif question_type == "what":
            return self._generate_explanation_answer(relevant_words, intent)
        elif question_type == "why":
            return self._generate_reasoning_answer(relevant_words, intent)
        else:
            return self._generate_general_answer(relevant_words, intent)
    
    def _classify_question_type(self, tokens: List[Dict]) -> str:
        """Classify question type based on tokens."""
        question_words = [t['text'] for t in tokens if t['pos'] in ['WDT', 'WP', 'WRB']]
        
        if any(word in ['what', 'which'] for word in question_words):
            return "definition"
        elif any(word in ['how'] for word in question_words):
            return "how"
        elif any(word in ['why'] for word in question_words):
            return "why"
        else:
            return "general"
    
    def _extract_intent(self, tokens: List[Dict], entities: List[Dict]) -> Dict:
        """Extract intent from question."""
        intent = {
            'topic': 'artificial intelligence',
            'focus': 'general',
            'entities': [e['text'] for e in entities],
            'key_terms': [t['text'] for t in tokens if t['pos'] in ['NN', 'NNS', 'NNP', 'NNPS']]
        }
        
        # Determine focus based on key terms
        tech_terms = ['neural', 'network', 'learning', 'model', 'algorithm']
        if any(term in intent['key_terms'] for term in tech_terms):
            intent['focus'] = 'technical'
        
        return intent
    
    def _generate_definition_answer(self, words: List[str], intent: Dict) -> str:
        """Generate definition-style answer."""
        # Filter meaningful words
        meaningful_words = [w for w in words if w.lower() not in ['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']]
        core_words = meaningful_words[:5] if len(meaningful_words) >= 5 else meaningful_words
        
        if len(core_words) >= 3:
            if intent['focus'] == 'technical':
                answer = f"{core_words[0].title()} is a {core_words[1]} technology that uses {core_words[2]}. It enables {core_words[3] if len(core_words) > 3 else 'advanced processing'} and {core_words[4] if len(core_words) > 4 else 'intelligent systems'}."
            else:
                answer = f"{core_words[0].title()} refers to {core_words[1]} and {core_words[2]} systems. It enables {core_words[3] if len(core_words) > 3 else 'intelligent processing'} through {core_words[4] if len(core_words) > 4 else 'advanced algorithms'}."
        else:
            answer = f"{core_words[0].title()} is an important concept in {core_words[1] if len(core_words) > 1 else 'technology'}."
        
        return answer
    
    def _generate_process_answer(self, words: List[str], intent: Dict) -> str:
        """Generate process-style answer."""
        # Filter meaningful words
        meaningful_words = [w for w in words if w.lower() not in ['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']]
        core_words = meaningful_words[:6] if len(meaningful_words) >= 6 else meaningful_words
        
        if len(core_words) >= 4:
            answer = f"{core_words[0].title()} works through several steps: {core_words[1]}, {core_words[2]}, and {core_words[3]}. This process involves {core_words[4] if len(core_words) > 4 else 'advanced algorithms'}."
        else:
            answer = f"{core_words[0].title()} operates through {core_words[1] if len(core_words) > 1 else 'complex processes'} and {core_words[2] if len(core_words) > 2 else 'intelligent systems'}."
        
        return answer
    
    def _generate_explanation_answer(self, words: List[str], intent: Dict) -> str:
        """Generate explanation-style answer."""
        core_words = words[:5]
        
        answer = f"{core_words[0].title()} is {core_words[1]} that {core_words[2]}. It works by {core_words[3]} and {core_words[4]}."
        
        return answer
    
    def _generate_reasoning_answer(self, words: List[str], intent: Dict) -> str:
        """Generate reasoning-style answer."""
        core_words = words[:5]
        
        answer = f"{core_words[0].title()} is important because it {core_words[1]}. This enables {core_words[2]} and {core_words[3]}, leading to {core_words[4]}."
        
        return answer
    
    def _generate_general_answer(self, words: List[str], intent: Dict) -> str:
        """Generate general answer."""
        # Filter out irrelevant words and focus on meaningful terms
        meaningful_words = []
        for word in words:
            # Skip common words that don't add meaning
            if word.lower() not in ['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must']:
                meaningful_words.append(word)
        
        # Take first 4-5 meaningful words
        core_words = meaningful_words[:5] if len(meaningful_words) >= 5 else meaningful_words
        
        if len(core_words) >= 3:
            # Create more coherent sentence structure
            if intent['focus'] == 'technical':
                answer = f"{core_words[0].title()} is a {core_words[1]} technology that enables {core_words[2]}. It involves {core_words[3] if len(core_words) > 3 else 'advanced processing'} and {core_words[4] if len(core_words) > 4 else 'intelligent systems'}."
            else:
                answer = f"{core_words[0].title()} represents {core_words[1]} and {core_words[2]}. It includes {core_words[3] if len(core_words) > 3 else 'advanced capabilities'} and {core_words[4] if len(core_words) > 4 else 'intelligent processing'}."
        else:
            # Fallback to simple structure
            answer = f"{core_words[0].title()} is an important concept in {core_words[1] if len(core_words) > 1 else 'technology'}."
        
        return answer


def enhanced_semantic_matching(query: str, dataset_words: List[str], 
                             nlp_processor: AdvancedNLPProcessor) -> List[Tuple[str, float]]:
    """Enhanced semantic matching using multiple similarity measures."""
    scores = defaultdict(float)
    
    # Get query tokens
    query_tokens = nlp_processor.advanced_tokenize(query)
    query_text = " ".join([t['text'] for t in query_tokens])
    
    # Method 1: Semantic similarity using sentence transformers
    if nlp_processor.sentence_transformers_available:
        for word in dataset_words:
            similarity = nlp_processor.get_semantic_similarity(query_text, word)
            scores[word] += similarity * 0.4  # 40% weight
    
    # Method 2: TF-IDF similarity
    if nlp_processor.sklearn_available:
        tfidf_scores = nlp_processor.get_tfidf_similarity(query_text, dataset_words)
        for word, score in tfidf_scores:
            scores[word] += score * 0.3  # 30% weight
    
    # Method 3: Hash similarity (original method)
    query_hashes = [t['hash'] for t in query_tokens]
    for word in dataset_words:
        word_hash = nlp_processor.hash_dataset.get(word, word_to_hash(word))
        hash_sim = max(hash_similarity(qh, word_hash) for qh in query_hashes)
        scores[word] += hash_sim * 0.2  # 20% weight
    
    # Method 4: Semantic clustering bonus
    if nlp_processor.nltk_available:
        for word in dataset_words:
            if word in nlp_processor.enhanced_vocab:
                word_info = nlp_processor.enhanced_vocab[word]
                # Bonus for technical terms
                if word_info['pos'] in ['NN', 'NNS'] and word_info['sentiment'] > 0:
                    scores[word] += 0.1  # 10% bonus
    
    # Sort by combined score
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def advanced_transformer_enhanced_answer(question: str, words: List[str], 
                                       hash_dataset: Dict[str, str]) -> Tuple[str, Dict]:
    """Generate answer using advanced NLP and transformer traits."""
    # Initialize advanced NLP processor
    nlp_processor = AdvancedNLPProcessor(hash_dataset)
    
    # Get enhanced semantic matches
    semantic_matches = enhanced_semantic_matching(question, words, nlp_processor)
    
    # Extract entities and analyze question
    entities = nlp_processor.extract_entities(question)
    question_tokens = nlp_processor.advanced_tokenize(question)
    
    # Generate coherent answer
    relevant_words = [word for word, _ in semantic_matches[:15]]
    answer = nlp_processor.generate_coherent_answer(question, relevant_words)
    
    # Prepare processing information
    processing_info = {
        'question_tokens': question_tokens,
        'entities': entities,
        'semantic_matches': semantic_matches[:10],
        'nlp_capabilities': {
            'nltk_available': nlp_processor.nltk_available,
            'spacy_available': nlp_processor.spacy_available,
            'sentence_transformers_available': nlp_processor.sentence_transformers_available,
            'sklearn_available': nlp_processor.sklearn_available
        }
    }
    
    return answer, processing_info
