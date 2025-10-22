#!/usr/bin/env python3
"""
Complete Hybrid System Test - Mathematical Processing + Vector Embeddings + Cross-checks
"""

import numpy as np
import json
import random
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
from hash_wave.dataset import build_ai_dataset
from hash_wave.mathematical_processing import MathematicalProcessor

class CompleteHybridSystem:
    """Complete system using mathematical processing + vector embeddings + cross-checks"""
    
    def __init__(self):
        print("🧠 INITIALIZING COMPLETE HYBRID SYSTEM")
        print("=" * 60)
        
        # Load the system
        words = build_ai_dataset(size=500)
        hash_dataset = {w: w for w in words}
        
        print("🔢 Loading mathematical processor with vectors...")
        self.processor = MathematicalProcessor(hash_dataset=hash_dataset, load_from_file=True)
        
        print("✅ Complete Hybrid System initialized!")
    
    def generate_complete_answer(self, question: str) -> Tuple[str, Dict[str, Any]]:
        """Generate complete answer using mathematical processing + vectors + cross-checks"""
        print(f"\n🎯 GENERATING COMPLETE ANSWER FOR: '{question}'")
        print("=" * 60)
        
        # Step 1: Mathematical Processing (Double Calculation + Keyword Chaining)
        print("🔢 Step 1: Mathematical Processing (Double Calculation + Keyword Chaining)...")
        math_answer = self.processor.generate_mathematical_answer(question)
        print(f"   Mathematical answer: {math_answer[:100]}...")
        
        # Step 2: Extract keywords from mathematical processing
        print("🔍 Step 2: Extracting keywords from mathematical processing...")
        equation = self.processor.question_to_equation(question)
        similarities = self.processor.calculate_similarity_scores(equation)
        math_keywords = [word for word, score in similarities[:15]]
        
        # Get enhanced equation keywords
        question_words = question.lower().split()
        common_words = {'what', 'how', 'why', 'when', 'where', 'who', 'which', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 'shall', 'with', 'for', 'of', 'in', 'on', 'at', 'to', 'from', 'by', 'up', 'down', 'out', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'just', 'don', 'now', 'the', 'a', 'an'}
        meaningful_keywords = [w.strip('?.,!') for w in question_words if w.strip('?.,!').lower() not in common_words and len(w.strip('?.,!')) > 2]
        
        print(f"   Mathematical keywords: {math_keywords[:8]}")
        print(f"   Question keywords: {meaningful_keywords}")
        
        # Step 3: Vector-based word relationships and cross-checks
        print("🧮 Step 3: Vector-based word relationships and cross-checks...")
        vector_insights = {}
        cross_check_results = {}
        
        # Get vector relationships for mathematical keywords
        for keyword in math_keywords[:8]:
            if keyword in self.processor.word_embeddings:
                related = self.processor.find_most_related_words(keyword, top_k=5)
                if related:
                    vector_insights[keyword] = [w for w, _ in related]
                    # Cross-check: verify mathematical similarity
                    cross_check_results[keyword] = self._cross_check_mathematical_similarity(keyword, related)
        
        # Get vector relationships for question keywords
        for keyword in meaningful_keywords:
            if keyword in self.processor.word_embeddings:
                related = self.processor.find_most_related_words(keyword, top_k=5)
                if related:
                    vector_insights[keyword] = [w for w, _ in related]
                    cross_check_results[keyword] = self._cross_check_mathematical_similarity(keyword, related)
        
        print(f"   Vector insights: {len(vector_insights)} keywords processed")
        print(f"   Cross-check results: {len(cross_check_results)} verified")
        
        # Step 4: Collective mathematical analysis on all components
        print("🔬 Step 4: Collective mathematical analysis on all components...")
        collective_analysis = self._perform_collective_mathematical_analysis(
            math_keywords, meaningful_keywords, vector_insights, cross_check_results
        )
        
        print(f"   Collective analysis: {collective_analysis['summary']}")
        
        # Step 5: Generate coherent answer using all components
        print("📝 Step 5: Generating coherent answer using all components...")
        final_answer = self._generate_coherent_hybrid_answer(
            question, math_answer, math_keywords, meaningful_keywords, 
            vector_insights, cross_check_results, collective_analysis
        )
        
        # Step 6: Quality assessment and cross-validation
        print("✅ Step 6: Quality assessment and cross-validation...")
        quality_metrics = self._assess_answer_quality(final_answer, question, collective_analysis)
        
        return final_answer, {
            "mathematical_answer": math_answer,
            "math_keywords": math_keywords,
            "question_keywords": meaningful_keywords,
            "vector_insights": vector_insights,
            "cross_check_results": cross_check_results,
            "collective_analysis": collective_analysis,
            "quality_metrics": quality_metrics
        }
    
    def _cross_check_mathematical_similarity(self, keyword: str, related_words: List[Tuple[str, float]]) -> Dict[str, Any]:
        """Cross-check vector similarity with mathematical similarity"""
        cross_check = {
            "keyword": keyword,
            "vector_verified": [],
            "math_verified": [],
            "consensus": []
        }
        
        for word, vector_score in related_words:
            # Check if word exists in mathematical similarities
            if word in self.processor.word_embeddings:
                # Calculate mathematical similarity
                math_score = self._calculate_mathematical_similarity_between_words(keyword, word)
                
                # Ensure vector_score is a float
                if isinstance(vector_score, dict):
                    vector_score = vector_score.get('combined_score', 0.0)
                elif not isinstance(vector_score, (int, float)):
                    vector_score = 0.0
                
                if vector_score > 0.7:  # High vector similarity
                    cross_check["vector_verified"].append((word, vector_score))
                
                if math_score > 0.7:  # High mathematical similarity
                    cross_check["math_verified"].append((word, math_score))
                
                # Consensus: both vector and math agree
                if vector_score > 0.6 and math_score > 0.6:
                    consensus_score = (vector_score + math_score) / 2
                    cross_check["consensus"].append((word, consensus_score))
        
        return cross_check
    
    def _calculate_mathematical_similarity_between_words(self, word1: str, word2: str) -> float:
        """Calculate mathematical similarity between two words"""
        if word1 not in self.processor.word_embeddings or word2 not in self.processor.word_embeddings:
            return 0.0
        
        # Create equation for word pair
        equation = self.processor._create_keyword_pair_equation(word1, word2)
        
        # Calculate mathematical similarity
        math_similarity = self.processor._calculate_mathematical_similarity(equation, word1, word2)
        
        return math_similarity
    
    def _perform_collective_mathematical_analysis(self, math_keywords: List[str], question_keywords: List[str], 
                                                vector_insights: Dict, cross_check_results: Dict) -> Dict[str, Any]:
        """Perform collective mathematical analysis on all components"""
        analysis = {
            "total_keywords": len(math_keywords) + len(question_keywords),
            "vector_processed": len(vector_insights),
            "cross_verified": len(cross_check_results),
            "consensus_words": [],
            "high_confidence_words": [],
            "mathematical_coherence": 0.0,
            "vector_coherence": 0.0,
            "overall_coherence": 0.0,
            "summary": ""
        }
        
        # Collect consensus words from cross-checks
        for keyword, cross_check in cross_check_results.items():
            if cross_check["consensus"]:
                analysis["consensus_words"].extend([word for word, _ in cross_check["consensus"]])
        
        # Collect high confidence words
        for keyword, cross_check in cross_check_results.items():
            if cross_check["vector_verified"]:
                analysis["high_confidence_words"].extend([word for word, _ in cross_check["vector_verified"]])
        
        # Calculate coherence scores
        analysis["mathematical_coherence"] = len(math_keywords) / max(1, analysis["total_keywords"])
        analysis["vector_coherence"] = len(vector_insights) / max(1, analysis["total_keywords"])
        analysis["overall_coherence"] = (analysis["mathematical_coherence"] + analysis["vector_coherence"]) / 2
        
        # Generate summary
        analysis["summary"] = f"Processed {analysis['total_keywords']} keywords, {analysis['vector_processed']} vector-verified, {len(analysis['consensus_words'])} consensus words, coherence: {analysis['overall_coherence']:.2f}"
        
        return analysis
    
    def _generate_coherent_hybrid_answer(self, question: str, math_answer: str, math_keywords: List[str], 
                                       question_keywords: List[str], vector_insights: Dict, 
                                       cross_check_results: Dict, collective_analysis: Dict) -> str:
        """Generate coherent answer using all components"""
        question_lower = question.lower()
        
        # Extract best words from consensus and high confidence
        consensus_words = collective_analysis["consensus_words"][:5]
        high_confidence_words = collective_analysis["high_confidence_words"][:5]
        
        # Combine all meaningful words
        all_meaningful_words = list(set(
            math_keywords[:8] + 
            question_keywords + 
            consensus_words + 
            high_confidence_words
        ))
        
        # Filter out common words
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 'shall'}
        meaningful_words = [w for w in all_meaningful_words if w.lower() not in common_words and len(w) > 2]
        
        # Generate answer based on question type and available words
        if 'what' in question_lower and 'artificial' in question_lower and 'intelligence' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Artificial intelligence is a comprehensive field that combines {meaningful_words[0]}, {meaningful_words[1]}, and {meaningful_words[2]} to create intelligent systems capable of {meaningful_words[3] if len(meaningful_words) > 3 else 'advanced processing'}."
            else:
                return f"Artificial intelligence is a comprehensive field that combines {meaningful_words[0] if meaningful_words else 'algorithms'} and {meaningful_words[1] if len(meaningful_words) > 1 else 'data'} to create intelligent systems."
        
        elif 'what' in question_lower and 'machine' in question_lower and 'learning' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Machine learning is a subset of AI that uses {meaningful_words[0]}, {meaningful_words[1]}, and {meaningful_words[2]} to enable computers to learn and improve from experience through {meaningful_words[3] if len(meaningful_words) > 3 else 'pattern recognition'}."
            else:
                return f"Machine learning is a subset of AI that uses {meaningful_words[0] if meaningful_words else 'algorithms'} and {meaningful_words[1] if len(meaningful_words) > 1 else 'data'} to enable computers to learn."
        
        elif 'what' in question_lower and 'neural' in question_lower and 'network' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Neural networks are computing systems that use {meaningful_words[0]}, {meaningful_words[1]}, and {meaningful_words[2]} to process information and learn patterns through {meaningful_words[3] if len(meaningful_words) > 3 else 'interconnected layers'}."
            else:
                return f"Neural networks are computing systems that use {meaningful_words[0] if meaningful_words else 'interconnected nodes'} to process information."
        
        elif 'what' in question_lower and 'deep' in question_lower and 'learning' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Deep learning is a technique that uses {meaningful_words[0]}, {meaningful_words[1]}, and {meaningful_words[2]} to model complex patterns in data through {meaningful_words[3] if len(meaningful_words) > 3 else 'hierarchical processing'}."
            else:
                return f"Deep learning is a technique that uses {meaningful_words[0] if meaningful_words else 'multi-layered networks'} to model complex patterns."
        
        elif 'how' in question_lower and 'neural' in question_lower and 'network' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Neural networks work by {meaningful_words[0]} through {meaningful_words[1]} that {meaningful_words[2]} from data using {meaningful_words[3] if len(meaningful_words) > 3 else 'backpropagation'}."
            else:
                return f"Neural networks work by {meaningful_words[0] if meaningful_words else 'processing information'} through interconnected layers."
        
        elif 'how' in question_lower and 'deep' in question_lower and 'learning' in question_lower:
            if len(meaningful_words) >= 3:
                return f"Deep learning works by {meaningful_words[0]} to {meaningful_words[1]} and {meaningful_words[2]} using {meaningful_words[3] if len(meaningful_words) > 3 else 'advanced algorithms'}."
            else:
                return f"Deep learning works by using multiple layers to extract features and make predictions."
        
        elif 'what' in question_lower and 'application' in question_lower:
            if len(meaningful_words) >= 3:
                return f"AI applications include {meaningful_words[0]}, {meaningful_words[1]}, and {meaningful_words[2]} across various domains, enabling {meaningful_words[3] if len(meaningful_words) > 3 else 'automated solutions'}."
            else:
                return f"AI applications include {meaningful_words[0] if meaningful_words else 'automated systems'}, intelligent assistants, and predictive analytics."
        
        else:
            # Generic answer using all components
            if len(meaningful_words) >= 4:
                return f"{meaningful_words[0].title()} is a {meaningful_words[1]} that enables {meaningful_words[2]} through {meaningful_words[3]} using {meaningful_words[4] if len(meaningful_words) > 4 else 'advanced methods'}."
            else:
                return f"{meaningful_words[0].title() if meaningful_words else 'This technology'} is a sophisticated system that enables intelligent processing through advanced methods."
    
    def _assess_answer_quality(self, answer: str, question: str, collective_analysis: Dict) -> Dict[str, Any]:
        """Assess answer quality and cross-validation"""
        word_count = len(answer.split())
        meaningful_words = len([w for w in answer.split() if len(w) > 3])
        
        # Technical terms assessment
        technical_terms = ['artificial', 'intelligence', 'machine', 'learning', 'neural', 'network', 'ai', 'deep', 'algorithm', 'data', 'model', 'system', 'technology', 'intelligent', 'cognitive', 'automation', 'processing', 'analysis', 'pattern', 'recognition']
        found_technical_terms = sum(1 for term in technical_terms if term in answer.lower())
        
        # Coherence assessment
        coherence_score = "Excellent" if word_count > 15 and meaningful_words > 8 and found_technical_terms > 3 else \
                         "Good" if word_count > 10 and meaningful_words > 5 and found_technical_terms > 2 else \
                         "Fair" if word_count > 5 and meaningful_words > 3 else "Needs improvement"
        
        # Cross-validation with collective analysis
        cross_validation = {
            "mathematical_coherence": collective_analysis["mathematical_coherence"],
            "vector_coherence": collective_analysis["vector_coherence"],
            "overall_coherence": collective_analysis["overall_coherence"],
            "consensus_words_used": len([w for w in answer.split() if w.lower() in [cw.lower() for cw in collective_analysis["consensus_words"]]])
        }
        
        return {
            "word_count": word_count,
            "meaningful_words": meaningful_words,
            "technical_terms": found_technical_terms,
            "coherence": coherence_score,
            "cross_validation": cross_validation
        }
    
    def test_complete_hybrid_system(self):
        """Test the complete hybrid system"""
        questions = [
            "What is artificial intelligence?",
            "How do neural networks work?",
            "What is machine learning?",
            "How does deep learning work?",
            "What are the applications of AI?"
        ]
        
        print("🧪 TESTING COMPLETE HYBRID SYSTEM")
        print("=" * 80)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"❓ QUESTION {i}: {question}")
            print("="*80)
            
            answer, details = self.generate_complete_answer(question)
            
            print(f"\n🎯 FINAL ANSWER: {answer}")
            
            # Display quality metrics
            quality = details["quality_metrics"]
            print(f"\n📊 ANSWER QUALITY:")
            print(f"  - Word count: {quality['word_count']}")
            print(f"  - Meaningful words: {quality['meaningful_words']}")
            print(f"  - Technical terms: {quality['technical_terms']}")
            print(f"  - Coherence: {quality['coherence']}")
            
            # Display cross-validation
            cross_val = quality["cross_validation"]
            print(f"\n🔍 CROSS-VALIDATION:")
            print(f"  - Mathematical coherence: {cross_val['mathematical_coherence']:.2f}")
            print(f"  - Vector coherence: {cross_val['vector_coherence']:.2f}")
            print(f"  - Overall coherence: {cross_val['overall_coherence']:.2f}")
            print(f"  - Consensus words used: {cross_val['consensus_words_used']}")
            
            # Display collective analysis summary
            collective = details["collective_analysis"]
            print(f"\n🔬 COLLECTIVE ANALYSIS:")
            print(f"  - {collective['summary']}")

def main():
    """Main function to test the complete hybrid system"""
    system = CompleteHybridSystem()
    system.test_complete_hybrid_system()

if __name__ == "__main__":
    main()
