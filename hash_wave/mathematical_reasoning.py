"""
Mathematical Reasoning Module for Hash-Wave AI System
Uses mathematical comparison and cause-effect chains to create reasoning chains
"""

import json
import numpy as np
from typing import List, Dict, Any, Tuple
from collections import defaultdict

class MathematicalReasoning:
    """Handles mathematical reasoning using AI mathematical understanding and cause-effect chains."""
    
    def __init__(self, ai_understanding_file: str = 'ai_mathematical_understanding.json', 
                 cause_effect_file: str = 'comprehensive_reference_cause_effect.json'):
        self.ai_understanding = self._load_ai_understanding(ai_understanding_file)
        self.cause_effect_data = self._load_cause_effect_data(cause_effect_file)
        self.reasoning_chain = []
        self.mathematical_space = {}
        
    def _load_ai_understanding(self, file_path: str) -> Dict:
        """Load AI mathematical understanding data."""
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"⚠️ AI understanding file not found: {file_path}")
            return {}
    
    def _load_cause_effect_data(self, file_path: str) -> Dict:
        """Load cause-effect relationship data."""
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"⚠️ Cause-effect file not found: {file_path}")
            return {}
    
    def create_reasoning_chain(self, question: str, keywords: List[str], 
                             mathematical_results: Dict) -> Dict:
        """Create a mathematical reasoning chain based on question and results."""
        print("🧮 CREATING MATHEMATICAL REASONING CHAIN")
        print("=" * 60)
        
        self.reasoning_chain = []
        question_lower = question.lower()
        
        # Step 1: Analyze mathematical results
        math_analysis = self._analyze_mathematical_results(mathematical_results)
        self.reasoning_chain.append({
            'step': 'mathematical_analysis',
            'description': 'Analyzed mathematical properties of the question',
            'math_data': math_analysis,
            'english': f"Mathematical analysis shows {math_analysis['complexity']} complexity with {math_analysis['patterns']} patterns detected."
        })
        
        # Step 2: Find cause-effect relationships
        cause_effect_analysis = self._find_cause_effect_relationships(question_lower, keywords)
        self.reasoning_chain.append({
            'step': 'cause_effect_analysis',
            'description': 'Identified cause-effect relationships',
            'math_data': cause_effect_analysis,
            'english': f"Found {len(cause_effect_analysis['relationships'])} cause-effect relationships: {cause_effect_analysis['summary']}"
        })
        
        # Step 3: Map to mathematical space
        math_space_mapping = self._map_to_mathematical_space(keywords, cause_effect_analysis)
        self.reasoning_chain.append({
            'step': 'mathematical_space_mapping',
            'description': 'Mapped concepts to mathematical space',
            'math_data': math_space_mapping,
            'english': f"Mathematical space contains {math_space_mapping['dimensions']} dimensions with {math_space_mapping['connections']} connections."
        })
        
        # Step 4: Calculate reasoning vectors
        reasoning_vectors = self._calculate_reasoning_vectors(keywords, math_space_mapping)
        self.reasoning_chain.append({
            'step': 'reasoning_vector_calculation',
            'description': 'Calculated reasoning vectors',
            'math_data': reasoning_vectors,
            'english': f"Reasoning vectors show {reasoning_vectors['strength']} strength with {reasoning_vectors['coherence']} coherence."
        })
        
        # Step 5: Generate mathematical reasoning
        math_reasoning = self._generate_mathematical_reasoning(reasoning_vectors, cause_effect_analysis)
        self.reasoning_chain.append({
            'step': 'mathematical_reasoning',
            'description': 'Generated mathematical reasoning chain',
            'math_data': math_reasoning,
            'english': f"Mathematical reasoning: {math_reasoning['reasoning']}"
        })
        
        # Step 6: Convert to English explanation
        english_explanation = self._convert_to_english_explanation(math_reasoning, question)
        
        return {
            'reasoning_chain': self.reasoning_chain,
            'mathematical_reasoning': math_reasoning,
            'english_explanation': english_explanation,
            'confidence': self._calculate_reasoning_confidence()
        }
    
    def _analyze_mathematical_results(self, mathematical_results: Dict) -> Dict:
        """Analyze mathematical properties of the results."""
        analysis = {
            'complexity': 'high' if mathematical_results.get('variance', 0) > 100000 else 'medium' if mathematical_results.get('variance', 0) > 10000 else 'low',
            'patterns': len(mathematical_results.get('keywords', [])),
            'mathematical_signature': mathematical_results.get('variance', 0),
            'equation_strength': mathematical_results.get('sum', 0) / 1000000 if mathematical_results.get('sum', 0) > 0 else 0
        }
        return analysis
    
    def _find_cause_effect_relationships(self, question: str, keywords: List[str]) -> Dict:
        """Find cause-effect relationships for the question and keywords."""
        relationships = []
        summary_parts = []
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            
            # Check AI understanding for mathematical relationships
            if (isinstance(self.ai_understanding, dict) and 
                'mathematical_relationships' in self.ai_understanding and
                keyword_lower in self.ai_understanding['mathematical_relationships']):
                
                math_rel = self.ai_understanding['mathematical_relationships'][keyword_lower]
                if isinstance(math_rel, dict):
                    relationships.append({
                        'concept': keyword,
                        'type': 'mathematical_relationship',
                        'causality_strength': math_rel.get('causality_strength', 0),
                        'equality_strength': math_rel.get('equality_strength', 0),
                        'complexity': math_rel.get('complexity_score', 0)
                    })
                    summary_parts.append(f"{keyword} has causality strength {math_rel.get('causality_strength', 0):.2f}")
            
            # Check cause-effect data
            if (isinstance(self.cause_effect_data, dict) and 
                'cause_effect_relationships' in self.cause_effect_data and
                keyword_lower in self.cause_effect_data['cause_effect_relationships']):
                
                cause_effects = self.cause_effect_data['cause_effect_relationships'][keyword_lower]
                if isinstance(cause_effects, list):
                    for effect in cause_effects[:3]:  # Limit to top 3
                        if isinstance(effect, dict):
                            relationships.append({
                                'concept': keyword,
                                'type': 'cause_effect',
                                'effect': effect.get('effect', ''),
                                'relationship_type': effect.get('type', ''),
                                'sentence': effect.get('sentence', '')
                            })
                            summary_parts.append(f"{keyword} → {effect.get('effect', '')}")
        
        return {
            'relationships': relationships,
            'summary': '; '.join(summary_parts[:5])  # Limit summary length
        }
    
    def _map_to_mathematical_space(self, keywords: List[str], cause_effect_analysis: Dict) -> Dict:
        """Map concepts to mathematical space using vectors and relationships."""
        dimensions = []
        connections = []
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            
            # Get mathematical properties
            if (isinstance(self.ai_understanding, dict) and 
                'mathematical_relationships' in self.ai_understanding and
                keyword_lower in self.ai_understanding['mathematical_relationships']):
                
                math_props = self.ai_understanding['mathematical_relationships'][keyword_lower]
                if isinstance(math_props, dict):
                    concept_vector = self.ai_understanding.get('concept_vectors', {}).get(keyword_lower, [])
                    
                    dimensions.append({
                        'concept': keyword,
                        'vector': concept_vector,
                        'mathematical_signature': math_props.get('mathematical_signature', []),
                        'complexity': math_props.get('complexity_score', 0)
                    })
                    
                    # Find connections to other concepts
                    for other_keyword in keywords:
                        if other_keyword != keyword:
                            connection_strength = self._calculate_connection_strength(keyword, other_keyword)
                            if connection_strength > 0.5:
                                connections.append({
                                    'from': keyword,
                                    'to': other_keyword,
                                    'strength': connection_strength
                                })
        
        return {
            'dimensions': len(dimensions),
            'connections': len(connections),
            'mathematical_space': dimensions,
            'connection_matrix': connections
        }
    
    def _calculate_connection_strength(self, concept1: str, concept2: str) -> float:
        """Calculate connection strength between two concepts."""
        concept1_lower = concept1.lower()
        concept2_lower = concept2.lower()
        
        # Check if concepts are in AI understanding
        if (concept1_lower in self.ai_understanding.get('mathematical_relationships', {}) and 
            concept2_lower in self.ai_understanding.get('mathematical_relationships', {})):
            
            # Get concept vectors
            vec1 = self.ai_understanding.get('concept_vectors', {}).get(concept1_lower, [])
            vec2 = self.ai_understanding.get('concept_vectors', {}).get(concept2_lower, [])
            
            if vec1 and vec2 and len(vec1) == len(vec2):
                # Calculate cosine similarity
                dot_product = sum(a * b for a, b in zip(vec1, vec2))
                norm1 = sum(a * a for a in vec1) ** 0.5
                norm2 = sum(b * b for b in vec2) ** 0.5
                
                if norm1 > 0 and norm2 > 0:
                    return dot_product / (norm1 * norm2)
        
        return 0.0
    
    def _calculate_reasoning_vectors(self, keywords: List[str], math_space_mapping: Dict) -> Dict:
        """Calculate reasoning vectors based on mathematical space mapping."""
        reasoning_vectors = []
        total_strength = 0
        coherence_scores = []
        
        for dimension in math_space_mapping.get('mathematical_space', []):
            concept = dimension['concept']
            vector = dimension['vector']
            complexity = dimension['complexity']
            
            # Calculate reasoning strength
            strength = complexity * 0.7 + len(vector) * 0.3 if vector else complexity
            total_strength += strength
            
            reasoning_vectors.append({
                'concept': concept,
                'vector': vector,
                'strength': strength,
                'complexity': complexity
            })
            
            # Calculate coherence with other concepts
            coherence = self._calculate_coherence(concept, keywords)
            coherence_scores.append(coherence)
        
        avg_coherence = sum(coherence_scores) / len(coherence_scores) if coherence_scores else 0
        
        return {
            'vectors': reasoning_vectors,
            'strength': total_strength / len(keywords) if keywords else 0,
            'coherence': avg_coherence,
            'total_vectors': len(reasoning_vectors)
        }
    
    def _calculate_coherence(self, concept: str, all_keywords: List[str]) -> float:
        """Calculate coherence of a concept with other keywords."""
        concept_lower = concept.lower()
        coherence_score = 0
        
        # Check deduction chains for this concept
        deduction_chains = self.ai_understanding.get('deduction_chains', {}).get(concept_lower, [])
        
        for chain in deduction_chains:
            if isinstance(chain, dict):
                related_concept = chain.get('related', '')
                if related_concept in [kw.lower() for kw in all_keywords]:
                    coherence_score += chain.get('strength', 0)
        
        return min(coherence_score, 1.0)
    
    def _generate_mathematical_reasoning(self, reasoning_vectors: Dict, cause_effect_analysis: Dict) -> Dict:
        """Generate mathematical reasoning based on vectors and cause-effect analysis."""
        reasoning_steps = []
        
        # Step 1: Analyze vector relationships
        vectors = reasoning_vectors.get('vectors', [])
        if vectors:
            strongest_concept = max(vectors, key=lambda x: x['strength'])
            reasoning_steps.append(f"Primary concept: {strongest_concept['concept']} (strength: {strongest_concept['strength']:.2f})")
        
        # Step 2: Analyze cause-effect relationships
        relationships = cause_effect_analysis.get('relationships', [])
        for rel in relationships[:3]:  # Top 3 relationships
            if rel['type'] == 'cause_effect':
                reasoning_steps.append(f"Causal relationship: {rel['concept']} → {rel['effect']}")
            elif rel['type'] == 'mathematical_relationship':
                reasoning_steps.append(f"Mathematical relationship: {rel['concept']} (causality: {rel['causality_strength']:.2f})")
        
        # Step 3: Generate mathematical equation
        equation = self._generate_mathematical_equation(reasoning_vectors, cause_effect_analysis)
        reasoning_steps.append(f"Mathematical equation: {equation}")
        
        return {
            'reasoning': '; '.join(reasoning_steps),
            'equation': equation,
            'confidence': reasoning_vectors.get('coherence', 0),
            'steps': reasoning_steps
        }
    
    def _generate_mathematical_equation(self, reasoning_vectors: Dict, cause_effect_analysis: Dict) -> str:
        """Generate a mathematical equation representing the reasoning."""
        vectors = reasoning_vectors.get('vectors', [])
        relationships = cause_effect_analysis.get('relationships', [])
        
        if not vectors:
            return "No mathematical basis found"
        
        # Create equation based on strongest concepts
        equation_parts = []
        for i, vector in enumerate(vectors[:3]):  # Top 3 concepts
            concept = vector['concept']
            strength = vector['strength']
            equation_parts.append(f"{concept}({strength:.2f})")
        
        if len(equation_parts) > 1:
            equation = " + ".join(equation_parts[:-1]) + f" = {equation_parts[-1]}"
        else:
            equation = equation_parts[0] if equation_parts else "No equation"
        
        return equation
    
    def _convert_to_english_explanation(self, math_reasoning: Dict, question: str) -> str:
        """Convert mathematical reasoning to raw explanation without templates."""
        reasoning = math_reasoning.get('reasoning', '')
        equation = math_reasoning.get('equation', '')
        confidence = math_reasoning.get('confidence', 0)
        
        # Return raw mathematical reasoning without templates
        if "No mathematical basis found" in reasoning:
            return "No mathematical basis found for this question."
        
        # Extract raw mathematical data
        raw_explanation = self._extract_raw_mathematical_data(reasoning, equation, confidence)
        
        return raw_explanation
    
    def _extract_raw_mathematical_data(self, reasoning: str, equation: str, confidence: float) -> str:
        """Convert raw mathematical data to words using vector-based generation."""
        if "No mathematical basis found" in reasoning:
            return "No mathematical basis found."
        
        # Extract mathematical components for vector processing
        primary_concepts = []
        math_relationships = []
        causal_relationships = []
        
        # Extract primary concepts with their strength values
        if "Primary concept:" in reasoning:
            primary_parts = reasoning.split("Primary concept:")[1:]
            for part in primary_parts:
                if "(" in part and ")" in part:
                    concept_part = part.split(";")[0].strip()
                    primary_concepts.append(concept_part)
        
        # Extract mathematical relationships with causality values
        if "Mathematical relationship:" in reasoning:
            math_parts = reasoning.split("Mathematical relationship:")[1:]
            for part in math_parts:
                if "causality:" in part:
                    concept_part = part.split(";")[0].strip()
                    math_relationships.append(concept_part)
        
        # Extract causal relationships
        if "Causal relationship:" in reasoning:
            causal_parts = reasoning.split("Causal relationship:")[1:]
            for part in causal_parts:
                if "→" in part:
                    relationship = part.split(";")[0].strip()
                    causal_relationships.append(relationship)
        
        # Generate words from mathematical vectors
        generated_words = self._generate_words_from_mathematical_vectors(
            primary_concepts, math_relationships, causal_relationships, equation, confidence
        )
        
        return generated_words
    
    def _generate_words_from_mathematical_vectors(self, primary_concepts, math_relationships, causal_relationships, equation, confidence):
        """Generate comprehensive reasoning summary from mathematical vectors."""
        if not primary_concepts and not math_relationships and not causal_relationships:
            return "No mathematical basis found."
        
        # Extract mathematical data for analysis
        analysis_data = {
            'primary_concepts': [],
            'mathematical_relationships': [],
            'causal_relationships': [],
            'equations': [],
            'confidence': confidence
        }
        
        # Process primary concepts with their strengths
        for concept in primary_concepts:
            if "(" in concept and ")" in concept:
                concept_name = concept.split("(")[0].strip()
                strength_part = concept.split("(")[1].split(")")[0]
                try:
                    strength = float(strength_part.split(":")[1].strip())
                    analysis_data['primary_concepts'].append({
                        'name': concept_name,
                        'strength': strength,
                        'level': 'strong' if strength > 2.5 else 'significant' if strength > 2.0 else 'moderate'
                    })
                except:
                    analysis_data['primary_concepts'].append({
                        'name': concept_name,
                        'strength': 0,
                        'level': 'basic'
                    })
        
        # Process mathematical relationships with causality
        for concept in math_relationships:
            if "(" in concept and "causality:" in concept:
                concept_name = concept.split("(")[0].strip()
                causality_part = concept.split("causality:")[1].split(")")[0]
                try:
                    causality = float(causality_part.strip())
                    analysis_data['mathematical_relationships'].append({
                        'name': concept_name,
                        'causality': causality,
                        'type': 'causally connected' if causality > 0.3 else 'mathematically related'
                    })
                except:
                    analysis_data['mathematical_relationships'].append({
                        'name': concept_name,
                        'causality': 0,
                        'type': 'mathematical'
                    })
        
        # Process causal relationships
        for relationship in causal_relationships:
            if "→" in relationship:
                parts = relationship.split("→")
                if len(parts) == 2:
                    cause = parts[0].strip()
                    effect = parts[1].strip()
                    analysis_data['causal_relationships'].append({
                        'cause': cause,
                        'effect': effect
                    })
        
        # Process equations
        if equation and equation != "No equation":
            analysis_data['equations'].append(equation)
        
        # Generate comprehensive reasoning summary
        return self._generate_comprehensive_reasoning_summary(analysis_data)
    
    def _generate_comprehensive_reasoning_summary(self, analysis_data):
        """Generate a comprehensive reasoning summary explaining what the system did."""
        summary_parts = []
        
        # Start with what the system analyzed
        if analysis_data['primary_concepts']:
            main_concept = analysis_data['primary_concepts'][0]
            summary_parts.append(f"I analyzed {main_concept['name']} and found it has {main_concept['level']} mathematical strength ({main_concept['strength']:.2f})")
        
        # Explain mathematical relationships found
        if analysis_data['mathematical_relationships']:
            for rel in analysis_data['mathematical_relationships']:
                summary_parts.append(f"I discovered that {rel['name']} is {rel['type']} with causality strength {rel['causality']:.2f}")
        
        # Explain causal chains found
        if analysis_data['causal_relationships']:
            for rel in analysis_data['causal_relationships']:
                summary_parts.append(f"I identified that {rel['cause']} leads to {rel['effect']}")
        
        # Explain equations generated
        if analysis_data['equations']:
            for eq in analysis_data['equations']:
                summary_parts.append(f"I created the mathematical equation: {eq}")
        
        # Explain confidence assessment
        confidence = analysis_data['confidence']
        if confidence > 0.7:
            confidence_desc = "high confidence"
        elif confidence > 0.4:
            confidence_desc = "moderate confidence"
        else:
            confidence_desc = "low confidence"
        
        summary_parts.append(f"Based on this mathematical analysis, I have {confidence_desc} ({confidence:.2f}) in this reasoning")
        
        # Combine into comprehensive summary
        if summary_parts:
            return ". ".join(summary_parts) + "."
        else:
            return "I performed mathematical analysis but found no significant patterns."
    
    def _get_confidence_description(self, confidence: float) -> str:
        """Convert numerical confidence to human language."""
        if confidence >= 0.8:
            return "very confident"
        elif confidence >= 0.6:
            return "quite confident"
        elif confidence >= 0.4:
            return "moderately confident"
        elif confidence >= 0.2:
            return "somewhat confident"
        else:
            return "not very confident"
    
    def _calculate_reasoning_confidence(self) -> float:
        """Calculate overall confidence based on human-understandable reasoning quality."""
        if not self.reasoning_chain:
            return 0.0
        
        # Calculate confidence based on meaningful reasoning indicators
        confidence_factors = []
        
        for step in self.reasoning_chain:
            if step['step'] == 'mathematical_analysis':
                # Higher confidence if we found meaningful patterns
                patterns = step['math_data'].get('patterns', 0)
                if patterns > 0:
                    confidence_factors.append(0.7 + min(0.3, patterns * 0.1))  # 0.7 to 1.0
                else:
                    confidence_factors.append(0.3)
                    
            elif step['step'] == 'cause_effect_analysis':
                # Higher confidence if we found meaningful relationships
                relationships = step['math_data'].get('relationships', [])
                if len(relationships) > 0:
                    # Check if relationships are meaningful (not just technical)
                    meaningful_rels = sum(1 for rel in relationships if rel.get('type') == 'cause_effect')
                    if meaningful_rels > 0:
                        confidence_factors.append(0.8 + min(0.2, meaningful_rels * 0.1))  # 0.8 to 1.0
                    else:
                        confidence_factors.append(0.6)  # Mathematical relationships only
                else:
                    confidence_factors.append(0.2)
                    
            elif step['step'] == 'mathematical_space_mapping':
                # Higher confidence if we mapped concepts to meaningful space
                dimensions = step['math_data'].get('dimensions', 0)
                connections = step['math_data'].get('connections', 0)
                if dimensions > 0:
                    base_confidence = 0.6
                    connection_bonus = min(0.3, connections * 0.1)
                    confidence_factors.append(base_confidence + connection_bonus)  # 0.6 to 0.9
                else:
                    confidence_factors.append(0.1)
                    
            elif step['step'] == 'reasoning_vector_calculation':
                # Higher confidence if vectors show meaningful strength
                strength = step['math_data'].get('strength', 0)
                coherence = step['math_data'].get('coherence', 0)
                if strength > 0:
                    # Combine strength and coherence for confidence
                    strength_confidence = min(0.8, strength * 0.2)  # 0 to 0.8
                    coherence_confidence = min(0.2, coherence * 0.2)  # 0 to 0.2
                    confidence_factors.append(0.5 + strength_confidence + coherence_confidence)  # 0.5 to 1.0
                else:
                    confidence_factors.append(0.2)
                    
            elif step['step'] == 'mathematical_reasoning':
                # Higher confidence if reasoning is meaningful and not just technical
                reasoning_text = step['math_data'].get('reasoning', '')
                if "No mathematical basis found" not in reasoning_text:
                    # Check if reasoning contains meaningful concepts
                    if "Primary concept:" in reasoning_text or "Causal relationship:" in reasoning_text:
                        confidence_factors.append(0.9)
                    else:
                        confidence_factors.append(0.6)
                else:
                    confidence_factors.append(0.1)
        
        # Calculate weighted average with emphasis on meaningful reasoning
        if confidence_factors:
            # Give more weight to cause-effect and reasoning steps
            weights = [1.0, 1.5, 1.0, 1.2, 1.5]  # Weight for each step type
            weighted_sum = sum(factor * weight for factor, weight in zip(confidence_factors, weights[:len(confidence_factors)]))
            total_weight = sum(weights[:len(confidence_factors)])
            return min(1.0, weighted_sum / total_weight)
        else:
            return 0.0
    
    def get_reasoning_summary(self) -> str:
        """Get a summary of the reasoning chain."""
        if not self.reasoning_chain:
            return "No reasoning chain available"
        
        summary_parts = []
        for step in self.reasoning_chain:
            summary_parts.append(f"• {step['description']}: {step['english']}")
        
        return "\n".join(summary_parts)
