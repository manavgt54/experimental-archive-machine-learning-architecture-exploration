#!/usr/bin/env python3
"""
Manual Cause-Effect Dataset
Mimics dataset content quality with predefined rules:
- ==== means equal (same meaning)
- ------ means cause-effect chain
- ____ means grammar support
"""

# MANUAL CAUSE-EFFECT DATASET
# Based on AI/ML knowledge from the original dataset

CAUSE_EFFECT_DATASET = {
    # CORE AI CONCEPTS
    "artificial": {
        "equals": ["synthetic", "machine-made", "computer-generated"],
        "causes": ["intelligence", "learning", "reasoning", "automation"],
        "grammar": ["adjective", "noun"]
    },
    
    "intelligence": {
        "equals": ["smartness", "cognition", "reasoning", "understanding"],
        "causes": ["learning", "adaptation", "problem-solving", "decision-making"],
        "grammar": ["noun", "adjective"]
    },
    
    "machine": {
        "equals": ["computer", "system", "device", "automaton"],
        "causes": ["learning", "processing", "automation", "efficiency"],
        "grammar": ["noun", "adjective"]
    },
    
    "learning": {
        "equals": ["training", "education", "adaptation", "improvement"],
        "causes": ["intelligence", "prediction", "classification", "optimization"],
        "grammar": ["noun", "verb", "adjective"]
    },
    
    "neural": {
        "equals": ["brain-like", "biological", "networked", "interconnected"],
        "causes": ["networks", "processing", "recognition", "pattern-matching"],
        "grammar": ["adjective"]
    },
    
    "network": {
        "equals": ["system", "web", "graph", "interconnection"],
        "causes": ["learning", "communication", "processing", "distributed-computing"],
        "grammar": ["noun", "verb"]
    },
    
    "deep": {
        "equals": ["profound", "complex", "multi-layered", "sophisticated"],
        "causes": ["learning", "understanding", "abstraction", "hierarchical-processing"],
        "grammar": ["adjective", "adverb"]
    },
    
    "algorithm": {
        "equals": ["procedure", "method", "technique", "process"],
        "causes": ["learning", "optimization", "prediction", "classification"],
        "grammar": ["noun"]
    },
    
    "data": {
        "equals": ["information", "facts", "records", "observations"],
        "causes": ["learning", "training", "analysis", "insights"],
        "grammar": ["noun", "adjective"]
    },
    
    "model": {
        "equals": ["representation", "simulation", "framework", "structure"],
        "causes": ["prediction", "inference", "generalization", "understanding"],
        "grammar": ["noun", "verb"]
    },
    
    # MACHINE LEARNING METHODS
    "supervised": {
        "equals": ["guided", "labeled", "instructed", "directed"],
        "causes": ["learning", "classification", "regression", "prediction"],
        "grammar": ["adjective"]
    },
    
    "unsupervised": {
        "equals": ["unlabeled", "self-directed", "autonomous", "independent"],
        "causes": ["clustering", "discovery", "pattern-finding", "exploration"],
        "grammar": ["adjective"]
    },
    
    "reinforcement": {
        "equals": ["reward-based", "trial-and-error", "adaptive", "feedback-driven"],
        "causes": ["learning", "optimization", "decision-making", "behavior"],
        "grammar": ["noun", "adjective"]
    },
    
    "classification": {
        "equals": ["categorization", "sorting", "labeling", "grouping"],
        "causes": ["prediction", "organization", "decision-making", "automation"],
        "grammar": ["noun"]
    },
    
    "regression": {
        "equals": ["prediction", "estimation", "forecasting", "modeling"],
        "causes": ["prediction", "analysis", "trend-identification", "optimization"],
        "grammar": ["noun"]
    },
    
    "clustering": {
        "equals": ["grouping", "segmentation", "partitioning", "organization"],
        "causes": ["discovery", "pattern-recognition", "organization", "insights"],
        "grammar": ["noun"]
    },
    
    # NEURAL NETWORK COMPONENTS
    "layer": {
        "equals": ["level", "stratum", "tier", "stage"],
        "causes": ["processing", "transformation", "abstraction", "feature-extraction"],
        "grammar": ["noun"]
    },
    
    "neuron": {
        "equals": ["node", "unit", "cell", "processor"],
        "causes": ["activation", "computation", "signal-processing", "learning"],
        "grammar": ["noun"]
    },
    
    "weight": {
        "equals": ["parameter", "coefficient", "strength", "connection"],
        "causes": ["learning", "adaptation", "optimization", "adjustment"],
        "grammar": ["noun", "verb"]
    },
    
    "activation": {
        "equals": ["firing", "triggering", "stimulation", "response"],
        "causes": ["processing", "computation", "signal-transmission", "learning"],
        "grammar": ["noun"]
    },
    
    "backpropagation": {
        "equals": ["error-backflow", "gradient-descent", "learning-algorithm", "optimization"],
        "causes": ["learning", "weight-updating", "error-correction", "training"],
        "grammar": ["noun"]
    },
    
    # COMPUTER VISION
    "image": {
        "equals": ["picture", "photo", "visual", "representation"],
        "causes": ["recognition", "analysis", "processing", "understanding"],
        "grammar": ["noun"]
    },
    
    "recognition": {
        "equals": ["identification", "detection", "classification", "discrimination"],
        "causes": ["automation", "analysis", "decision-making", "processing"],
        "grammar": ["noun"]
    },
    
    "detection": {
        "equals": ["discovery", "identification", "localization", "finding"],
        "causes": ["analysis", "monitoring", "alerting", "processing"],
        "grammar": ["noun"]
    },
    
    "segmentation": {
        "equals": ["partitioning", "division", "separation", "isolation"],
        "causes": ["analysis", "understanding", "processing", "classification"],
        "grammar": ["noun"]
    },
    
    # NATURAL LANGUAGE PROCESSING
    "language": {
        "equals": ["speech", "communication", "text", "discourse"],
        "causes": ["understanding", "processing", "generation", "analysis"],
        "grammar": ["noun"]
    },
    
    "processing": {
        "equals": ["analysis", "computation", "manipulation", "transformation"],
        "causes": ["understanding", "insights", "decisions", "automation"],
        "grammar": ["noun", "verb"]
    },
    
    "translation": {
        "equals": ["conversion", "transformation", "mapping", "interpretation"],
        "causes": ["communication", "understanding", "accessibility", "globalization"],
        "grammar": ["noun"]
    },
    
    "generation": {
        "equals": ["creation", "production", "synthesis", "formation"],
        "causes": ["content", "creativity", "automation", "efficiency"],
        "grammar": ["noun"]
    },
    
    # APPLICATIONS
    "healthcare": {
        "equals": ["medical", "clinical", "therapeutic", "diagnostic"],
        "causes": ["diagnosis", "treatment", "prevention", "care"],
        "grammar": ["noun", "adjective"]
    },
    
    "diagnosis": {
        "equals": ["identification", "assessment", "evaluation", "analysis"],
        "causes": ["treatment", "prevention", "care", "intervention"],
        "grammar": ["noun"]
    },
    
    "treatment": {
        "equals": ["therapy", "intervention", "care", "remediation"],
        "causes": ["healing", "recovery", "improvement", "cure"],
        "grammar": ["noun"]
    },
    
    "finance": {
        "equals": ["monetary", "economic", "financial", "fiscal"],
        "causes": ["trading", "investment", "risk-management", "optimization"],
        "grammar": ["noun", "adjective"]
    },
    
    "trading": {
        "equals": ["exchange", "commerce", "transaction", "deal"],
        "causes": ["profit", "efficiency", "liquidity", "market-activity"],
        "grammar": ["noun"]
    },
    
    "education": {
        "equals": ["learning", "instruction", "training", "teaching"],
        "causes": ["knowledge", "skills", "development", "growth"],
        "grammar": ["noun"]
    },
    
    "personalization": {
        "equals": ["customization", "adaptation", "individualization", "tailoring"],
        "causes": ["efficiency", "satisfaction", "relevance", "effectiveness"],
        "grammar": ["noun"]
    },
    
    # TECHNICAL CONCEPTS
    "optimization": {
        "equals": ["improvement", "enhancement", "refinement", "tuning"],
        "causes": ["efficiency", "performance", "accuracy", "speed"],
        "grammar": ["noun"]
    },
    
    "efficiency": {
        "equals": ["effectiveness", "productivity", "performance", "optimization"],
        "causes": ["cost-reduction", "speed", "resource-utilization", "profitability"],
        "grammar": ["noun"]
    },
    
    "accuracy": {
        "equals": ["precision", "correctness", "exactness", "reliability"],
        "causes": ["trust", "confidence", "reliability", "effectiveness"],
        "grammar": ["noun"]
    },
    
    "scalability": {
        "equals": ["expandability", "growth-capability", "flexibility", "adaptability"],
        "causes": ["growth", "expansion", "flexibility", "sustainability"],
        "grammar": ["noun"]
    },
    
    "robustness": {
        "equals": ["reliability", "stability", "durability", "resilience"],
        "causes": ["trust", "reliability", "safety", "confidence"],
        "grammar": ["noun"]
    },
    
    # ETHICS AND SAFETY
    "bias": {
        "equals": ["prejudice", "discrimination", "unfairness", "partiality"],
        "causes": ["unfairness", "discrimination", "inequality", "harm"],
        "grammar": ["noun"]
    },
    
    "fairness": {
        "equals": ["equity", "justice", "impartiality", "equality"],
        "causes": ["trust", "acceptance", "equality", "justice"],
        "grammar": ["noun"]
    },
    
    "privacy": {
        "equals": ["confidentiality", "secrecy", "protection", "security"],
        "causes": ["trust", "security", "protection", "confidence"],
        "grammar": ["noun"]
    },
    
    "transparency": {
        "equals": ["clarity", "openness", "visibility", "understandability"],
        "causes": ["trust", "accountability", "understanding", "confidence"],
        "grammar": ["noun"]
    },
    
    "accountability": {
        "equals": ["responsibility", "liability", "answerability", "duty"],
        "causes": ["trust", "reliability", "safety", "responsibility"],
        "grammar": ["noun"]
    }
}

def get_cause_effect_relationships():
    """Get the cause-effect relationships in the specified format"""
    relationships = {}
    
    for word, data in CAUSE_EFFECT_DATASET.items():
        relationships[word] = {
            "equals": data["equals"],  # ==== means equal
            "causes": data["causes"],  # ------ means cause-effect chain
            "grammar": data["grammar"]  # ____ means grammar support
        }
    
    return relationships

def save_cause_effect_dataset(filename="manual_cause_effect_dataset.json"):
    """Save the manual cause-effect dataset"""
    import json
    
    relationships = get_cause_effect_relationships()
    
    with open(filename, 'w') as f:
        json.dump(relationships, f, indent=2)
    
    print(f"💾 Manual cause-effect dataset saved to {filename}")
    return relationships

if __name__ == "__main__":
    # Save the dataset
    relationships = save_cause_effect_dataset()
    
    print(f"\n📊 MANUAL CAUSE-EFFECT DATASET CREATED")
    print(f"Total words: {len(relationships)}")
    
    # Show some examples
    print(f"\n🔥 EXAMPLES:")
    for word in ["artificial", "intelligence", "learning", "neural"]:
        if word in relationships:
            data = relationships[word]
            print(f"  {word}:")
            print(f"    ==== {data['equals'][:2]}")  # equals
            print(f"    ------ {data['causes'][:2]}")  # causes
            print(f"    ____ {data['grammar']}")  # grammar






