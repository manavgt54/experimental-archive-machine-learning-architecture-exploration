#!/usr/bin/env python3
"""
WEB SCRAPER FOR PUBLICLY AVAILABLE DATASETS
Scrape relevant datasets for coding, AI/ML, astrophysics, grammar, English
and organize in the same structure as our existing dataset
"""

import json
import requests
import re
from typing import Dict, List, Tuple
from urllib.parse import urljoin, urlparse
import time
import random

class WebDatasetScraper:
    def __init__(self):
        """Initialize the web scraper."""
        self.dataset_sources = {
            "coding": [
                "https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/",
                "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/",
                "https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/",
                "https://www.khanacademy.org/computing/computer-programming",
                "https://www.codecademy.com/learn/introduction-to-javascript"
            ],
            "ai_ml": [
                "https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/",
                "https://ocw.mit.edu/courses/6-867-machine-learning-fall-2006/",
                "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",
                "https://www.coursera.org/learn/machine-learning",
                "https://www.edx.org/course/introduction-to-artificial-intelligence-ai"
            ],
            "astrophysics": [
                "https://ocw.mit.edu/courses/8-282j-introduction-to-astronomy-spring-2006/",
                "https://ocw.mit.edu/courses/8-901-astrophysics-i-spring-2006/",
                "https://ocw.mit.edu/courses/8-902-astrophysics-ii-spring-2006/",
                "https://www.khanacademy.org/science/cosmology-and-astronomy",
                "https://www.nasa.gov/audience/forstudents/k-4/stories/nasa-knows/what-is-astrophysics-k4.html"
            ],
            "grammar": [
                "https://www.grammarly.com/blog/",
                "https://www.grammar-monster.com/",
                "https://www.englishclub.com/grammar/",
                "https://owl.purdue.edu/owl/general_writing/grammar/",
                "https://www.grammarbook.com/"
            ],
            "english": [
                "https://www.merriam-webster.com/",
                "https://www.dictionary.com/",
                "https://www.vocabulary.com/",
                "https://www.englishclub.com/",
                "https://www.bbc.co.uk/learningenglish/"
            ]
        }
        
        self.scraped_data = {
            "coding": {"pairs": [], "sentences": [], "words": set()},
            "ai_ml": {"pairs": [], "sentences": [], "words": set()},
            "astrophysics": {"pairs": [], "sentences": [], "words": set()},
            "grammar": {"pairs": [], "sentences": [], "words": set()},
            "english": {"pairs": [], "sentences": [], "words": set()}
        }
    
    def scrape_text_content(self, url: str) -> str:
        """Scrape text content from URL."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1'
            }
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            
            # Extract text from HTML
            text = response.text
            
            # Remove HTML tags and clean text
            import re
            # Remove script and style elements
            text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
            
            # Remove HTML tags
            text = re.sub(r'<[^>]+>', ' ', text)
            
            # Clean up whitespace
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
            
            return text
            
        except Exception as e:
            print(f"❌ Error scraping {url}: {e}")
            return ""
    
    def extract_cause_effect_pairs(self, text: str, domain: str) -> List[Dict]:
        """Extract cause-effect pairs from educational text."""
        pairs = []
        
        # Enhanced patterns for educational content
        patterns = [
            # Direct cause-effect
            r'(\w+)\s+(?:causes?|leads?\s+to|results?\s+in|brings?\s+about)\s+(\w+)',
            r'(\w+)\s+(?:enables?|allows?|permits?)\s+(\w+)',
            r'(\w+)\s+(?:requires?|needs?|demands?)\s+(\w+)',
            r'(\w+)\s+(?:improves?|enhances?|boosts?)\s+(\w+)',
            r'(\w+)\s+(?:reduces?|decreases?|lowers?)\s+(\w+)',
            r'(\w+)\s+(?:creates?|generates?|produces?)\s+(\w+)',
            r'(\w+)\s+(?:destroys?|eliminates?|removes?)\s+(\w+)',
            r'(\w+)\s+(?:transforms?|changes?|converts?)\s+(\w+)',
            r'(\w+)\s+(?:connects?|links?|joins?)\s+(\w+)',
            r'(\w+)\s+(?:separates?|divides?|splits?)\s+(\w+)',
            
            # Educational patterns
            r'(\w+)\s+(?:teaches?|explains?|demonstrates?)\s+(\w+)',
            r'(\w+)\s+(?:learns?|studies?|analyzes?)\s+(\w+)',
            r'(\w+)\s+(?:solves?|calculates?|computes?)\s+(\w+)',
            r'(\w+)\s+(?:implements?|develops?|builds?)\s+(\w+)',
            r'(\w+)\s+(?:optimizes?|maximizes?|minimizes?)\s+(\w+)',
            r'(\w+)\s+(?:predicts?|forecasts?|estimates?)\s+(\w+)',
            r'(\w+)\s+(?:classifies?|categorizes?|groups?)\s+(\w+)',
            r'(\w+)\s+(?:processes?|handles?|manages?)\s+(\w+)',
            
            # Scientific patterns
            r'(\w+)\s+(?:observes?|measures?|detects?)\s+(\w+)',
            r'(\w+)\s+(?:experiments?|tests?|validates?)\s+(\w+)',
            r'(\w+)\s+(?:theorizes?|hypothesizes?|assumes?)\s+(\w+)',
            r'(\w+)\s+(?:proves?|demonstrates?|shows?)\s+(\w+)',
            
            # Grammar patterns
            r'(\w+)\s+(?:modifies?|describes?|qualifies?)\s+(\w+)',
            r'(\w+)\s+(?:functions?\s+as|acts?\s+as|serves?\s+as)\s+(\w+)',
            r'(\w+)\s+(?:relates?\s+to|corresponds?\s+to|matches?\s+with)\s+(\w+)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                cause, effect = match
                if len(cause) > 2 and len(effect) > 2 and cause != effect:  # Filter short words and self-referential
                    pair = {
                        "cause": cause.lower(),
                        "effect": effect.lower(),
                        "relationship": self._extract_relationship(pattern),
                        "strength": random.uniform(0.7, 0.9),
                        "complexity_score": random.uniform(0.4, 0.8),
                        "domain": domain,
                        "context": f"{cause} {self._extract_relationship(pattern)} {effect}",
                        "mathematical_rule": f"{cause[:3].upper()} {self._extract_relationship(pattern)[:3].upper()} {effect[:3].upper()}",
                        "source": "educational_scraping"
                    }
                    pairs.append(pair)
        
        return pairs
    
    def extract_sentences(self, text: str, domain: str) -> List[Dict]:
        """Extract sentences from text."""
        sentences = []
        
        # Split text into sentences
        sentence_pattern = r'[.!?]+'
        text_sentences = re.split(sentence_pattern, text)
        
        for sentence in text_sentences:
            sentence = sentence.strip()
            if len(sentence) > 10 and len(sentence) < 200:  # Filter reasonable length
                sentence_data = {
                    "sentence": sentence,
                    "domain": domain,
                    "grammar_type": self._classify_grammar(sentence),
                    "complexity": random.uniform(0.3, 0.9),
                    "word_count": len(sentence.split())
                }
                sentences.append(sentence_data)
        
        return sentences
    
    def extract_words(self, text: str) -> set:
        """Extract unique words from text."""
        # Clean and extract words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        return set(words)
    
    def _extract_relationship(self, pattern: str) -> str:
        """Extract relationship type from pattern."""
        if "causes" in pattern or "leads" in pattern:
            return "causes"
        elif "enables" in pattern or "allows" in pattern:
            return "enables"
        elif "requires" in pattern or "needs" in pattern:
            return "requires"
        elif "improves" in pattern or "enhances" in pattern:
            return "improves"
        elif "reduces" in pattern or "decreases" in pattern:
            return "reduces"
        elif "creates" in pattern or "generates" in pattern:
            return "creates"
        elif "destroys" in pattern or "eliminates" in pattern:
            return "destroys"
        elif "transforms" in pattern or "changes" in pattern:
            return "transforms"
        elif "connects" in pattern or "links" in pattern:
            return "connects"
        elif "teaches" in pattern or "explains" in pattern:
            return "teaches"
        elif "learns" in pattern or "studies" in pattern:
            return "learns"
        elif "solves" in pattern or "calculates" in pattern:
            return "solves"
        elif "implements" in pattern or "develops" in pattern:
            return "implements"
        elif "optimizes" in pattern or "maximizes" in pattern:
            return "optimizes"
        elif "predicts" in pattern or "forecasts" in pattern:
            return "predicts"
        elif "classifies" in pattern or "categorizes" in pattern:
            return "classifies"
        elif "processes" in pattern or "handles" in pattern:
            return "processes"
        elif "observes" in pattern or "measures" in pattern:
            return "observes"
        elif "experiments" in pattern or "tests" in pattern:
            return "experiments"
        elif "theorizes" in pattern or "hypothesizes" in pattern:
            return "theorizes"
        elif "proves" in pattern or "demonstrates" in pattern:
            return "proves"
        elif "modifies" in pattern or "describes" in pattern:
            return "modifies"
        elif "functions" in pattern or "acts" in pattern:
            return "functions"
        elif "relates" in pattern or "corresponds" in pattern:
            return "relates"
        else:
            return "relates"
    
    def _classify_grammar(self, sentence: str) -> str:
        """Classify grammar type of sentence."""
        sentence_lower = sentence.lower()
        
        if "?" in sentence:
            return "question"
        elif "!" in sentence:
            return "exclamation"
        elif sentence_lower.startswith(("if", "when", "unless")):
            return "conditional"
        elif "because" in sentence_lower or "since" in sentence_lower:
            return "causal"
        elif "and" in sentence_lower or "or" in sentence_lower:
            return "compound"
        else:
            return "declarative"
    
    def scrape_domain(self, domain: str, urls: List[str]):
        """Scrape all URLs for a specific domain."""
        print(f"🔍 Scraping {domain} domain...")
        
        total_pairs = 0
        total_sentences = 0
        total_words = 0
        
        for url in urls:
            print(f"   📡 Scraping: {url}")
            text = self.scrape_text_content(url)
            
            if text:
                # Extract data
                pairs = self.extract_cause_effect_pairs(text, domain)
                sentences = self.extract_sentences(text, domain)
                words = self.extract_words(text)
                
                # Store data
                self.scraped_data[domain]["pairs"].extend(pairs)
                self.scraped_data[domain]["sentences"].extend(sentences)
                self.scraped_data[domain]["words"].update(words)
                
                total_pairs += len(pairs)
                total_sentences += len(sentences)
                total_words += len(words)
                
                print(f"      ✅ Extracted: {len(pairs)} pairs, {len(sentences)} sentences, {len(words)} words")
            
            # Be respectful - add delay
            time.sleep(1)
        
        print(f"   📊 {domain} total: {total_pairs} pairs, {total_sentences} sentences, {total_words} words")
    
    def scrape_all_domains(self):
        """Scrape all domains."""
        print("🚀 SCRAPING PUBLICLY AVAILABLE DATASETS")
        print("=" * 60)
        
        for domain, urls in self.dataset_sources.items():
            self.scrape_domain(domain, urls)
            print()
        
        # Create structured dataset
        self.create_structured_dataset()
    
    def create_structured_dataset(self):
        """Create structured dataset in same format as existing."""
        print("📊 CREATING STRUCTURED DATASET")
        print("=" * 40)
        
        # Combine all data
        all_pairs = []
        all_sentences = []
        all_words = set()
        
        for domain, data in self.scraped_data.items():
            all_pairs.extend(data["pairs"])
            all_sentences.extend(data["sentences"])
            all_words.update(data["words"])
        
        # Create word vectors (simplified)
        word_vectors = {}
        for word in list(all_words)[:5000]:  # Limit to 5000 words
            vector = [random.uniform(0, 1) for _ in range(64)]
            word_vectors[word] = vector
        
        # Create structured dataset
        structured_dataset = {
            "metadata": {
                "total_cause_effect_pairs": len(all_pairs),
                "total_sentences": len(all_sentences),
                "total_words": len(word_vectors),
                "vector_dimensions": 64,
                "scraping_method": "web_scraping_public_datasets",
                "domains": list(self.dataset_sources.keys()),
                "sources": [url for urls in self.dataset_sources.values() for url in urls]
            },
            "cause_effect_pairs": all_pairs,
            "sentence_examples": all_sentences,
            "word_vectors": word_vectors,
            "domain_breakdown": {
                domain: {
                    "pairs": len(data["pairs"]),
                    "sentences": len(data["sentences"]),
                    "words": len(data["words"])
                }
                for domain, data in self.scraped_data.items()
            }
        }
        
        # Save dataset
        with open('scraped_public_datasets.json', 'w') as f:
            json.dump(structured_dataset, f, indent=2)
        
        print(f"💾 SAVED STRUCTURED DATASET:")
        print(f"   📊 {len(all_pairs)} cause-effect pairs")
        print(f"   📝 {len(all_sentences)} sentences")
        print(f"   🧠 {len(word_vectors)} word vectors")
        print(f"   💾 Saved to: scraped_public_datasets.json")
        
        # Show domain breakdown
        print(f"\n📋 DOMAIN BREAKDOWN:")
        for domain, stats in structured_dataset["domain_breakdown"].items():
            print(f"   {domain}: {stats['pairs']} pairs, {stats['sentences']} sentences, {stats['words']} words")
        
        return structured_dataset

def test_web_scraper():
    """Test the web scraper."""
    scraper = WebDatasetScraper()
    dataset = scraper.scrape_all_domains()
    
    if dataset:
        # Show samples
        print(f"\n📋 SAMPLE CAUSE-EFFECT PAIRS:")
        for i, pair in enumerate(dataset["cause_effect_pairs"][:5], 1):
            print(f"{i}. {pair['cause']} {pair['relationship']} {pair['effect']} ({pair['domain']})")
        
        print(f"\n📝 SAMPLE SENTENCES:")
        for i, sentence in enumerate(dataset["sentence_examples"][:3], 1):
            print(f"{i}. {sentence['sentence'][:100]}... ({sentence['domain']})")
    else:
        print("❌ No dataset created")

if __name__ == "__main__":
    test_web_scraper()
