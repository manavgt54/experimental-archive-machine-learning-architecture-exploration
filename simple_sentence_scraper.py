#!/usr/bin/env python3
"""
SIMPLE SENTENCE SCRAPER
Just scrape every sentence from educational sites and save to file
No fancy processing, just raw sentences
"""

import requests
import re
import json
from typing import List

class SimpleSentenceScraper:
    def __init__(self):
        """Initialize the simple sentence scraper."""
        self.educational_sites = [
            # MIT OpenCourseWare
            "https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/",
            "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/",
            "https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/",
            "https://ocw.mit.edu/courses/6-867-machine-learning-fall-2006/",
            "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/",
            "https://ocw.mit.edu/courses/8-282j-introduction-to-astronomy-spring-2006/",
            "https://ocw.mit.edu/courses/8-901-astrophysics-i-spring-2006/",
            
            # Khan Academy
            "https://www.khanacademy.org/computing/computer-programming",
            "https://www.khanacademy.org/science/cosmology-and-astronomy",
            
            # Other Educational Sites
            "https://www.codecademy.com/learn/introduction-to-javascript",
            "https://www.coursera.org/learn/machine-learning",
            "https://www.edx.org/course/introduction-to-artificial-intelligence-ai",
            "https://www.grammarly.com/blog/",
            "https://www.grammar-monster.com/",
            "https://www.englishclub.com/grammar/",
            "https://owl.purdue.edu/owl/general_writing/grammar/",
            "https://www.merriam-webster.com/",
            "https://www.dictionary.com/",
            "https://www.vocabulary.com/",
            "https://www.bbc.co.uk/learningenglish/"
        ]
        
        self.all_sentences = []
    
    def scrape_sentences_from_url(self, url: str) -> List[str]:
        """Scrape all sentences from a URL."""
        try:
            print(f"📡 Scraping: {url}")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # Get raw HTML
            html_content = response.text
            
            # Remove script and style elements
            html_content = re.sub(r'<script[^>]*>.*?</script>', '', html_content, flags=re.DOTALL | re.IGNORECASE)
            html_content = re.sub(r'<style[^>]*>.*?</style>', '', html_content, flags=re.DOTALL | re.IGNORECASE)
            
            # Remove HTML tags
            text_content = re.sub(r'<[^>]+>', ' ', html_content)
            
            # Clean up whitespace
            text_content = re.sub(r'\s+', ' ', text_content)
            text_content = text_content.strip()
            
            # Split into sentences
            sentences = re.split(r'[.!?]+', text_content)
            
            # Clean and filter sentences
            clean_sentences = []
            for sentence in sentences:
                sentence = sentence.strip()
                # Keep sentences that are reasonable length and contain actual content
                if (len(sentence) > 10 and 
                    len(sentence) < 500 and 
                    not sentence.isdigit() and
                    not sentence.startswith('http') and
                    len(sentence.split()) > 3):
                    clean_sentences.append(sentence)
            
            print(f"   ✅ Extracted {len(clean_sentences)} sentences")
            return clean_sentences
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            return []
    
    def scrape_all_sites(self):
        """Scrape all educational sites."""
        print("🚀 SCRAPING ALL EDUCATIONAL SITES FOR SENTENCES")
        print("=" * 60)
        
        total_sentences = 0
        
        for i, url in enumerate(self.educational_sites, 1):
            print(f"\n📋 Site {i}/{len(self.educational_sites)}")
            sentences = self.scrape_sentences_from_url(url)
            self.all_sentences.extend(sentences)
            total_sentences += len(sentences)
            
            # Be respectful - add delay
            import time
            time.sleep(2)
        
        print(f"\n📊 TOTAL SENTENCES COLLECTED: {total_sentences}")
        
        # Save all sentences to file
        self.save_sentences()
    
    def save_sentences(self):
        """Save all sentences to a simple text file."""
        print(f"\n💾 SAVING {len(self.all_sentences)} SENTENCES TO FILE")
        
        # Save as simple text file
        with open('all_educational_sentences.txt', 'w', encoding='utf-8') as f:
            for i, sentence in enumerate(self.all_sentences, 1):
                f.write(f"{i:4d}. {sentence}\n")
        
        # Also save as JSON for structure
        sentences_data = {
            "metadata": {
                "total_sentences": len(self.all_sentences),
                "source": "educational_sites_scraping",
                "sites_scraped": len(self.educational_sites)
            },
            "sentences": self.all_sentences
        }
        
        with open('all_educational_sentences.json', 'w', encoding='utf-8') as f:
            json.dump(sentences_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved to:")
        print(f"   📄 all_educational_sentences.txt")
        print(f"   📄 all_educational_sentences.json")
        
        # Show sample sentences
        print(f"\n📝 SAMPLE SENTENCES:")
        for i, sentence in enumerate(self.all_sentences[:10], 1):
            print(f"{i:2d}. {sentence[:100]}...")

def test_simple_scraper():
    """Test the simple sentence scraper."""
    scraper = SimpleSentenceScraper()
    scraper.scrape_all_sites()

if __name__ == "__main__":
    test_simple_scraper()





