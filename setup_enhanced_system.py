#!/usr/bin/env python3
"""
Setup script for Enhanced Hash-Wave Neural Intelligence System

This script installs the required advanced Python libraries and downloads
necessary models for the enhanced system.

Run this script before using the enhanced CLI to ensure all dependencies
are properly installed.
"""

import subprocess
import sys
import os


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Installing {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {description}")
        print(f"Error: {e.stderr}")
        return False


def install_pip_packages():
    """Install required pip packages."""
    packages = [
        "nltk>=3.8.1",
        "spacy>=3.7.0", 
        "sentence-transformers>=2.2.2",
        "scikit-learn>=1.3.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "transformers>=4.30.0",
        "torch>=2.0.0",
        "textblob>=0.17.1",
        "wordcloud>=1.9.2",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pandas>=2.0.0",
        "networkx>=3.1",
        "gensim>=4.3.0"
    ]
    
    print("Installing Python packages...")
    for package in packages:
        success = run_command(f"pip install {package}", package)
        if not success:
            print(f"Warning: Failed to install {package}")
    
    return True


def download_spacy_models():
    """Download required spaCy models."""
    models = ["en_core_web_sm", "en_core_web_md"]
    
    print("\nDownloading spaCy models...")
    for model in models:
        success = run_command(f"python -m spacy download {model}", f"spaCy model {model}")
        if success:
            print(f"✓ {model} downloaded successfully")
            break  # Only need one model
        else:
            print(f"Warning: Failed to download {model}")
    
    return True


def download_nltk_data():
    """Download required NLTK data."""
    print("\nDownloading NLTK data...")
    
    nltk_data = [
        "punkt",
        "stopwords", 
        "wordnet",
        "averaged_perceptron_tagger",
        "vader_lexicon"
    ]
    
    for data in nltk_data:
        success = run_command(f"python -c \"import nltk; nltk.download('{data}', quiet=True)\"", f"NLTK {data}")
        if not success:
            print(f"Warning: Failed to download NLTK {data}")
    
    return True


def test_imports():
    """Test if all required libraries can be imported."""
    print("\nTesting library imports...")
    
    libraries = [
        ("nltk", "NLTK"),
        ("spacy", "spaCy"),
        ("sentence_transformers", "Sentence Transformers"),
        ("sklearn", "Scikit-learn"),
        ("numpy", "NumPy"),
        ("torch", "PyTorch"),
        ("transformers", "Transformers")
    ]
    
    all_imported = True
    
    for lib, name in libraries:
        try:
            __import__(lib)
            print(f"✓ {name} imported successfully")
        except ImportError as e:
            print(f"✗ Failed to import {name}: {e}")
            all_imported = False
    
    return all_imported


def test_spacy_model():
    """Test if spaCy model is working."""
    print("\nTesting spaCy model...")
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("This is a test sentence.")
        print("✓ spaCy model working correctly")
        return True
    except Exception as e:
        print(f"✗ spaCy model test failed: {e}")
        return False


def test_sentence_transformers():
    """Test if sentence transformers is working."""
    print("\nTesting Sentence Transformers...")
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(["This is a test sentence."])
        print("✓ Sentence Transformers working correctly")
        return True
    except Exception as e:
        print(f"✗ Sentence Transformers test failed: {e}")
        return False


def main():
    """Main setup function."""
    print("ENHANCED HASH-WAVE NEURAL INTELLIGENCE SYSTEM SETUP")
    print("="*60)
    print("This script will install advanced Python libraries for enhanced AI capabilities.")
    print("="*60)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"Python version: {sys.version}")
    
    # Install packages
    print("\n1. Installing Python packages...")
    install_pip_packages()
    
    # Download spaCy models
    print("\n2. Downloading spaCy models...")
    download_spacy_models()
    
    # Download NLTK data
    print("\n3. Downloading NLTK data...")
    download_nltk_data()
    
    # Test imports
    print("\n4. Testing library imports...")
    imports_ok = test_imports()
    
    # Test specific functionality
    print("\n5. Testing specific functionality...")
    spacy_ok = test_spacy_model()
    transformers_ok = test_sentence_transformers()
    
    # Summary
    print("\n" + "="*60)
    print("SETUP SUMMARY")
    print("="*60)
    
    if imports_ok and spacy_ok and transformers_ok:
        print("✓ All libraries installed and working correctly!")
        print("✓ Enhanced system is ready to use")
        print("\nTo start the enhanced CLI, run:")
        print("  python enhanced_cli.py")
    else:
        print("⚠ Some libraries may not be working correctly")
        print("The system will still work with reduced functionality")
        print("\nTo start the enhanced CLI, run:")
        print("  python enhanced_cli.py")
    
    print("\nFor basic functionality without advanced libraries, you can still use:")
    print("  python transformer_cli.py")
    print("  python demo_transformer_traits.py")


if __name__ == "__main__":
    main()




