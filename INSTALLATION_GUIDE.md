# Installation Guide for Enhanced Hash-Wave Neural Intelligence System

## 🚀 Quick Start

### **Option 1: Automated Installation (Recommended)**
```bash
python setup_enhanced_system.py
```

### **Option 2: Manual Installation**
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## 📋 System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **Memory**: 4GB RAM minimum (8GB recommended)
- **Storage**: 2GB free space for models and libraries

## 📦 Required Libraries

### **Core Libraries**
- `nltk>=3.8.1` - Natural Language Toolkit
- `spacy>=3.7.0` - Industrial-strength NLP
- `sentence-transformers>=2.2.2` - Semantic similarity
- `scikit-learn>=1.3.0` - Machine learning
- `numpy>=1.24.0` - Numerical computations

### **Additional Libraries**
- `torch>=2.0.0` - PyTorch framework
- `transformers>=4.30.0` - Hugging Face transformers
- `textblob>=0.17.1` - Simple NLP operations
- `pandas>=2.0.0` - Data manipulation
- `matplotlib>=3.7.0` - Plotting
- `seaborn>=0.12.0` - Statistical visualization

## 🔧 Installation Steps

### **Step 1: Clone or Download**
Ensure you have all the files in your project directory.

### **Step 2: Install Python Libraries**
```bash
pip install -r requirements.txt
```

### **Step 3: Download spaCy Models**
```bash
python -m spacy download en_core_web_sm
```

If the above fails, try:
```bash
python -m spacy download en_core_web_md
```

### **Step 4: Download NLTK Data**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('vader_lexicon')"
```

### **Step 5: Test Installation**
```bash
python demo_enhanced_system.py
```

## 🎯 Usage Options

### **Enhanced System (with all libraries)**
```bash
python enhanced_cli.py
```

### **Basic System (without advanced libraries)**
```bash
python transformer_cli.py
```

### **Demonstration**
```bash
python demo_enhanced_system.py
```

## 🔍 Troubleshooting

### **Common Issues**

#### **1. Import Errors**
```
ModuleNotFoundError: No module named 'nltk'
```
**Solution**: Install missing libraries
```bash
pip install nltk spacy sentence-transformers scikit-learn
```

#### **2. spaCy Model Not Found**
```
OSError: [E050] Can't find model 'en_core_web_sm'
```
**Solution**: Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

#### **3. NLTK Data Missing**
```
LookupError: Resource 'punkt' not found
```
**Solution**: Download NLTK data
```bash
python -c "import nltk; nltk.download('punkt')"
```

#### **4. Memory Issues**
```
RuntimeError: CUDA out of memory
```
**Solution**: Use CPU-only models or reduce batch size

#### **5. Slow Performance**
**Solution**: 
- Use smaller models
- Enable GPU if available
- Reduce dataset size

### **Performance Optimization**

#### **For Better Performance**
```bash
# Install GPU version of PyTorch (if you have CUDA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Use smaller sentence transformer model
# Edit hash_wave/advanced_nlp.py and change:
# self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
# to:
# self.sentence_model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
```

#### **For Minimal Installation**
```bash
# Install only essential libraries
pip install nltk spacy scikit-learn numpy
python -m spacy download en_core_web_sm
```

## 📊 Capability Matrix

| Library | Feature | Required | Optional |
|---------|---------|----------|----------|
| NLTK | Tokenization, POS tagging | ✓ | |
| spaCy | Named entity recognition | ✓ | |
| Sentence Transformers | Semantic similarity | | ✓ |
| Scikit-learn | TF-IDF, clustering | | ✓ |
| NumPy | Numerical operations | ✓ | |
| PyTorch | Deep learning | | ✓ |

## 🎉 Verification

### **Test Enhanced System**
```bash
python enhanced_cli.py
> capabilities
> ask What is artificial intelligence?
```

### **Expected Output**
```
✓ NLTK: ✓
✓ spaCy: ✓  
✓ Sentence Transformers: ✓
✓ Scikit-learn: ✓
```

### **Test Basic System**
```bash
python transformer_cli.py
> ask What is artificial intelligence?
```

## 📝 Notes

- **First Run**: May take longer due to model downloads
- **Internet Required**: For downloading models and data
- **Storage**: Models require ~1GB of disk space
- **Memory**: 4GB RAM minimum for full functionality
- **Fallback**: System works without advanced libraries

## 🆘 Support

If you encounter issues:

1. **Check Python version**: `python --version` (should be 3.8+)
2. **Update pip**: `pip install --upgrade pip`
3. **Clear cache**: `pip cache purge`
4. **Reinstall**: `pip uninstall -r requirements.txt && pip install -r requirements.txt`

## 🎯 Next Steps

After successful installation:

1. **Run the enhanced CLI**: `python enhanced_cli.py`
2. **Try example questions**: `ask What is AI?`
3. **Explore capabilities**: `capabilities`
4. **Compare systems**: `compare What is machine learning?`
5. **Analyze questions**: `analyze How do neural networks work?`

The enhanced system is now ready to provide significantly improved answers with advanced NLP capabilities!




