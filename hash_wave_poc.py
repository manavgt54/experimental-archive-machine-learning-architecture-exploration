#!/usr/bin/env python3
"""
Minimal hash-wave + neural streaming prototype

- Builds a 500-word AI-related dataset
- Deterministic hashing to a symbol pattern per word
- Converts questions to a wave of hashes
- Matches relevant words via exact and fuzzy logic
- Optional fine-tuning boosts between related terms
- Streams an answer by ordering/weighting matched concepts
- Prints intermediate outputs for a sample question

Python 3, no external deps.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

# -----------------------------
# 1) Dataset Creation (500 unique words/phrases)
# -----------------------------

BASE_AI_TERMS: List[str] = [
	# Core AI
	"ai", "artificial", "intelligence", "agent", "autonomy", "reasoning", "knowledge",
	"symbolic", "subsymbolic", "heuristic", "planning", "search", "inference", "logic",
	"bayesian", "probability", "uncertainty", "decision", "utility", "reward",
	# Machine Learning
	"machine", "learning", "supervised", "unsupervised", "reinforcement", "semi-supervised",
	"self-supervised", "generalization", "overfitting", "underfitting", "regularization",
	"optimization", "gradient", "descent", "loss", "objective", "feature", "representation",
	"embedding", "classifier", "regression", "clustering", "dimensionality", "reduction",
	"pca", "svm", "knn", "naive", "bayes", "random", "forest", "xgboost", "lightgbm",
	# Deep Learning
	"neural", "network", "deep", "layer", "activation", "relu", "sigmoid", "tanh",
	"dropout", "batch", "normalization", "convolution", "cnn", "rnn", "lstm", "gru",
	"transformer", "attention", "self-attention", "positional", "encoding", "token",
	"embedding", "encoder", "decoder", "pretraining", "fine-tuning", "backpropagation",
	"weights", "bias", "parameters", "forward", "backward", "residual", "skip", "heads",
	# Data & Training
	"dataset", "augmentation", "preprocessing", "normalization", "standardization", "scaling",
	"label", "annotation", "sampling", "mini-batch", "epoch", "iteration", "learning-rate",
	"scheduler", "optimizer", "adam", "sgd", "momentum", "weight-decay", "early-stopping",
	# NLP
	"nlp", "language", "tokenization", "subword", "byte-pair", "bpe", "sentencepiece",
	"lemmatization", "stemming", "pos", "ner", "parsing", "syntax", "semantics",
	"translation", "summarization", "qa", "dialogue", "retrieval", "rag", "prompt",
	"alignment", "safety", "toxicity", "bias", "fairness",
	# Vision
	"vision", "image", "object", "detection", "segmentation", "recognition", "resnet",
	"inception", "vit", "yolo", "detr",
	# Speech / Audio
	"speech", "audio", "asr", "tts", "spectrogram", "mel", "wav2vec",
	# Robotics
	"robotics", "control", "kinematics", "dynamics", "manipulation", "navigation",
	"localization", "slam", "perception", "planner",
	# Reasoning & Tools
	"tool", "toolformer", "chain-of-thought", "reasoners", "planning", "graphs",
	"knowledge-graph", "symbol-grounding", "program-synthesis",
	# Systems
	"inference-engine", "runtime", "latency", "throughput", "scalability", "serving",
	"quantization", "pruning", "distillation", "compilation", "kernel", "accelerator",
	"gpu", "tpu", "cpu", "memory", "bandwidth",
	# MLOps
	"mlops", "deployment", "monitoring", "observability", "drift", "data-quality",
	"feature-store", "pipeline", "orchestration", "evaluation", "benchmark",
	# Ethics & Governance
	"privacy", "security", "governance", "policy", "compliance", "auditability",
	"explainability", "interpretability", "transparency",
	# Math
	"linear", "algebra", "matrix", "vector", "tensor", "calculus", "derivative",
	"gradient", "integral", "statistics", "entropy", "information", "theory",
	# LLMs
	"llm", "large", "models", "pretraining", "instruction", "alignment", "rlhf",
	"sft", "preference", "reward-modeling", "inference-time", "speculative", "decoding",
	"beam-search", "top-k", "top-p", "temperature",
]

# Ensure uniqueness and lowercase
seed_terms: List[str] = []
for term in BASE_AI_TERMS:
	lt = term.strip().lower()
	if lt and lt not in seed_terms:
		seed_terms.append(lt)

# Expand to reach 500 unique tokens by composing variants
random.seed(42)
SUFFIXES = [
	"theory", "method", "system", "module", "metric", "process", "pipeline", "stack",
	"interface", "engine", "optimizer", "objective", "layer", "kernel", "graph", "vector",
	"tensor", "embedding", "encoder", "decoder", "routing", "adapter", "head", "token",
	"stream", "cache", "index", "retriever", "planner", "controller", "critic", "actor",
	"policy", "reward", "dataset", "sampler", "augment", "regularizer", "monitor", "probe",
]

PREFIXES = [
	"neural", "probabilistic", "differentiable", "symbolic", "hybrid", "sparse", "dense",
	"hierarchical", "causal", "temporal", "spatial", "graph", "multi-modal", "robust",
	"adaptive", "online", "offline", "distributed", "scalable", "interpretable",
]

ai_dataset: List[str] = list(seed_terms)

# Add composed terms until we reach 500 unique entries
while len(ai_dataset) < 500:
	base = random.choice(seed_terms)
	choice = random.random()
	if choice < 0.33:
		candidate = f"{base}-{random.choice(SUFFIXES)}"
	elif choice < 0.66:
		candidate = f"{random.choice(PREFIXES)}-{base}"
	else:
		candidate = f"{random.choice(PREFIXES)}-{base}-{random.choice(SUFFIXES)}"
	if candidate not in ai_dataset:
		ai_dataset.append(candidate)

# -----------------------------
# 2) Hash-Wave Mapping
# -----------------------------

# Map 16 hex chars to a compact 16-symbol alphabet
HEX_TO_SYMBOL = {
	"0": "!", "1": "@", "2": "#", "3": "$", "4": "%", "5": "^", "6": "&", "7": "*",
	"8": "(", "9": ")", "a": "-", "b": "_", "c": "+", "d": "=", "e": "[", "f": "]",
}

SYMBOLS = list(HEX_TO_SYMBOL.values())


def word_to_hash(word: str, length: int = 16) -> str:
	"""Deterministically convert a word to a symbol-pattern hash of fixed length."""
	w = word.strip().lower()
	digest = hashlib.sha1(w.encode("utf-8")).hexdigest()  # 40 hex chars
	# Map hex to symbols and trim
	mapped = "".join(HEX_TO_SYMBOL[h] for h in digest)
	return mapped[:length]


# Build hash dataset
hash_dataset: Dict[str, str] = {w: word_to_hash(w) for w in ai_dataset}

# Invert index for convenience
hash_to_word: Dict[str, str] = {v: k for k, v in hash_dataset.items()}

# -----------------------------
# 3) Question Processing
# -----------------------------

WORD_RE = re.compile(r"[a-zA-Z0-9_\-]+")


def tokenize(text: str) -> List[str]:
	return [t.lower() for t in WORD_RE.findall(text)]


def question_to_wave(question: str) -> List[str]:
	"""Convert question into a sequence of hashes (wave). Unknown tokens get placeholder hashes."""
	tokens = tokenize(question)
	wave: List[str] = []
	for tok in tokens:
		if tok in hash_dataset:
			wave.append(hash_dataset[tok])
		else:
			# Use deterministic placeholder to keep structure without polluting dataset
			wave.append("~" + word_to_hash(tok, length=12))
	return wave

# -----------------------------
# 4) Matching Algorithm (exact + fuzzy/partial)
# -----------------------------

def string_similarity(a: str, b: str) -> float:
	return SequenceMatcher(None, a, b).ratio()


def match_question(question_wave: List[str], question_tokens: List[str],
				  hash_dataset: Dict[str, str]) -> List[Tuple[str, float]]:
	"""
	Score dataset words by relevance to the question using:
	- Exact hash hits
	- Token lexical similarity (for unknowns)
	- Substring/partial similarity
	Returns list of (word, score) sorted by descending score.
	"""
	scores: Dict[str, float] = defaultdict(float)

	# Precompute reverse map from hash to words for exact hits
	reverse: Dict[str, str] = {v: k for k, v in hash_dataset.items()}

	# 1) Exact hash matches
	for h in question_wave:
		if h.startswith("~"):
			continue
		word = reverse.get(h)
		if word:
			scores[word] += 1.0

	# 2) Fuzzy matches for tokens not in dataset
	unknown_tokens = [t for t, h in zip(question_tokens, question_wave) if h.startswith("~")]
	if unknown_tokens:
		for utok in unknown_tokens:
			# Compare against a small candidate sample for speed (but we only have 500 anyway)
			for w in ai_dataset:
				sim = 0.0
				# direct lexical similarity
				sim = max(sim, string_similarity(utok, w))
				# partial containment boost
				if utok in w or w in utok:
					sim = max(sim, 0.66)
				if sim > 0.5:
					scores[w] += sim * 0.6  # weight fuzzy lower than exact

	# 3) Partial hash similarity between unknown placeholder hashes and dataset hashes
	# (very light heuristic: shared symbol prefix)
	for h in question_wave:
		if not h.startswith("~"):
			continue
		for w, wh in hash_dataset.items():
			shared_prefix = 0
			for ca, cb in zip(h[1:], wh):  # skip '~'
				if ca == cb:
					shared_prefix += 1
				else:
					break
			if shared_prefix >= 4:
				scores[w] += 0.3 + 0.05 * (shared_prefix - 4)

	# Sort by score
	ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
	return ranked

# -----------------------------
# 5) Optional Fine-Tuning Layer
# -----------------------------

FINE_TUNE: Dict[Tuple[str, str], float] = {
	("neural", "network"): 0.9,
	("learning", "model"): 0.7,
	("transformer", "attention"): 0.85,
	("reinforcement", "policy"): 0.75,
	("privacy", "security"): 0.6,
	("inference", "latency"): 0.5,
	("dataset", "augmentation"): 0.55,
	("alignment", "safety"): 0.65,
}


def apply_fine_tuning(ranked: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
	if not ranked:
		return ranked
	score_map = dict(ranked)
	for (src, tgt), boost in FINE_TUNE.items():
		if src in score_map:
			# Boost target proportionally but keep bounded
			score_map[tgt] = score_map.get(tgt, 0.0) + boost * (0.5 + 0.5 * min(1.0, score_map[src]))
	return sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)

# -----------------------------
# 6) Neural Streaming Output
# -----------------------------

def neural_streaming(matched_words: List[Tuple[str, float]], max_tokens: int = 24) -> str:
	"""
	Simulate streaming by selecting high-scoring words, preserving some question order influence.
	"""
	if not matched_words:
		return "I do not have enough context to answer."

	# Order by score with slight tie-break by word length (just to diversify)
	ordered = sorted(matched_words, key=lambda x: (round(x[1], 4), len(x[0])), reverse=True)
	selected = [w for w, _ in ordered[:max_tokens]]

	# Simple phrasing template
	fragments: List[str] = []
	for w in selected:
		# Make it a bit more natural for hyphenated tokens
		fragments.append(w.replace("-", " "))

	# Create a few sentences out of fragments
	mid = max(4, len(fragments) // 3)
	end = max(8, 2 * len(fragments) // 3)
	sent_parts = [
		" ".join(fragments[:mid]).strip(),
		" ".join(fragments[mid:end]).strip(),
		" ".join(fragments[end:]).strip(),
	]
	sentences = [p for p in sent_parts if p]
	if not sentences:
		return " ".join(fragments)
	return ". ".join(s.capitalize() for s in sentences) + "."

# -----------------------------
# 7) Orchestration
# -----------------------------

def answer_question(question: str) -> Tuple[str, List[str], List[Tuple[str, float]]]:
	# Build wave
	wave = question_to_wave(question)
	# Tokens for fuzzy matching context
	tokens = tokenize(question)
	# Match
	ranked = match_question(wave, tokens, hash_dataset)
	# Fine-tune
	ranked_ft = apply_fine_tuning(ranked)
	# Stream
	answer = neural_streaming(ranked_ft)
	return answer, wave, ranked_ft[:20]


# -----------------------------
# 8) Sample Run
# -----------------------------
if __name__ == "__main__":
	question = "What is AI and how is it used?"
	answer, wave, top_matches = answer_question(question)

	print("=== Dataset Summary ===")
	print(f"Dataset size: {len(ai_dataset)} unique tokens")
	print(f"Examples: {ai_dataset[:10]}")
	print()

	print("=== Input Question ===")
	print(question)
	print()

	print("=== Question Hash-Wave (first 12 hashes) ===")
	print(wave[:12])
	print()

	print("=== Top Matched Words (word, score) ===")
	for w, s in top_matches:
		print(f"{w:24s}  {s:.3f}")
	print()

	print("=== Neural Streaming Answer ===")
	print(answer)

























