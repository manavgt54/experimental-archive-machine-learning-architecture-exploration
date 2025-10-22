from __future__ import annotations

from typing import Generator, Iterable, List, Tuple

# Try to import NLP libraries for enhancement
try:
    import nltk
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


def neural_streaming(matched_words: List[Tuple[str, float]], max_tokens: int = 24) -> str:
	if not matched_words:
		return "I do not have enough context to answer."
	ordered = sorted(matched_words, key=lambda x: (round(x[1], 4), len(x[0])), reverse=True)
	selected = [w for w, _ in ordered[:max_tokens]]
	fragments = [w.replace("-", " ") for w in selected]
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


def stream_tokens(matched_words: List[Tuple[str, float]], limit: int) -> Generator[str, None, None]:
	ordered = sorted(matched_words, key=lambda x: (round(x[1], 4), len(x[0])), reverse=True)
	count = 0
	for w, _ in ordered:
		if count >= limit:
			break
		yield w.replace("-", " ")
		count += 1


def stream_symbol_hashes(matched_words: List[Tuple[str, float]], hash_dataset: dict[str, str], limit: int) -> Generator[str, None, None]:
	ordered = sorted(matched_words, key=lambda x: (round(x[1], 4), len(x[0])), reverse=True)
	count = 0
	for w, _ in ordered:
		if count >= limit:
			break
		h = hash_dataset.get(w)
		if h and len(h) >= 3:
			yield h
			count += 1


def enhanced_neural_streaming(matched_words: List[Tuple[str, float]], max_tokens: int = 24) -> str:
	"""
	Enhanced neural streaming with NLP improvements.
	Uses the original logic but filters out stop words for better coherence.
	"""
	if not matched_words:
		return "I do not have enough context to answer."
	
	# Filter out stop words if NLTK is available
	if NLTK_AVAILABLE:
		try:
			stop_words = set(stopwords.words('english'))
			# Filter out stop words and very short words
			filtered_words = [(w, score) for w, score in matched_words 
							if w.lower() not in stop_words and len(w) > 2]
			if filtered_words:
				matched_words = filtered_words
		except:
			# Fallback to original if NLTK fails
			pass
	
	# Use the original neural streaming logic
	ordered = sorted(matched_words, key=lambda x: (round(x[1], 4), len(x[0])), reverse=True)
	selected = [w for w, _ in ordered[:max_tokens]]
	fragments = [w.replace("-", " ") for w in selected]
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
