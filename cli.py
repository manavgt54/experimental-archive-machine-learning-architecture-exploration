#!/usr/bin/env python3
from __future__ import annotations

import argparse
from typing import List

from hash_wave.answer import build_system, answer_question, stream_answer, stream_sequenced_hashes, stream_sequenced_words, compare_question_answer_hashes, stream_with_memory, get_memory_insights, stream_grammar_enhanced, stream_neural_aware, get_sequential_awareness
from hash_wave.memory import HashMemory
from hash_wave.tokenize import tokenize, question_to_wave
from hash_wave.matching import match_question
from hash_wave.storage import save_question_wave, load_question_wave
from hash_wave.finetune import apply_context_boosts, apply_fine_tuning


def main() -> None:
	parser = argparse.ArgumentParser(description="Hash-Wave + Neural Streaming CLI")
	parser.add_argument("command", choices=[
		"build", "hash", "wave", "match", "answer", "store", "load", "stream", "sequence", "compare", "memory", "insights", "grammar", "neural", "awareness"
	], help="Instruction/command to run")
	parser.add_argument("--question", dest="question", type=str, default="What is AI and how is it used?", help="Input question")
	parser.add_argument("--size", dest="size", type=int, default=500, help="Dataset size")
	parser.add_argument("--path", dest="path", type=str, default=None, help="Custom path to store/load wave JSON")
	parser.add_argument("--symbols", dest="symbols", action="store_true", help="Stream symbol hashes instead of words")
	parser.add_argument("--words", dest="words_mode", action="store_true", help="For 'sequence', output words instead of hashes")
	args = parser.parse_args()

	words, hash_ds = build_system(dataset_size=args.size)
	memory = HashMemory()

	if args.command == "build":
		print(f"Dataset size: {len(words)}")
		print(words[:20])
		return

	if args.command == "hash":
		for w in words[:10]:
			print(w, hash_ds[w])
		return

	if args.command == "wave":
		wave = question_to_wave(args.question, hash_ds)
		print(wave)
		return

	if args.command == "store":
		wave = question_to_wave(args.question, hash_ds)
		save_question_wave(args.question, wave, path=args.path or None)
		print("Stored question wave.")
		return

	if args.command == "load":
		q, w = load_question_wave(path=args.path or None)
		print("Loaded question:", q)
		print("Wave:", w)
		return

	if args.command == "match":
		wave = question_to_wave(args.question, hash_ds)
		tokens: List[str] = tokenize(args.question)
		ranked = match_question(wave, tokens, hash_ds)
		ranked = apply_context_boosts(ranked, tokens)
		ranked = apply_fine_tuning(ranked)
		for idx, (w, s) in enumerate(ranked[:max(3, 4 * len(tokens))], start=1):
			print(f"{idx}. {w:24s}  {s:.3f}")
		return

	if args.command == "answer":
		ans, wave, top = answer_question(args.question, words, hash_ds)
		print("=== Question ===")
		print(args.question)
		print("\n=== Wave (single-hash) ===")
		print(wave)
		print("\n=== Top Matches (numbered) ===")
		for idx, (w, s) in enumerate(top, start=1):
			print(f"{idx}. {w:24s}  {s:.3f}")
		print("\n=== Answer ===")
		print(ans)
		return

	if args.command == "stream":
		print("=== Streaming (word or symbol hashes) ===")
		for tok in stream_answer(args.question, words, hash_ds, symbols=args.symbols):
			print(tok)
		return

	if args.command == "sequence":
		if args.words_mode:
			line = stream_with_memory(args.question, words, hash_ds, memory, use_memory=True)
		else:
			line = stream_sequenced_hashes(args.question, words, hash_ds)
		print(line)
		return

	if args.command == "grammar":
		line = stream_grammar_enhanced(args.question, words, hash_ds, memory)
		print("=== Grammar-Enhanced Answer ===")
		print(line)
		return

	if args.command == "neural":
		print("=== Neural Token Streaming ===")
		answer = stream_neural_aware(args.question, words, hash_ds, memory, show_processing=True)
		print(f"\nFinal Answer: {answer}")
		return

	if args.command == "awareness":
		awareness_data = get_sequential_awareness(args.question, words, hash_ds)
		print("=== Sequential Awareness Analysis ===")
		print(f"Question: {args.question}")
		print(f"Question Tokens: {awareness_data['question_tokens']}")
		print(f"Answer Tokens: {awareness_data['answer_tokens']}")
		print(f"\nAwareness Scores:")
		for metric, value in awareness_data['awareness_scores'].items():
			print(f"  {metric}: {value:.4f}")
		print(f"\nSequential Comparisons:")
		for i, comp in enumerate(awareness_data['sequential_comparisons'][:3], 1):
			print(f"  {i}. Q: '{comp['question_token']}' -> Best matches:")
			for j, match in enumerate(comp['best_matches'][:2], 1):
				print(f"     {j}. A: '{match['answer_token']}' (sim: {match['similarity']:.3f}, ctx: {match['context_score']:.3f})")
		return

	if args.command == "compare":
		comparison = compare_question_answer_hashes(args.question, words, hash_ds)
		print("=== Hash Comparison Analysis ===")
		print(f"Question: {args.question}")
		print(f"Answer: {comparison['answer_text']}")
		print(f"\nQuestion Hashes: {comparison['question_hashes']}")
		print(f"Answer Hashes: {comparison['answer_hashes']}")
		print(f"\nSimilarity Metrics:")
		for metric, value in comparison['metrics'].items():
			print(f"  {metric}: {value:.4f}")
		print(f"\nBest Matches:")
		for i, (q_hash, a_hash, score) in enumerate(comparison['best_matches'][:5], 1):
			print(f"  {i}. Q: {q_hash} -> A: {a_hash} (score: {score:.4f})")
		return

	if args.command == "memory":
		stats = memory.get_memory_stats()
		print("=== Hash Memory Stats ===")
		for key, value in stats.items():
			print(f"{key}: {value}")
		print("\n=== Recent Memories ===")
		recent = memory.list_memories(limit=5)
		for i, mem in enumerate(recent, 1):
			print(f"{i}. Q: {mem['question'][:50]}...")
			print(f"   A: {mem['answer_text'][:50]}...")
			print(f"   Similarity: {mem['similarity_metrics']['similarity']:.4f}")
		return

	if args.command == "insights":
		insights = get_memory_insights(args.question, words, hash_ds, memory)
		print("=== Enhanced Memory Insights ===")
		print(f"Question: {insights['question']}")
		print(f"Question Hashes: {insights['question_hashes']}")
		print(f"\nMemory Stats: {insights['memory_stats']}")
		print(f"\nMatch Quality Metrics:")
		quality = insights['match_quality']
		print(f"  Perfect Matches: {quality['total_perfect_matches']}")
		print(f"  Structural Matches: {quality['total_structural_matches']}")
		print(f"  Average Similarity: {quality['avg_similarity']:.4f}")
		print(f"  High Confidence Matches: {quality['high_confidence_matches']}")
		print(f"\nRelevant Memories: {len(insights['relevant_memories'])}")
		for i, rel_mem in enumerate(insights['relevant_memories'][:3], 1):
			print(f"  {i}. Adjusted Similarity: {rel_mem['similarity']:.4f}")
			print(f"     Original Similarity: {rel_mem['original_similarity']:.4f}")
			print(f"     Perfect Matches: {rel_mem.get('perfect_matches', 0)}")
			print(f"     Structural Matches: {rel_mem.get('structural_matches', 0)}")
			print(f"     Match Factor: {rel_mem.get('match_factor', 1.0):.2f}")
			print(f"     Q: {rel_mem['memory']['question'][:50]}...")
			print(f"     A: {rel_mem['memory']['answer_text'][:50]}...")
		return


if __name__ == "__main__":
	main()
