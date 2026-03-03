"""
Script to generate movie synopses from titles.

Usage:
    python generate.py --title "The Last Starfighter Returns"
    python generate.py --title "Cosmic Adventures" --model weights/movie_synopsis_10.pt
    python generate.py --title "Space Wars" --temperature 1.0 --top_k 100
"""

import argparse
from train import generate_from_title
from config import get_latest_weights, get_config
import torch

# For metrics
from torchmetrics.text.wer import WordErrorRate
from torchmetrics.text.cer import CharErrorRate
import csv
import os


def main():
    parser = argparse.ArgumentParser(description="Generate movie synopsis from title")
    parser.add_argument(
        "--title", 
        type=str, 
        required=True, 
        help="Movie title to generate synopsis for"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default=None, 
        help="Model checkpoint path (default: latest)"
    )
    parser.add_argument(
        "--temperature", 
        type=float, 
        default=1.1, 
        help="Sampling temperature: higher=more random, lower=more focused (default: 0.8)"
    )
    parser.add_argument(
        "--top_k", 
        type=int, 
        default=50, 
        help="Only sample from top k tokens (default: 50, 0=greedy)"
    )
    parser.add_argument(
        "--repetition_penalty", 
        type=float, 
        default=1.2, 
        help="Penalty for repeating tokens (default: 1.2, 1.0=no penalty, higher=less repetition)"
    )

    parser.add_argument(
        "--batch_compare",
        action="store_true",
        help="If set, run metrics for all titles in dataset/movies_plots.csv. Ignores --title."
    )

    args = parser.parse_args()
    
    config = get_config()
    
    if args.model:
        model_path = args.model
    else:
        model_path = get_latest_weights(config)
    
    if model_path is None:
        print("No trained model found. Please train the model first with:")
        print("  python train.py")
        return

    if args.batch_compare:
        # Batch mode: compare all titles in dataset/movies_plots.csv
        dataset_path = os.path.join(os.path.dirname(__file__), "dataset", "movies_plots.csv")
        if not os.path.exists(dataset_path):
            print(f"Dataset not found: {dataset_path}")
            return
        print(f"Using model: {model_path}")
        print(f"Evaluating all titles in {dataset_path}")
        wer_metric = WordErrorRate()
        cer_metric = CharErrorRate()
        wers, cers, cosine_similarities = [], [], []
        n = 0
        with open(dataset_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = row.get("Title", "").strip()
                reference = row.get("PlotSummary", "").strip()
                if not title or not reference or len(reference) < 50:
                    continue
                try:
                    generated = generate_from_title(title, model_path, args.temperature, args.top_k, repetition_penalty=args.repetition_penalty)
                except Exception as e:
                    print(f"Error generating for '{title}': {e}")
                    continue

                # Metrics expect lists of strings
                wer = wer_metric([generated], [reference])
                cer = cer_metric([generated], [reference])

                # Updated cosine similarity calculation using masking
                def compute_cosine_similarity(text1, text2):
                    # Convert texts to tensors
                    vec1 = torch.tensor([ord(c) for c in text1], dtype=torch.float32)
                    vec2 = torch.tensor([ord(c) for c in text2], dtype=torch.float32)

                    # Create masks for valid elements
                    len1, len2 = len(vec1), len(vec2)
                    max_len = max(len1, len2)
                    mask1 = torch.cat([torch.ones(len1), torch.zeros(max_len - len1)])
                    mask2 = torch.cat([torch.ones(len2), torch.zeros(max_len - len2)])

                    # Pad vectors to the same length
                    vec1 = torch.cat([vec1, torch.zeros(max_len - len1)])
                    vec2 = torch.cat([vec2, torch.zeros(max_len - len2)])

                    # Apply masks
                    vec1 *= mask1
                    vec2 *= mask2

                    # Compute cosine similarity
                    dot_product = torch.dot(vec1, vec2)
                    norm1 = torch.norm(vec1)
                    norm2 = torch.norm(vec2)
                    return (dot_product / (norm1 * norm2)).item()

                cosine_sim = compute_cosine_similarity(generated, reference)

                wers.append(wer.item())
                cers.append(cer.item())
                cosine_similarities.append(cosine_sim)

                n += 1
                print("-"*40)
                print(f"Title: {title}")
                print(f"Reference: {reference[:120]}...")
                print(f"Generated: {generated[:120]}...")
                print(f"WER: {wer:.4f} | CER: {cer:.4f} | Cosine Similarity: {cosine_sim:.4f}")
                if n >= 100:
                    print("(Stopping after 100 for demo. Remove this limit for full dataset.)")
                    break
        if wers:
            print("="*40)
            print(f"Avg WER: {sum(wers)/len(wers):.4f} | Avg CER: {sum(cers)/len(cers):.4f} | Avg Cosine Similarity: {sum(cosine_similarities)/len(cosine_similarities):.4f}")
            print("="*40)
        else:
            print("No valid samples found for evaluation.")
        return
    # Single title mode
    print(f"Using model: {model_path}")
    print(f"Movie title: {args.title}")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Rep. penalty: {args.repetition_penalty}")
    print("-" * 50)
    try:
        synopsis = generate_from_title(args.title, model_path, args.temperature, args.top_k, repetition_penalty=args.repetition_penalty)
        print(f"Generated Synopsis:\n{synopsis}")
    except Exception as e:
        print(f"Error generating synopsis: {e}")


if __name__ == "__main__":
    main()
