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
    
    print(f"Using model: {model_path}")
    print(f"Movie title: {args.title}")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Rep. penalty: {args.repetition_penalty}")
    print("-" * 50)
    
    try:
        synopsis = generate_from_title(args.title, model_path, args.temperature, args.top_k, args.repetition_penalty)
        print(f"Generated Synopsis:\n{synopsis}")
    except Exception as e:
        print(f"Error generating synopsis: {e}")


if __name__ == "__main__":
    main()
