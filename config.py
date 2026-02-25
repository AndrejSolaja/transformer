from pathlib import Path
from typing import Dict, Any

def get_config():
    """
    Returns:
        A static dictionary of model configuration variables for movie synopsis generation.
        Title -> Synopsis generation.
    """
    return {
        # Training parameters
        "batch_size": 8,
        "num_epochs": 50,
        "learning_rate": 1e-4,
        
        # Model architecture
        "context_size": 256,           # Max sequence length
        "model_dimension": 512,        # Embedding dimension
        "number_of_blocks": 6,         # Transformer layers
        "heads": 8,                    # Attention heads
        "feed_forward_dimension": 2048,
        "dropout": 0.1,
        
        # Tokenizer settings
        "min_frequency": 2,
        "vocab_size": 30000,
        
        # Paths
        "model_folder": "weights",
        "model_basename": "movie_synopsis_",
        "preload": "latest",               # Set to "latest" or epoch number to resume
        "tokenizer_file": "tokenizer.json",
        "experiment_name": "runs/movie_synopsis",
        
        # Dataset settings
        "dataset_path": "dataset/movies_plots.csv",
        "max_movies": None,            # None = use all movies
        
        # Misc
        "seed": 561
    }

def get_weights_file_path(config, epoch: str) -> str:
    """Get the saved model weights path for a specific epoch."""
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path(model_folder) / model_filename)

def get_latest_weights(config) -> str:
    """Get the latest saved model weights from a folder."""
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_files = list(Path(model_folder).glob(f"{model_basename}*.pt"))
    
    if len(model_files) == 0:
        return None
    
    model_files.sort()
    return str(model_files[-1])
