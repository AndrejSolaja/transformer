"""
Dataset module for Movie Synopsis Generation.
Handles loading movie data and creating PyTorch datasets.
Title -> Synopsis generation from CSV dataset.
"""

import csv
import re
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """
    Clean text by removing excess whitespace.
    
    Args:
        text: Raw text.
    
    Returns:
        Cleaned text with normalized whitespace.
    """
    if not text:
        return ""
    
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Replace multiple spaces with single space
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Replace 3+ newlines with 2 newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    return text.strip()


def load_movie_data(config) -> List[Dict[str, str]]:
    """
    Load movie dataset from CSV file with Title and PlotSummary columns.
    
    Args:
        config: Configuration dictionary.
    
    Returns:
        List of dictionaries with 'title' and 'synopsis' keys.
    """
    dataset_path = Path(config["dataset_path"])
    
    processed = []
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            title = clean_text(row.get("Title", ""))
            synopsis = clean_text(row.get("PlotSummary", ""))
            
            # Skip if title or synopsis is empty/too short
            if not title or not synopsis or len(synopsis) < 50:
                continue
            
            processed.append({
                "title": title,
                "synopsis": synopsis
            })
            
            # Limit movies if specified
            max_movies = config.get("max_movies")
            if max_movies and len(processed) >= max_movies:
                break
    
    print(f"Loaded {len(processed)} movies from {dataset_path}")
    
    return processed


class MovieSynopsisDataset(Dataset):
    """Dataset for movie title to synopsis generation."""
    
    def __init__(self, data: List[Dict], tokenizer, context_size: int):
        """
        Initialize the dataset.
        
        Args:
            data: List of dictionaries with 'title' and 'synopsis' keys.
            tokenizer: HuggingFace tokenizer for encoding text.
            context_size: Maximum sequence length.
        """
        self.data = data
        self.tokenizer = tokenizer
        self.context_size = context_size
        
        # Special token IDs
        self.pad_token_id = tokenizer.token_to_id("[PAD]")
        self.sos_token_id = tokenizer.token_to_id("[SOS]")
        self.eos_token_id = tokenizer.token_to_id("[EOS]")
        self.unk_token_id = tokenizer.token_to_id("[UNK]")
        
        # Create tensors for special tokens
        self.sos_token = torch.tensor([self.sos_token_id], dtype=torch.int64)
        self.eos_token = torch.tensor([self.eos_token_id], dtype=torch.int64)
        self.pad_token = torch.tensor([self.pad_token_id], dtype=torch.int64)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single item from the dataset.
        
        Returns:
            Dictionary with encoder_input, decoder_input, encoder_mask, 
            decoder_mask, label, source_text (title), target_text (synopsis).
        """
        item = self.data[idx]
        title = item["title"]
        synopsis = item["synopsis"]
        
        # Tokenize
        title_tokens = self.tokenizer.encode(title).ids
        synopsis_tokens = self.tokenizer.encode(synopsis).ids
        
        # Truncate if too long
        max_title_tokens = self.context_size - 2  # Reserve space for SOS and EOS
        max_synopsis_tokens = self.context_size - 1  # Reserve space for SOS or EOS
        
        if len(title_tokens) > max_title_tokens:
            title_tokens = title_tokens[:max_title_tokens]
        
        if len(synopsis_tokens) > max_synopsis_tokens:
            synopsis_tokens = synopsis_tokens[:max_synopsis_tokens]
        
        # Calculate padding needed
        enc_num_padding = self.context_size - len(title_tokens) - 2
        dec_num_padding = self.context_size - len(synopsis_tokens) - 1
        
        # Build encoder input: [SOS] + title + [EOS] + [PAD]...
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(title_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token_id] * enc_num_padding, dtype=torch.int64)
        ])
        
        # Build decoder input: [SOS] + synopsis + [PAD]...
        decoder_input = torch.cat([
            self.sos_token,
            torch.tensor(synopsis_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
        ])
        
        # Build label: synopsis + [EOS] + [PAD]...
        label = torch.cat([
            torch.tensor(synopsis_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
        ])
        
        # Ensure correct size
        encoder_input = encoder_input[:self.context_size]
        decoder_input = decoder_input[:self.context_size]
        label = label[:self.context_size]
        
        # Create masks
        encoder_mask = (encoder_input != self.pad_token_id).unsqueeze(0).unsqueeze(0).int()
        decoder_mask = (decoder_input != self.pad_token_id).unsqueeze(0).int() & causal_mask(self.context_size)
        
        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "source_text": title,
            "target_text": synopsis
        }


def causal_mask(size: int) -> torch.Tensor:
    """
    Generate a causal mask for the decoder.
    
    Args:
        size: Size of the square mask.
    
    Returns:
        Lower triangular boolean mask of shape (1, size, size).
    """
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0
