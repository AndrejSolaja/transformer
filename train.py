"""
Training script for Movie Synopsis Generator.
Trains a Transformer model to generate synopsis from movie names.
"""

# Torch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Local modules
from dataset import load_movie_data, MovieSynopsisDataset, causal_mask
from model import build_transformer
from config import get_weights_file_path, get_latest_weights, get_config

# HuggingFace tokenizers
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# Utils
from pathlib import Path
from tqdm import tqdm
import random


# Set random seeds for reproducibility
config = get_config()
SEED = config.get("seed", 42)
torch.manual_seed(SEED)
random.seed(SEED)


def get_all_texts(data):
    """Yield all texts from dataset for tokenizer training."""
    for item in data:
        yield item["title"]
        yield item["synopsis"]


def get_or_build_tokenizer(config, data):
    """
    Build or load BPE tokenizer from all texts in dataset.
    
    Args:
        config: Configuration dictionary.
        data: List of movie data dictionaries.
    
    Returns:
        Trained tokenizer.
    """
    tokenizer_path = Path(config["tokenizer_file"])
    
    if not tokenizer_path.exists():
        print("Building new BPE tokenizer...")
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
            min_frequency=config.get("min_frequency", 2),
            vocab_size=config.get("vocab_size", 10000)
        )
        tokenizer.train_from_iterator(get_all_texts(data), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        print(f"Tokenizer saved to {tokenizer_path}")
    else:
        print(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    return tokenizer


def get_model(config, vocab_size):
    """
    Build transformer model for synopsis generation.
    
    Args:
        config: Configuration dictionary.
        vocab_size: Size of the vocabulary.
    
    Returns:
        Initialized Transformer model.
    """
    model = build_transformer(
        source_vocab_size=vocab_size,
        target_vocab_size=vocab_size,
        source_context_size=config["context_size"],
        target_context_size=config["context_size"],
        model_dimension=config.get("model_dimension", 256),
        number_of_blocks=config.get("number_of_blocks", 4),
        heads=config.get("heads", 8),
        dropout=config.get("dropout", 0.1),
        feed_forward_dimension=config.get("feed_forward_dimension", 1024)
    )
    return model


def get_dataset(config):
    """
    Load data and create train/val dataloaders.
    
    Args:
        config: Configuration dictionary.
    
    Returns:
        train_dataloader, val_dataloader, tokenizer
    """
    # Load movie data
    print(f"Loading dataset from {config['dataset_path']}...")
    data = load_movie_data(config)
    print(f"Loaded {len(data)} movies")
    
    # Build tokenizer
    tokenizer = get_or_build_tokenizer(config, data)
    
    # Split data (90% train, 10% validation)
    train_size = int(0.9 * len(data))
    train_data = data[:train_size]
    val_data = data[train_size:]
    
    print(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")
    
    # Create datasets
    train_dataset = MovieSynopsisDataset(train_data, tokenizer, config["context_size"])
    val_dataset = MovieSynopsisDataset(val_data, tokenizer, config["context_size"])
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    return train_dataloader, val_dataloader, tokenizer


def generate_synopsis(model, encoder_input, encoder_mask, tokenizer, max_len, device, temperature=0.8, top_k=50, repetition_penalty=1.2):
    """
    Generate synopsis autoregressively with temperature and top-k sampling.
    
    Args:
        model: Trained transformer model.
        encoder_input: Encoded movie name tensor.
        encoder_mask: Encoder attention mask.
        tokenizer: Tokenizer for decoding.
        max_len: Maximum generation length.
        device: Torch device.
        temperature: Sampling temperature (higher = more random, lower = more focused).
        top_k: Only sample from top k tokens (0 = greedy).
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, >1.0 = discourage repeats).
    
    Returns:
        Generated token tensor.
    """
    sos_token_id = tokenizer.token_to_id("[SOS]")
    eos_token_id = tokenizer.token_to_id("[EOS]")
    
    # Encode the movie name
    encoder_output = model.encode(encoder_input, encoder_mask)
    
    # Start with SOS token
    decoder_input = torch.tensor([[sos_token_id]], dtype=torch.int64, device=device)
    
    while decoder_input.size(1) < max_len:
        # Create decoder mask
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(encoder_mask).to(device)
        
        # Decode
        out = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
        
        # Project to get logits
        logits = model.project(out[:, -1])
        
        # Apply repetition penalty - reduce logits for already generated tokens
        if repetition_penalty != 1.0:
            for token_id in decoder_input[0].tolist():
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty
        
        # Apply temperature
        if temperature > 0:
            logits = logits / temperature
            
            # Top-k filtering
            if top_k > 0:
                top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                min_top_k = top_k_values[:, -1].unsqueeze(-1)
                logits = torch.where(logits < min_top_k, torch.full_like(logits, float('-inf')), logits)
            
            # Sample from distribution
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            # Greedy decoding
            _, next_token = torch.max(logits, dim=1)
        
        # Append to decoder input
        decoder_input = torch.cat([
            decoder_input,
            next_token.unsqueeze(0)
        ], dim=1)
        
        # Stop if EOS
        if next_token.item() == eos_token_id:
            break
    
    return decoder_input


def validate(model, val_dataloader, tokenizer, config, device, writer, epoch):
    """
    Run validation and generate sample outputs.
    
    Args:
        model: Transformer model.
        val_dataloader: Validation dataloader.
        tokenizer: Tokenizer.
        config: Configuration.
        device: Torch device.
        writer: TensorBoard writer.
        epoch: Current epoch number.
    """
    model.eval()
    console_width = 80
    
    print("\n" + "=" * console_width)
    print(f"VALIDATION - Epoch {epoch}")
    print("=" * console_width)
    
    with torch.no_grad():
        for i, batch in enumerate(val_dataloader):
            if i >= 3:  # Show 3 examples
                break
            
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            
            # Generate synopsis
            generated = generate_synopsis(
                model, encoder_input, encoder_mask,
                tokenizer, config["context_size"], device
            )
            
            # Decode texts
            source_title = batch["source_text"][0]
            target_synopsis = batch["target_text"][0]
            generated_text = tokenizer.decode(generated.squeeze().tolist())
            
            # Clean up generated text
            generated_text = generated_text.replace("[SOS]", "").replace("[EOS]", "").replace("[PAD]", "").strip()
            
            print("-" * console_width)
            print(f"Title: {source_title}")
            print(f"Target: {target_synopsis[:150]}...")
            print(f"Generated: {generated_text[:150]}...")
    
    print("=" * console_width + "\n")


def train_model(config):
    """
    Main training loop.
    
    Args:
        config: Configuration dictionary.
    """
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create model folder
    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_dataloader, val_dataloader, tokenizer = get_dataset(config)
    
    # Build model
    vocab_size = tokenizer.get_vocab_size()
    model = get_model(config, vocab_size).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Tensorboard
    writer = SummaryWriter(config["experiment_name"])
    
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], eps=1e-9)
    
    pad_token_id = tokenizer.token_to_id("[PAD]")
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_token_id, label_smoothing=0.1).to(device)
    
    # Resume from checkpoint if available
    initial_epoch = 0
    global_step = 0
    
    preload = config.get("preload", None)
    if preload == "latest":
        model_filename = get_latest_weights(config)
    elif preload:
        model_filename = get_weights_file_path(config, preload)
    else:
        model_filename = None
    
    if model_filename and Path(model_filename).exists():
        print(f"Loading model from {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        initial_epoch = state["epoch"] + 1
        global_step = state.get("global_step", 0)
    else:
        print("Starting training from scratch")
    
    # Training loop
    for epoch in range(initial_epoch, config["num_epochs"]):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch:02d}")
        
        epoch_loss = 0
        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)
            
            # Forward pass
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            proj_output = model.project(decoder_output)
            
            # Loss
            loss = loss_fn(proj_output.view(-1, vocab_size), label.view(-1))
            epoch_loss += loss.item()
            
            batch_iterator.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
            # Log to tensorboard
            writer.add_scalar("train/loss", loss.item(), global_step)
            global_step += 1
        
        avg_loss = epoch_loss / len(train_dataloader)
        print(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}")
        writer.add_scalar("train/epoch_loss", avg_loss, epoch)
        
        # Validation
        validate(model, val_dataloader, tokenizer, config, device, writer, epoch)
        
        # Save checkpoint every 5 epochs and at the last epoch
        if epoch % 5 == 0 or epoch == config["num_epochs"] - 1:
            model_filename = get_weights_file_path(config, f"{epoch:02d}")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step
            }, model_filename)
            print(f"Saved checkpoint: {model_filename}")
    
    writer.close()
    print("Training complete!")


def generate_from_title(movie_title: str, model_path: str = None, temperature: float = 0.8, top_k: int = 50, repetition_penalty: float = 1.2) -> str:
    """
    Generate synopsis for a given movie title.
    
    Args:
        movie_title: Title of the movie.
        model_path: Path to model checkpoint (uses latest if None).
        temperature: Sampling temperature (0.8 default, higher = more random).
        top_k: Only sample from top k tokens (50 default).
        repetition_penalty: Penalty for repeating tokens (1.2 default, 1.0 = no penalty).
    
    Returns:
        Generated synopsis string.
    """
    config = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer
    tokenizer_path = Path(config["tokenizer_file"])
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}. Train the model first.")
    
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    
    # Load model
    if model_path is None:
        model_path = get_latest_weights(config)
    
    if model_path is None:
        raise FileNotFoundError("No trained model found. Train the model first.")
    
    model = get_model(config, vocab_size).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    
    # Prepare input
    sos_token_id = tokenizer.token_to_id("[SOS]")
    eos_token_id = tokenizer.token_to_id("[EOS]")
    pad_token_id = tokenizer.token_to_id("[PAD]")
    
    title_tokens = tokenizer.encode(movie_title).ids
    
    # Build encoder input: [SOS] + title + [EOS] + [PAD]...
    enc_padding = config["context_size"] - len(title_tokens) - 2
    if enc_padding < 0:
        title_tokens = title_tokens[:config["context_size"] - 2]
        enc_padding = 0
    
    encoder_input = torch.cat([
        torch.tensor([sos_token_id]),
        torch.tensor(title_tokens, dtype=torch.int64),
        torch.tensor([eos_token_id]),
        torch.tensor([pad_token_id] * enc_padding)
    ]).unsqueeze(0).to(device)
    
    encoder_mask = (encoder_input != pad_token_id).unsqueeze(0).unsqueeze(0).int().to(device)
    
    # Generate
    with torch.no_grad():
        generated = generate_synopsis(model, encoder_input, encoder_mask, tokenizer, config["context_size"], device, temperature, top_k, repetition_penalty)
    
    # Decode and clean up
    synopsis = tokenizer.decode(generated.squeeze().tolist())
    synopsis = synopsis.replace("[SOS]", "").replace("[EOS]", "").replace("[PAD]", "").strip()
    
    return synopsis


if __name__ == "__main__":
    config = get_config()
    train_model(config)
