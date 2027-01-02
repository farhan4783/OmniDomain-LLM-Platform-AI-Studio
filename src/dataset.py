"""
Dataset class for Web Development LLM training
Handles data loading, preprocessing, and batching
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
from tqdm import tqdm


def _read_texts_from_file(data_path: Path) -> List[str]:
    """Load raw text records from .json, .jsonl, or .txt files."""
    data_path = Path(data_path)
    texts: List[str] = []
    if data_path.suffix == ".jsonl":
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    txt = item.get("text", "")
                    if txt:
                        texts.append(txt)
    elif data_path.suffix == ".json":
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            txt = item.get("text", "") if isinstance(item, dict) else str(item)
            if txt:
                texts.append(txt)
    elif data_path.suffix == ".txt":
        with open(data_path, "r", encoding="utf-8") as f:
            txt = f.read()
        if txt.strip():
            texts.append(txt)
    return texts


class WebDevDataset(Dataset):
    """
    PyTorch Dataset for web development text data
    """
    
    def __init__(
        self,
        data_path: Path,
        tokenizer,
        max_length: int = 1024,
        stride: int = 512,
    ):
        """
        Args:
            data_path: Path to processed data file
            tokenizer: WebDevTokenizer instance
            max_length: Maximum sequence length
            stride: Stride for creating overlapping sequences
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        # Load data
        self.samples = self._load_data(data_path)
        
    def _load_data(self, data_path: Path) -> List[List[int]]:
        """Load and tokenize data"""
        print(f"Loading data from {data_path}...")
        
        samples = []
        
        if data_path.suffix in ('.json', '.jsonl'):
            texts = _read_texts_from_file(data_path)
            for text in tqdm(texts, desc="Tokenizing"):
                token_ids = self.tokenizer.encode(text, add_special_tokens=True)
                for i in range(0, len(token_ids), self.stride):
                    chunk = token_ids[i:i + self.max_length]
                    if len(chunk) >= 50:
                        samples.append(chunk)
        
        elif data_path.suffix == '.txt':
            with open(data_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Encode entire text
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            
            # Create overlapping chunks
            for i in range(0, len(token_ids), self.stride):
                chunk = token_ids[i:i + self.max_length]
                if len(chunk) >= 50:
                    # Add special tokens
                    chunk = (
                        [self.tokenizer.special_token_ids['bos_token']] +
                        chunk +
                        [self.tokenizer.special_token_ids['eos_token']]
                    )
                    samples.append(chunk)
        
        print(f"Loaded {len(samples)} samples")
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample
        
        Returns:
            Dictionary with:
                - input_ids: Token IDs
                - attention_mask: Attention mask
                - labels: Target token IDs (shifted input_ids)
        """
        token_ids = self.samples[idx]
        
        # Pad if necessary
        if len(token_ids) < self.max_length:
            padding_length = self.max_length - len(token_ids)
            token_ids = token_ids + [self.tokenizer.special_token_ids['pad_token']] * padding_length
        else:
            token_ids = token_ids[:self.max_length]
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = [
            1 if token_id != self.tokenizer.special_token_ids['pad_token'] else 0
            for token_id in token_ids
        ]
        
        # For language modeling, labels are the same as input_ids
        # The model will learn to predict the next token
        labels = token_ids.copy()
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }


class PackedPretrainDataset(Dataset):
    """
    Zero-padding sequence packing dataset for efficient causal pretraining.
    Concatenates tokenized multi-domain documents separated by <BOS>/<EOS> tokens
    and slices exact max_length blocks so 100% of tokens contribute to loss and
    PyTorch SDPA FlashAttention (`is_causal=True`) runs without padding masks.
    """

    def __init__(self, data_path: Path, tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.special_token_ids.get("pad_token", 0)
        self.blocks, self.total_real_tokens = self._pack_data(Path(data_path))

    def _pack_data(self, data_path: Path) -> Tuple[List[List[int]], int]:
        texts = _read_texts_from_file(data_path)
        stream: List[int] = []
        for text in tqdm(texts, desc=f"Packing {data_path.name}"):
            ids = self.tokenizer.encode(text, add_special_tokens=True)
            stream.extend(ids)

        total_real = len(stream)
        blocks: List[List[int]] = []
        for i in range(0, len(stream), self.max_length):
            blk = stream[i : i + self.max_length]
            if len(blk) == self.max_length:
                blocks.append(blk)
            elif not blocks and len(blk) >= 16:
                blocks.append(blk)

        print(
            f"Packed {len(texts)} docs ({total_real:,} tokens) -> "
            f"{len(blocks)} dense blocks of length {self.max_length}"
        )
        return blocks, total_real

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self.blocks[idx]
        if len(ids) < self.max_length:
            pad_len = self.max_length - len(ids)
            attn = [1] * len(ids) + [0] * pad_len
            ids = ids + [self.pad_id] * pad_len
            is_fully_packed = False
        else:
            attn = [1] * self.max_length
            is_fully_packed = True

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(ids, dtype=torch.long),
            "is_packed": torch.tensor(is_fully_packed, dtype=torch.bool),
        }


class WebDevDataModule:
    """
    Data module for managing train/val/test datasets and dataloaders.
    Supports both overlapping chunking and zero-padding sequence packing.
    """
    
    def __init__(
        self,
        train_path: Path,
        val_path: Path,
        test_path: Optional[Path],
        tokenizer,
        batch_size: int = 32,
        max_length: int = 1024,
        num_workers: int = 0,
        pack_sequences: bool = False,
        distributed: bool = False,
    ):
        self.train_path = Path(train_path)
        self.val_path = Path(val_path)
        self.test_path = Path(test_path) if test_path else None
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_workers = num_workers
        self.pack_sequences = pack_sequences
        self.distributed = distributed
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.train_sampler = None
    
    def setup(self):
        """Setup datasets"""
        print("Setting up datasets...")
        ds_cls = PackedPretrainDataset if self.pack_sequences else WebDevDataset
        
        self.train_dataset = ds_cls(
            self.train_path,
            self.tokenizer,
            self.max_length
        )
        
        self.val_dataset = ds_cls(
            self.val_path,
            self.tokenizer,
            self.max_length
        )
        
        if self.test_path and self.test_path.exists():
            self.test_dataset = ds_cls(
                self.test_path,
                self.tokenizer,
                self.max_length
            )
    
    def train_dataloader(self) -> DataLoader:
        """Get training dataloader"""
        if self.train_dataset is None:
            self.setup()
        assert self.train_dataset is not None
        if self.distributed:
            self.train_sampler = DistributedSampler(self.train_dataset, shuffle=True)
            shuffle = False
        else:
            self.train_sampler = None
            shuffle = True

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader"""
        if self.val_dataset is None:
            self.setup()
        assert self.val_dataset is not None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    
    def test_dataloader(self) -> Optional[DataLoader]:
        """Get test dataloader"""
        if self.test_dataset is None:
            return None
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for batching
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
    }


if __name__ == "__main__":
    # Test the dataset
    from tokenizer import WebDevTokenizer
    from config import DataConfig
    
    # Create dummy data for testing
    dummy_data = [
        {"text": "function test() { return <div>Hello</div>; }"},
        {"text": "const App = () => { return <h1>React App</h1>; }"},
        {"text": ".container { display: flex; align-items: center; }"},
    ]
    
    test_file = DataConfig.processed_data_dir / "test.json"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(test_file, 'w') as f:
        json.dump(dummy_data, f)
    
    # Create tokenizer
    tokenizer = WebDevTokenizer(vocab_size=1000)
    tokenizer.train([item['text'] for item in dummy_data])
    
    # Create dataset
    dataset = WebDevDataset(test_file, tokenizer, max_length=128)
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample: {dataset[0]}")
    
    # Test dataloader
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
    batch = next(iter(dataloader))
    
    print(f"\nBatch shapes:")
    for key, value in batch.items():
        print(f"{key}: {value.shape}")
