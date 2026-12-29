"""
Custom Tokenizer for Web Development LLM
Implements BPE (Byte Pair Encoding) tokenization with web development specific vocabulary
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
import pickle


def bytes_to_unicode() -> Dict[int, str]:
    """
    Reversible GPT-2 style mapping from UTF-8 bytes (0..255) to printable unicode chars.
    Guarantees zero <UNK> tokens for arbitrary text, math symbols, code, and emojis.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class WebDevTokenizer:
    """
    Universal tokenizer optimized for code and multi-domain text.
    Supports lossless Byte-Level BPE (default) as well as legacy word-level BPE.
    """
    
    def __init__(
        self,
        vocab_size: int = 50000,
        special_tokens: Optional[Dict[str, str]] = None,
        byte_level: bool = True,
    ):
        self.vocab_size = vocab_size
        self.byte_level = byte_level
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._pretoken_pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )
        
        # Special tokens
        self.special_tokens = special_tokens or {
            "pad_token": "<PAD>",
            "unk_token": "<UNK>",
            "bos_token": "<BOS>",
            "eos_token": "<EOS>",
            "code_start": "<CODE>",
            "code_end": "</CODE>",
            "html_tag": "<HTML>",
            "css_tag": "<CSS>",
            "js_tag": "<JS>",
        }
        
        # Vocabulary and merges
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: Dict[Tuple[str, str], int] = {}
        self._bpe_cache: Dict[str, List[str]] = {}
        
        # Token IDs for special tokens
        self.special_token_ids: Dict[str, int] = {}
        
        # Web development specific patterns
        self.code_patterns = {
            'html_tag': r'<[^>]+>',
            'css_property': r'[a-z-]+\s*:',
            'js_function': r'function\s+\w+',
            'class_name': r'class\s+\w+',
            'variable': r'(var|let|const)\s+\w+',
            'import': r'import\s+.*from',
        }
        
    def _get_stats(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        """Get frequency of adjacent pairs in vocabulary"""
        pairs = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs
    
    def _merge_pair(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """Merge the most frequent pair in vocabulary"""
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    new_word.append(replacement)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq
        
        return new_word_freqs
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for tokenization while preserving indentation and line breaks"""
        # Standardize newlines
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Preserve newlines and indentation using reversible markers
        text = text.replace('\n', ' Ċ ')
        text = text.replace('\t', ' Ĉ ')
        text = text.replace('    ', ' ĠĠĠĠ ').replace('  ', ' ĠĠ ')
        
        # Add spaces around punctuation
        text = re.sub(r'([.,!?;:])', r' \1 ', text)
        
        # Normalize whitespace
        text = re.sub(r'[ ]+', ' ', text)
        
        return text.strip()
    
    def train(self, texts: List[str], verbose: bool = True, fast: bool = True):
        """
        Train the tokenizer on a corpus of texts.
        Uses Rust-backed ByteLevel BPE (via `tokenizers`) when available for 32k+ scaling,
        falling back cleanly to pure-Python BPE.
        """
        if verbose:
            print("Training tokenizer...")
            print(f"Target vocabulary size: {self.vocab_size} (byte_level={self.byte_level})")

        self.vocab = {}
        self.merges = {}
        self.special_token_ids = {}
        self._bpe_cache = {}

        if fast and self.byte_level:
            try:
                from tokenizers import Tokenizer, models, trainers, pre_tokenizers

                byte_alphabet = list(self.byte_encoder.values())
                special_list = list(self.special_tokens.values())
                rust_tok = Tokenizer(models.BPE())
                rust_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                trainer = trainers.BpeTrainer(
                    vocab_size=self.vocab_size,
                    special_tokens=special_list,
                    initial_alphabet=byte_alphabet,
                    show_progress=verbose,
                )
                rust_tok.train_from_iterator(texts, trainer=trainer)
                model_data = json.loads(rust_tok.to_str())["model"]

                self.vocab = {k: int(v) for k, v in model_data["vocab"].items()}
                self.special_token_ids = {
                    name: self.vocab[tok] for name, tok in self.special_tokens.items()
                }
                self.merges = {
                    (pair[0], pair[1]): idx for idx, pair in enumerate(model_data["merges"])
                }
                self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}

                if verbose:
                    print(f"\nFast Byte-Level BPE training complete!")
                    print(f"Final vocabulary size: {len(self.vocab)}")
                    print(f"Number of merges: {len(self.merges)}")
                return
            except Exception as exc:
                if verbose:
                    print(f"Fast BPE notice ({exc}); falling back to pure-Python BPE.")

        # Pure-Python fallback
        current_vocab_size = 0
        for token_name, token in self.special_tokens.items():
            self.vocab[token] = current_vocab_size
            self.special_token_ids[token_name] = current_vocab_size
            current_vocab_size += 1

        if self.byte_level:
            word_freqs = Counter()
            for text in texts:
                for chunk in self._pretoken_pattern.findall(text):
                    encoded_chunk = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                    word_freqs[tuple(encoded_chunk)] += 1

            for ch in self.byte_encoder.values():
                if ch not in self.vocab:
                    self.vocab[ch] = current_vocab_size
                    current_vocab_size += 1
        else:
            word_freqs = Counter()
            for text in texts:
                text = self._preprocess_text(text)
                words = text.split()
                word_freqs.update(words)

            word_freqs = {
                tuple(word) + ('</w>',): freq
                for word, freq in word_freqs.items()
            }

            chars = {'Ċ', 'Ĉ', 'Ġ', '</w>'}
            for word in word_freqs.keys():
                chars.update(word)

            for char in sorted(chars):
                if char not in self.vocab:
                    self.vocab[char] = current_vocab_size
                    current_vocab_size += 1
        
        merge_count = 0
        while current_vocab_size < self.vocab_size:
            pairs = self._get_stats(word_freqs)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            word_freqs = self._merge_pair(best_pair, word_freqs)
            merged_token = ''.join(best_pair)
            if merged_token not in self.vocab:
                self.vocab[merged_token] = current_vocab_size
                self.merges[best_pair] = merge_count
                current_vocab_size += 1
                merge_count += 1
            if verbose and merge_count % 1000 == 0:
                print(f"Merges: {merge_count}, Vocab size: {current_vocab_size}")
        
        self.inverse_vocab = {idx: token for token, idx in self.vocab.items()}
        if verbose:
            print(f"\nTokenizer training complete!")
            print(f"Final vocabulary size: {len(self.vocab)}")
            print(f"Number of merges: {len(self.merges)}")
    
    def _tokenize_word(self, word: str) -> List[str]:
        """Tokenize a single word or byte-chunk using cached BPE merges."""
        if not word:
            return []
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached
        
        word_tuple = tuple(word) if self.byte_level else (tuple(word) + ('</w>',))
        
        while len(word_tuple) > 1:
            pairs = [(word_tuple[i], word_tuple[i + 1]) for i in range(len(word_tuple) - 1)]
            valid_pairs = [(pair, self.merges.get(pair, float('inf'))) for pair in pairs]
            if not any(idx != float('inf') for _, idx in valid_pairs):
                break
            
            best_pair = min(valid_pairs, key=lambda x: x[1])[0]
            if best_pair not in self.merges:
                break
            
            new_word = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) == best_pair:
                    new_word.append(''.join(best_pair))
                    i += 2
                else:
                    new_word.append(word_tuple[i])
                    i += 1
            word_tuple = tuple(new_word)

        result = list(word_tuple)
        if len(self._bpe_cache) < 50000:
            self._bpe_cache[word] = result
        return result
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode text to token IDs."""
        tokens = []
        if self.byte_level:
            for chunk in self._pretoken_pattern.findall(text):
                byte_str = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                tokens.extend(self._tokenize_word(byte_str))
        else:
            text = self._preprocess_text(text)
            for word in text.split():
                tokens.extend(self._tokenize_word(word))
        
        token_ids = [
            self.vocab.get(token, self.special_token_ids['unk_token'])
            for token in tokens
        ]
        
        if add_special_tokens:
            token_ids = (
                [self.special_token_ids['bos_token']] +
                token_ids +
                [self.special_token_ids['eos_token']]
            )
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        special_ids = set(self.special_token_ids.values())
        
        tokens = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in special_ids:
                continue
            tokens.append(self.inverse_vocab.get(token_id, self.special_tokens['unk_token']))
        
        text = ''.join(tokens)
        if self.byte_level:
            byte_arr = bytearray(
                self.byte_decoder[ch] for ch in text if ch in self.byte_decoder
            )
            return byte_arr.decode("utf-8", errors="replace")

        text = text.replace('</w>', ' ')
        text = text.replace('▁', ' ')
        text = text.replace('Ċ', '\n')
        text = text.replace('Ĉ', '    ')
        text = text.replace('Ġ', ' ')
        return text.strip()
    
    def save(self, save_path: Path):
        """Save tokenizer to disk"""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        with open(save_path / 'vocab.json', 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        
        # Save merges
        with open(save_path / 'merges.pkl', 'wb') as f:
            pickle.dump(self.merges, f)
        
        # Save config
        config = {
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens,
            'special_token_ids': self.special_token_ids,
            'byte_level': self.byte_level,
        }
        with open(save_path / 'config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        print(f"Tokenizer saved to {save_path}")
    
    @classmethod
    def load(cls, load_path: Path) -> 'WebDevTokenizer':
        """Load tokenizer from disk"""
        load_path = Path(load_path)
        
        # Load config
        with open(load_path / 'config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Create tokenizer instance (default byte_level=False for legacy saved configs)
        tokenizer = cls(
            vocab_size=config['vocab_size'],
            special_tokens=config['special_tokens'],
            byte_level=config.get('byte_level', False),
        )
        
        # Load vocabulary
        with open(load_path / 'vocab.json', 'r', encoding='utf-8') as f:
            tokenizer.vocab = json.load(f)
        
        # Load merges
        with open(load_path / 'merges.pkl', 'rb') as f:
            tokenizer.merges = pickle.load(f)
        
        # Restore other attributes
        tokenizer.special_token_ids = config['special_token_ids']
        tokenizer.inverse_vocab = {idx: token for token, idx in tokenizer.vocab.items()}
        
        print(f"Tokenizer loaded from {load_path}")
        return tokenizer
    
    def __len__(self) -> int:
        """Return vocabulary size"""
        return len(self.vocab)


if __name__ == "__main__":
    # Test the tokenizer
    sample_texts = [
        "function HelloWorld() { return <div>Hello World</div>; }",
        "const App = () => { const [state, setState] = useState(0); }",
        ".container { display: flex; justify-content: center; }",
        "import React from 'react'; export default App;",
    ]
    
    tokenizer = WebDevTokenizer(vocab_size=1000)
    tokenizer.train(sample_texts, verbose=True)
    
    # Test encoding/decoding
    test_text = "function test() { return <div>Test</div>; }"
    print(f"\nOriginal text: {test_text}")
    
    encoded = tokenizer.encode(test_text)
    print(f"Encoded: {encoded}")
    
    decoded = tokenizer.decode(encoded)
    print(f"Decoded: {decoded}")
