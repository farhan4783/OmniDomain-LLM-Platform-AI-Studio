"""
Dense Bi-Encoder Embeddings, Persistent Vector Index & Cross-Encoder Reranker
Upgrade E (Priority 3) from upgrade.md:
- Local Dense Bi-Encoder supporting cached HuggingFace bi-encoders (bge-small / MiniLM)
  and a fast offline Semantic LSA + Concept-Bridge encoder
- Persistent binary vector index saved to domains/<id>/vector.index
  (supporting FAISS / HNSWlib if installed, or zero-dependency float32 cosine index)
- Stage-2 Cross-Encoder Reranker scoring top-20 RRF candidates down to top-K passages
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def _sparse_to_float32(mat: Any) -> np.ndarray:
    to_arr = getattr(mat, "toarray", None)
    if callable(to_arr):
        return np.asarray(to_arr(), dtype=np.float32)
    return np.asarray(mat, dtype=np.float32)


# Bidirectional clinical, legal, financial, cybersecurity & engineering synonym/paraphrase bridges
SEMANTIC_CONCEPT_BRIDGES: Tuple[Tuple[str, ...], ...] = (
    ("myocardial infarction", "heart attack", "acute coronary syndrome", "stemi", "cardiac ischemia"),
    ("cerebrovascular accident", "stroke", "brain ischemia", "ischemic stroke"),
    ("hypertension", "high blood pressure", "elevated arterial pressure"),
    ("hypoglycemia", "low blood sugar", "low glucose"),
    ("diabetic ketoacidosis", "dka", "ketoacidosis", "hyperglycemic crisis"),
    ("anaphylaxis", "severe allergic reaction", "epinephrine shock"),
    ("anticoagulation", "blood thinner", "heparin", "warfarin", "thrombus prevention"),
    ("fiduciary", "duty of care", "trustee obligation", "client best interest"),
    ("indemnification", "hold harmless", "liability reimbursement"),
    ("statute", "legislation", "law", "regulatory mandate", "compliance rule"),
    ("hipaa", "patient privacy", "protected health information", "phi", "medical data protection"),
    ("liquidity", "cash flow", "working capital", "short term solvency"),
    ("amortization", "loan repayment schedule", "principal and interest installment"),
    ("volatility", "variance", "price fluctuation", "market risk", "value at risk"),
    ("sharpe ratio", "risk adjusted return", "excess return per volatility"),
    ("phishing", "credential harvesting", "social engineering", "deceptive email attack"),
    ("sql injection", "sqli", "database query injection", "unsanitized sql parameter"),
    ("cross site scripting", "xss", "script injection", "dom payload"),
    ("zero trust", "least privilege", "continuous verification", "microsegmentation"),
    ("csrf", "cross site request forgery", "forged state request"),
    ("polymorphism", "dynamic dispatch", "subtype substitution", "interface inheritance"),
    ("asynchronous", "non blocking", "async await", "event loop concurrency"),
)

_PHRASE_TO_GROUP: Dict[str, int] = {}
for _gid, _group in enumerate(SEMANTIC_CONCEPT_BRIDGES):
    for _phrase in _group:
        _PHRASE_TO_GROUP[_phrase] = _gid


def expand_semantic_text(text: str) -> str:
    """Append canonical semantic concept tags for cross-terminology paraphrases."""
    lowered = text.lower()
    additions: List[str] = []
    for phrase, gid in _PHRASE_TO_GROUP.items():
        if phrase in lowered:
            additions.append(f"__concept_{gid}__")
            for sibling in SEMANTIC_CONCEPT_BRIDGES[gid]:
                if sibling != phrase:
                    additions.append(sibling)
    if not additions:
        return text
    return f"{text} " + " ".join(additions)


def _corpus_fingerprint(docs: Sequence[Dict[str, Any]], backend_tag: str) -> str:
    hasher = hashlib.sha1()
    hasher.update(backend_tag.encode("utf-8"))
    for doc in docs:
        hasher.update(str(doc.get("title", "")).encode("utf-8", errors="ignore"))
        hasher.update(b"\x00")
        hasher.update(str(doc.get("content", "")).encode("utf-8", errors="ignore"))
        hasher.update(b"\x01")
    return hasher.hexdigest()


class DenseBiEncoder:
    """
    Produces L2-normalized float32 dense embeddings for passages and queries.
    Uses local HuggingFace bi-encoder (when requested & cached locally) or
    Semantic LSA + Concept-Bridge dense projection cleanly offline.
    """

    def __init__(self, target_dim: int = 128, hf_model_name: Optional[str] = None):
        self.target_dim = target_dim
        self.hf_model_name = hf_model_name
        self.backend_name = "semantic-lsa-v1"
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.vocab: Optional[Dict[str, int]] = None
        self.idf: Optional[np.ndarray] = None
        self.svd_components: Optional[np.ndarray] = None  # shape (dim, vocab_size)
        self.dim: int = target_dim
        self._hf_tok = None
        self._hf_model = None

        if hf_model_name:
            self._try_load_hf(hf_model_name)

    def _try_load_hf(self, model_name: str):
        try:
            from transformers import AutoTokenizer, AutoModel  # type: ignore

            self._hf_tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self._hf_model = AutoModel.from_pretrained(model_name, local_files_only=True)
            self._hf_model.eval()
            self.backend_name = f"hf:{model_name}"
        except Exception:
            self._hf_tok = None
            self._hf_model = None

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        if mat.size == 0:
            return mat.astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return (mat / norms).astype(np.float32)

    def _encode_hf(self, texts: List[str]) -> np.ndarray:
        import torch

        assert self._hf_tok is not None and self._hf_model is not None
        enc = self._hf_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = self._hf_model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
        arr = pooled.cpu().numpy().astype(np.float32)
        self.dim = int(arr.shape[1])
        return self._l2_normalize(arr)

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit dense projection on document texts and return L2-normalized float32 embeddings."""
        if not texts:
            self.dim = self.target_dim
            return np.zeros((0, self.target_dim), dtype=np.float32)

        if self._hf_model is not None:
            return self._encode_hf(texts)

        expanded = [expand_semantic_text(t) for t in texts]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"(?u)\b[\w.#+-]+\b",
        )
        tfidf = self.vectorizer.fit_transform(expanded)
        n_docs, n_feats = tfidf.shape
        n_comp = min(self.target_dim, max(1, min(n_docs - 1, n_feats - 1)))

        if n_comp >= 2 and n_feats >= 3:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            reduced = self.svd.fit_transform(tfidf).astype(np.float32)
            self.svd_components = np.asarray(self.svd.components_, dtype=np.float32)
        else:
            dense_raw = _sparse_to_float32(tfidf)
            if n_feats < self.target_dim:
                pad = np.zeros((n_docs, self.target_dim - n_feats), dtype=np.float32)
                reduced = np.hstack([dense_raw, pad])
                self.svd_components = np.eye(self.target_dim, n_feats, dtype=np.float32)
            else:
                reduced = dense_raw[:, : self.target_dim]
                self.svd_components = np.eye(self.target_dim, n_feats, dtype=np.float32)

        vocab_map = self.vectorizer.vocabulary_ or {}
        self.vocab = {str(k): int(v) for k, v in vocab_map.items()}
        idf_arr = getattr(self.vectorizer, "idf_", None)
        self.idf = np.asarray(idf_arr, dtype=np.float32) if idf_arr is not None else None
        self.dim = int(reduced.shape[1])
        return self._l2_normalize(reduced)

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode queries into the fitted dense embedding space."""
        if not queries:
            return np.zeros((0, max(1, self.dim)), dtype=np.float32)
        if self._hf_model is not None:
            return self._encode_hf(queries)
        if self.vectorizer is not None:
            expanded = [expand_semantic_text(q) for q in queries]
            q_tfidf = self.vectorizer.transform(expanded)
            if self.svd is not None:
                proj = np.asarray(self.svd.transform(q_tfidf), dtype=np.float32)
            elif self.svd_components is not None:
                dense_q = _sparse_to_float32(q_tfidf)
                proj = dense_q @ self.svd_components.T
            else:
                dense_q = _sparse_to_float32(q_tfidf)
                proj = dense_q[:, : self.dim]
            return self._l2_normalize(proj)
        return np.zeros((len(queries), max(1, self.dim)), dtype=np.float32)


class PersistentVectorIndex:
    """
    Persistent dense vector store written to `domains/<id>/vector.index`.
    Uses FAISS / HNSWlib automatically when available, or deterministic float32
    inner-product/cosine search persisted via zero-pickle binary archive.
    """

    def __init__(self, index_path: Optional[Path] = None, backend: str = "auto"):
        self.index_path = Path(index_path) if index_path else None
        self.requested_backend = backend
        self.backend = self._detect_backend(backend)
        self.embeddings: np.ndarray = np.zeros((0, 128), dtype=np.float32)
        self.fingerprint: str = ""
        self.encoder: Optional[DenseBiEncoder] = None
        self._faiss_index = None
        self._hnsw_index = None

    @staticmethod
    def _detect_backend(requested: str) -> str:
        if requested == "numpy":
            return "numpy_flat"
        if requested in ("auto", "faiss"):
            try:
                import faiss  # type: ignore  # noqa: F401
                return "faiss"
            except ImportError:
                pass
        if requested in ("auto", "hnswlib"):
            try:
                import hnswlib  # type: ignore  # noqa: F401
                return "hnswlib"
            except ImportError:
                pass
        return "numpy_flat"

    def _build_native_ann(self, emb: np.ndarray):
        self._faiss_index = None
        self._hnsw_index = None
        if emb.shape[0] == 0:
            return
        if self.backend == "faiss":
            import faiss  # type: ignore

            idx = faiss.IndexFlatIP(emb.shape[1])
            idx.add(np.ascontiguousarray(emb, dtype=np.float32))
            self._faiss_index = idx
        elif self.backend == "hnswlib":
            import hnswlib  # type: ignore

            idx = hnswlib.Index(space="cosine", dim=emb.shape[1])
            idx.init_index(max_elements=max(emb.shape[0], 16), ef_construction=100, M=16)
            idx.add_items(emb, np.arange(emb.shape[0]))
            idx.set_ef(max(50, min(emb.shape[0], 200)))
            self._hnsw_index = idx

    def _restore_encoder_from_npz(self, data) -> DenseBiEncoder:
        dim = int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 and self.embeddings.shape[0] > 0 else 128
        enc = DenseBiEncoder(target_dim=dim)
        enc.dim = dim
        if "meta_json" in data:
            meta = json.loads(str(data["meta_json"].item()))
            vocab = meta.get("vocab")
            if vocab is not None and "idf" in data and "svd_components" in data:
                vec = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    lowercase=True,
                    token_pattern=r"(?u)\b[\w.#+-]+\b",
                )
                vec.vocabulary_ = {k: int(v) for k, v in vocab.items()}
                vec.idf_ = data["idf"].astype(np.float64)
                # Populate fixed_vocabulary_ so sklearn transform works directly without refitting
                vec.fixed_vocabulary_ = True
                enc.vectorizer = vec
                enc.vocab = vec.vocabulary_
                enc.idf = data["idf"].astype(np.float32)
                enc.svd_components = data["svd_components"].astype(np.float32)
        return enc

    def build_or_load(
        self,
        docs: Sequence[Dict[str, Any]],
        texts: List[str],
        encoder: Optional[DenseBiEncoder] = None,
    ) -> bool:
        """
        Load vector.index from disk if corpus fingerprint matches; otherwise encode
        and persist vector.index to disk. Returns True if loaded from cache.
        """
        fp = _corpus_fingerprint(docs, self.backend)
        if self.index_path is not None and self.index_path.exists():
            try:
                with np.load(self.index_path, allow_pickle=False) as data:
                    saved_fp = str(data["fingerprint"].item()) if "fingerprint" in data else ""
                    if saved_fp == fp and "embeddings" in data:
                        self.embeddings = data["embeddings"].astype(np.float32)
                        self.fingerprint = saved_fp
                        self.encoder = encoder if (encoder is not None and encoder._hf_model is not None) else self._restore_encoder_from_npz(data)
                        self._build_native_ann(self.embeddings)
                        return True
            except Exception:
                pass

        enc = encoder or DenseBiEncoder()
        self.embeddings = enc.fit_transform(texts)
        self.encoder = enc
        self.fingerprint = fp
        self._build_native_ann(self.embeddings)
        if self.index_path is not None:
            self.save()
        return False

    def save(self):
        """Persist embeddings and dense encoder state cleanly into `domains/<id>/vector.index`."""
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "embeddings": np.ascontiguousarray(self.embeddings, dtype=np.float32),
            "fingerprint": np.array(self.fingerprint),
        }
        meta: Dict[str, Any] = {
            "version": 1,
            "backend": self.backend,
            "dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 128,
            "count": int(self.embeddings.shape[0]),
        }
        if self.encoder is not None and self.encoder.vocab is not None:
            meta["vocab"] = self.encoder.vocab
            if self.encoder.idf is not None:
                arrays["idf"] = self.encoder.idf
            if self.encoder.svd_components is not None:
                arrays["svd_components"] = self.encoder.svd_components

        arrays["meta_json"] = np.array(json.dumps(meta))
        with open(self.index_path, "wb") as f:
            np.savez_compressed(f, **arrays)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """Return (doc_idx, cosine_similarity) pairs sorted descending."""
        if self.encoder is None or self.embeddings.shape[0] == 0:
            return []
        q_emb = self.encoder.encode_queries([query])
        if q_emb.shape[0] == 0 or q_emb.shape[1] != self.embeddings.shape[1]:
            return []

        k = min(top_k, self.embeddings.shape[0])
        if self._faiss_index is not None:
            scores, ids = self._faiss_index.search(q_emb, k)
            return [
                (int(idx), float(sc))
                for idx, sc in zip(ids[0], scores[0])
                if idx >= 0 and sc > 0.05
            ]

        if self._hnsw_index is not None:
            labels, distances = self._hnsw_index.knn_query(q_emb, k=k)
            return [
                (int(idx), float(1.0 - dist))
                for idx, dist in zip(labels[0], distances[0])
                if (1.0 - dist) > 0.05
            ]

        sims = (self.embeddings @ q_emb[0]).ravel()
        top_indices = np.argsort(-sims)[:k]
        return [(int(idx), float(sims[idx])) for idx in top_indices if float(sims[idx]) > 0.05]


class CrossEncoderReranker:
    """
    Stage-2 Cross-Encoder Reranker over top-20 Stage-1 RRF candidates.
    Uses a cached local HuggingFace cross-encoder if specified, otherwise scores
    jointly using concept-expanded term coverage, proximity windows, and bigram precision.
    """

    def __init__(self, hf_model_name: Optional[str] = None):
        self._hf_tok = None
        self._hf_model = None
        self.backend_name = "semantic-cross-v1"
        if hf_model_name:
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore

                self._hf_tok = AutoTokenizer.from_pretrained(hf_model_name, local_files_only=True)
                self._hf_model = AutoModelForSequenceClassification.from_pretrained(
                    hf_model_name, local_files_only=True
                )
                self._hf_model.eval()
                self.backend_name = f"hf:{hf_model_name}"
            except Exception:
                self._hf_tok = None
                self._hf_model = None

    @staticmethod
    def _tokens(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_+.#-]+", text.lower())

    def _score_pair_offline(self, query: str, title: str, content: str) -> float:
        q_raw = self._tokens(query)
        q_exp = set(self._tokens(expand_semantic_text(query)))
        if not q_exp:
            return 0.0

        doc_text = f"{title}. {content}"
        doc_exp_tokens = self._tokens(expand_semantic_text(doc_text))
        doc_exp_set = set(doc_exp_tokens)

        # 1. Semantic concept coverage
        coverage = len(q_exp & doc_exp_set) / max(len(q_exp), 1)

        # 2. Exact query bigram overlap
        q_bigrams = {f"{q_raw[i]} {q_raw[i+1]}" for i in range(len(q_raw) - 1)}
        doc_raw = self._tokens(doc_text)
        doc_bigrams = {f"{doc_raw[i]} {doc_raw[i+1]}" for i in range(len(doc_raw) - 1)}
        bigram_bonus = (len(q_bigrams & doc_bigrams) / max(len(q_bigrams), 1)) if q_bigrams else 0.0

        # 3. Sliding-window co-occurrence concentration (10-token window)
        best_window = 0.0
        win = 10
        if doc_exp_tokens:
            limit = max(1, len(doc_exp_tokens) - win + 1)
            for s in range(0, limit, 2):
                slice_set = set(doc_exp_tokens[s : s + win])
                best_window = max(best_window, len(q_exp & slice_set) / max(len(q_exp), 1))

        # 4. Concept-group direct alignment boost
        q_groups = {_PHRASE_TO_GROUP[p] for p in _PHRASE_TO_GROUP if p in query.lower()}
        d_groups = {_PHRASE_TO_GROUP[p] for p in _PHRASE_TO_GROUP if p in doc_text.lower()}
        concept_boost = (len(q_groups & d_groups) / max(len(q_groups), 1)) if q_groups else 0.0

        return 1.6 * coverage + 1.4 * best_window + 0.9 * bigram_bonus + 1.5 * concept_boost

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Rerank Stage-1 RRF candidates jointly with query and return top_k."""
        if not candidates:
            return []

        if self._hf_model is not None and self._hf_tok is not None:
            import torch

            pairs = [(query, f"{c.get('title', '')}. {c.get('content', '')[:800]}") for c in candidates]
            enc = self._hf_tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                logits = self._hf_model(**enc).logits.squeeze(-1).cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            scored = []
            for cand, ce_score in zip(candidates, logits):
                c_copy = dict(cand)
                c_copy["rerank_score"] = round(float(ce_score), 4)
                c_copy["retrieval_stage"] = f"rrf+{self.backend_name}"
                scored.append((float(ce_score) + 0.15 * c_copy.get("score", 0.0), c_copy))
            scored.sort(key=lambda x: -x[0])
            return [c for _, c in scored[:top_k]]

        scored = []
        for cand in candidates:
            ce_score = self._score_pair_offline(
                query, cand.get("title", ""), cand.get("content", "")
            )
            c_copy = dict(cand)
            c_copy["rerank_score"] = round(float(ce_score), 4)
            c_copy["retrieval_stage"] = "rrf+cross_encoder"
            total_score = c_copy.get("score", 0.0) * 0.45 + ce_score * 1.35
            scored.append((total_score, c_copy))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:top_k]]
