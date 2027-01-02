"""
Hybrid RAG (Retrieval-Augmented Generation) Grounding Engine
Upgrade 3 from upgrade.md:
- Combines BM25 lexical scoring with TF-IDF subword vector cosine similarity
- Fuses rankings via Reciprocal Rank Fusion (RRF, k=60)
- Supports overlapping document chunking and multi-format ingestion
  (.txt, .md, .json, .jsonl, .docx via built-in zip/XML, optional .pdf)
"""

import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Any

from bs4 import BeautifulSoup
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from vector_store import PersistentVectorIndex, CrossEncoderReranker
from guardrails import get_pii_redactor


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> List[str]:
    """Split long documents into overlapping character chunks respecting word boundaries."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 100)
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            space_idx = clean.rfind(" ", start + step // 2, end)
            if space_idx > start:
                end = space_idx
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _format_table_rows_markdown(rows: List[List[str]]) -> str:
    """Convert extracted table rows into clean Markdown table format."""
    cleaned = [[re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row] for row in rows if any(cell for cell in row)]
    if not cleaned:
        return ""
    col_count = max(len(r) for r in cleaned)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned]
    lines = ["| " + " | ".join(padded[0]) + " |", "| " + " | ".join(["---"] * col_count) + " |"]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_pdf_native(raw_bytes: bytes) -> str:
    """
    Zero-dependency fallback PDF layout & text extractor.
    Handles uncompressed and FlateDecode object streams, BT/ET text operators,
    and columnar tabular spacing.
    """
    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Invalid PDF header.")

    chunks: List[str] = []
    # Collect stream contents (decompressing FlateDecode where applicable)
    stream_pattern = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
    candidates = [m.group(1) for m in stream_pattern.finditer(raw_bytes)] or [raw_bytes]

    decoded_streams: List[str] = []
    for raw_stream in candidates:
        data = raw_stream
        try:
            data = zlib.decompress(raw_stream)
        except Exception:
            pass
        decoded_streams.append(data.decode("latin-1", errors="replace"))

    literal_pat = re.compile(r"\((?:\\.|[^\\)])*\)")
    for stream_text in decoded_streams:
        for line in re.findall(r"\((?:\\.|[^\\)])*\)\s*Tj|\[(.*?)\]\s*TJ", stream_text, flags=re.DOTALL):
            if line:
                parts = [
                    p[1:-1].replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
                    for p in literal_pat.findall(line)
                ]
                if parts:
                    chunks.append(" ".join(parts))
        for match in re.finditer(r"(\((?:\\.|[^\\)])*\))\s*(?:Tj|'|\" )", stream_text):
            lit = match.group(1)[1:-1].replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
            if lit.strip():
                chunks.append(lit.strip())

    # Preserve simple pipe-delimited rows or whitespace-aligned lines cleanly
    return "\n".join(dict.fromkeys(c.strip() for c in chunks if c.strip()))


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """
    Extract structured text & tables from uploaded .txt, .md, .docx, .json, .jsonl,
    .html, or .pdf (pdfplumber tables -> pypdf layout -> native PDF parser fallback).
    """
    ext = Path(filename).suffix.lower()
    if ext in (".txt", ".md"):
        return raw_bytes.decode("utf-8", errors="replace")

    if ext in (".html", ".htm"):
        soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator="\n")

    if ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        texts = [elem.text for elem in root.iter() if elem.tag.endswith("}t") and elem.text]
        return "\n".join(texts)

    if ext == ".pdf":
        # 1. Preferred: pdfplumber with layout & Markdown table extraction
        try:
            import pdfplumber  # type: ignore

            pages_out: List[str] = []
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                for page in pdf.pages:
                    p_txt = page.extract_text(layout=True) or page.extract_text() or ""
                    if p_txt.strip():
                        pages_out.append(p_txt.strip())
                    for table in page.extract_tables() or []:
                        md_tbl = _format_table_rows_markdown(table)
                        if md_tbl:
                            pages_out.append(md_tbl)
            return "\n\n".join(pages_out)
        except ImportError:
            pass

        # 2. Secondary: pypdf layout extraction
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            pass

        # 3. Built-in zero-dependency native PDF layout & stream parser
        extracted = _extract_pdf_native(raw_bytes)
        if not extracted.strip():
            raise ValueError("Could not extract text from PDF; ensure it contains selectable text rather than scanned images.")
        return extracted

    if ext in (".json", ".jsonl"):
        return raw_bytes.decode("utf-8", errors="replace")

    return raw_bytes.decode("utf-8", errors="replace")


class HybridDomainIndex:
    """
    2-Stage Retrieval Engine combining:
    - Stage 1: BM25 lexical + Subword Char-TFIDF + Persistent Dense Vector Index (`vector.index`) fused via RRF
    - Stage 2: Cross-Encoder Reranker over top-20 RRF candidates down to top-K precision passages
    """

    def __init__(
        self,
        domain_id: str,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        index_dir: Optional[Path] = None,
    ):
        self.domain_id = domain_id
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.index_dir = Path(index_dir) if index_dir else None
        self.vector_index_path = (self.index_dir / "vector.index") if self.index_dir else None
        self.vector_index = PersistentVectorIndex(index_path=self.vector_index_path)
        self.reranker = CrossEncoderReranker()
        self.docs: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_freqs: Counter = Counter()
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.loaded_vector_from_cache: bool = False

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9_+.#-]+", text.lower())

    def build(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        self.doc_tokens = []
        self.doc_freqs = Counter()
        corpus_strings = []

        for doc in docs:
            combined = f"{doc.get('title', '')} {doc.get('content', '')} {' '.join(doc.get('tags', []))}"
            corpus_strings.append(combined)
            tokens = self._tokenize(combined)
            self.doc_tokens.append(tokens)
            for t in set(tokens):
                self.doc_freqs[t] += 1

        n_docs = len(self.docs)
        if n_docs == 0:
            self.avg_dl = 1.0
            self.idf = {}
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_dl = max(total_len / n_docs, 1.0)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in self.doc_freqs.items()
        }

        try:
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                lowercase=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus_strings)
        except ValueError:
            self.vectorizer = None
            self.tfidf_matrix = None

        self.loaded_vector_from_cache = self.vector_index.build_or_load(docs, corpus_strings)

    def search(self, query: str, top_k: int = 3, use_reranker: bool = True) -> List[Dict[str, Any]]:
        if not self.docs:
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        q_set = set(q_tokens)
        bm25_scores: Dict[int, float] = {}

        for idx, (doc, tokens) in enumerate(zip(self.docs, self.doc_tokens)):
            if not tokens:
                continue
            tf = Counter(tokens)
            dl = len(tokens)
            bm25 = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.5)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                bm25 += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-8)

            title_tokens = set(self._tokenize(doc.get("title", "")))
            overlap_ratio = len(q_set & title_tokens) / max(len(q_set), 1)
            total_bm25 = bm25 + (overlap_ratio * 2.5)
            if total_bm25 > 0.05:
                bm25_scores[idx] = total_bm25

        # Subword Vector Cosine Similarity
        vec_scores: Dict[int, float] = {}
        if self.vectorizer is not None and self.tfidf_matrix is not None:
            q_vec = self.vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
            for idx, sim in enumerate(sims):
                if sim > 0.08:
                    vec_scores[idx] = float(sim)

        # Dense Bi-Encoder Vector Similarity (from persistent vector.index)
        dense_pool_k = max(20, top_k * 5)
        dense_hits = self.vector_index.search(query, top_k=dense_pool_k)
        dense_scores: Dict[int, float] = {idx: sim for idx, sim in dense_hits}

        candidate_ids = set(bm25_scores.keys()) | set(vec_scores.keys()) | set(dense_scores.keys())
        if not candidate_ids:
            return []

        bm25_ranked = {
            idx: rank
            for rank, (idx, _) in enumerate(sorted(bm25_scores.items(), key=lambda x: -x[1]), start=1)
        }
        vec_ranked = {
            idx: rank
            for rank, (idx, _) in enumerate(sorted(vec_scores.items(), key=lambda x: -x[1]), start=1)
        }
        dense_ranked = {
            idx: rank
            for rank, (idx, _) in enumerate(sorted(dense_scores.items(), key=lambda x: -x[1]), start=1)
        }

        fused = []
        for idx in candidate_ids:
            rrf = 0.0
            if idx in bm25_ranked:
                rrf += 1.0 / (self.rrf_k + bm25_ranked[idx])
            if idx in vec_ranked:
                rrf += 1.0 / (self.rrf_k + vec_ranked[idx])
            if idx in dense_ranked:
                rrf += 1.25 / (self.rrf_k + dense_ranked[idx])
            combined = (
                rrf * 100.0
                + bm25_scores.get(idx, 0.0) * 0.15
                + vec_scores.get(idx, 0.0) * 0.5
                + dense_scores.get(idx, 0.0) * 1.2
            )
            fused.append((combined, idx))

        fused.sort(key=lambda x: -x[0])
        pool_limit = max(20, top_k) if use_reranker else top_k
        stage1_results = []
        for score, idx in fused[:pool_limit]:
            doc = self.docs[idx]
            content = doc.get("content", "")
            snippet = content[:320] + ("..." if len(content) > 320 else "")
            stage1_results.append({
                "domain_id": self.domain_id,
                "title": doc.get("title", "Domain Reference"),
                "source": doc.get("source", "knowledge_base"),
                "score": round(float(score), 3),
                "bm25_score": round(bm25_scores.get(idx, 0.0), 3),
                "vector_score": round(vec_scores.get(idx, 0.0), 3),
                "dense_score": round(dense_scores.get(idx, 0.0), 3),
                "snippet": snippet,
                "content": content,
            })

        if use_reranker and stage1_results:
            return self.reranker.rerank(query, stage1_results, top_k=top_k)
        return stage1_results[:top_k]


class DomainRAGEngine:
    """Multi-domain Hybrid RRF RAG engine with chunking & file ingestion."""

    def __init__(self, domains_dir: Optional[Path] = None):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
        self.indices: Dict[str, HybridDomainIndex] = {}
        self.rebuild_all()

    def _load_domain_docs(self, domain_dir: Path) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        kb_path = domain_dir / "knowledge.json"
        if kb_path.exists():
            try:
                with open(kb_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and item.get("content"):
                            docs.append({
                                "title": item.get("title", "Knowledge Entry"),
                                "content": item["content"],
                                "tags": item.get("tags", []),
                                "source": item.get("source", "knowledge.json"),
                            })
            except Exception as e:
                print(f"Notice reading {kb_path}: {e}")

        kb_sub = domain_dir / "knowledge"
        if kb_sub.exists() and kb_sub.is_dir():
            for fp in kb_sub.glob("*"):
                if fp.suffix.lower() in (".md", ".txt") and fp.is_file():
                    try:
                        text = fp.read_text(encoding="utf-8")
                        for c_idx, chunk in enumerate(chunk_text(text)):
                            docs.append({
                                "title": f"{fp.stem.replace('_', ' ').title()} (Part {c_idx + 1})",
                                "content": chunk,
                                "tags": [fp.stem],
                                "source": fp.name,
                            })
                    except Exception:
                        pass

        jsonl_path = domain_dir / "train.jsonl"
        if jsonl_path.exists():
            try:
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        instr = item.get("instruction", "")
                        inp = item.get("input", "")
                        out = item.get("output", "")
                        if instr or out:
                            content = f"{instr}\n{inp}\n{out}".strip()
                            docs.append({
                                "title": instr[:80] or f"Training Example #{i + 1}",
                                "content": content,
                                "tags": [],
                                "source": "train.jsonl",
                            })
            except Exception as e:
                print(f"Notice reading {jsonl_path}: {e}")

        return docs

    def rebuild_domain(self, domain_id: str):
        domain_dir = self.domains_dir / domain_id
        if not domain_dir.exists():
            return
        docs = self._load_domain_docs(domain_dir)
        idx = HybridDomainIndex(domain_id, index_dir=domain_dir)
        idx.build(docs)
        self.indices[domain_id] = idx

    def rebuild_all(self):
        self.indices.clear()
        if not self.domains_dir.exists():
            return
        for d in sorted(self.domains_dir.iterdir()):
            if d.is_dir():
                self.rebuild_domain(d.name)

    def add_knowledge(
        self,
        domain_id: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        source: str = "knowledge.json",
    ) -> Dict[str, Any]:
        domain_dir = self.domains_dir / domain_id
        domain_dir.mkdir(parents=True, exist_ok=True)
        kb_path = domain_dir / "knowledge.json"

        existing: List[Dict[str, Any]] = []
        if kb_path.exists():
            try:
                with open(kb_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []

        redactor = get_pii_redactor()
        clean_title = redactor.redact_text(title.strip()).text
        clean_content = redactor.redact_text(content.strip()).text

        entry = {
            "title": clean_title,
            "content": clean_content,
            "tags": tags or [],
            "source": source,
        }
        existing.append(entry)

        with open(kb_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

        self.rebuild_domain(domain_id)
        return entry

    def ingest_file(
        self,
        domain_id: str,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int = 600,
        overlap: int = 120,
    ) -> int:
        """Parse and chunk an uploaded file (.txt, .md, .docx, .json, .jsonl, .pdf) into RAG."""
        text = extract_text_from_bytes(filename, raw_bytes)
        ext = Path(filename).suffix.lower()

        added = 0
        if ext == ".jsonl":
            for i, line in enumerate(text.splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                content = obj.get("content") or f"{obj.get('instruction', '')}\n{obj.get('output', '')}".strip()
                if content:
                    self.add_knowledge(
                        domain_id,
                        title=obj.get("title") or obj.get("instruction", f"{filename} #{i + 1}")[:80],
                        content=content,
                        tags=obj.get("tags", [Path(filename).stem]),
                        source=filename,
                    )
                    added += 1
        elif ext == ".json":
            loaded = json.loads(text)
            items = loaded if isinstance(loaded, list) else [loaded]
            for i, obj in enumerate(items):
                if isinstance(obj, dict) and obj.get("content"):
                    self.add_knowledge(
                        domain_id,
                        title=obj.get("title", f"{filename} #{i + 1}"),
                        content=obj["content"],
                        tags=obj.get("tags", [Path(filename).stem]),
                        source=filename,
                    )
                    added += 1
        else:
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
            stem = Path(filename).stem.replace("_", " ").title()
            for i, c in enumerate(chunks):
                self.add_knowledge(
                    domain_id,
                    title=f"{stem} (Chunk {i + 1}/{len(chunks)})",
                    content=c,
                    tags=[Path(filename).stem],
                    source=filename,
                )
                added += 1
        return added

    def ingest_url(
        self,
        domain_id: str,
        url: str,
        chunk_size: int = 600,
        overlap: int = 120,
        timeout: int = 10,
        fetcher=None,
    ) -> Dict[str, Any]:
        """Fetch an HTTP/HTTPS web page, parse readable prose & tables, chunk and index into RAG."""
        clean_url = url.strip()
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")

        if fetcher is not None:
            html_text = fetcher(clean_url)
        else:
            resp = requests.get(
                clean_url,
                timeout=timeout,
                headers={"User-Agent": "OmniDomain-RAG-Ingestor/1.0"},
            )
            resp.raise_for_status()
            html_text = resp.text

        soup = BeautifulSoup(html_text, "html.parser")
        page_title = (soup.title.string.strip() if soup.title and soup.title.string else clean_url)
        for tag in soup(["script", "style", "nav", "footer", "aside", "noscript"]):
            tag.decompose()

        blocks: List[str] = []
        for table in soup.find_all("table"):
            rows = []
            for tr in table.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)
            md_tbl = _format_table_rows_markdown(rows)
            if md_tbl:
                blocks.append(md_tbl)
            table.decompose()

        text_elements = soup.find_all(["h1", "h2", "h3", "h4", "p", "li"])
        if text_elements:
            for el in text_elements:
                t = el.get_text(" ", strip=True)
                if len(t) >= 20:
                    blocks.append(t)
        else:
            raw_text = soup.get_text(separator=" ", strip=True)
            if raw_text:
                blocks.append(raw_text)

        full_text = "\n\n".join(blocks).strip()
        chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(f"No readable content extracted from {clean_url}")

        for i, chunk in enumerate(chunks):
            self.add_knowledge(
                domain_id,
                title=f"{page_title[:70]} (Part {i + 1}/{len(chunks)})",
                content=chunk,
                tags=["web", domain_id],
                source=clean_url,
            )

        return {
            "domain_id": domain_id,
            "url": clean_url,
            "title": page_title,
            "chunks_indexed": len(chunks),
        }

    def get_vector_status(self) -> Dict[str, Any]:
        """Return persistent vector.index & reranker diagnostics across registered domains."""
        per_domain: Dict[str, Any] = {}
        for d_id, idx in self.indices.items():
            per_domain[d_id] = {
                "docs": len(idx.docs),
                "vector_index_exists": bool(idx.vector_index_path and idx.vector_index_path.exists()),
                "vector_dim": int(idx.vector_index.embeddings.shape[1]) if idx.vector_index.embeddings.ndim == 2 else 0,
                "backend": idx.vector_index.backend,
                "loaded_from_cache": idx.loaded_vector_from_cache,
                "reranker": idx.reranker.backend_name,
            }
        return per_domain

    def get_domain_knowledge(self, domain_id: str) -> List[Dict[str, Any]]:
        idx = self.indices.get(domain_id)
        if not idx:
            self.rebuild_domain(domain_id)
            idx = self.indices.get(domain_id)
        return idx.docs if idx else []

    def retrieve(self, query: str, domain_id: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if domain_id not in self.indices:
            self.rebuild_domain(domain_id)
        idx = self.indices.get(domain_id)
        return idx.search(query, top_k=top_k) if idx else []

    def retrieve_multi_domain(
        self,
        query: str,
        domain_weights: Dict[str, float],
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        combined: List[Dict[str, Any]] = []
        for domain_id, weight in domain_weights.items():
            hits = self.retrieve(query, domain_id, top_k=top_k)
            for h in hits:
                h_copy = dict(h)
                h_copy["weighted_score"] = round(h["score"] * max(weight, 0.2), 3)
                combined.append(h_copy)

        combined.sort(key=lambda x: -x["weighted_score"])
        return combined[:top_k]


_rag_engine: Optional[DomainRAGEngine] = None


def get_rag_engine(domains_dir: Optional[Path] = None) -> DomainRAGEngine:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = DomainRAGEngine(domains_dir=domains_dir)
    return _rag_engine
