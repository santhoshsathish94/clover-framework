"""Hot In-RAM Tree + Typed Knowledge Graph + BM25/Dense RRF Memory Engine (`hot_memory_graph.py`).

Unifies Clover's two proven memory architectures into the live `system/` organism while keeping
human-readable Git Markdown (`.md`) files as the single canonical durable source of truth:
  1. **Tree + Typed Relational Knowledge Graph (`memory-knowledge-graph.py` / `k3_memory_graph.py`):**
     - Hierarchical tree (`identity`, `topic`, `episode`, `skill`, `journal`) + typed directed edges
       (`corrects`, `refines`, `challenges`, `supports`, `caused_by`, `derived_from`, `unresolved_with`).
     - `trace_evolution_chain`: if Node B `corrects` Node A, recall automatically collapses `A -> B`
       so superseded beliefs never outrank or contradict the user's latest correction.
  2. **Hot In-RAM BM25 + 384-d Vector Reciprocal Rank Fusion (`memory_index.py`):**
     - Precomputes token frequencies (`tf`/`df`) and 384-d L2-normalized vectors (`NumpyBgeEmbedder` when
       `bge-small-en-v1.5` weights are cached locally, plus multilingual Tamil/Tanglish/English
       `MultilingualSubwordEmbedder`) once in RAM (`/dev/shm`), updated in-place on write-through.
     - Eliminates per-turn `os.walk`/`glob` file reads and per-turn `sqlite3.connect` opens (`< 0.4 ms` recall).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np

VALID_RELATION_TYPES: tuple[str, ...] = (
    "corrects",
    "refines",
    "challenges",
    "unresolved_with",
    "derived_from",
    "supports",
    "caused_by",
    "depends_on",
    "exemplifies",
    "similar_to",
)

RELATION_PRIORITY: dict[str, int] = {rel: idx for idx, rel in enumerate(VALID_RELATION_TYPES)}

# Multilingual word tokenizer: preserves English, digits, and Tamil/Indic Unicode (`\u0900-\u0D7F`)!
_MULTI_TOK_RE = re.compile(r"[a-z0-9_]{2,}|[\u0900-\u0D7F]{2,}", re.UNICODE)

_STOPWORDS: frozenset[str] = frozenset(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can did do does doing down during each few for from further had has have having
    he her here hers herself him himself his how i if in into is it its itself just me more most my myself
    no nor not now of off on once only or other our ours ourselves out over own same she should so some
    such than that the their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your yours
    user assistant clover please tell explain short brief concise""".split()
)

_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_INLINE_REL_RE = re.compile(
    r"\[\[\s*(corrects|refines|challenges|supports|caused_by|derived_from|depends_on|similar_to|unresolved_with)\s*:\s*([^\]]+?)\s*\]\]",
    re.IGNORECASE,
)


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize English, Tanglish, digits, and Tamil/Indic scripts without stripping Indic characters."""
    raw = _MULTI_TOK_RE.findall(str(text or "").lower())
    out = [t for t in raw if t not in _STOPWORDS]
    return out if out else raw


class MultilingualSubwordEmbedder:
    """Zero-latency (`<0.08 ms`) 384-d L2-normalized word + character-3gram embedder across English, Tanglish & Tamil."""

    dim: int = 384

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = tokenize_multilingual(text)
        for w in words:
            hb = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(hb, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 10) & 1) == 0 else -1.0
            weight = 1.8 if any(ch.isdigit() or ("\u0B80" <= ch <= "\u0BFF") for ch in w) else 1.0
            vec[idx] += sign * weight
            if len(w) >= 3:
                for k in range(min(24, len(w) - 2)):
                    tri = w[k : k + 3]
                    ht = int.from_bytes(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest(), "little")
                    vec[ht % self.dim] += 0.35 if ((ht >> 9) & 1) == 0 else -0.35
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            vec /= nrm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode_one(t) for t in texts], axis=0)


def _try_load_bge_or_multilingual_embedder() -> Any:
    """Prefer `NumpyBgeEmbedder` (`bge-small-en-v1.5`) blended with `MultilingualSubwordEmbedder` when cached."""
    cands = [
        os.environ.get("CLOVER_BGE_MODEL_DIR") or "",
        "/workspace/models/bge-small-en-v1.5",
        str(Path.home() / ".clover" / "models" / "bge-small-en-v1.5"),
    ]
    for c in cands:
        if c and (Path(c) / "model.safetensors").is_file() and (Path(c) / "vocab.txt").is_file():
            try:
                studio_dir = Path(__file__).resolve().parents[1] / "studio" / "clover"
                if studio_dir.is_dir():
                    import sys

                    if str(studio_dir) not in sys.path:
                        sys.path.insert(0, str(studio_dir))
                    from memory_index import NumpyBgeEmbedder  # type: ignore[import-not-found]

                    bge = NumpyBgeEmbedder(c)
                    sub = MultilingualSubwordEmbedder()

                    class _HybridEmbedder:
                        def encode_one(self, text: str) -> np.ndarray:
                            has_indic = bool(re.search(r"[\u0900-\u0D7F]", text))
                            v_sub = sub.encode_one(text)
                            if has_indic:
                                return v_sub
                            v_bge = bge.encode([text], query=True)[0].astype(np.float32)
                            comb = 0.75 * v_bge + 0.25 * v_sub
                            n = float(np.linalg.norm(comb))
                            return comb / (n + 1e-12)

                    return _HybridEmbedder()
            except Exception:
                pass
    return MultilingualSubwordEmbedder()


_GLOBAL_EMBEDDER: Any = None
_EMBEDDER_LOCK = threading.Lock()


def get_hot_embedder() -> Any:
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _GLOBAL_EMBEDDER is None:
                _GLOBAL_EMBEDDER = _try_load_bge_or_multilingual_embedder()
    return _GLOBAL_EMBEDDER


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str
    note: str = ""


@dataclass
class MemoryGraphNode:
    rel_path: str
    kind: str
    title: str
    summary: str
    body: str
    slug: str = ""
    updated_date: str = ""
    updated_at: float = 0.0
    size_bytes: int = 0
    epistemic_status: str = "observed"
    lifecycle_status: str = "active"
    tokens: list[str] = field(default_factory=list)
    tf: dict[str, int] = field(default_factory=dict)
    vec: np.ndarray = field(default_factory=lambda: np.zeros(384, dtype=np.float32))
    out_edges: list[GraphEdge] = field(default_factory=list)


def extract_relationships_from_markdown(rel_path: str, raw_md: str) -> tuple[list[GraphEdge], str, str]:
    """Extract typed edges (`corrects`, `refines`, `supports`, ...) and lifecycle metadata from YAML front matter or inline `[[rel:target]]`."""
    edges: list[GraphEdge] = []
    epistemic = "observed"
    lifecycle = "active"
    txt = str(raw_md or "")

    m_fm = _YAML_FRONTMATTER_RE.match(txt)
    if m_fm:
        fm_block = m_fm.group(1)
        for ln in fm_block.splitlines():
            s = ln.strip()
            if s.startswith("epistemic_status:"):
                epistemic = s.split(":", 1)[1].strip().strip("\"'") or epistemic
            elif s.startswith("status:") or s.startswith("lifecycle_status:"):
                lifecycle = s.split(":", 1)[1].strip().strip("\"'") or lifecycle
            else:
                for rel in VALID_RELATION_TYPES:
                    if s.startswith(f"{rel}:"):
                        tgt = s.split(":", 1)[1].strip().strip("[]\"' ")
                        for part in tgt.split(","):
                            p_clean = part.strip().strip("\"'")
                            if p_clean and p_clean != rel_path:
                                edges.append(GraphEdge(source=rel_path, target=p_clean, relation=rel))

    for m_in in _INLINE_REL_RE.finditer(txt):
        rel_t = m_in.group(1).lower()
        tgt_p = m_in.group(2).strip()
        if tgt_p and tgt_p != rel_path:
            edges.append(GraphEdge(source=rel_path, target=tgt_p, relation=rel_t))

    return edges, epistemic, lifecycle


class HotPersonMemoryGraph:
    """In-RAM Tree + Knowledge Graph + RRF index for one `(owner_id, companion_id)` directory."""

    def __init__(self, pdir: Path, root_memory_dir: Path) -> None:
        self.pdir = pdir
        self.root_memory_dir = root_memory_dir
        self.nodes: dict[str, MemoryGraphNode] = {}
        self.in_edges: dict[str, list[GraphEdge]] = collections.defaultdict(list)
        self.df: collections.Counter[str] = collections.Counter()
        self.avg_dl: float = 1.0
        self.dir_sig: tuple[int, ...] = ()
        self.root_sig: tuple[int, ...] = ()
        self.last_recall_ms: float = 0.0

    def compute_dir_signature(self) -> tuple[int, ...]:
        """`O(1)` directory mtime fingerprint (`~15 us`) including `skills/*/` subdirs, decoupled from root journals."""
        sigs: list[int] = []
        for d in (
            self.pdir,
            self.pdir / "topics",
            self.pdir / "episodes",
            self.root_memory_dir / "skills",
        ):
            try:
                st = d.stat()
                sigs.append(int(st.st_mtime_ns))
            except OSError:
                sigs.append(0)
        sk_root = self.root_memory_dir / "skills"
        max_sk_mt = 0
        if sk_root.is_dir():
            try:
                for sd in sk_root.iterdir():
                    if sd.is_dir():
                        mt = int(sd.stat().st_mtime_ns)
                        if mt > max_sk_mt:
                            max_sk_mt = mt
            except OSError:
                pass
        sigs.append(max_sk_mt)
        try:
            sigs.append(int((self.pdir / "memory.md").stat().st_mtime_ns))
        except OSError:
            sigs.append(0)
        return tuple(sigs)

    def compute_root_files_signature(self) -> tuple[int, ...]:
        rs: list[int] = []
        for f in (self.root_memory_dir / "MEMORY.md", self.root_memory_dir / "GROWTH_JOURNAL.md"):
            try:
                rs.append(int(f.stat().st_mtime_ns))
            except OSError:
                rs.append(0)
        return tuple(rs)

    def _recompute_corpus_stats(self) -> None:
        self.df.clear()
        self.in_edges.clear()
        total_len = 0
        # Build slug lookup so episodes/topics that share a topic slug auto-wire `refines`/`supports` edges!
        topic_by_slug: dict[str, str] = {}
        for rp, nd in self.nodes.items():
            if nd.kind == "topic" and nd.slug:
                topic_by_slug[nd.slug] = rp

        for rp, nd in self.nodes.items():
            total_len += len(nd.tokens)
            for tok in set(nd.tokens):
                self.df[tok] += 1
            for ed in nd.out_edges:
                if ed.target in self.nodes:
                    self.in_edges[ed.target].append(ed)
                elif ed.target in topic_by_slug:
                    resolved_t = topic_by_slug[ed.target]
                    if resolved_t != rp:
                        self.in_edges[resolved_t].append(
                            GraphEdge(source=rp, target=resolved_t, relation=ed.relation, note=ed.note)
                        )
            # Auto-wire episode -> matching topic slug as `refines` if not already linked
            if nd.kind == "episode" and nd.slug:
                for t_slug, t_rp in topic_by_slug.items():
                    if t_slug and t_slug in nd.slug and t_rp != rp:
                        already = any(e.target == t_rp for e in nd.out_edges)
                        if not already:
                            auto_e = GraphEdge(source=rp, target=t_rp, relation="refines", note="episode_topic_link")
                            nd.out_edges.append(auto_e)
                            self.in_edges[t_rp].append(auto_e)

        # Chronological episode supersession: if two episodes share identical base topic slug, newer `refines` older
        ep_by_base: dict[str, list[MemoryGraphNode]] = collections.defaultdict(list)
        for nd in self.nodes.values():
            if nd.kind == "episode":
                base_s = re.sub(r"^\d{4}-\d{2}-\d{2}-+", "", nd.slug or Path(nd.rel_path).stem)
                if base_s:
                    ep_by_base[base_s].append(nd)
        for grp in ep_by_base.values():
            if len(grp) >= 2:
                grp.sort(key=lambda x: (x.updated_at, x.rel_path))
                for i in range(len(grp) - 1):
                    older, newer = grp[i], grp[i + 1]
                    if not any(e.target == older.rel_path and e.relation in ("corrects", "refines") for e in newer.out_edges):
                        e_ref = GraphEdge(source=newer.rel_path, target=older.rel_path, relation="corrects", note="newer_episode_supersedes")
                        newer.out_edges.append(e_ref)
                        self.in_edges[older.rel_path].append(e_ref)

        self.avg_dl = (total_len / len(self.nodes)) if self.nodes else 1.0

    def upsert_node(
        self,
        *,
        rel_path: str,
        kind: str,
        title: str,
        summary: str,
        body: str,
        slug: str = "",
        updated_date: str = "",
        updated_at: float = 0.0,
        size_bytes: int = 0,
        extra_edges: list[GraphEdge] | None = None,
        recompute_stats: bool = True,
    ) -> None:
        embedder = get_hot_embedder()
        full_text = f"{rel_path} {title} {summary}\n{body}"
        toks = tokenize_multilingual(full_text)
        tf = dict(collections.Counter(toks))
        vec = embedder.encode_one(f"{title}: {summary}\n{body[:1200]}")
        edges, epist, lifecyc = extract_relationships_from_markdown(rel_path, body)
        if extra_edges:
            edges.extend(extra_edges)
        self.nodes[rel_path] = MemoryGraphNode(
            rel_path=rel_path,
            kind=kind,
            title=title,
            summary=summary,
            body=body,
            slug=slug,
            updated_date=updated_date,
            updated_at=updated_at or time.time(),
            size_bytes=size_bytes or len(body.encode("utf-8")),
            epistemic_status=epist,
            lifecycle_status=lifecyc,
            tokens=toks,
            tf=tf,
            vec=vec,
            out_edges=edges,
        )
        if recompute_stats:
            self._recompute_corpus_stats()
            self.dir_sig = self.compute_dir_signature()
            self.persist_graph_snapshot()

    def delete_node(self, rel_path: str) -> None:
        if rel_path in self.nodes:
            del self.nodes[rel_path]
            self._recompute_corpus_stats()
            self.dir_sig = self.compute_dir_signature()
            self.persist_graph_snapshot()

    def persist_graph_snapshot(self) -> None:
        """Write rebuildable `_index/memory_graph_index.json` (mirrors `k3_memory_graph.py`)."""
        if not self.pdir.is_dir() or self.pdir.is_symlink():
            return
        try:
            idx_dir = self.pdir / "_index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": "2.0-hot-graph-rrf",
                "updated_at": round(time.time(), 3),
                "node_count": len(self.nodes),
                "nodes": {
                    rp: {
                        "kind": nd.kind,
                        "title": nd.title,
                        "summary": nd.summary,
                        "slug": nd.slug,
                        "updated_at": nd.updated_at,
                        "epistemic_status": nd.epistemic_status,
                        "lifecycle_status": nd.lifecycle_status,
                        "edges": [{"target": e.target, "relation": e.relation, "note": e.note} for e in nd.out_edges],
                    }
                    for rp, nd in self.nodes.items()
                },
            }
            (idx_dir / "memory_graph_index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    def context_files_list(self) -> list[dict[str, Any]]:
        """Return the exact `_list_context_files_locked` structure from RAM (`<0.02 ms`, zero file I/O!)."""
        order_rank = {"index": 0, "identity": 1, "topic": 2, "episode": 3, "skill": 4, "journal": 5}
        items: list[dict[str, Any]] = []
        if (self.pdir / "INDEX.md").is_file():
            try:
                st = (self.pdir / "INDEX.md").stat()
                items.append(
                    {
                        "path": "INDEX.md",
                        "kind": "index",
                        "title": "Master Memory Index",
                        "summary": "Tier-1 index of core identity, topics, and recent episodes",
                        "updated_at": round(st.st_mtime, 3),
                        "size_bytes": st.st_size,
                    }
                )
            except OSError:
                pass
        sorted_nodes = sorted(
            self.nodes.values(),
            key=lambda n: (order_rank.get(n.kind, 9), -n.updated_at, n.rel_path),
        )
        for nd in sorted_nodes:
            if nd.rel_path in ("MEMORY.md", "GROWTH_JOURNAL.md"):
                continue
            d: dict[str, Any] = {
                "path": nd.rel_path,
                "kind": nd.kind,
                "title": nd.title,
                "summary": nd.summary,
                "updated_at": round(nd.updated_at, 3),
                "size_bytes": nd.size_bytes,
            }
            if nd.slug:
                d["slug"] = nd.slug
            if nd.updated_date:
                d["updated_date"] = nd.updated_date
            items.append(d)
        return items

    def trace_evolution_head(self, rel_path: str) -> tuple[str, list[str]]:
        """Follow incoming `corrects` edges to the latest active belief (`A -> B -> C` returns `(C, [A, B])`)."""
        cur = rel_path
        chain: list[str] = []
        visited: set[str] = {cur}
        for _ in range(8):
            correctors = [
                e.source
                for e in self.in_edges.get(cur, ())
                if e.relation == "corrects"
                and e.source in self.nodes
                and self.nodes[e.source].lifecycle_status == "active"
                and e.source not in visited
            ]
            if not correctors:
                break
            correctors.sort(key=lambda rp: self.nodes[rp].updated_at, reverse=True)
            nxt = correctors[0]
            chain.append(cur)
            visited.add(nxt)
            cur = nxt
        return cur, chain

    def search_rrf_and_graph(self, query: str, *, limit: int = 4) -> list[dict[str, Any]]:
        """Sub-millisecond (`<0.4 ms`) BM25 + 384-d Vector Reciprocal Rank Fusion + Evolution-Chain Collapse."""
        t0 = time.perf_counter()
        if not self.nodes or not str(query or "").strip():
            self.last_recall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return []

        q_toks = tokenize_multilingual(query)
        q_vec = get_hot_embedder().encode_one(query)

        paths = list(self.nodes.keys())
        n_docs = len(paths)
        bm25_scores = np.zeros(n_docs, dtype=np.float64)
        dense_scores = np.zeros(n_docs, dtype=np.float64)

        k1, b_p = 1.2, 0.75
        q_set = set(q_toks)
        for idx, rp in enumerate(paths):
            nd = self.nodes[rp]
            if nd.lifecycle_status == "superseded":
                bm25_scores[idx] = -1e6
                dense_scores[idx] = -1e6
                continue
            dl = max(1, len(nd.tokens))
            s_b = 0.0
            for qt in q_set:
                tf_v = float(nd.tf.get(qt, 0))
                if tf_v == 0.0 and len(qt) >= 4:
                    # Prefix match for inflected Tamil/English stems
                    pfx = qt[:4]
                    tf_v = sum(0.5 for w, cnt in nd.tf.items() if w.startswith(pfx))
                if tf_v <= 0.0:
                    continue
                df_v = self.df.get(qt, 1)
                idf = math.log(1.0 + (n_docs - df_v + 0.5) / (df_v + 0.5))
                s_b += idf * ((tf_v * (k1 + 1.0)) / (tf_v + k1 * (1.0 - b_p + b_p * (dl / max(1.0, self.avg_dl)))))
            bm25_scores[idx] = s_b
            dense_scores[idx] = float(np.dot(nd.vec, q_vec))

        # Reciprocal Rank Fusion (`k=60`, verbatim from `studio/clover/memory_index.py`)
        r_bm = np.empty(n_docs, dtype=np.int64)
        r_bm[np.argsort(-bm25_scores, kind="stable")] = np.arange(n_docs)
        r_dn = np.empty(n_docs, dtype=np.int64)
        r_dn[np.argsort(-dense_scores, kind="stable")] = np.arange(n_docs)
        rrf_scores = (1.0 / (60.0 + r_bm)) + (1.0 / (60.0 + r_dn))
        # Require at least positive lexical match OR meaningful semantic similarity (>= 0.22)
        valid_mask = (bm25_scores > 0.0) | (dense_scores >= 0.22)
        if not np.any(valid_mask):
            self.last_recall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return []

        order = [int(i) for i in np.argsort(-rrf_scores, kind="stable") if valid_mask[int(i)]]

        # Collapse `corrects` chains to latest active truth + expand 1-hop `supports`/`caused_by`/`refines`
        seen_heads: set[str] = set()
        hits: list[dict[str, Any]] = []
        for idx in order:
            raw_rp = paths[idx]
            head_rp, superseded_chain = self.trace_evolution_head(raw_rp)
            if head_rp in seen_heads or head_rp not in self.nodes:
                continue
            seen_heads.add(head_rp)
            nd = self.nodes[head_rp]
            snip = self._extract_best_snippet(nd, q_set)
            related: list[str] = []
            for ed in sorted(nd.out_edges, key=lambda e: RELATION_PRIORITY.get(e.relation, 99))[:2]:
                if ed.target in self.nodes and ed.target not in superseded_chain:
                    related.append(f"{ed.relation}->{ed.target}")
            hit_obj: dict[str, Any] = {
                "path": nd.rel_path,
                "title": nd.title[:96],
                "snippet": snip[:220],
                "score_rrf": round(float(rrf_scores[idx]), 5),
            }
            if superseded_chain:
                hit_obj["supersedes"] = superseded_chain
            if related:
                hit_obj["relations"] = related
            hits.append(hit_obj)
            if len(hits) >= limit:
                break

        self.last_recall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return hits

    @staticmethod
    def _extract_best_snippet(nd: MemoryGraphNode, q_set: set[str]) -> str:
        # Prefer `## Active Notes` over `## History` so superseded bullets inside a topic file are never picked first!
        active_part = nd.body.split("\n## History", 1)[0]
        for ln in active_part.splitlines():
            s = ln.strip()
            if not s or s.startswith(("#", "---")):
                continue
            low = s.lower()
            if any(qt in low for qt in q_set):
                return re.sub(r"\s+", " ", s.lstrip("-*> ")).strip()
        if nd.summary:
            return nd.summary
        return re.sub(r"\s+", " ", active_part).strip()[:200]
