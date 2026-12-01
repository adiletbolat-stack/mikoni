"""Labeled retrieval queries and measured evaluation for the isolated RAG demo."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from mikoni_rag_demo import demo_data_dir
from mikoni_retrieval import RetrievalConfig, RetrievalEngine
from mikoni_sqlite import MemoryRepository, RepositoryError, SCHEMA_VERSION
from mikoni_vector_index import ChromaVectorStore, SentenceTransformerProvider, VectorIndexError, load_vector_config

LABELED_QUERIES: tuple[dict[str, str], ...] = (
    {"query": "What separates secure remote shell access from clear text terminal access?", "expected_path": "networking/ssh-telnet.md", "topic": "ssh-telnet", "expected_content": "SSH encrypts the session; Telnet transmits it without transport encryption."},
    {"query": "Which syslog severity is most urgent and which one means debug detail?", "expected_path": "monitoring/syslog-severity.md", "topic": "syslog-severity", "expected_content": "Severity levels run from emergency 0 to debug 7."},
    {"query": "What do the three letters in AAA mean for access control?", "expected_path": "monitoring/aaa.md", "topic": "aaa", "expected_content": "Authentication, authorization, and accounting."},
    {"query": "How can flow records show traffic volume without storing each packet payload?", "expected_path": "monitoring/netflow.md", "topic": "netflow", "expected_content": "Flow summaries describe conversations and counters rather than full payloads."},
    {"query": "How do the vulnerability identifier and severity score differ?", "expected_path": "cybersecurity/cve-cvss.md", "topic": "cve-cvss", "expected_content": "CVE names a vulnerability; CVSS scores severity and is not risk by itself."},
    {"query": "What security goals are confidentiality, integrity and availability?", "expected_path": "cybersecurity/cia-triad.md", "topic": "cia-triad", "expected_content": "The CIA triad describes confidentiality, integrity, and availability."},
    {"query": "Why can a hash verify data but not decrypt it?", "expected_path": "cryptography/hashing.md", "topic": "hashing", "expected_content": "A cryptographic hash is one way; encryption is reversible with a key."},
    {"query": "What is the difference between an intrusion detector and a blocker?", "expected_path": "cybersecurity/ids-ips.md", "topic": "ids-ips", "expected_content": "IDS detects and alerts; IPS is deployed inline to block or prevent."},
    {"query": "How does the ATT&CK knowledge base describe attacker behavior?", "expected_path": "cybersecurity/mitre-attack.md", "topic": "mitre-attack", "expected_content": "ATT&CK organizes adversary tactics and techniques observed in real behavior."},
    {"query": "What should responders do first after a confirmed security incident?", "expected_path": "cybersecurity/incident-response.md", "topic": "incident-response", "expected_content": "Follow a prepared lifecycle: preparation, detection, containment, eradication, recovery, lessons."},
    {"query": "What is the purpose of translating a domain name to an address?", "expected_path": "networking/dns.md", "topic": "dns", "expected_content": "DNS resolves names to records such as IP addresses."},
    {"query": "Which protocol assigns an address and gateway automatically on a LAN?", "expected_path": "networking/dhcp.md", "topic": "dhcp", "expected_content": "DHCP leases addresses and other configuration to clients."},
    {"query": "Why is TCP considered reliable compared with a datagram service?", "expected_path": "networking/tcp-udp.md", "topic": "tcp-udp", "expected_content": "TCP provides ordered delivery and retransmission; UDP has lower protocol overhead without those guarantees."},
    {"query": "How does an access control list differ from a stateful firewall rule?", "expected_path": "cybersecurity/firewalls.md", "topic": "firewall", "expected_content": "Firewalls enforce policy; stateful devices track connection state."},
    {"query": "What does NetFlow reveal to a network operator?", "expected_path": "monitoring/netflow.md", "topic": "netflow", "expected_content": "Traffic endpoints, protocol, timing, and byte or packet counters."},
    {"query": "How do certificates help a browser decide it reached the intended server?", "expected_path": "cryptography/tls-certificates.md", "topic": "tls-certificates", "expected_content": "Certificates bind an identity to a public key and are validated through trust chains and hostname checks."},
    {"query": "What is a collision attack against a digest function?", "expected_path": "cryptography/hash-collisions.md", "topic": "hash-collisions", "expected_content": "Finding distinct inputs that produce the same hash digest."},
    {"query": "What is the difference between a threat feed and actionable threat intelligence?", "expected_path": "cybersecurity/threat-intelligence.md", "topic": "threat-intelligence", "expected_content": "Intelligence adds context and relevance to collected indicators."},
)


def evaluate(k: int = 5) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive")
    data_dir = demo_data_dir()
    repository = MemoryRepository(data_dir)
    if not repository.database_path.is_file() or repository.schema_version() != SCHEMA_VERSION:
        raise RepositoryError("Demo database is missing or incompatible")
    vector_config = load_vector_config(data_dir)
    store = ChromaVectorStore(vector_config)
    if store.existing_collection() is None:
        raise VectorIndexError("Demo vector collection is missing")
    import json as _json
    calibration = _json.loads((data_dir / "rag_demo_calibration.json").read_text(encoding="utf-8"))
    engine = RetrievalEngine(
        repository, vector_store=store,
        embedding_provider=SentenceTransformerProvider(vector_config.model_name),
        config=RetrievalConfig(max_cosine_distance=float(calibration["max_cosine_distance"])),
    )
    hits = relevant = reciprocal_ranks = 0
    rows = []
    for item in LABELED_QUERIES:
        result = engine.retrieve(item["query"], token_budget=900, force_knowledge_search=True)
        ranked_paths = [candidate.relative_path for candidate in result.candidates[:k]]
        is_hit = item["expected_path"] in ranked_paths
        hits += int(is_hit)
        relevant += len(set(ranked_paths) & {item["expected_path"]})
        reciprocal_ranks += 1 / (ranked_paths.index(item["expected_path"]) + 1) if is_hit else 0
        rows.append({"query": item["query"], "expected_path": item["expected_path"],
                     "retrieved_paths": ranked_paths, "hit_at_k": is_hit,
                     "relevant_content": item["expected_content"],
                     "channels": result.diagnostics.channel_counts})
    count = len(LABELED_QUERIES)
    return {
        "dataset_queries": count, "k": k,
        "recall_at_k": hits / count,
        "precision_at_k": relevant / (count * k),
        "mrr_at_k": reciprocal_ranks / count,
        "results": rows,
        "warning": "Synthetic labeled set; evaluates this demo corpus, not general retrieval quality.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.k), indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RepositoryError, VectorIndexError) as error:
        print(f"Evaluation failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["LABELED_QUERIES", "evaluate"]
