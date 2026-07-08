import argparse
import sys

from ingest import load_corpus
from store import ChunkStore
from graph import build_graph


def run(query, docs_folder):
    chunks = load_corpus(docs_folder)
    if not chunks:
        print(f"no readable .txt/.md/.pdf files found in {docs_folder}")
        sys.exit(1)

    store = ChunkStore(chunks)
    app = build_graph(store)

    result = app.invoke({"query": query, "retries": 0})

    print("\n=== ANSWER ===")
    print(result["answer"])

    print("\n=== GROUNDING CHECK ===")
    bad = [v for v in result["verification"] if v["verdict"] != "supported"]
    if not bad:
        print("every claim checked out against the source chunks.")
    else:
        for b in bad:
            print(f"- [{b['verdict']}] \"{b['sentence']}\" -> {b['reason']}")

    print("\n=== CROSS-DOCUMENT CONTRADICTIONS ===")
    if not result["contradictions"]:
        print("no contradictions found across the corpus.")
    else:
        for c in result["contradictions"]:
            print(f"- topic: {c.get('topic')}")
            print(f"  {c.get('source_a')}: {c.get('source_a_claim')}")
            print(f"  {c.get('source_b')}: {c.get('source_b_claim')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Define 'query' as the positional argument
    parser.add_argument("query", help="question to ask the corpus")
    parser.add_argument("--docs", default="hr_policy_2024.txt", help="folder of source docs")
    args = parser.parse_args()
    run(args.query, args.docs)
