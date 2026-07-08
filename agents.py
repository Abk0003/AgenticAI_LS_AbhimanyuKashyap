"""
Three agents, each with one job. They don't share a prompt or a persona,
they share a state dict that graph.py passes between them.

- synthesize_agent: writes the answer, has to tag every sentence with the
  chunk id(s) it's drawing from. If it can't point to a chunk, it has to
  say so instead of making something up.
- verify_agent: takes the synthesizer's output and independently checks
  each claim against the actual chunk text. Doesn't get to see the
  synthesizer's reasoning, only the final claims + the source chunks, on
  purpose - it should not be talked into agreeing.
- contradiction_agent: separate job entirely, runs over the whole corpus
  (not just what was retrieved for one query) looking for places where two
  sources disagree on the same fact.
"""

import json
import os
import re
from google import genai
from google.genai import types

MODEL = "gemini-3.1-flash-lite"
_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    return _client


def _call(system, user, max_tokens=1200):
    resp = _get_client().models.generate_content(
        model=MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        ),
    )
    return resp.text


def _extract_json(raw):
    # models like to wrap json in markdown fences even when told not to
    raw = raw.strip()
    raw = re.sub(r"^```json\s*|\s*```$", "", raw)
    raw = re.sub(r"^```\s*|\s*```$", "", raw)
    return json.loads(raw)


def synthesize_agent(query, chunks):
    context = "\n\n".join(f"[{c['id']}]: {c['text']}" for c in chunks)
    system = (
        "You answer questions using ONLY the provided source chunks. "
        "Every sentence in your answer must end with the chunk id(s) it "
        "comes from, like this: [source::chunk2]. If the sources don't "
        "cover part of the question, say so explicitly instead of filling "
        "the gap from general knowledge. Do not merge facts from two "
        "chunks into a claim neither chunk supports on its own."
    )
    user = f"Sources:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    return _call(system, user)


def verify_agent(answer, chunks):
    """
    Re-reads the answer against the raw source text and flags any sentence
    whose citation doesn't actually support it. This agent never sees the
    question, only the claim + the chunk it points to - it's checking
    grounding, not correctness of the overall response.
    """
    chunk_lookup = {c["id"]: c["text"] for c in chunks}
    system = (
        "You are a strict fact-checker. You will be given an answer where "
        "each sentence is tagged with a source chunk id, and the raw text "
        "of every chunk. For each sentence, decide if the chunk text "
        "actually supports the claim, partially supports it, or does not "
        "support it at all (including cases where the sentence adds "
        "specifics - like numbers or conditions - that are not in the "
        "chunk). Return ONLY a JSON array, no markdown fences, like: "
        '[{"sentence": "...", "cited_chunk": "...", "verdict": "supported|partial|unsupported", '
        '"reason": "short reason"}]'
    )
    user = (
        f"Answer to check:\n{answer}\n\n"
        f"Chunk texts:\n" + "\n".join(f"[{k}]: {v}" for k, v in chunk_lookup.items())
    )
    raw = _call(system, user, max_tokens=1500)
    try:
        return _extract_json(raw)
    except json.JSONDecodeError:
        return [{"sentence": "(verifier output could not be parsed)", "cited_chunk": "",
                  "verdict": "unsupported", "reason": raw[:200]}]


def contradiction_agent(store, topic_hint=None):
    """
    Scans across sources (not limited to one query's retrieved chunks) for
    factual disagreements. topic_hint narrows it if the user is asking
    about something specific, otherwise it just compares every source
    pairwise on overlapping topics found via retrieval.
    """
    sources = store.all_sources()
    if len(sources) < 2:
        return []

    pairs_flagged = []
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            src_a, src_b = sources[i], sources[j]
            chunks_a = store.get_by_source(src_a)
            chunks_b = store.get_by_source(src_b)

            # only bother sending chunks that are topically close, cheap filter
            # using overlap of retrieval against each other's text
            relevant_b = []
            for ca in chunks_a:
                relevant_b.extend(store.search(ca["text"], k=2))
            relevant_b = [c for c in relevant_b if c["source"] == src_b]

            if not relevant_b:
                continue

            text_a = "\n".join(f"[{c['id']}]: {c['text']}" for c in chunks_a)
            text_b = "\n".join(f"[{c['id']}]: {c['text']}" for c in {c['id']: c for c in relevant_b}.values())

            system = (
                "Compare the two source documents below. List only genuine "
                "factual contradictions - same topic, different stated fact "
                "(different numbers, different eligibility, different "
                "deadlines etc). Ignore stylistic differences or one doc "
                "simply covering something the other doesn't. Return ONLY "
                'a JSON array, no markdown fences: [{"topic": "...", '
                '"source_a_claim": "...", "source_b_claim": "...", '
                '"chunk_a": "...", "chunk_b": "..."}]. Return [] if none.'
            )
            user = f"Document A ({src_a}):\n{text_a}\n\nDocument B ({src_b}):\n{text_b}"
            raw = _call(system, user, max_tokens=1000)
            try:
                found = _extract_json(raw)
                for f in found:
                    f["source_a"] = src_a
                    f["source_b"] = src_b
                pairs_flagged.extend(found)
            except json.JSONDecodeError:
                continue

    return pairs_flagged