# notebooklm-plus

A small multi-agent system for asking questions over a folder of documents,
built for the Agentic AI capstone. Started as "let's clone NotebookLM" and
turned into "let's fix the two things about NotebookLM that actually bug
me": it writes confident answers that drift from what the source actually
says, and if you feed it two documents that disagree with each other it
just... picks one and doesn't tell you.

## The problem, specifically

Ask NotebookLM something that spans two of your sources and it'll happily
merge them into one clean paragraph. Looks great. But there's no way to
tell which sentence came from which doc, and no mechanism that catches it
if the model quietly invents a number that isn't in either source. If your
sources actively contradict each other (an old policy doc + a newer memo
that updates it, say), it silently resolves the conflict for you instead
of flagging it. For anything you're actually going to rely on - policy
docs, research notes, financial filings - that's the failure mode that
matters.

## What this does differently

Three agents, each with a narrow job, wired through LangGraph:

1. **Synthesizer** - answers the question from retrieved chunks, and has
   to tag every sentence with the exact chunk id it came from.
2. **Verifier** - a *separate* pass that re-reads each claim against the
   raw chunk text and marks it supported / partial / unsupported. It never
   sees the synthesizer's reasoning, only the finished claim + the source
   text, so it can't just agree with itself.
3. **Contradiction detector** - runs independently of any single query,
   compares documents pairwise across the whole corpus, and surfaces
   places where two sources state different facts about the same thing
   (different deadlines, different numbers, different eligibility rules).

## Orchestration pattern: Supervisor

This isn't a fixed pipeline. A router node reads the verifier's output and
decides what happens next:

```
retrieve -> synthesize -> verify --[unsupported claims found]--> synthesize (retry, told what was wrong)
                              \--[clean, or 2 retries used]--> contradiction check -> done
```

The retry loop is the reason it's a Supervisor pattern and not a Pipeline:
the path through the graph is a runtime decision made by inspecting agent
output, not a fixed sequence of steps.

## Why TF-IDF instead of embeddings

No API cost for indexing, no model download, and for the kind of documents
this is aimed at (policy docs, contracts, meeting notes) exact terms like
"90 days" or "Section 4" matter more than they do for embeddings to pick
up on well. Swapping in a real embedding model later is a one-line change
in `store.py` if the corpus gets bigger or fuzzier.

## Running it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your-key-here
python main.py "How many days can I work remotely and how much leave carries over?"
```

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) - the free tier is enough to run this comfortably.

Drop your own `.txt`, `.md`, or `.pdf` files into `sample_docs/` (or point
`--docs` at another folder) and ask anything.

The two sample docs in `sample_docs/` are a deliberately outdated HR policy
and a newer memo that changes some of it (remote work days went from 3 to
4 and now covers probation staff, leave carryover went from 0 to 5 days).
Ask a remote-work or leave question and you should see the contradiction
detector catch both.

## Files

- `ingest.py` - loads and chunks source docs
- `store.py` - TF-IDF retrieval over the chunks
- `agents.py` - the three agents (synthesize / verify / detect contradictions)
- `graph.py` - LangGraph state machine wiring the agents together
- `main.py` - CLI entry point

## Known limitations

- TF-IDF retrieval will miss semantically-related-but-differently-worded
  passages; fine for policy-doc-style corpora, less fine for prose.
- Contradiction detection is O(n^2) in number of source documents. Fine
  for a handful of docs, would need batching for a large corpus.
- The verifier catches ungrounded claims but can't catch a source document
  that is itself wrong - garbage in, garbage out, same as any RAG system.