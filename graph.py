"""
Orchestration. This is a Supervisor pattern: a router node looks at the
verifier's output and decides whether to accept the answer, send it back
to the synthesizer with the specific unsupported claims flagged, or give
up after too many retries. It's not a fixed pipeline because the path
through the graph actually depends on what the verifier finds.

State keeps growing as it moves through nodes - nobody needs a shared
memory server for a graph this size, a dict is fine.
"""

from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from agents import synthesize_agent, verify_agent, contradiction_agent


MAX_RETRIES = 2


class GraphState(TypedDict):
    query: str
    chunks: List[dict]
    answer: str
    verification: List[dict]
    retries: int
    contradictions: List[dict]


def retrieve_node(state, store):
    chunks = store.search(state["query"], k=6)
    return {"chunks": chunks}


def synthesize_node(state):
    retry_note = ""
    if state.get("verification"):
        bad = [v for v in state["verification"] if v["verdict"] != "supported"]
        if bad:
            flagged = "\n".join(f"- \"{b['sentence']}\" was flagged: {b['reason']}" for b in bad)
            retry_note = f"\n\nYour previous attempt had unsupported claims:\n{flagged}\nFix these - either ground them properly or remove them."
    answer = synthesize_agent(state["query"] + retry_note, state["chunks"])
    return {"answer": answer, "retries": state.get("retries", 0) + 1}


def verify_node(state):
    verification = verify_agent(state["answer"], state["chunks"])
    return {"verification": verification}


def router(state):
    unsupported = [v for v in state["verification"] if v["verdict"] == "unsupported"]
    if not unsupported or state["retries"] > MAX_RETRIES:
        return "done"
    return "retry"


def contradiction_node(state, store):
    contradictions = contradiction_agent(store)
    return {"contradictions": contradictions}


def build_graph(store):
    g = StateGraph(GraphState)

    g.add_node("retrieve", lambda s: retrieve_node(s, store))
    g.add_node("synthesize", synthesize_node)
    g.add_node("verify", verify_node)
    g.add_node("check_contradictions", lambda s: contradiction_node(s, store))

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", router, {
        "retry": "synthesize",
        "done": "check_contradictions",
    })
    g.add_edge("check_contradictions", END)

    return g.compile()
