"""Optional LangGraph executor and a stock-agent compatible state patch."""

from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .records import Slot, plan


class State(TypedDict, total=False):
    question: str
    slots: list[Slot]
    results: Annotated[list, add]
    answer: dict


def compile_graph(agent):
    def prepare(state):
        return {"slots": plan(state["question"], agent.subjects)}

    def dispatch(state):
        return [
            Send("search", {"slot": s, "id": i}) for i, s in enumerate(state["slots"])
        ]

    def search(job):
        return {"results": [(job["id"], agent.lookup(job["slot"], "agent"))]}

    def inspect(state):
        if any(agent.missing(state["slots"][i], step) for i, step in state["results"]):
            return "supplement"
        return "verify"

    def supplement(state):
        return {
            "results": [
                (i, agent.lookup(state["slots"][i], "agent", True))
                for i, step in state["results"]
                if agent.missing(state["slots"][i], step)
            ]
        }

    def verify(state):
        groups = [[] for _ in state["slots"]]
        for i, step in state["results"]:
            groups[i].append(step)
        return {
            "answer": agent.finalize(state["question"], state["slots"], groups, "agent")
        }

    graph = StateGraph(State)
    for name, node in [
        ("plan", prepare),
        ("search", search),
        ("supplement", supplement),
        ("verify", verify),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", dispatch, ["search"])
    graph.add_conditional_edges("search", inspect, ["supplement", "verify"])
    graph.add_edge("supplement", "verify")
    graph.add_edge("verify", END)
    return graph.compile()


def stock_node(agent):
    """For parent graphs with a shallow merge reducer on data and metadata."""
    graph = compile_graph(agent)

    def collect(state):
        data = state.get("data", {})
        question = data.get("evidence_query") or data.get("query", "")
        try:
            result = graph.invoke({"question": question})["answer"]
        except ValueError as exc:
            result = {"complete": False, "answer": str(exc), "items": [], "sources": []}
        return {
            "data": {"report_evidence": result},
            "metadata": {"evidence_ready": result["complete"]},
        }

    return collect
