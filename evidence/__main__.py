"""CLI, local desktop demo and stdio server."""

import argparse
import json
from pathlib import Path

from .agent import MODES, Agent
from .records import DEFAULT


def runner(agent, use_graph=False, mode="agent"):
    if use_graph and mode == "agent":
        from .graph import compile_graph

        graph = compile_graph(agent)
        return lambda q: graph.invoke({"question": q})["answer"]
    return lambda q: agent.ask(q, mode)


def main():
    parser = argparse.ArgumentParser(description="研报对读 · 本地多文档取证")
    parser.add_argument(
        "command",
        choices=["ask", "serve", "eval", "mcp", "download"],
        nargs="?",
        default="ask",
    )
    parser.add_argument(
        "question", nargs="?", default="松屿科技和青原电子 2025Q2 的营业收入谁更高？"
    )
    parser.add_argument("--docs", type=Path, default=DEFAULT)
    parser.add_argument("--model", type=Path, help="已下载的本地 BGE 文件夹")
    parser.add_argument("--graph", action="store_true", help="LangGraph 执行器")
    parser.add_argument("--mode", choices=MODES, default="agent")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动服务后打开默认浏览器")
    args = parser.parse_args()
    if args.command == "serve" and args.mode != "agent":
        parser.error("网页使用完整检索流程。请用 ask 或 eval 比较各模式。")
    if args.graph and args.mode != "agent":
        parser.error("图执行器只支持 agent 模式。")
    from .vectors import Encoder, download

    if args.command == "download":
        download(args.model or "local/bge")
        return
    if args.command == "eval" and (args.docs != DEFAULT or args.graph):
        parser.error("固定评测只允许示例文档和同步执行器。图执行器由等价测试核对。")
    model = Encoder(args.model) if args.model else None
    text = args.docs.read_text(encoding="utf-8-sig")
    agent = Agent(text, model)
    ask = runner(agent, args.graph, args.mode)
    if args.command == "serve":
        from .web import serve

        serve(agent, text, args.port, args.graph, runner, args.open)
    elif args.command == "mcp":
        from .tools import make_server

        make_server(agent, ask).run(transport="stdio")
    elif args.command == "eval":
        from .bench import evaluate, summary

        print(
            json.dumps(evaluate(agent, args.mode), ensure_ascii=False, indent=2)
            if args.json
            else summary(agent)
        )
    else:
        r = ask(args.question)
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        else:
            print(r["answer"])
            for item in r["items"]:
                print(
                    item["label"],
                    item.get("display", item["status"]),
                    *item["citations"],
                )
            for source in r["sources"]:
                print(source["ref"], source["title"], source["header"], source["text"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as e:
        raise SystemExit(str(e))
