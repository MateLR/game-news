"""Демонстрация по сохранённым данным. Сетевые запросы не выполняются."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    summary = read("results-combined.json")["summary"]
    for mode, row in summary.items():
        print(f"1. {mode}: {row['successful']}/{row['attempted']} карточек")

    rows = read("structured.json")
    assert len(rows) == 20
    print("2. Проверку прошли", sum(row["attempts"][-1]["valid"] for row in rows),
          "из", len(rows), "после", sum(len(row["attempts"])-1 for row in rows), "повторов")

    for mode in ("direct", "mcp"):
        tests = read(mode+".json")["tests"]
        print("3.", mode, "точных планов", sum(t["correct"] for t in tests), "из", len(tests))

    runs = read("agents.json")
    for mode in ("fixed", "agent"):
        group = [r for r in runs if r["mode"] == mode]
        print("4.", mode, "успешных сценариев", sum(r["success"] for r in group), "из", len(group))
    example = next(r for r in runs if r["scenario"] == "temporary" and r["mode"] == "agent")
    print(example["question"])
    for event in example["events"]:
        if "tool" in event:
            print(event["tool"], event["args"], "→", event["result"].get("error","успех"))
    print("Ответ:", example["answer"])

    results = read("rag_results.json")
    assert len(results) == 72
    for row in results:
        if row["id"] == 3 and row["mode"] in ("dense","parent"):
            print("5.", row["mode"], row["answer"])
    print("Ответ агента с поиском:", read("integration.json")["answer"])


if __name__ == "__main__":
    main()
