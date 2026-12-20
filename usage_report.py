from provider import read


def account():
    rows = read("structured.json")
    groups = {"Извлечение": [a for r in rows for a in r["attempts"]],
              "Черновики": [r["draft_usage"] for r in rows if "draft_usage" in r]}
    for name in ("direct", "mcp"):
        groups[name] = [u for t in read(name+".json")["tests"] for u in t["usage"]]
    groups["Всего"] = [s for group in groups.values() for s in group]
    for label, group in groups.items():
        i, o, total = [sum(x[k] for x in group) for k in ("input", "output", "tokens")]
        print(label, len(group), i, o, total, round((i*.30+o*1.20)/1e6,7))


if __name__ == "__main__":
    account()
