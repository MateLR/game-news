import json
from statistics import mean
from provider import read
from structured import Fact, ValidationError, workflow


def compare(rows):
    refs = {r["post_id"]: r["fact_kind"] for r in read("data/combined_references.json")}
    print("Режим    N   JSON  Pydantic  Повторы  Итог  Тип факта  Секунды  Токены")
    for mode in ("prompt", "schema"):
        group = [r for r in rows if r["mode"] == mode]
        runs = [r["attempts"] for r in group]
        print(f"{mode:7} {len(group):2} {sum(a[0]['json'] for a in runs):5}"
              f" {sum(a[0]['valid'] for a in runs):8} {sum(len(a)-1 for a in runs):8}"
              f" {sum(a[-1]['valid'] for a in runs):5}"
              f" {sum(r.get('analysis', {}).get('fact_kind') == refs[r['id']] for r in group):9}"
              f" {mean(sum(y['seconds'] for y in a) for a in runs):8.3f}"
              f" {mean(sum(y['tokens'] for y in a) for a in runs):7.1f}")


def controlled():
    source = "Сегодня вышла игра."
    good = dict(main_fact=source, evidence=source, attribution=None, fact_kind="event",
                must_keep=["Сегодня"], has_number=False)
    for change in [dict(extra=1), dict(fact_kind="fake"), dict(must_keep=[]),
                   dict(has_number=True), dict(evidence="Вчера вышла игра.")]:
        try:
            Fact.model_validate({**good, **change}, context={"source":source})
        except ValidationError as e:
            print(change, "→", e.errors()[0]["msg"])
        else:
            raise AssertionError(change)

    def simulate(outputs):
        calls = []
        def ask(messages, **kwargs):
            calls.append(messages[-1]["content"])
            return {"content":outputs.pop(0)}, {}
        result = workflow(source, "schema", ask)
        assert "Исправь" in calls[1]
        print(result["status"], "попыток извлечения", len(result["attempts"]), "всего вызовов", len(calls))
        return result, len(calls)

    draft = dict(headline="Новая игра", rewritten_text=source)
    fixed, count = simulate(["{", json.dumps(good), json.dumps(draft)])
    assert fixed["status"] == "ok" and count == 3
    failed, count = simulate(["{}"]*3)
    assert failed["status"] == "review" and "draft" not in failed and count == 3
    assert workflow(" ", "prompt")["status"] == "no_text"


if __name__ == "__main__":
    compare(read("structured.json"))
    controlled()
