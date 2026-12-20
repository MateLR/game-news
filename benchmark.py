"""Compare both architectures on the ordered Telegram queue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import sys

from editorial import COMBINED_GENERATION, PROFILE, evaluate_combined_news
from workflow import (
    ARCHIVE_SIZE, SOURCE_POINTS, ChatClient, evaluate_news, score_news, update_archive,
)

ROOT = Path(__file__).resolve().parent
ARCHITECTURES = ("one_shot", "sequential")


def setting_from_file(path, name):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError):
        raise ValueError("Не удалось прочитать .env как UTF-8") from None

    value = ""
    for line in lines:
        variable, separator, raw_value = line.strip().removeprefix("export ").partition("=")
        if not separator or variable.strip() != name:
            continue
        try:
            fields = shlex.split(raw_value, comments=True)
        except ValueError:
            raise ValueError(f"Проверь кавычки вокруг {name} в .env") from None
        if len(fields) > 1 or any(character.isspace() for field in fields for character in field):
            raise ValueError(f"В значении {name} в .env не должно быть пробелов")
        value = fields[0] if fields else ""
    return value


def load_client(parser):
    def setting(name):
        return setting_from_file(ROOT / ".env", name) or os.getenv(name, "").strip()

    try:
        base_url = setting("API_BASE_URL")
        model = setting("API_MODEL")
        key = setting("API_KEY")
        if not base_url or not model:
            raise ValueError("Укажи API_BASE_URL и API_MODEL в .env")
        if not key and sys.stdin.isatty():
            key = getpass.getpass("API_KEY (ввод скрыт): ").strip()
        if not key:
            raise ValueError("Укажи API_KEY в .env или окружении")
        return ChatClient(base_url, key, model)
    except ValueError as error:
        parser.error(str(error))


def read_data():
    archive = json.loads((ROOT / "data/archive_topics.json").read_text(encoding="utf-8"))
    queue = json.loads((ROOT / "data/incoming.json").read_text(encoding="utf-8"))
    ids = [post["post_id"] for post in archive + queue]
    if len(archive) != ARCHIVE_SIZE or len(ids) != len(set(ids)):
        raise ValueError("Нужен архив из 20 тем и уникальные ID во всех данных")
    for post in queue:
        if post["source_kind"] not in SOURCE_POINTS or bool(post["text"].strip()) != ("reference" in post):
            raise ValueError(f"Неполная тестовая запись {post['post_id']}")
    return archive, queue


def reference_card(candidate):
    if "reference" not in candidate:
        return None
    label = candidate["reference"]
    topic = candidate["text"].splitlines()[0]
    editorial = {key: label[key] for key in ("category", "impact", "reach", "urgency")}
    comparison = {key: label[key] for key in ("status", "matched_post_id", "new_fact", "reason")}
    return score_news({"topic": topic, **editorial}, comparison, candidate["source_kind"])


def run_case(client, candidate, archives, reference, reference_archive, mode, index, evaluator=evaluate_news):
    order = ARCHITECTURES if index % 2 == 0 else ARCHITECTURES[::-1]
    results = {}
    for architecture in order:
        current_archive = reference_archive if mode == "paired" else archives[architecture]
        result = evaluator(client, architecture, candidate, current_archive)
        result["archive_ids"] = [post["post_id"] for post in current_archive]
        results[architecture] = result
        card = result.get("card")
        if card and mode == "replay":
            archives[architecture] = update_archive(
                current_archive, candidate["post_id"], card["topic"], card["decision"],
            )
        if result.get("fatal"):
            break

    return {"post_id": candidate["post_id"], "reference": reference if mode == "paired" else None,
            "runs": results}


def average(values):
    return round(mean(values), 4) if values else None


def accuracy(rows, field):
    return average([row["reference"][field] == result["card"][field] for row, result in rows])


def summarize(cases, architecture, mode):
    attempted = [(row, row["runs"][architecture]) for row in cases
                 if architecture in row["runs"] and row["runs"][architecture]["outcome"] != "no_text"]
    good = [(row, result) for row, result in attempted if result["outcome"] == "ok"]
    skipped = sum(row["runs"].get(architecture, {}).get("outcome") == "no_text" for row in cases)
    complete_tokens = [result["tokens"] for _, result in attempted if result["tokens"] is not None]
    summary = {
        "attempted": len(attempted),
        "no_text": skipped,
        "successful": len(good),
        "success_rate": round(len(good) / len(attempted), 4) if attempted else None,
        "mean_seconds": average([result["seconds"] for _, result in attempted]),
        "mean_calls": average([result["calls"] for _, result in attempted]),
        "mean_tokens": average(complete_tokens),
        "cases_with_complete_usage": len(complete_tokens),
    }
    if mode == "paired":
        scored = [(row, result) for row, result in attempted if "card" in result]
        positives = [(row, result) for row, result in attempted if row["reference"]["status"] == "duplicate"]
        flags = [(row, result) for row, result in scored if result["card"]["status"] == "duplicate"]
        true_positives = sum(row["reference"]["status"] == "duplicate" for row, _ in flags)
        summary["quality"] = {
            "labeled_successful_cases": len(scored),
            "category_accuracy": accuracy(scored, "category"),
            "status_accuracy": accuracy(scored, "status"),
            "decision_accuracy": accuracy(scored, "decision"),
            "decision_accuracy_including_errors": average([
                "card" in result and result["card"]["decision"] == row["reference"]["decision"]
                for row, result in attempted
            ]),
            "importance_mae": average([
                abs(result["card"]["importance"] - row["reference"]["importance"]) for row, result in scored
            ]),
            "duplicate_true_positives": true_positives,
            "duplicate_reference_count": len(positives),
            "duplicate_flag_count": len(flags),
            "duplicate_precision": round(true_positives / len(flags), 4) if flags else None,
            "duplicate_recall": round(true_positives / len(positives), 4) if positives else None,
            "updates_incorrectly_flagged_as_duplicates": sum(row["reference"]["status"] == "update" for row, _ in flags),
        }
    return summary


def differences(cases):
    results = []
    for case in cases:
        runs = case["runs"]
        if not all("card" in runs.get(name, {}) for name in ARCHITECTURES):
            continue
        one, seq = (runs[name]["card"] for name in ARCHITECTURES)
        fields = ("status", "decision", "category", "importance")
        if any(one[field] != seq[field] for field in fields):
            results.append({
                "post_id": case["post_id"],
                **{name: {key: runs[name]["card"][key] for key in (*fields, "reason")} for name in ARCHITECTURES},
                "reference": case["reference"],
            })
    return results


def add_combined_references(report):
    references = json.loads((ROOT / "data/combined_references.json").read_text(encoding="utf-8"))
    by_id = {row["post_id"]: row for row in references}
    for case in report["cases"]:
        case["editorial_reference"] = by_id.get(case["post_id"])
    for architecture in ARCHITECTURES:
        attempts = [
            (case["runs"][architecture], case["editorial_reference"], case["reference"])
            for case in report["cases"] if case["editorial_reference"] and architecture in case["runs"]
        ]
        scored = [(run, reference) for run, reference, _ in attempts if "analysis" in run]
        report["summary"][architecture]["editorial"] = {
            "extracted_analyses": len(scored),
            "valid_drafts": sum("draft" in run for run, _, _ in attempts),
            "matches_on_all_inputs": {
                field: sum(run.get("card", {}).get(field) == reference[field] for run, _, reference in attempts)
                for field in ("category", "status", "decision")
            },
            "fact_kind_accuracy": average([
                run["analysis"]["fact_kind"] == reference["fact_kind"] for run, reference in scored
            ]),
        }


def paired_cases(client, queue, initial_archive, jobs, evaluator):
    archive = initial_archive
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for offset in range(0, len(queue), jobs):
            pending = []
            for index, candidate in enumerate(queue[offset:offset + jobs], start=offset):
                reference = reference_card(candidate)
                future = executor.submit(run_case, client, candidate, None, reference, archive, "paired", index, evaluator)
                pending.append((candidate, future))
                if reference:
                    archive = update_archive(archive, candidate["post_id"], reference["topic"], reference["decision"])
            yield from ((candidate, future.result()) for candidate, future in pending)


def benchmark(client, initial_archive, queue, mode, jobs=1, *, evaluator=evaluate_news):
    archives = {name: initial_archive for name in ARCHITECTURES}
    reference_archive = initial_archive
    cases = []
    interrupted = False
    try:
        if jobs > 1:
            rows = paired_cases(client, queue, initial_archive, jobs, evaluator)
        else:
            rows = (
                (candidate, run_case(client, candidate, archives, reference_card(candidate),
                                     reference_archive, mode, index, evaluator))
                for index, candidate in enumerate(queue)
            )
        for index, (candidate, case) in enumerate(rows):
            reference = case["reference"]
            cases.append(case)
            status = " / ".join(f"{name}: {row.get('error', row['outcome'])}" for name, row in case["runs"].items())
            print(f"{index + 1}/{len(queue)} {candidate['post_id']} {status}", file=sys.stderr)
            if any(result.get("fatal") for result in case["runs"].values()):
                break
            if reference and mode == "paired":
                reference_archive = update_archive(
                    reference_archive, candidate["post_id"], reference["topic"], reference["decision"],
                )
    except KeyboardInterrupt:
        interrupted = True

    complete = not interrupted and len(cases) == len(queue) and all(
        not result.get("fatal") for case in cases for result in case["runs"].values()
    )
    summary = {name: summarize(cases, name, mode) for name in ARCHITECTURES}
    return {
        "complete": complete, "mode": mode, "model_requested": client.model, "jobs": jobs,
        "usable": complete and all(metrics["successful"] > 0 for metrics in summary.values()),
        "requested_cases": len(queue),
        "summary": summary,
        "differences": differences(cases),
        "final_archives": archives if mode == "replay" else {"reference": reference_archive},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("paired", "replay"), default="paired")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 5), help="Параллельные новости в paired")
    parser.add_argument("--limit", type=int, help="Ограничить число записей для пробного запуска")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--with-rewrite", action="store_true", help="Оценка, главный факт и тестовый черновик")
    args = parser.parse_args()
    if args.mode == "replay" and args.jobs != 1:
        parser.error("Режим replay обрабатывает новости строго последовательно")
    if args.with_rewrite and args.mode != "paired":
        parser.error("Совместный эксперимент запускается в режиме paired")
    archive, queue = read_data()
    if args.limit is not None:
        if not 1 <= args.limit <= len(queue):
            parser.error(f"--limit должен быть от 1 до {len(queue)}")
        queue = queue[:args.limit]
    client = load_client(parser)
    evaluator = evaluate_combined_news if args.with_rewrite else evaluate_news
    report = benchmark(client, archive, queue, args.mode, args.jobs, evaluator=evaluator)
    if args.with_rewrite:
        report.update(experiment="score_extract_rewrite", profile=PROFILE, generation=COMBINED_GENERATION)
        add_combined_references(report)
    report["provider"] = client.provider
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт: {args.output.resolve()}")
    if not report["usable"]:
        print("Для сравнения нужен завершённый прогон с корректными карточками обеих версий.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
