"""Read-only operations shared between the CLI and the stdio process."""
import json
from pathlib import Path
from typing import Annotated
from pydantic import Field, validate_call
from mcp.server.fastmcp import FastMCP

server = FastMCP("Game News")
DATA = Path(__file__).resolve().parent / "data"


def rows(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@server.tool()
@validate_call
def incoming(post_id: Annotated[str, Field(pattern=r"^[0-9]{6}$", strict=True)]) -> dict:
    """Прочитать текст сообщения из входящей очереди по шестизначному ID."""
    for row in rows("incoming.json"):
        if row["post_id"] == post_id:
            return dict(post_id=post_id, text=row["text"][:1800] or None)
    return {"error": "unknown_id"}


@server.tool()
@validate_call
def search(query: Annotated[str, Field(min_length=2, max_length=50, pattern=r"^[\w .’'-]+$", strict=True)]) -> dict:
    """Найти темы архива по подстроке без учёта регистра. Возвращает число и до пяти тем."""
    term = query.strip().casefold()
    if len(term) < 2:
        return {"error": "empty_query"}
    hits = [r for r in rows("archive_topics.json") if term in r["topic"].casefold()]
    return dict(count=len(hits), hits=hits[:5])


@server.tool()
def queue_stats() -> dict:
    """Подсчитать все входящие сообщения, тексты и пустые публикации."""
    records = rows("incoming.json")
    texts = sum(bool(r["text"].strip()) for r in records)
    return dict(total=len(records), texts=texts, empty=len(records)-texts)


FUNCTIONS = {f.__name__: f for f in (incoming, search, queue_stats)}

if __name__ == "__main__":
    server.run(transport="stdio")
