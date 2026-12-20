"""Optional fourth tool, registered only when this entry point is used."""
import asyncio
import sys
from typing import Annotated
from pydantic import Field
from agent import run, server
from news_server import FUNCTIONS
from rag import Encoder, Index, np, ROOT, read, save


@server.tool()
def knowledge(query: Annotated[str, Field(min_length=3,max_length=300)]) -> dict:
    """Семантический поиск по полным текстам новостей и темам. Для вопросов о фактах без ID."""
    hits=index.find(query,encoder.encode([query])[0],"parent")
    return {"sources":[{"id":key,"text":value} for key,value in hits.items()]}


async def main():
    FUNCTIONS["knowledge"]=knowledge
    specs={t.name:t for t in await server.list_tools()}
    question="Используй knowledge. Кто оценил предзаказы GTA VI? Верни компанию и ID источника."
    result=await run(("demo",question,["Sensor Tower","581790"],"ok"),True,specs)
    print(result["answer"])
    save("integration.json",result)


if __name__=="__main__":
    encoder=Encoder()
    index=Index(read("chunks.json"),np.load(ROOT/"vectors.npz")["docs"])
    if "--live" in sys.argv:
        asyncio.run(main())
    else:
        print(knowledge("Кто оценил предзаказы GTA VI?"))
