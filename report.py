from statistics import mean
from provider import ROOT, read


def account(label,rows):
    i,o,t=[sum(r[key] for r in rows) for key in ("input","output","tokens")]
    print(label,len(rows),i,o,t,round((.3*i+1.2*o)/1e6,7))


def agents():
    rows=read("agents.json")
    assert len(rows)==24
    chart=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="580" viewBox="0 0 800 580">',
           '<rect width="100%" height="100%" fill="#f7fafc"/><g font-family="Arial" fill="#16293a">',
           '<text x="30" y="38" font-size="23" font-weight="bold">Редактор игровых новостей · 12 сценариев</text>']
    table=["| № | Сценарий | Workflow | Агент | LLM | Инструменты | Токены | Секунды |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    for i,(x,y) in enumerate(zip(rows[::2],rows[1::2]),1):
        assert x["question"]==y["question"]
        def label(r):
            return ("✓ " if r["success"] else "✗ ")+r["answer"].replace("|",",")
        fields=[str(i),x["question"],label(x),label(y)]
        fields.extend(f"{x[k]} / {y[k]}" for k in ("calls","tools","tokens","seconds"))
        table.append("|"+"|".join(fields)+"|")
    (ROOT/"cases.md").write_text("# По каждому запросу\n\nВ парах сначала workflow, затем агент.\n\n"+"\n".join(table),encoding="utf-8")
    for j,(k,title,div) in enumerate([("success","Успешные сценарии, %",.12),("correct","Полные ответы, %",.08),
                                      ("calls","Обращения к LLM",1),("tools","Вызовы инструментов",1),
                                      ("tokens","Токены",1),("seconds","Секунд на задачу",12)]):
        values=[sum(r[k] for r in rows[m::2])/div for m in (0,1)]
        print(k,values)
        y=76+j*83
        chart.append(f'<text x="30" y="{y}" font-weight="bold">{title}</text>')
        for m,(v,color,name) in enumerate(zip(values,["#436087","#067966"],["Workflow","Агент"])):
            top=y+9+m*22
            width=510*v/max(values)
            chart.append(f'<text x="30" y="{top+13}" font-size="14">{name}</text><rect x="134" y="{top}" width="{width}" height="15" rx="3" fill="{color}"/><text x="{145+width}" y="{top+13}" font-size="14">{v:.2f}</text>')
    (ROOT/"comparison.svg").write_text("".join(chart)+"</g></svg>",encoding="utf-8")
    account("HW04",[u for r in rows for u in r["usage"]])


def rag():
    rows=read("rag_results.json")
    assert len(rows)==72
    for i in range(4):
        group=rows[i::4]
        print(group[0]["mode"],[round(mean(r[k] for r in group if r["gold"]),4) for k in ("hit","recall","rr")],
              round(mean(r["chars"] for r in group),2),round(mean(r["rank_ms"]+r["encode_ms"] for r in group),3))
    account("HW05",[r["usage"] for r in rows])
    if (ROOT/"integration.json").exists():
        account("demo",read("integration.json")["usage"])


if __name__=="__main__":
    agents()
    if (ROOT/"rag_results.json").exists(): rag()
