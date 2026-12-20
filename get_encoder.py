from pathlib import Path
import hashlib
import urllib.request

folder=Path(__file__).resolve().parent/"encoder"
folder.mkdir(exist_ok=True)
base="https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/"
for name,expected in [
    ("tokenizer.json","2C3387BE76557BD40970CEC13153B3BBF80407865484B209E655E5E4729076B8"),
    ("onnx/model_quint8_avx2.onnx","98A01D88B7DE996CDEA58C32CA71208C09968D143798814B2EA09D3439DC334F")]:
    path=folder/Path(name).name
    if not path.exists():
        urllib.request.urlretrieve(base+name,path)
    if hashlib.sha256(path.read_bytes()).hexdigest().upper()!=expected:
        raise ValueError(f"Контрольная сумма не совпадает. Проверьте версию {name}")
    print(path.name,"OK")
