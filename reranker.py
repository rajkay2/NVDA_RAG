"""CPU inference for cross-encoder/ms-marco-MiniLM-L-6-v2. Download only on explicit setup."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
DIRECTORY = Path(__file__).resolve().parent / "models" / REVISION
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
}


def assets(download=False):
    paths = []
    for name, expected in FILES.items():
        path = DIRECTORY / Path(name).name
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != expected:
            if not download:
                raise RuntimeError("Missing or invalid MiniLM files. Run python reranker.py first.")
            import httpx
            url = f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/{REVISION}/{name}"
            response = httpx.get(url, follow_redirects=True, timeout=120)
            response.raise_for_status()
            if sha256(response.content).hexdigest() != expected:
                raise RuntimeError(f"Checksum mismatch for {name}")
            DIRECTORY.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        paths.append(str(path))
    return paths


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime as ort
    from tokenizers import Padding, Tokenizer, Truncation

    vocab, weights = assets()
    tokenizer = Tokenizer.from_file(vocab)
    tokenizer.truncation = Truncation(max_length=512)
    tokenizer.padding = Padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return tokenizer.compile(), session


def scores(question, passages):
    """Score joint query/passage pairs. Sigmoid values indicate order, not calibrated confidence."""
    if not passages:
        return []
    tokenizer, session = load_model()
    result = []
    for start in range(0, len(passages), 8):
        pairs = tokenizer.encode_batch([(question, p) for p in passages[start:start+8]])
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        feed = {x.name: np.asarray([getattr(pair, fields[x.name]) for pair in pairs], dtype=np.int64)
                for x in session.get_inputs()}
        logits = session.run(None, feed)[0].reshape(-1)
        if len(logits) != len(pairs) or not np.isfinite(logits).all():
            raise ValueError("Invalid cross-encoder output")
        result.extend((1 / (1 + np.exp(-logits.astype(float)))).tolist())
    return result


if __name__ == "__main__":
    assets(download=True)
    load_model()
    print("MiniLM cross-encoder ready on CPU.")
