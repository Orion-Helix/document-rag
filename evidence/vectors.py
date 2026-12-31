"""Local-only BGE. Never load Python from a model repository."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
BASE = "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/" + REVISION
FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


def check(data, name):
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"{name} 与指定版本的摘要不符。")


def download(directory):
    import urllib.request

    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        target = root / Path(name).name
        if target.exists():
            check(target.read_bytes(), name)
            continue
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as response:
            data = response.read(26000000)
        check(data, name)
        target.write_bytes(data)


class Encoder:
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(directory)
        for key in FILES:
            check((root / Path(key).name).read_bytes(), key)
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding()
        self.query = lru_cache(256)(self._query)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / "model_quantized.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts):
        import numpy as np

        output = []
        for i in range(0, len(texts), 16):
            batch = self.tok.encode_batch(texts[i : i + 16])
            inputs = {
                name: np.asarray([getattr(e, key) for e in batch], dtype=np.int64)
                for name, key in (
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                )
            }
            cls = self.session.run(None, inputs)[0][:, 0]
            output.append(
                cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-10)
            )
        return np.concatenate(output)

    def _query(self, text):
        return self.encode(["为这个句子生成表示以用于检索相关文章：" + text])[0]
