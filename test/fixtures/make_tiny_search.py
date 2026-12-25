"""Generate the tiny-embed and tiny-rank fixtures (random weights, seeded).

Both reuse tiny-clf's tokenizer and carry no manifest.json, so they also cover
inferring the task from config.json. golden.json holds the answers of the
HuggingFace tokenizer + ONNX Runtime in Python, not of ort-server.
    pip install onnx onnxruntime "tokenizers==0.22.*" numpy  # the crate tok_ffi pins
    python test/fixtures/make_tiny_search.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from tokenizers import Tokenizer

HERE = Path(__file__).parent
MAX = 64
VOCAB = sum(1 for _ in open(HERE / "tiny-clf" / "vocab.txt", encoding="utf-8"))
rng = np.random.default_rng(7)


def write(name, size, output, tail, config):
    """Each token's vector depends on its id and its segment, so wrong segment
    ids change the answer."""
    dst = HERE / name
    dst.mkdir(exist_ok=True)
    for f in ("tokenizer.json", "vocab.txt"):
        shutil.copy(HERE / "tiny-clf" / f, dst / f)
    (dst / "tokenizer_config.json").write_text(json.dumps({"model_max_length": MAX}))
    (dst / "config.json").write_text(json.dumps({"model_type": "bert", **config}))
    init = [
        nh.from_array(rng.normal(size=(VOCAB, size)).astype(np.float32), "ids_w"),
        nh.from_array(rng.normal(size=(2, size)).astype(np.float32), "types_w"),
    ]
    nodes = [
        h.make_node("Gather", ["ids_w", "input_ids"], ["a"]),
        h.make_node("Gather", ["types_w", "token_type_ids"], ["b"]),
        h.make_node("Mul", ["a", "b"], ["tokens"]),
        *tail,
    ]
    ins = [
        h.make_tensor_value_info(n, T.INT64, ["batch", "seq"])
        for n in ("input_ids", "attention_mask", "token_type_ids")
    ]
    graph = h.make_graph(nodes, name, ins, [output], init)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, dst / "model.onnx")
    return dst, ort.InferenceSession(str(dst / "model.onnx"))


def run(session, enc):
    return session.run(
        None,
        {
            "input_ids": np.array([enc.ids], np.int64),
            "attention_mask": np.ones((1, len(enc.ids)), np.int64),
            "token_type_ids": np.array([enc.type_ids], np.int64),
        },
    )[0]


tok = Tokenizer.from_file(str(HERE / "tiny-clf" / "tokenizer.json"))
assert tok.padding is None
tok.enable_truncation(MAX)  # longest_first, HuggingFace's truncation=True

dst, session = write(
    "tiny-embed",
    8,
    h.make_tensor_value_info("last_hidden_state", T.FLOAT, ["batch", "seq", 8]),
    [h.make_node("Identity", ["tokens"], ["last_hidden_state"])],
    {"architectures": ["BertModel"]},
)
golden = []
for text in ("hello world", "caf\u00e9 \u4f60\u597d \U0001F680", "", "a b c d e f g h " * 10):
    enc = tok.encode(text)
    hidden = run(session, enc)[0]
    unit = lambda v: (v / np.linalg.norm(v)).tolist()  # noqa: E731
    golden.append(
        {
            "input": text,
            "tokens": len(enc.ids),
            "truncated": len(enc.overflowing) > 0,
            "mean": unit(hidden.mean(axis=0)),
            "cls": unit(hidden[0]),
            "mean_raw": hidden.mean(axis=0).tolist(),
        }
    )
(dst / "golden.json").write_text(json.dumps(golden, indent=1))

dst, session = write(
    "tiny-rank",
    8,
    h.make_tensor_value_info("logits", T.FLOAT, ["batch", 1]),
    [
        h.make_node("ReduceMean", ["tokens"], ["m"], axes=[1], keepdims=0),
        # ReduceSum takes its axes as an input from opset 13 on.
        h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([1], np.int64))),
        h.make_node("ReduceSum", ["m", "ax"], ["logits"], keepdims=1),
    ],
    {"architectures": ["BertForSequenceClassification"], "id2label": {"0": "LABEL_0"}},
)
query = "where is the red bicycle"
docs = ["the bicycle is by the wall", "tax return", "one two three four five six " * 10, "caf\u00e9"]
scores, cut = [], []
for d in docs:
    enc = tok.encode(query, d)
    scores.append(float(run(session, enc)[0][0]))
    cut.append(len(enc.overflowing) > 0)
(dst / "golden.json").write_text(
    json.dumps({"query": query, "documents": docs, "scores": scores, "truncated": cut}, indent=1)
)
