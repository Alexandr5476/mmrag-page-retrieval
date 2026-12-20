import math
import time

import numpy as np
import torch

from baseline import PREFIX
from challenge import read_jsonl, write_jsonl
from windows_ocr import top_pages, windows


@torch.inference_mode()
def encode(encoder, batch):
    t = encoder.tokenizer
    ids = [[t.cls_token_id, *w.ids, t.sep_token_id] for w in batch]
    if max(map(len, ids)) > 512:
        raise ValueError("Window too large")
    features = t.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(encoder.device)
    cls = encoder.model(**features).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()


def build_index(encoder, pages, index, cfg):
    start = time.perf_counter()
    rows = list(windows(read_jsonl(pages), encoder.tokenizer, cfg))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i].text))
    batches = []
    size = cfg["batch"]
    for pos in range(0, len(rows), size):
        group = [rows[i] for i in order[pos:pos+size]]
        batches.append(encode(encoder, group))
        if pos % 100 == 0:
            print(pos + len(group), "/", len(rows), flush=True)
    np.savez(index, vectors=np.vstack(batches)[np.argsort(order)],
             docs=[r.doc for r in rows], pages=[r.page for r in rows])
    return dict(device=encoder.device, pages=len({(w.doc, w.page) for w in rows}),
                chunks=len(rows), index_bytes=index.stat().st_size,
                seconds=time.perf_counter()-start, peak_vram_mib=encoder.peak_mib())


def predict(encoder, index, questions, output):
    with np.load(index) as f:
        docs, pages, vectors = f["docs"], f["pages"], f["vectors"]
    predictions, latencies = [], []
    for q in read_jsonl(questions):
        start = time.perf_counter()
        query = encoder.encode([PREFIX + q["question"]])[0]
        ids = np.flatnonzero(docs == q["doc_id"])
        scores = vectors[ids] @ query
        best = top_pages(pages[ids].tolist(), scores.tolist())
        predictions.append({"question_id": q["question_id"], "page_ids": best})
        latencies.append(1000 * (time.perf_counter()-start))
    write_jsonl(output, predictions)
    return dict(device=encoder.device, questions=len(predictions), search_ms=sum(latencies),
                p95_ms=sorted(latencies)[math.ceil(.95*len(latencies))-1],
                peak_vram_mib=encoder.peak_mib(), latencies_ms=latencies)
