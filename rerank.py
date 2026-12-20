"""Score every OCR window in the supplied document with Qwen3-Reranker."""
from collections import defaultdict
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from challenge import read_jsonl, write_jsonl
from project import CONFIG, STORE, save
from windows_ocr import windows, top_pages

# Transformers example at https://huggingface.co/Qwen/Qwen3-Reranker-4B
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements '
          'based on the Query and the Instruct provided. Note that the answer can only '
          'be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = "Given a web search query, retrieve relevant passages that answer the query"


def prepare(pages, cfg):
    t = AutoTokenizer.from_pretrained(STORE / "BAAI")
    start = time.perf_counter()
    docs = defaultdict(list)
    params = CONFIG["experiments"][cfg["windows_from"]]
    for w in windows(read_jsonl(pages), t, params):
        docs[w.doc].append((w.page, w.text))
    return docs, time.perf_counter() - start


class Reranker:
    def __init__(self, cfg, load=True):
        self.cfg = cfg
        path = STORE / "qfiles"
        self.t = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.prefix = self.t.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.t.encode(SUFFIX, add_special_tokens=False)
        self.columns = [self.t.convert_tokens_to_ids(x) for x in ("no", "yes")]
        if load:
            self.model = AutoModelForCausalLM.from_pretrained(
                path, device_map={"": 0}, dtype=getattr(torch, cfg["dtype"]),
                attn_implementation="sdpa",
            ).eval()
            assert self.model.device.type == "cuda"

    def pairs(self, query, rows):
        strings = [f"<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {s}" for _, s in rows]
        ids = self.t(strings, padding=False, truncation=False,
                     return_attention_mask=False)["input_ids"]
        pairs = [(p, self.prefix + x + self.suffix) for (p, _), x in zip(rows, ids, strict=True)]
        pairs.sort(key=lambda item: -len(item[1]))
        if len(pairs[0][1]) > 8192:
            raise ValueError("Pair longer than 8192 tokens")
        return pairs

    @torch.inference_mode()
    def scores(self, pairs, batch):
        scores = []
        i = 0
        while i < len(pairs):
            n = len(pairs[i][1])
            size = max(1, min(batch, self.cfg["token_budget"] // n,
                              self.cfg["attention_budget"] // (n*n)))
            ids = [x for _, x in pairs[i:i+size]]
            inputs = self.t.pad({"input_ids": ids}, padding=True, return_tensors="pt",
                                verbose=False).to("cuda")
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
            binary = logits[:, -1, self.columns].float()
            scores.append(binary.log_softmax(dim=-1)[:, 1].exp())
            i += len(ids)
            # Release unused allocator blocks before Windows starts paging GPU memory.
            if torch.cuda.memory_reserved() > 9600 * 2**20:
                del inputs, logits, binary
                torch.cuda.empty_cache()
        values = torch.cat(scores).tolist()
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite probability")
        return values


def benchmark(model, docs, questions, folder):
    # Compare the same set of 48 long pairs from a single dev document.
    q = max(read_jsonl(questions), key=lambda q: len(docs[q["doc_id"]]))
    pairs = model.pairs(q["question"], docs[q["doc_id"]])[:48]
    model.scores(pairs[:4], 4)
    results = []
    for batch in (4, 8, 12, 16):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.scores(pairs, batch)
        item = dict(batch=batch, seconds=time.perf_counter()-start,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(item, flush=True)
        results.append(item)
        save(folder / "benchmark.json", dict(dev_query=q["question_id"], pairs=len(pairs),
                                             lengths=[len(x) for _, x in pairs], runs=results))


def predict(model, docs, seconds, questions, output):
    predictions, latencies, counts = [], [], []
    checkpoint = STORE / ("progress_" + output.stem + ".json")
    queries = list(read_jsonl(questions))
    for q in queries:
        start = time.perf_counter()
        pairs = model.pairs(q["question"], docs[q["doc_id"]])
        scores = model.scores(pairs, model.cfg["batch"])
        best = top_pages([p for p, _ in pairs], scores)
        predictions.append(dict(question_id=q["question_id"], page_ids=best))
        latencies.append(1000*(time.perf_counter()-start))
        counts.append(len(pairs))
        save(checkpoint, dict(predictions=predictions, latencies=latencies, counts=counts))
        print(len(counts), "/", len(queries), "pairs", sum(counts),
              "search_s", round(sum(latencies)/1000, 2), flush=True)
    write_jsonl(output, predictions)
    return dict(device="cuda", questions=len(predictions), index_bytes=0,
                indexing_seconds=None, corpus_preparation_s=seconds, pairs=sum(counts),
                pairs_per_query=counts, search_ms=sum(latencies), latencies_ms=latencies,
                p95_ms=sorted(latencies)[math.ceil(.95*len(latencies))-1],
                peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
