"""One run per process so CUDA peaks and cold first queries stay independent."""
import argparse
import sys

from project import CONFIG, DATA, ROOT, SOURCE, STORE, save

sys.path.insert(0, str(SOURCE))
import baseline
from challenge import page_catalog, read_jsonl
from evaluate import evaluate


def check(folder, split):
    result = evaluate(list(read_jsonl(DATA / f"{split}.jsonl")),
                      read_jsonl(folder / f"{split}.jsonl"), page_catalog(DATA / "pages.jsonl"))
    save(folder / f"{split}_metrics.json", result)
    print(result)


def lengths(tokenizer):
    import numpy as np
    sizes = np.array([len(tokenizer.encode(p["ocr_text"], add_special_tokens=False,
                                           truncation=False, verbose=False))
                      for p in read_jsonl(DATA / "pages.jsonl")])
    limit = 512 - tokenizer.num_special_tokens_to_add(pair=False)
    loss = np.maximum(sizes - limit, 0)
    return dict(pages=len(sizes), empty=int(sum(sizes == 0)), capacity=limit,
                total=int(sizes.sum()), mean=float(sizes.mean()),
                percentiles={str(p): float(np.percentile(sizes, p)) for p in [0,25,50,75,90,95,99,100]},
                truncated=int(sum(loss > 0)), truncated_share=float((loss > 0).mean()),
                lost=int(loss.sum()), lost_share=float(loss.sum() / sizes.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG["experiments"])
    parser.add_argument("action", choices=["index", "dev", "test", "lengths", "check", "benchmark"])
    args = parser.parse_args()
    name, action = args.name, args.action
    if action == "benchmark" and name != "qwen":
        parser.error("Benchmark is defined for qwen only")
    if action == "lengths" and name != "baseline":
        parser.error("Run lengths with baseline")
    folder = ROOT / "results" / name
    cfg = CONFIG["experiments"][name]
    pages = DATA / "pages.jsonl"
    index = STORE / (name + ".npz")
    if action == "check":
        for split in ("dev", "test"):
            check(folder, split)
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(CONFIG["seed"])
    print(torch.__version__, torch.cuda.get_device_name())
    if action == "lengths":
        from transformers import AutoTokenizer
        stats = lengths(AutoTokenizer.from_pretrained(STORE / "BAAI"))
        save(folder / "lengths.json", stats)
        print(stats)
        return
    questions = DATA / f"{action}.jsonl"
    output = folder / f"{action}.jsonl"
    if name in ("baseline", "chunks"):
        encoder = baseline.Encoder(STORE / "BAAI")
        if name == "chunks":
            import chunk_search
            if action == "index":
                stats = chunk_search.build_index(encoder, pages, index, cfg)
            else:
                stats = chunk_search.predict(encoder, index, questions, output)
        elif action == "index":
            stats = baseline.build_index(encoder, pages, index, cfg["batch"])
        else:
            stats = baseline.predict(encoder, index, questions, output)
    elif name == "qwen":
        import rerank
        if action == "index":
            parser.error("Qwen has no index. Use dev or test directly.")
        model = rerank.Reranker(cfg)
        docs, seconds = rerank.prepare(pages, cfg)
        if action == "benchmark":
            rerank.benchmark(model, docs, DATA / "dev.jsonl", folder)
            return
        stats = rerank.predict(model, docs, seconds, questions, output)
    save(folder / f"{action}_resources.json", stats)
    print(stats)
    if action != "index":
        check(folder, action)


if __name__ == "__main__":
    main()

