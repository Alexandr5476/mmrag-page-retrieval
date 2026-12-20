"""Fetch only the OCR dataset and the official scripts used by the experiments."""
import argparse
import hashlib
import urllib.request

from project import CONFIG, ROOT, SOURCE, STORE


def course():
    manifest = (ROOT / "course.sha256").read_text().splitlines()
    for line in manifest:
        checksum, name = line.split()
        dest = SOURCE / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = ("https://raw.githubusercontent.com/spbuiinod2026/MMRagChallenge/"
                   + CONFIG["teacher"] + "/" + name)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {dest}")
        print("OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", choices=CONFIG["models"], default=[])
    args = parser.parse_args()
    course()
    if args.models:
        from huggingface_hub import snapshot_download
        for key in args.models:
            repo, revision = CONFIG["models"][key]
            snapshot_download(repo, revision=revision, local_dir=STORE / key,
                              allow_patterns=["*.safetensors", "model.safetensors.index.json",
                                              "config.json", "tokenizer*.json", "vocab.*",
                                              "special_tokens_map.json", "merges.txt",
                                              "generation_config.json", "chat_template.jinja"])
