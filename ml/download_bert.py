"""Fetch the optional pretrained model without sending any reviews."""

from huggingface_hub import snapshot_download

from ml.data import ROOT

if __name__ == "__main__":
    print(
        snapshot_download(
            repo_id="nlptown/bert-base-multilingual-uncased-sentiment",
            revision="8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d",
            local_dir=ROOT / "models" / "multilingual",
            allow_patterns=[
                "config.json",
                "tokenizer*.json",
                "special_tokens_map.json",
                "model.safetensors",
                "vocab.txt",
            ],
        )
    )
    if not (ROOT / "models/multilingual/model.safetensors").is_file():
        raise RuntimeError(
            "No safetensors weights available. Leave multilingual mode disabled."
        )
