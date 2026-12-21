"""Check pinned PI05 weights and tokenizer; downloads require explicit opt-in."""

import argparse
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "workflows/eval-libero-pi05.json"
POLICY_FILES = (
    "config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json",
    "policy_preprocessor_step_2_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "config.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Explicitly download ~9.35 GB of model weights plus tokenizer files")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    config = json.loads(CONFIG.read_text())["policy"]
    tokenizer = config["options"]["tokenizer"]
    print(f"Model: {config['path']} @ {config['revision']} (~9.35 GB)", flush=True)
    print(f"Tokenizer: {tokenizer['repo_id']} @ {tokenizer['revision']} (requires your Hub access grant)", flush=True)
    print("Uses the Hugging Face cache (HF_HOME/HF_HUB_CACHE); no backbone model weights are needed.", flush=True)
    if args.download:
        # Check gated tokenizer access first, before spending bandwidth on the large model.
        print("Download explicitly enabled. Checking tokenizer access first...", flush=True)
    missing = []
    for repo, revision, filenames in (
        (tokenizer["repo_id"], tokenizer["revision"], TOKENIZER_FILES),
        (config["path"], config["revision"], POLICY_FILES),
    ):
        for filename in filenames:
            try:
                hf_hub_download(repo, filename, revision=revision, local_files_only=not args.download)
            except LocalEntryNotFoundError:
                if args.download:
                    # An online failure may follow successful downloads. Preserve
                    # the network error instead of reporting an offline cache miss.
                    raise
                missing.append(f"{repo}/{filename}")
    if missing:
        print("Missing cached files:\n  " + "\n  ".join(missing))
        parser.exit(1, "No files downloaded. Complete Hub login/access, then explicitly run with --download.\n")
    print("All pinned policy and tokenizer files are cached. Inference can run offline.")


if __name__ == "__main__":
    main()
