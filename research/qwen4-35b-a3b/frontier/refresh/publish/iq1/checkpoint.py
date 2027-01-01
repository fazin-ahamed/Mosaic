"""Immutable, zero-copy split GGUF assembly. Only download may access the Hub."""
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass, asdict

REPO = "Andy5k/Qwen4-35B-A3B-Mix-GGUF"
REV = "197bec5e27e138520c614efabd92233abbacfd65"
DRAFT = "incoai/Qwen4-35B-A3B-DFlash2"
DREV = "c57d1bbcaafd9d1f76926faeec721d46328d4272"


@dataclass(frozen=True)
class Part:
    source: str
    alias: str
    size: int
    sha256: str

    def verify(self, path):
        if path.stat().st_size != self.size:
            raise ValueError(f"Wrong length for {self.source}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"SHA-256 mismatch for {self.source}")


PARTS = (
    Part("Qwen4-35B-A3B-Mix-00001-of-00002-IQ1_S.gguf", "Mosaic-00001-of-00002.gguf",
         9276284672, "9cc181124093a69d97aa87b5a86740cd525bdbe0e16da5dd34149a3e6cee3668"),
    Part("Qwen4-35B-A3B-Mix-00002-of-00002.gguf", "Mosaic-00002-of-00002.gguf",
         11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    Part("config.json", "draft/config.json", 2072,
         "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    Part("model.safetensors", "draft/model.safetensors", 790326328,
         "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"),
)
VISION = Part("mmproj-F16.gguf", "mmproj-F16.gguf", 899283200,
              "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")


def manifest(vision=False):
    parts = PARTS + ((VISION,) if vision else ())
    return dict(target=REPO, revision=REV, draft=DRAFT, draft_revision=DREV,
                file_bytes=sum(p.size for p in parts), files=[asdict(p) for p in parts])


def inspect(first, second, draft_config):
    from install.gguf import Metadata, model_config
    a, b = [Metadata(p, tensors=True) for p in (first, second)]
    for i, meta in enumerate((a, b)):
        if [meta.values.get("split." + k) for k in ("no", "count", "tensors.count")] != [i, 2, 912]:
            raise ValueError(f"Invalid split metadata for part {i + 1}")
    kinds = list(a.tensors.values())
    if (a.values["general.architecture"] != "qwen4exp" or len(kinds) != 911
            or kinds.count(19) != 72 or kinds.count(29) != 11
            or b.tensors != {"per_layer_token_embd.weight": 20}
            or b.extents["per_layer_token_embd.weight"] != (128, 160003584)):
        raise ValueError("Wrong mixed IQ1 target or PLE table")
    config = model_config(a)["text_config"]
    draft = json.loads(draft_config.read_bytes())
    if (config["num_hidden_layers"] != 40 or config["num_experts"] != 256
            or config["hidden_size"] != draft["hidden_size"] or draft["hidden_size"] != 2048
            or config["vocab_size"] != draft["vocab_size"] or draft["vocab_size"] != 248320
            or draft["architectures"] != ["DFlash2DraftModel"]):
        raise ValueError("Wrong target or incompatible draft geometry")
    return config


def aliases(directory, sources):
    directory.mkdir(parents=True, exist_ok=True)
    for part, file in sources.items():
        dest = directory / part.alias
        dest.parent.mkdir(exist_ok=True)
        if dest.is_symlink() and dest.resolve() == file.resolve():
            continue
        dest.symlink_to(file.resolve(strict=True))
    return directory / PARTS[0].alias


def assemble(location, download=False, vision=False):
    from install.local import prepare_local_model
    from install import paths
    files = {}
    for part in PARTS + ((VISION,) if vision else ()):
        is_draft = part.alias.startswith("draft/")
        if location:
            path = location / ("draft" if is_draft else "") / part.source
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(DRAFT if is_draft else REPO, part.source,
                                         revision=DREV if is_draft else REV,
                                         local_files_only=not download))
        part.verify(path)
        files[part] = path
    inspect(*(files[part] for part in PARTS[:3]))
    identity = hashlib.sha256(str([p.resolve() for p in files.values()]).encode()).hexdigest()
    folder = paths.DATA / "verified" / identity
    first = aliases(folder, files)
    return prepare_local_model(first, draft=folder / "draft", models_dir=paths.MODELS, language_only=not vision,
                               mmproj=folder / VISION.alias if vision else None)


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
