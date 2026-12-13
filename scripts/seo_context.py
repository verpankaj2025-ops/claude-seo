"""Build a disposable, local LLMLingua-2 overview of SEO findings."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import venv
import tempfile

MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
REVISION = "5f0c82792b7ea14c6484e015b6a072009496b7f2"
KEEP = re.compile(r"https?://|[0-9@|`<>{}]|\b(?:no|not|never|missing|unknown|unverified|blocked|failed|without|critical|high|medium|low|to confirm|not checked)\b", re.I)


def load():
    from llmlingua import PromptCompressor
    local = os.environ.get("SEO_LLMLINGUA_MODEL")
    options = {"trust_remote_code": False}
    if not local:
        options["revision"] = REVISION
    return PromptCompressor(model_name=local or MODEL, use_llmlingua2=True,
                            device_map="cpu", model_config=options)


def compact(text, get_model, rate):
    output = []
    fence = None
    for line in text.splitlines(keepends=True):
        body = line.strip()
        if body.startswith(("```", "~~~")):
            if not fence:
                fence = body[:3]
            elif body.startswith(fence):
                fence = None
            output.append(line)
            continue
        if (fence or len(body) < 240 or len(body) > 12000 or not body[0].isalpha()
                or line[0].isspace() or KEEP.search(body)):
            output.append(line)
            continue
        engine = get_model()
        compressed = engine.compress_prompt(
            [body], rate=rate, force_reserve_digit=True,
            force_tokens=[".", "!", "?", ","],
        )["compressed_prompt"].strip()
        def count(value):
            return len(engine.oai_tokenizer.encode_ordinary(value))
        if compressed and count(compressed) < count(body):
            output.append(compressed + line[len(body):])
        else:
            output.append(line)
    return "".join(output)


def isolated_python():
    root = Path.home() / ".cache" / "claude-seo" / "llmlingua-0.2.2"
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install():
    python = isolated_python()
    venv.create(python.parent.parent, with_pip=True)
    pip = [str(python), "-m", "pip", "install"]
    if sys.platform.startswith("linux"):
        subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu",
                              "torch==2.8.0"], check=True)
    subprocess.run(pip + ["llmlingua==0.2.2", "torch==2.8.0",
                          "transformers==4.48.3", "accelerate==1.5.2"], check=True)
    return subprocess.call([str(python), str(Path(__file__).resolve()), "--warmup"])


def main():
    if sys.argv[1:] == ["--install"]:
        return install()
    if sys.argv[1:] == ["--warmup"]:
        load()
        print("LLMLingua-2 model loaded on CPU.")
        return 0
    if os.environ.get("SEO_CONTEXT_OFF") == "1":
        return 2
    python = isolated_python()
    if python.is_file() and Path(sys.prefix) != python.parent.parent:
        return subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("findings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=0.55)
    args = parser.parse_args()
    if not 0 < args.rate <= 1:
        parser.error("rate must be in (0, 1]")
    folder = args.findings.resolve(strict=True)
    dst = args.output.absolute()
    if dst.is_symlink() or dst.resolve().is_relative_to(folder):
        parser.error("write outside the original findings directory")
    paths = sorted(p for p in folder.glob("*.md") if p.is_file() and not p.is_symlink())
    if not paths or sum(p.stat().st_size for p in paths) > 2_000_000:
        parser.error("expected 1 or more Markdown files, at most 2 MB total")
    model = None

    def engine():
        nonlocal model
        if model is None:
            model = load()
        return model

    original = []
    brief = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        original.append(text)
        brief.append("## Source: " + path.name + "\n" + compact(text, engine, args.rate))
    digest = "# Lossy overview. Verify against source files before use.\n\n" + "\n\n".join(brief)
    if model is None:
        print("No eligible prose. Use original findings.", file=sys.stderr)
        return 2
    encode = model.oai_tokenizer.encode_ordinary
    before = len(encode("\n\n".join(original)))
    after = len(encode(digest))
    if after >= before:
        print("No net savings. Use original findings.", file=sys.stderr)
        return 2
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dst.parent, encoding="utf-8", delete=False) as f:
        f.write(digest)
    os.replace(f.name, dst)
    print(f"LLMLingua-2 cl100k_base {before} -> {after} ({1-after/before:.1%} saved)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Compression unavailable ({type(exc).__name__}). Use original findings.", file=sys.stderr)
        sys.exit(2)
