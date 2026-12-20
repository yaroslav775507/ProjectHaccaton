"""Local handoff archives for the code and the trusted models, distributed separately."""
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256

from src.common import ROOT, MODEL, MAN, read_json, sha


def archive(target, paths):
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        z.mkdir("Project/artifacts/")
        for p in sorted(paths):
            z.write(p, "Project/" + p.relative_to(ROOT).as_posix())
    with ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("archive error")
        for p in paths:
            if sha256(z.read("Project/" + p.relative_to(ROOT).as_posix())).hexdigest() != sha(p):
                raise ValueError("packaging mismatch")
    print(len(paths), "files", target.name, sha(target))


def main():
    allowed = ["src", "configs", "deployment", "tests", "fixtures", "reports", "manifests", "notebooks"]
    paths = [ROOT / f for f in ("README.md", "requirements.txt", "requirements-dev.txt",
                                "Dockerfile", ".dockerignore", ".gitignore")]
    for folder in allowed:
        paths.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and not p.is_symlink() and
                     not set(p.parts).intersection({".ipynb_checkpoints", "__pycache__", ".venv", "runtime"}) and
                     not p.name.startswith(".env") and
                     p.suffix in {".py", ".ipynb", ".md", ".png", ".json", ".example", ".sh"})
    dest = ROOT / "dist"
    dest.mkdir(exist_ok=True)
    source = dest / "MarketScreener-1m-v2-source.zip"
    artifacts = dest / "MarketScreener-1m-v2-models.zip"
    models = []
    results = read_json(ROOT / "reports/v2/comparison.json")
    for key, name in (("v1", "model-manifest.json"), ("v2", "v2/model-manifest.json"),
                      ("flat", "v2/flat-manifest.json")):
        meta = read_json(MAN / name)
        p = MODEL.parent / meta["artifact"]
        if (p.parent != MODEL.parent or p.is_symlink() or sha(p) != meta["sha256"] or
                meta["model_version"] != results["versions"][key]):
            raise ValueError("model digest or reported version mismatch")
        models.append(p)
    archive(source, paths)
    archive(artifacts, models)
    (dest / "SHA256SUMS-v2.txt").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in (source, artifacts))
    )


if __name__ == "__main__":
    main()
