"""Build arxiv/_dist/arxiv_submission.tar.gz: only the files the build uses,
with all LaTeX comments removed, plus thesis.bbl."""
import re, shutil, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "_dist" / "src"
shutil.rmtree(DIST.parent, ignore_errors=True); DIST.mkdir(parents=True)

def strip(text):
    out = []
    for line in text.split("\n"):
        if re.match(r"^\s*%", line):
            continue                      # whole-line comment: drop
        out.append(re.sub(r"(?<!\\)%.*$", "%", line))  # keep bare % (it suppresses spaces)
    return "\n".join(out)

used, seen = [], set()
def walk(path):
    text = (ROOT / path).read_text()
    for m in re.finditer(r"\\(input|includegraphics)(?:\[[^\]]*\])?\{([^}]*)\}", strip(text)):
        p = m.group(2).replace(r"\resultsdir", "thesis_assets/holdout")
        if m.group(1) == "input" and not p.endswith(".tex"):
            p += ".tex"
        if p in seen: continue
        seen.add(p); used.append(p)
        if p.endswith(".tex"): walk(p)
walk("thesis.tex")

for p in ["thesis.tex"] + used:
    dst = DIST / p; dst.parent.mkdir(parents=True, exist_ok=True)
    if p.endswith(".tex"):
        dst.write_text(strip((ROOT / p).read_text()))
    else:
        shutil.copy2(ROOT / p, dst)
shutil.copy2(ROOT / "thesis.bbl", DIST / "thesis.bbl")

tar = DIST.parent / "arxiv_submission.tar.gz"
with tarfile.open(tar, "w:gz") as tf:
    for f in sorted(DIST.rglob("*")):
        if f.is_file(): tf.add(f, arcname=str(f.relative_to(DIST)))
import zipfile
zp = DIST.parent / "arxiv_submission.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(DIST.rglob("*")):
        if f.is_file(): zf.write(f, arcname=str(f.relative_to(DIST)))
print(f"zip {zp.stat().st_size/1e6:.1f} MB")
size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
print(f"{len(used)+2} files, {size/1e6:.1f} MB unpacked, tarball {tar.stat().st_size/1e6:.1f} MB")
left = [l for f in DIST.rglob("*.tex") for l in f.read_text().split("\n") if re.search(r"(?<!\\)%.+", l)]
print("comment text remaining:", len(left))
