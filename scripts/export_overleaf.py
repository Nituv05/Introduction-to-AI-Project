"""Copy the report and the slides into two self-contained folders for Overleaf.

    python scripts/export_overleaf.py ~/Desktop/FER_Overleaf

Every ../ path of report/main.tex and slides/main.tex is rewritten to a local folder
(figures/, tables/), so each folder compiles on its own with XeLaTeX. The output contains face figures (results/figures/faces_*): keep it
out of public repositories.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = ["arch_cnn", "arch_resnet", "arch_convnext", "arch_vit", "regimes", "pipeline"]


def used(tex: str, macro: str) -> set[str]:
    return set(re.findall(r"\\" + macro + r"\{([^}#]+)\}", tex))


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def check_local(tex: str, name: str) -> None:
    bad = [line for line in tex.splitlines() if re.search(r"[{\s]\.\./", line)]
    if bad:
        raise SystemExit(f"{name}: paths outside the folder remain:\n" + "\n".join(bad))


def report(out: Path) -> None:
    src = ROOT / "report"
    tex = (src / "main.tex").read_text()
    tex = tex.replace(r"\IfFileExists{../results/figures/#1.pdf}{\includegraphics[width=#2]{../results/figures/#1.pdf}}",
                      r"\IfFileExists{figures/#1.pdf}{\includegraphics[width=#2]{figures/#1.pdf}}")
    tex = tex.replace(r"\IfFileExists{../results/figures/#1.png}{\includegraphics[width=#2]{../results/figures/#1.png}}",
                      r"\IfFileExists{figures/#1.png}{\includegraphics[width=#2]{figures/#1.png}}")
    tex = re.sub(r"^% Build:.*$", "% Overleaf: compiler XeLaTeX, main document main.tex.", tex, count=1, flags=re.M)
    check_local(tex, "report")
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(tex)
    copy(src / "refs.bib", out / "refs.bib")
    copy(src / "figures" / "hust_logo.png", out / "figures" / "hust_logo.png")
    for f in sorted((src / "tables").glob("*.tex")):
        copy(f, out / "tables" / f.name)
    for name in used(tex, "figfile"):
        copy(ROOT / "results" / "figures" / f"{name}.pdf", out / "figures" / f"{name}.pdf")
    for name in used(tex, "imgfile"):
        copy(ROOT / "results" / "figures" / f"{name}.png", out / "figures" / f"{name}.png")
    for name in ARCH:
        copy(src / "figures" / f"{name}.pdf", out / "figures" / f"{name}.pdf")
        copy(src / "figures" / f"{name}.tex", out / "figures" / "tikz_src" / f"{name}.tex")
    for f in ["preamble.tex", "archstyle.tex"]:
        copy(src / "figures" / f, out / "figures" / "tikz_src" / f)


def slides(out: Path) -> None:
    src = ROOT / "slides"
    tex = (src / "main.tex").read_text()
    reps = [
        (r"\graphicspath{{images/}{../results/figures/}}", r"\graphicspath{{images/}{figures/}}"),
        (r"\IfFileExists{../results/figures/#1.pdf}", r"\IfFileExists{figures/#1.pdf}"),
        (r"\IfFileExists{../results/figures/#1.png}", r"\IfFileExists{figures/#1.png}"),
        (r"\IfFileExists{../report/tables/#1.tex}", r"\IfFileExists{tables/#1.tex}"),
        (r"\input{../report/tables/#1.tex}", r"\input{tables/#1.tex}"),
        (r"\IfFileExists{../report/figures/#1.pdf}{\includegraphics[width=#2]{../report/figures/#1.pdf}}",
         r"\IfFileExists{figures/#1.pdf}{\includegraphics[width=#2]{figures/#1.pdf}}"),
    ]
    for a, b in reps:
        tex = tex.replace(a, b)
    tex = re.sub(r"^% Build:.*$", "% Overleaf: compiler XeLaTeX, main document main.tex.", tex, count=1, flags=re.M)
    check_local(tex, "slides")
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(tex)
    copy(src / "beamerthemeHUST.sty", out / "beamerthemeHUST.sty")
    for f in sorted((src / "images").glob("*.png")):
        copy(f, out / "images" / f.name)
    for f in sorted((ROOT / "report" / "tables").glob("*.tex")):
        copy(f, out / "tables" / f.name)
    for name in used(tex, "fig"):
        copy(ROOT / "results" / "figures" / f"{name}.pdf", out / "figures" / f"{name}.pdf")
    for name in used(tex, "img"):
        copy(ROOT / "results" / "figures" / f"{name}.png", out / "figures" / f"{name}.png")
    for name in used(tex, "arch"):
        copy(ROOT / "report" / "figures" / f"{name}.pdf", out / "figures" / f"{name}.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.expanduser()
    for part in ("report", "slides"):
        if (out / part).exists():
            shutil.rmtree(out / part)
    report(out / "report")
    slides(out / "slides")
    print(f"wrote {out}/report and {out}/slides (both XeLaTeX)")


if __name__ == "__main__":
    main()
