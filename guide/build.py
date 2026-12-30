"""Puts all chapters into one page that opens in any browser: guide.html   (python build.py)"""
import base64
import re
from pathlib import Path
import markdown

HERE = Path(__file__).parent
STYLE = """
:root { --ink: #1d2433; --soft: #5b6475; --line: #e3e7ee; --back: #fbfcfe; --card: #ffffff; --blue: #1f63c4; --code: #f2f5fa; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root { --ink: #e8ebf2; --soft: #a3adbf; --line: #2c3444; --back: #12161f; --card: #181e2a; --blue: #7fb2ff; --code: #1f2635; color-scheme: dark; } }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 1rem; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body { margin: 0; background: var(--back); color: var(--ink); font: 17px/1.65 system-ui, "Segoe UI", Roboto, sans-serif; }
.all { display: grid; grid-template-columns: 17rem minmax(0, 1fr); max-width: 76rem; margin: 0 auto; }
nav { position: sticky; top: 0; height: 100vh; overflow: auto; padding: 2rem 1rem 2rem 1.25rem; border-right: 1px solid var(--line); font-size: .92rem; }
nav strong { display: block; margin-bottom: .8rem; font-size: 1.05rem; }
nav a { display: block; padding: .3rem .6rem; margin-left: -.6rem; border-radius: .4rem; color: var(--soft); text-decoration: none; line-height: 1.35; }
nav a:hover, nav a:focus-visible { background: var(--code); color: var(--ink); }
main { padding: 2rem clamp(1rem, 4vw, 3.5rem) 6rem; max-width: 56rem; }
section { padding-bottom: 2.5rem; margin-bottom: 2.5rem; border-bottom: 1px solid var(--line); }
h1 { font-size: 1.9rem; line-height: 1.2; margin: .5rem 0 1.2rem; }
h2 { font-size: 1.32rem; margin: 2.2rem 0 .6rem; line-height: 1.3; }
h3 { font-size: 1.08rem; margin: 1.7rem 0 .4rem; }
a { color: var(--blue); }
code { font: .87em ui-monospace, "JetBrains Mono", Consolas, monospace; background: var(--code); padding: .1em .35em; border-radius: .3em; }
pre { background: var(--code); padding: .9rem 1.1rem; border-radius: .6rem; overflow-x: auto; line-height: 1.5; }
pre code { background: none; padding: 0; }
.wide { overflow-x: auto; margin: 1rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .95rem; line-height: 1.45; }
th, td { text-align: left; padding: .5rem .75rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--soft); font-weight: 600; font-size: .86rem; }
img, video { max-width: 100%; height: auto; border-radius: .6rem; border: 1px solid var(--line); background: #fff; display: block; margin: 1rem 0; }
blockquote { margin: 1rem 0; padding: .2rem 1.1rem; border-left: 3px solid var(--blue); color: var(--soft); }
@media (max-width: 860px) { .all { display: block; } nav { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); } }
@media print { nav { display: none; } .all { display: block; } section { break-before: page; border: 0; } }
"""


def picture(found):
    """Pictures and films are written into the page itself, so that it is one single file."""
    path = HERE / found[2]
    if not path.exists():
        raise SystemExit(f"missing picture: {found[2]}")
    data = base64.b64encode(path.read_bytes()).decode()
    if path.suffix == ".mp4":
        return f'<video controls muted loop playsinline preload="metadata" aria-label="{found[1]}" src="data:video/mp4;base64,{data}"></video>'
    kind = {".svg": "svg+xml", ".jpg": "jpeg"}.get(path.suffix, path.suffix[1:])
    return f'<img alt="{found[1]}" src="data:image/{kind};base64,{data}">'


def chapters(show=picture):
    """Turns every chapter into HTML. Returns a list of (name, title, html). show: what to do with a picture or a film."""
    paths = sorted(HERE.glob("[0-9][0-9]_*.md"))
    where = {int(p.stem[:2]): p.stem for p in paths}
    link = lambda m: f'<a href="#{where[int(m[2])]}">{m[0]}</a>' if int(m[2]) in where else m[0]
    out = []
    for path in paths:
        text = path.read_text()
        if "@@" in text:
            print("still has an empty place:", path.name, re.findall(r"@@(\w+)@@", text))
        text = re.sub(r"(?m)^(?![-|>#`]|\d+\. |\s)(.+)\n(?=(- |1\. ))", r"\1\n\n", text)          # a list needs an empty line before it
        text = re.sub(r"(\d)–(\d)", "\\1\u2060–\u2060\\2", text)                                  # keep ranges such as 91–96 in one line
        html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
        parts = re.split(r"(<pre>.*?</pre>|<h\d>.*?</h\d>|<[^>]+>)", html, flags=re.S)
        html = "".join(re.sub(r"\b([Cc]hapter) (\d+)\b", link, x) if not x.startswith("<") else x for x in parts)     # "chapter 14" becomes a link
        html = re.sub(r'<img alt="([^"]*)" src="([^"]*)" ?/?>', show, html)
        html = html.replace("<table>", '<div class="wide"><table>').replace("</table>", "</table></div>")
        out.append((path.stem, re.sub(r" [(]<code>.*", "", re.search(r"<h1>(.*?)</h1>", html)[1]), html))
    return out


if __name__ == "__main__":
    all_ = chapters()
    links = "".join(f'<a href="#{name}">{title}</a>' for name, title, _ in all_)
    sections = "".join(f'<section id="{name}">{html}</section>' for name, _, html in all_)
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A robot that knows what is wrong</title>
<style>{STYLE}</style>
</head>
<body>
<div class="all">
<nav aria-label="Chapters"><strong>A robot that knows what is wrong</strong>{links}</nav>
<main>{sections}</main>
</div>
</body>
</html>
"""
    (HERE / "guide.html").write_text(page)
    print(f"guide.html: {len(all_)} chapters, {len(page) / 1e6:.1f} MB")
