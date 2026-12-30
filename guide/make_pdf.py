"""Makes the whole guide into one PDF: robot_guide.pdf   (python make_pdf.py, needs Google Chrome, ffmpeg and pdftotext)

A PDF can't play films, so each film becomes four pictures of its most important moments.
It prints twice: the first time to find out on which page every chapter starts, the second time with these numbers in the contents.
"""
import base64
import re
import subprocess
import tempfile
from pathlib import Path
from build import HERE, chapters, picture

TITLE = "A robot that knows what is wrong"
FILMS = HERE.parent / "films"
MOMENTS = {"1_dead_motor": (1.5, 4.6, 7.4, 19.6), "6_secret_jammed_joint": (1.5, 3.9, 6.7, 11.3), "8_getting_up": (.5, 2.0, 2.3, 4.5)}
CAPTIONS = {"1_dead_motor": "Four moments from the film 1_dead_motor.mp4: walking, the alarm, the decision, the report at home.",
            "6_secret_jammed_joint": "Four moments from the film 6_secret_jammed_joint.mp4. It says “weak” instead of “jammed”, but the joint is the right one.",
            "8_getting_up": "Four moments from the film 8_getting_up.mp4: from lying on its back to standing. The film shows the same with a dead motor and with a missing lower leg."}
PARTS = {0: "Start here", 2: "The four lessons", 6: "The robot, part by part", 14: "Results and lessons"}
STYLE = """
@page { size: A4; margin: 21mm 19mm 20mm 19mm; }
@page inside { @bottom-center { content: counter(page); font: 9pt "Noto Sans", sans-serif; color: #5b6475; } }
@page cover { margin: 0; }
%s
:root { --ink: #1d2433; --soft: #5b6475; --line: #d9dfe8; --blue: #1f63c4; --code: #f2f5fa; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html { font: 10.3pt/1.55 "Noto Sans", "Segoe UI", "DejaVu Sans", sans-serif; color: var(--ink); }
body { margin: 0; }
section { break-before: page; }
h1, h2, h3 { line-height: 1.25; break-after: avoid; }
h1 { font-size: 21pt; margin: 0 0 6mm; padding-bottom: 3mm; border-bottom: 1.2mm solid var(--blue); }
h2 { font-size: 14pt; margin: 8mm 0 2.5mm; color: #17407f; }
h3 { font-size: 11.3pt; margin: 6mm 0 1.5mm; }
p, li { break-inside: avoid; }
p.lead { break-after: avoid; }                    /* stays with the table, code or picture after it */
p.note { break-before: avoid; }                   /* a remark that belongs to the table before it */
p { margin: 0 0 2.8mm; }
ul, ol { margin: 0 0 3.2mm; padding-left: 6.5mm; }
li { margin-bottom: 1mm; }
a { color: var(--blue); text-decoration: none; }
code { font: .87em "DejaVu Sans Mono", monospace; background: var(--code); padding: .08em .3em; border-radius: .25em; overflow-wrap: anywhere; }
td code { white-space: nowrap; overflow-wrap: normal; }
h1 code, h2 code { background: none; padding: 0; font-size: .82em; }
pre { background: var(--code); border-left: 1mm solid #b9cdeb; padding: 3mm 4mm; border-radius: 1.2mm; line-height: 1.45; white-space: pre-wrap; break-inside: avoid; margin: 2.5mm 0 4mm; }
pre code { background: none; padding: 0; font-size: 8.3pt; }
table { border-collapse: collapse; width: 100%%; font-size: 9.2pt; line-height: 1.4; margin: 2.5mm 0 4.5mm; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { text-align: left; vertical-align: top; padding: 1.7mm 2.4mm; border-bottom: .25mm solid var(--line); }
th { background: #e8effa; color: #17407f; font-weight: 600; }
.short { break-inside: avoid; }
blockquote { margin: 3mm 0; padding: 1mm 4mm; border-left: 1mm solid var(--blue); background: #f6f9fe; break-inside: avoid; }
blockquote p { margin: 1mm 0; }
figure { margin: 3mm 0 5mm; break-inside: avoid; }
figure img { display: block; margin: 0 auto; max-width: 100%%; max-height: 118mm; border: .25mm solid var(--line); border-radius: 1.2mm; }
figcaption { font-size: 8.7pt; color: var(--soft); text-align: center; margin-top: 1.6mm; }
.cover { page: cover; height: 297mm; display: flex; flex-direction: column; background: #10203c; color: #fff; }
.cover img { width: 100%%; height: 128mm; object-fit: cover; display: block; }
.cover div { padding: 17mm 19mm 0; }
.cover .title { font-size: 34pt; font-weight: 700; line-height: 1.12; margin: 0 0 7mm; }
.cover p { font-size: 13pt; line-height: 1.55; max-width: 150mm; color: #d5e0f3; margin: 0 0 5mm; }
.cover ul { list-style: none; display: flex; gap: 10mm; padding: 0; margin: 9mm 0 0; }
.cover li { font-size: 9.6pt; line-height: 1.4; color: #b8c8e4; width: 36mm; }
.cover li strong { display: block; font-size: 20pt; line-height: 1.25; color: #fff; }
.contents { page: inside; break-before: page; }
.contents .title { font-size: 21pt; font-weight: 700; margin: 0 0 6mm; padding-bottom: 3mm; border-bottom: 1.2mm solid var(--blue); }
.contents .part { font-weight: 700; color: #17407f; margin: 7mm 0 1.5mm; }
.contents a { display: flex; align-items: baseline; color: var(--ink); padding: 1.15mm 0; }
.contents i { flex: 1; border-bottom: .3mm dotted #9aa6b8; margin: 0 2mm; }
"""


def moments(film, folder, across=2):
    """Four pictures of a film on one sheet."""
    for k, time in enumerate(MOMENTS[film]):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(time), "-i", str(FILMS / f"{film}.mp4"), "-frames:v", "1", f"{folder}/{film}_{k}.png"], check=True)
    out = f"{folder}/{film}.jpg"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{folder}/{film}_%d.png", "-vf", f"scale=900:-1,tile={across}x{4 // across}:padding=10:color=white", "-frames:v", "1", "-q:v", "3", out], check=True)
    return "data:image/jpeg;base64," + base64.b64encode(Path(out).read_bytes()).decode()


def figure(found):
    """A picture with its caption, or four moments of a film."""
    path = Path(found[2])
    if path.suffix == ".mp4":
        return f'</p><figure><img alt="{found[1]}" src="{moments(path.stem, work)}"><figcaption>{CAPTIONS[path.stem]}</figcaption></figure><p>'
    caption = "" if path.suffix == ".svg" else f"<figcaption>{found[1]}</figcaption>"
    return f"</p><figure>{picture(found)}{caption}</figure><p>"


def page_of_chapters(pdf, titles):
    """Looks for the page on which every chapter title stands at the top."""
    pages = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout.split("\f")
    plain = lambda s: re.sub(r"\W+", "", s)
    out = {}
    for number, page in enumerate(pages, 1):
        lines = [plain(x) for x in page.splitlines() if x.strip()]
        for name, title in titles.items():                                      # line 1 is the chapter name at the top of the page, then comes the title itself
            if name not in out and number > 2 and any(x.startswith(plain(title)[:30]) for x in lines[1:3]):
                out[name] = number
    return out


def html(all_, pages, cover):
    names = "".join(f'@page p{name[:2]} {{ @top-left {{ content: "{title}"; font: 8.5pt "Noto Sans", sans-serif; color: #5b6475; }} @bottom-center {{ content: counter(page); font: 9pt "Noto Sans", sans-serif; color: #5b6475; }} }}\n' for name, title, _ in all_)
    contents = ""
    for name, title, _ in all_:
        number = int(name[:2])
        contents += f'<div class="part">{PARTS[number]}</div>' if number in PARTS else ""
        contents += f'<a href="#{name}"><span>{title}</span><i></i><span>{pages.get(name, "")}</span></a>'
    body = ""
    for name, _, text in all_:
        text = re.sub(r'<div class="wide">(.*?)</div>', lambda m: f'<div class="{"short" if m[1].count("<tr>") <= 11 else "long"}">{m[1]}</div>', text, flags=re.S)
        text = re.sub(r"<p>\s*</p>", "", text)
        text = re.sub(r'<p>((?:(?!</p>).)*</p>\s*<(?:figure|pre|blockquote|div class="short"))', r'<p class="lead">\1', text, flags=re.S)
        text = re.sub(r'(</div>\s*)<p(?: class="lead")?>(?=["(&])', r'\1<p class="note">', text)
        text = re.sub(r"<thead>\s*<tr>(\s*<th[^>]*></th>)+\s*</tr>\s*</thead>", "", text)         # a table without a heading
        text = re.sub(r"%(</strong>)? \((?=\d)", r"%\1&nbsp;(", text)                          # "94% (91–96)" stays in one line
        body += f'<section id="{name}" style="page: p{name[:2]}">{text}</section>'
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title><style>{STYLE % names}</style></head><body>
<div class="cover"><img alt="The robot in a collapsed building" src="{cover}"><div>
<div class="title" style="padding:0">{TITLE}</div>
<p>A simulated four-legged robot walks into a collapsed building. Something goes wrong, and nobody tells it what. It works out whether the problem is its own body or the world around it, gets home and reports.</p>
<p>The complete explanation, from the first motor to the final exam.</p>
<ul><li><strong>100%</strong>of the missions got home in normal buildings</li><li><strong>94%</strong>got home in hard buildings</li><li><strong>90%</strong>of the reports were right in normal buildings</li><li><strong>86%</strong>were right in hard buildings</li></ul>
</div></div>
<div class="contents"><div class="title">Contents</div>{contents}</div>{body}</body></html>"""


def print_(text, out):
    page = Path(work) / "guide.html"
    page.write_text(text)
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", f"--user-data-dir={work}/chrome", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={out}", page.as_uri()],
                   check=True, capture_output=True, timeout=180)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        cover = "data:image/jpeg;base64," + base64.b64encode((HERE / "cover.jpg").read_bytes()).decode()               # made by robot/film_cover.py
        all_, out = chapters(figure), HERE / "robot_guide.pdf"
        titles = {name: title for name, title, _ in all_}
        print_(html(all_, {}, cover), out)
        pages = page_of_chapters(out, titles)
        missing = [t for n, t in titles.items() if n not in pages]
        if missing:
            raise SystemExit(f"page not found for: {missing}")
        print_(html(all_, pages, cover), out)
        if page_of_chapters(out, titles) != pages:
            raise SystemExit("the page numbers moved between the two prints")
    print(f"robot_guide.pdf: {len(all_)} chapters, {out.stat().st_size / 1e6:.1f} MB, chapters start on pages {list(pages.values())}")
