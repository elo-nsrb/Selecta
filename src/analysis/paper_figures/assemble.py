"""Assemble the main figures as SVG.

A figure template (``templates/FigureN_template.svg``) holds the schematics and one empty nested
``<svg id="...">`` box per data panel. ``fill`` copies each panel SVG from ``figures/`` into its box (ids prefixed
with the box id so panels do not clash), keeping the box position and width; ``export`` writes PDF and PNG with
Inkscape.
"""
import re
import shutil
import subprocess
from pathlib import Path

from lxml import etree

from .paths import ANALYSIS, FIGURES

TEMPLATES = ANALYSIS / "templates"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_PARSER = etree.XMLParser(huge_tree=True)
_URL = re.compile(r"url\(#([^)]+)\)")


def _len(v):
    """'606.75pt' / '183mm' / '12' -> (number, unit)."""
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([a-z%]*)\s*", v)
    return float(m.group(1)), m.group(2)


def panel_size_mm(path):
    root = etree.parse(str(path), _PARSER).getroot()
    to_mm = {"pt": 25.4 / 72, "mm": 1.0, "px": 25.4 / 96, "": 25.4 / 96, "in": 25.4, "cm": 10.0}
    (w, uw), (h, uh) = _len(root.get("width")), _len(root.get("height"))
    return w * to_mm[uw], h * to_mm[uh]


def _panel_children(path, prefix):
    """Children of a panel SVG (no metadata), every id and #reference prefixed; also its viewBox."""
    root = etree.parse(str(path), _PARSER).getroot()
    ids = {e.get("id") for e in root.iter() if isinstance(e.tag, str) and e.get("id")}
    for e in root.iter():
        if not isinstance(e.tag, str):
            continue
        for k, v in list(e.attrib.items()):
            if k == "id":
                e.set(k, prefix + v)
            elif "url(#" in v:
                e.set(k, _URL.sub(lambda m: f"url(#{prefix}{m.group(1)})" if m.group(1) in ids else m.group(0), v))
            elif k in (XLINK_HREF, "href") and v.startswith("#") and v[1:] in ids:
                e.set(k, "#" + prefix + v[1:])
        if etree.QName(e).localname == "style" and e.text and "url(#" in e.text:
            e.text = _URL.sub(lambda m: f"url(#{prefix}{m.group(1)})" if m.group(1) in ids else m.group(0), e.text)
    # transparent figure background, so the panel does not hide template text near its edges
    for fig in root:
        if isinstance(fig.tag, str) and (fig.get("id") or "").endswith("figure_1"):
            for c in list(fig):
                if isinstance(c.tag, str) and (c.get("id") or "").endswith("patch_1"):
                    fig.remove(c)
    vb = root.get("viewBox") or f"0 0 {_len(root.get('width'))[0]} {_len(root.get('height'))[0]}"
    kids = [c for c in root if isinstance(c.tag, str) and etree.QName(c).localname != "metadata"]
    return kids, [float(x) for x in vb.replace(",", " ").split()]


def fill(template, panels, out_svg, replace_text=None, move=None, page_height=None):
    """Fill the boxes of ``template`` with panel SVGs ({box id: file name in figures/}); write ``out_svg``.

    replace_text: {old: new} applied to the template's own text (e.g. an axis title drawn in the template).
    move: {box id: (x, y, width)} new place of a box, in the template's units.
    page_height: new page height, in the template's units (the width is unchanged).

    The box keeps its x, y and width; its height follows the panel's aspect ratio. Returns one row per panel.
    """
    tree = etree.parse(str(template), _PARSER)
    root = tree.getroot()
    for old, new in (replace_text or {}).items():
        hits = 0
        for e in root.iter():
            if not isinstance(e.tag, str):
                continue
            for attr in ("text", "tail"):
                v = getattr(e, attr)
                if v and old in v:
                    setattr(e, attr, v.replace(old, new))
                    hits += 1
        if not hits:
            print(f"text not found in the template: {old!r}")
    for box_id, (x, y, w) in (move or {}).items():
        box = root.find(f".//{{{SVG_NS}}}svg[@id='{box_id}']")
        unit = _len(box.get("width"))[1]
        box.set("x", f"{x:g}")
        box.set("y", f"{y:g}")
        box.set("width", f"{w:g}{unit}")
    if page_height is not None:
        vb = [float(v) for v in root.get("viewBox").replace(",", " ").split()]
        unit = _len(root.get("height"))[1]
        root.set("height", f"{page_height:g}{unit}")
        root.set("viewBox", f"{vb[0]:g} {vb[1]:g} {vb[2]:g} {page_height:g}")
    rows = []
    for box_id, name in panels.items():
        box = root.find(f".//{{{SVG_NS}}}svg[@id='{box_id}']")
        if box is None:
            raise KeyError(f"no box {box_id!r} in {template}")
        path = FIGURES / name
        kids, vb = _panel_children(path, f"{box_id}-")
        for c in list(box):
            box.remove(c)
        box.extend(kids)
        w, unit = _len(box.get("width"))
        old_h, _ = _len(box.get("height"))
        new_h = w * vb[3] / vb[2]
        box.set("viewBox", " ".join(f"{x:g}" for x in vb))
        box.set("height", f"{new_h:g}{unit}")
        box.set("preserveAspectRatio", "xMinYMin meet")
        rows.append({"box": box_id, "panel": name, "height change (%)": round(100 * (new_h / old_h - 1), 1)})
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_svg), xml_declaration=True, encoding="utf-8")
    return rows


def make_template(original_svg, out_svg, box_ids):
    """Template from an assembled figure: the same SVG with the data panel boxes emptied."""
    tree = etree.parse(str(original_svg), _PARSER)
    for box_id in box_ids:
        box = tree.getroot().find(f".//{{{SVG_NS}}}svg[@id='{box_id}']")
        if box is None:
            raise KeyError(f"no box {box_id!r} in {original_svg}")
        for c in list(box):
            box.remove(c)
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_svg), xml_declaration=True, encoding="utf-8")


def page_template(out_svg, width_mm, height_mm, panels, letters=(), drawings=(), letter_pt=9, print_width_mm=None):
    """Template for a figure laid out from scratch, panels at 100% scale.

    panels: [(box id, file name in figures/, x mm, y mm[, scale])]; letters: [(letter, x mm, y mm)] (baseline at y);
    drawings: [(x, y, w, h) mm] dashed boxes left for schematics drawn elsewhere.
    print_width_mm: the page is laid out in width_mm (e.g. the composite scale of the panels) and declared at this
    printed width; the letters are letter_pt at that printed width.
    """
    k = (print_width_mm or width_mm) / width_mm
    E = lambda tag, **a: etree.Element(f"{{{SVG_NS}}}{tag}", {k.replace("_", "-"): str(v) for k, v in a.items()})
    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap={None: SVG_NS, "xlink": "http://www.w3.org/1999/xlink"},
                         width=f"{width_mm * k:g}mm", height=f"{height_mm * k:g}mm",
                         viewBox=f"0 0 {width_mm} {height_mm}",
                         version="1.1")
    root.append(E("rect", x=0, y=0, width=width_mm, height=height_mm, fill="white"))
    for x, y, w, h in drawings:
        root.append(E("rect", id=f"drawing-{x}-{y}", x=x, y=y, width=w, height=h, fill="none", stroke="#aaaaaa",
                      stroke_width=0.25, stroke_dasharray="1.2,0.8"))
    for box_id, name, x, y, *sc in panels:          # optional 5th item: scale of the panel (default 1)
        w, h = panel_size_mm(FIGURES / name)
        k_ = sc[0] if sc else 1
        root.append(E("svg", id=box_id, x=f"{x:g}", y=f"{y:g}", width=f"{w * k_:.3f}", height=f"{h * k_:.3f}"))
    for L, x, y in letters:
        t = E("text", x=x, y=y, font_family="Arial, Helvetica, sans-serif", font_weight="bold",
              font_size=f"{letter_pt * 25.4 / 72 / k:.3f}")
        t.text = L
        root.append(t)
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(root).write(str(out_svg), xml_declaration=True, encoding="utf-8")


def inkscape():
    return shutil.which("inkscape") or next(
        (p for p in ["/Applications/Inkscape.app/Contents/MacOS/inkscape"] if Path(p).exists()), None)


def _inkscape_pdf(svg, pdf, timeout=900):
    """Inkscape SVG -> PDF. On macOS Inkscape can hang on exit after writing the file: once the PDF exists and
    has stopped growing, the process is stopped."""
    import time
    pdf = Path(pdf)
    if pdf.exists():
        pdf.unlink()
    proc = subprocess.Popen([inkscape(), str(svg), "--export-type=pdf", f"--export-filename={pdf}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start, last = time.time(), -1
    while proc.poll() is None and time.time() - start < timeout:
        time.sleep(3)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    if proc.poll() is None:
        proc.kill()
    if not pdf.exists():
        raise RuntimeError(f"Inkscape did not write {pdf}")


def export(svg, png_dpi=300):
    """PDF (Inkscape) and PNG (pdftoppm) next to the SVG."""
    svg = Path(svg)
    if inkscape() is None:
        print("Inkscape not found: SVG only")
        return {"svg": svg}
    out = {"svg": svg, "pdf": svg.with_suffix(".pdf"), "png": svg.with_suffix(".png")}
    _inkscape_pdf(svg, out["pdf"])
    subprocess.run(["pdftoppm", "-png", "-r", str(png_dpi), "-singlefile", str(out["pdf"]),
                    str(out["png"].with_suffix(""))], check=True)
    return out


def export_panels(panels, out_dir, scale, png_dpi=300):
    """Each panel as its own file at its printed size (the scale at which it is printed in the assembled figure):
    {name: file in figures/} -> out_dir/name.svg, .pdf, .png. Nothing is stretched: width and height get the same scale."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, f in panels.items():
        tree = etree.parse(str(FIGURES / f), _PARSER)
        root = tree.getroot()
        w, h = panel_size_mm(FIGURES / f)
        if not root.get("viewBox"):
            root.set("viewBox", f"0 0 {_len(root.get('width'))[0]} {_len(root.get('height'))[0]}")
        root.set("width", f"{w * scale:.3f}mm")
        root.set("height", f"{h * scale:.3f}mm")
        svg = out_dir / f"{name}.svg"
        tree.write(str(svg), xml_declaration=True, encoding="utf-8")
        if inkscape():
            _inkscape_pdf(svg, svg.with_suffix(".pdf"))
            subprocess.run(["pdftoppm", "-png", "-r", str(png_dpi), "-singlefile", str(svg.with_suffix(".pdf")),
                            str(svg.with_suffix(""))], check=True)
        rows.append({"panel": name, "width (mm)": round(w * scale, 1), "height (mm)": round(h * scale, 1)})
    return rows


def add_box(template, out_svg, box_id, x, y, width, height):
    """Copy of an (edited) figure with one more empty panel box, in the figure's own units."""
    tree = etree.parse(str(template), _PARSER)
    root = tree.getroot()
    old = root.find(f".//{{{SVG_NS}}}svg[@id='{box_id}']")
    if old is not None:
        old.getparent().remove(old)
    root.append(etree.Element(f"{{{SVG_NS}}}svg", id=box_id, x=f"{x:g}", y=f"{y:g}", width=f"{width:g}",
                              height=f"{height:g}"))
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_svg), xml_declaration=True, encoding="utf-8")


def _chain_transform(e):
    """Transforms of an element and its ancestors, outermost first."""
    ts = [a.get("transform") for a in reversed(list(e.iterancestors())) if a.get("transform")]
    if e.get("transform"):
        ts.append(e.get("transform"))
    return " ".join(ts)


def _place_of(part, place, prefix):
    """Transform for a new panel part: its namesake's in the edited figure, else (part ungrouped by hand, e.g. axes_1
    split into its axis/line groups, which then carry the panel transform themselves) the chain transform of its first
    descendant found there."""
    name = (part.get("id") or "")[len(prefix):]
    if name in place:
        return place[name]
    for d in part.iter():
        i = (d.get("id") or "")[len(prefix):] if isinstance(d.tag, str) else ""
        if i and i in place:
            return place[i]
    return None


def _anchor_xy(e):
    """Top-left corner (min x, min y) of the first path under e (the axes frame patch_2), or None. Reads the absolute
    and relative M/L/H/V commands of matplotlib and Inkscape rectangles."""
    for x in (e.iter() if e is not None else ()):
        d = x.get("d") if isinstance(x.tag, str) else None
        if not d:
            continue
        pts, cx, cy = [], 0.0, 0.0
        for cmd, args in re.findall(r"([MmLlHhVvZz])([^MmLlHhVvZz]*)", d):
            v = [float(n) for n in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args)]
            if cmd in "ML":
                for k in range(0, len(v) - 1, 2):
                    cx, cy = v[k], v[k + 1]; pts.append((cx, cy))
            elif cmd in "ml":
                for k in range(0, len(v) - 1, 2):
                    cx, cy = cx + v[k], cy + v[k + 1]; pts.append((cx, cy))
            elif cmd in "Hh":
                for n in v:
                    cx = n if cmd == "H" else cx + n; pts.append((cx, cy))
            elif cmd in "Vv":
                for n in v:
                    cy = n if cmd == "V" else cy + n; pts.append((cx, cy))
        if pts:
            return min(p[0] for p in pts), min(p[1] for p in pts)
    return None


def refill_flattened(edited_svg, out_svg, rows, extra_width=0, drop_deleted_text=False, anchor=None):
    """Refill a figure whose panels were flattened by hand editing (Inkscape ungroups the nested panel boxes).

    rows: [(old prefix, panel file in figures/, new prefix)]. Every element of the edited figure whose id starts with
    '<old prefix>-' is removed; each top-level element of the new panel (axes_1, axes_4, legend_1, ...) is placed with
    the transform its namesake has in the edited figure (so parts moved by hand stay where they were put), or with the
    transform of axes_1 when it has no namesake. The hand-made elements (titles, letters, icons) are kept.
    A part ungrouped by hand takes the placement of its first descendant found in the edited figure.
    drop_deleted_text: texts of the panel (text_N) deleted by hand in the edited figure are not drawn again.
    anchor: id of an element of the panel (e.g. "patch_2", the first axes frame) aligned on its position in the edited
    figure; for panels saved with bbox_inches="tight", whose origin moves when the text size changes.
    """
    tree = etree.parse(str(edited_svg), _PARSER)
    root = tree.getroot()
    for old, panel, new in rows:
        by_id = {e.get("id"): e for e in root.iter() if isinstance(e.tag, str) and (e.get("id") or "").startswith(old + "-")}
        place = {i[len(old) + 1:]: _chain_transform(e) for i, e in by_id.items()}
        default = place.get("axes_1", "")
        for e in by_id.values():
            p = e.getparent()
            if p is not None and not (p.get("id") or "").startswith(old + "-"):
                p.remove(e)
        kids, _ = _panel_children(FIGURES / panel, new + "-")
        shift = ""
        if anchor:
            a_old = _anchor_xy(by_id.get(f"{old}-{anchor}"))
            a_new = _anchor_xy(next((x for k in kids for x in k.iter() if isinstance(x.tag, str)
                                     and x.get("id") == f"{new}-{anchor}"), None))
            if a_old and a_new:
                shift = f" translate({a_old[0] - a_new[0]:.4f} {a_old[1] - a_new[1]:.4f})"
        defs = etree.SubElement(root, f"{{{SVG_NS}}}defs")
        for k in kids:
            if etree.QName(k).localname == "defs":
                defs.extend(list(k))
            elif (k.get("id") or "") == new + "-figure_1":
                for part in list(k):
                    name = (part.get("id") or "")[len(new) + 1:]
                    if drop_deleted_text:
                        for d in list(part.iter()):
                            i = (d.get("id") or "")[len(new) + 1:] if isinstance(d.tag, str) else ""
                            if re.fullmatch(r"text_\d+", i) and i not in place and d.getparent() is not None:
                                d.getparent().remove(d)
                    g = etree.SubElement(root, f"{{{SVG_NS}}}g", id=f"{new}-place-{name}")
                    t = _place_of(part, place, new + "-")
                    t = (default if t is None else t) + shift
                    if t.strip():
                        g.set("transform", t)
                    g.append(part)
    if extra_width:
        vb = [float(v) for v in root.get("viewBox").replace(",", " ").split()]
        w, unit = _len(root.get("width"))
        root.set("width", f"{w * (vb[2] + extra_width) / vb[2]:g}{unit}")
        root.set("viewBox", f"{vb[0]:g} {vb[1]:g} {vb[2] + extra_width:g} {vb[3]:g}")
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_svg), xml_declaration=True, encoding="utf-8")


def enlarge_text(svg_in, svg_out, factor, prefixes=None):
    """Multiply the font size of every <text>/<tspan> of a (hand-edited) figure by `factor`, keeping the layout: each
    text stays at its anchor (text-anchor start/middle/end). prefixes: only texts inside elements whose id starts with
    one of them (e.g. the panels of a page); None = every text."""
    tree = etree.parse(str(svg_in), _PARSER)
    root = tree.getroot()
    for e in root.iter():
        if not isinstance(e.tag, str) or etree.QName(e).localname not in ("text", "tspan"):
            continue
        if prefixes and not any((a.get("id") or "").startswith(tuple(prefixes)) for a in [e] + list(e.iterancestors())):
            continue
        st = e.get("style") or ""
        if re.search(r"font-size:\s*[\d.]+", st):
            e.set("style", re.sub(r"font-size:\s*([\d.]+)(px|pt)?",
                                  lambda m: f"font-size:{float(m.group(1)) * factor:g}{m.group(2) or ''}", st))
        elif e.get("font-size"):
            v = re.match(r"([\d.]+)(.*)", e.get("font-size"))
            e.set("font-size", f"{float(v.group(1)) * factor:g}{v.group(2)}")
    Path(svg_out).parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(svg_out), xml_declaration=True, encoding="utf-8")
