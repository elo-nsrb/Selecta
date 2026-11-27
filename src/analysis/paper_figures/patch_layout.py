"""Update a hand-edited figure page in place from regenerated matplotlib panels, element by element.

Pages assembled by notebook 20 (and then edited by hand in Inkscape) keep each panel's matplotlib ids with a prefix
(e.g. ``FigureS7-1-text_12``). After a statistics change (e.g. Holm instead of BH), only some artists of a panel change
(P labels, filled/open markers, legend text). This module replaces exactly those artists: for every id-ed artist of
the regenerated panel (text_*, PathCollection_*, line2d_*, patch_*, ...), the counterpart in the page (same id with the
page prefix) is compared after normalisation; when the content differs, the page element's children are replaced by
the regenerated ones (ids, glyphs, markers and clip paths re-prefixed; missing definitions copied into the page), and
the page element's own attributes (an Inkscape transform added by hand, for instance) are kept. Panels whose artist
inventory differs from the regenerated panel are reported and left untouched (ids would not correspond).

    from paper_figures.patch_layout import patch_page
    patch_page("Figures_final/FigureS7_p1.svg", "out.svg", {"FigureS7-1-": "figures/FigS_stanford_neonatal_vs_every_baseline.svg"})
"""
import collections
import copy
import re

from lxml import etree

SVG = "http://www.w3.org/2000/svg"
XL = "http://www.w3.org/1999/xlink"
ARTIST = re.compile(r"^(text|PathCollection|line2d|patch|LineCollection|PolyCollection|QuadMesh|FillBetweenPolyCollection)_\d+$")
REF = re.compile(r"url\(#([^)]+)\)")


def _parse(path):
    return etree.parse(str(path), etree.XMLParser(huge_tree=True, remove_blank_text=False))


def _norm(el, prefix=""):
    """Canonical content of an artist subtree: tags, comments, glyph/marker references and styles, ids stripped."""
    out = []
    for e in el.iter():
        if e.tag is etree.Comment:
            out.append("#" + (e.text or "").strip())
            continue
        if not isinstance(e.tag, str):
            continue
        tag = etree.QName(e).localname
        href = (e.get(f"{{{XL}}}href") or "").replace("#" + prefix, "#")
        style = e.get("style") or ""
        d = e.get("d") or ""
        out.append(f"{tag}|{href}|{style}|{len(d)}|{e.get('x', '')}|{e.get('y', '')}|{e.get('transform', '') if e is not el else ''}")
    return "\n".join(out)


def _inventory(ids):
    return collections.Counter(re.sub(r"_\d+$", "", i) for i in ids)


def _label(el):
    """Label of a text artist: the comment matplotlib writes before glyph paths, or the content of a <text>."""
    lines = [(e.text or "").strip() for e in el.iter() if e.tag is etree.Comment]
    if lines:
        return "\n".join(lines)
    t = el.find(f".//{{{SVG}}}text")
    if t is not None:
        return "".join(t.itertext()).strip()
    return None


def _style(s):
    return {k.strip(): v.strip() for k, v in (kv.split(":", 1) for kv in (s or "").split(";") if ":" in kv)}


def _mask(label):
    return re.sub(r"\bBH\b|\bHolm\b", "ADJ", re.sub(r"[\d.]+", "#", label or ""))


def patch_page(page_in, page_out, panels, verbose=True, min_agree=0.85):
    """panels: {page id prefix: regenerated panel svg}. Returns the list of changed artist ids.

    Pages saved by Inkscape keep matplotlib's ids and the text comments but rewrite styles and transforms, so the
    update is semantic: (1) texts are matched by id; when the label differs only in numbers or in the name of the
    adjustment (BH/Holm), the glyphs are replaced by the regenerated ones inside the page's own positioned group;
    (2) markers (PathCollection) matched by id with the same number of points take the regenerated fill colour,
    point by point. A panel whose id-matched texts agree in fewer than `min_agree` of the cases is left untouched
    (ids no longer correspond)."""
    page = _parse(page_in)
    root = page.getroot()
    by_id = {e.get("id"): e for e in root.iter() if isinstance(e.tag, str) and e.get("id")}
    page_defs = root.find(f"{{{SVG}}}defs")
    if page_defs is None:
        page_defs = etree.Element(f"{{{SVG}}}defs")
        root.insert(0, page_defs)
    changed = []
    for prefix, panel_path in panels.items():
        new = _parse(panel_path).getroot()
        new_by_id = {e.get("id"): e for e in new.iter() if isinstance(e.tag, str) and e.get("id")}
        texts = [i for i in new_by_id if re.match(r"^text_\d+$", i) and prefix + i in by_id]
        pairs = [(i, _label(by_id[prefix + i]), _label(new_by_id[i])) for i in texts]
        pairs = [p for p in pairs if p[1] is not None and p[2] is not None]
        agree = sum(_mask(o) == _mask(n) for _, o, n in pairs) / max(1, len(pairs))
        if agree < min_agree:
            print(f"  {prefix}: texts agree in {agree:.0%} only; left untouched ({panel_path})")
            continue
        # (1) texts: numbers / adjustment name. P labels whose ids shifted are paired in order of appearance.
        isp = lambda t: bool(re.match(r"^P\s*[=<]", t or ""))
        todo = [(i, i, o, n) for i, o, n in pairs if o != n and _mask(o) == _mask(n)]
        done_old = {i for i, _, _, _ in todo}
        oldp = sorted([(i[len(prefix):], _label(e)) for i, e in by_id.items() if i.startswith(prefix)
                       and re.match(r"^text_\d+$", i[len(prefix):]) and isp(_label(e))], key=lambda x: int(x[0][5:]))
        newp = sorted([(i, _label(e)) for i, e in new_by_id.items() if re.match(r"^text_\d+$", i) and isp(_label(e))],
                      key=lambda x: int(x[0][5:]))
        if len(oldp) == len(newp):
            for (oi, o), (ni, n) in zip(oldp, newp):
                if o != n and oi not in done_old:
                    todo.append((oi, ni, o, n))
        elif oldp or newp:
            print(f"  {prefix}: {len(oldp)} P labels in the page vs {len(newp)} regenerated; order pairing skipped")
        for i, ni, o, n in todo:
            old, nw = by_id[prefix + i], new_by_id[ni]
            ot = old.find(f".//{{{SVG}}}text")
            if ot is not None:                              # real <text> (svg.fonttype none)
                tgt = ot.find(f".//{{{SVG}}}tspan")
                tgt = tgt if tgt is not None and (tgt.text or "").strip() else ot
                for c in list(tgt):
                    if c.tag == f"{{{SVG}}}tspan" and tgt is ot:
                        tgt.remove(c)
                tgt.text = "".join(nw.find(f".//{{{SVG}}}text").itertext())
                changed.append(prefix + i)
                if verbose:
                    print(f"  {prefix}{i}: '{o}' -> '{n}' (text)")
                continue
            ogs = [e for e in old.iter(f"{{{SVG}}}g") if e is not old and e.find(f"{{{SVG}}}use") is not None]
            ngs = [e for e in nw.iter(f"{{{SVG}}}g") if e is not nw and e.find(f"{{{SVG}}}use") is not None]
            if not ogs or len(ogs) != len(ngs):
                print(f"  {prefix}{i}: glyph groups do not correspond, '{o}' left as is"); continue
            for og, ng in zip(ogs, ngs):                    # one glyph group per line of text
                for u in og.findall(f"{{{SVG}}}use"):
                    og.remove(u)
                for u in ng.findall(f"{{{SVG}}}use"):
                    u2 = copy.deepcopy(u)
                    h = u2.get(f"{{{XL}}}href")[1:]
                    u2.set(f"{{{XL}}}href", "#" + prefix + h)
                    if u2.get("id"):
                        u2.set("id", prefix + "h_" + u2.get("id"))
                    og.append(u2)
                    if prefix + h not in by_id:             # glyph not yet defined in the page
                        dd = copy.deepcopy(new_by_id[h]); dd.set("id", prefix + h)
                        page_defs.append(dd); by_id[prefix + h] = dd
            ocs = [e for e in old.iter() if e.tag is etree.Comment]
            for e, line in zip(ocs, n.split("\n")):
                e.text = f" {line} "
            changed.append(prefix + i)
            if verbose:
                print(f"  {prefix}{i}: '{o}' -> '{n}'")
        # (2) marker fills
        for i in [i for i in new_by_id if re.match(r"^PathCollection_\d+$", i) and prefix + i in by_id]:
            ou = [u for u in by_id[prefix + i].iter(f"{{{SVG}}}use")]
            nu = [u for u in new_by_id[i].iter(f"{{{SVG}}}use")]
            if len(ou) != len(nu):
                continue
            k = 0
            for a, b in zip(ou, nu):
                sa, sb = _style(a.get("style")), _style(b.get("style"))
                if "fill" in sb and sa.get("fill", "").lower() != sb["fill"].lower():
                    sa["fill"] = sb["fill"]
                    a.set("style", ";".join(f"{x}:{y}" for x, y in sa.items())); k += 1
            if k:
                changed.append(prefix + i)
                if verbose:
                    print(f"  {prefix}{i}: {k} marker fill(s) changed")
    page.write(str(page_out), xml_declaration=True, encoding="UTF-8", standalone=False)
    return changed
