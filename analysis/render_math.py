"""Make the LaTeX/Markdown in solutions and model explanations readable.

to_readable(text): plain Unicode for Excel cells (x², (a)/(b), ≥, ℝ ...). Fractions keep explicit
                   brackets so that the order of operations is never ambiguous.
to_html(text):     HTML with the maths left as TeX for MathJax to typeset in the browser
                   (text-mode LaTeX such as \\section, enumerate and \\textbf is converted to HTML,
                   Markdown is converted, maths is protected from the Markdown step).
"""
import html
import re

import markdown
from pylatexenc.latex2text import LatexNodes2Text, MacroTextSpec, get_default_latex_context_db

WRAP_RE = re.compile(r'^\s*\w+\s*=\s*r?"""\s*|\s*"""\s*$', re.S)
SUP = str.maketrans("0123456789+-=()nix", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱˣ")
SUB = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")


def _strip_wrapper(t):
    return WRAP_RE.sub("", t or "")


_db = get_default_latex_context_db().filter_context(keep_categories=None)
_db.add_context_category("thesis", prepend=True, macros=[
    MacroTextSpec("frac", simplify_repl="(%(1)s)/(%(2)s)"),
    MacroTextSpec("dfrac", simplify_repl="(%(1)s)/(%(2)s)"),
    MacroTextSpec("tfrac", simplify_repl="(%(1)s)/(%(2)s)"),
    MacroTextSpec("sqrt", simplify_repl="√(%(2)s)"),
    MacroTextSpec("geq", "≥"), MacroTextSpec("ge", "≥"), MacroTextSpec("leq", "≤"), MacroTextSpec("le", "≤"),
    MacroTextSpec("neq", "≠"), MacroTextSpec("ne", "≠"), MacroTextSpec("cdot", "·"), MacroTextSpec("times", "×"),
    MacroTextSpec("pm", "±"), MacroTextSpec("mp", "∓"), MacroTextSpec("infty", "∞"), MacroTextSpec("cup", "∪"),
    MacroTextSpec("cap", "∩"), MacroTextSpec("in", "∈"), MacroTextSpec("notin", "∉"),
    MacroTextSpec("Rightarrow", "⇒"), MacroTextSpec("Leftrightarrow", "⇔"), MacroTextSpec("to", "→"),
    MacroTextSpec("quad", "  "), MacroTextSpec("qquad", "    "), MacroTextSpec("emptyset", "∅"),
    MacroTextSpec("varnothing", "∅"), MacroTextSpec("approx", "≈"), MacroTextSpec("ldots", "…"),
    MacroTextSpec("dots", "…"), MacroTextSpec("cdots", "⋯"),
])
_conv = LatexNodes2Text(latex_context=_db, math_mode="text", strict_latex_spaces=False)


def _scripts(t):
    t = re.sub(r"\^\{([0-9+\-=()nix]+)\}|\^([0-9nix])", lambda m: (m.group(1) or m.group(2)).translate(SUP), t)
    t = re.sub(r"_\{([0-9+\-=(),]+)\}|_([0-9])", lambda m: (m.group(1) or m.group(2)).replace(",", "‚").translate(SUB), t)
    return t


ARRAY_RE = re.compile(r"\\begin\{(array|tabular|matrix|pmatrix|cases)\}(\{[^}]*\})?(.+?)\\end\{\1\}", re.S)


def _array_lines(m):
    rows = [r.replace("\\hline", "").strip() for r in m.group(3).split("\\\\")]
    rows = [r for r in rows if r]
    cells = [[_conv_safe(c.strip()) for c in r.split("&")] for r in rows]
    w = max(len(c) for c in cells)
    widths = [max(len(r[j]) if j < len(r) else 0 for r in cells) for j in range(w)]
    out = [" │ ".join((r[j] if j < len(r) else "").ljust(widths[j]) for j in range(w)) for r in cells]
    return "\n" + "\n".join(out) + "\n"


def _conv_safe(t):
    try:
        return _conv.latex_to_text(_scripts(t)).strip()
    except Exception:
        return t


def to_readable(text):
    t = _strip_wrapper(text)
    t = ARRAY_RE.sub(_array_lines, t)
    t = re.sub(r"\\section\*?\{([^}]*)\}", lambda m: m.group(1).upper(), t)
    t = _scripts(t)  # before conversion, while ^{..} braces still exist
    try:
        t = _conv.latex_to_text(t)
    except Exception:  # never lose the text
        pass
    t = _scripts(t)
    t = t.replace("**", "")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"(?m)^[ \t]+", "", t)
    return t.strip()


MATH_RE = re.compile(r"(\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<!\\)\$[^$\n]+?\$|\\begin\{(array|align\*?|aligned|cases|equation\*?)\}.+?\\end\{\2\})", re.S)


def _text_mode(t):
    t = re.sub(r"\\section\*?\{([^}]*)\}", r"\n\n#### \1\n\n", t)
    t = re.sub(r"\\subsection\*?\{([^}]*)\}", r"\n\n##### \1\n\n", t)
    t = re.sub(r"\\begin\{(enumerate|itemize)\}|\\end\{(enumerate|itemize)\}", "\n\n", t)
    t = re.sub(r"\\item\[([^\]]*)\]", r"\n\n- **\1** ", t)
    t = re.sub(r"\\item\b", "\n\n- ", t)
    t = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", t)
    t = re.sub(r"\\(textit|emph)\{([^}]*)\}", r"*\2*", t)
    t = t.replace("\\\\", "\n")
    return t


def to_html(text):
    t = _strip_wrapper(text)
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"\u0000M{len(store) - 1}\u0000"

    t = MATH_RE.sub(keep, t)  # protect maths (incl. arrays/tables) first
    t = _text_mode(t)
    h = markdown.markdown(html.escape(t, quote=False), extensions=["sane_lists"])
    return re.sub(r"\u0000M(\d+)\u0000", lambda m: html.escape(store[int(m.group(1))], quote=False), h)


def question_tex(q):
    """Questions in the key are TeX without delimiters, sometimes preceded by plain words."""
    q = (q or "").strip()
    if "$" in q or "\\[" in q or "\\(" in q:
        return q
    m = re.match(r"^([A-Za-z][A-Za-z ,.:]*?)\s+(\\.*)$", q, re.S)
    if m and " " in m.group(1):
        return f"{m.group(1)}\n\n$${m.group(2)}$$"
    return f"$${q}$$"
