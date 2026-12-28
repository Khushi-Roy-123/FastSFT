"""Math text normalization, \\boxed{} extraction, answer grading, and SFT formatting."""

from __future__ import annotations

import hashlib
import re
import signal
import threading
import unicodedata
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import sympy as sp

EOS_TOKEN = "<|endoftext|>"

RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
RE_WS = re.compile(r"\s+")
RE_INVALID_BOXED = re.compile(r"^(?:|none|n/?a|unknown|\?|proof|proven|q\.?e\.?d\.?)$", re.IGNORECASE)
RE_EMPTY_BOXED_ANY = re.compile(r"\\boxed\{\s*\}")
RE_TRAILING_EMPTY_BOXED = re.compile(
    r"(?:\n\s*|\s*)(?:\\\[\s*\\boxed\{\s*\}\s*\\\]|\\\(\s*\\boxed\{\s*\}\s*\\\)|"
    r"\$\$\s*\\boxed\{\s*\}\s*\$\$|\$\s*\\boxed\{\s*\}\s*\$|\\boxed\{\s*\})\s*$"
)
RE_PROOF_PROBLEM = re.compile(r"\b(?:prove|show that|demonstrate that|verify that|establish that)\b", re.IGNORECASE)
RE_PROOF_END = re.compile(
    r"(?:\\blacksquare|\\square|\bq\.?\s*e\.?\s*d\.?\b|hence proved|thus proved|"
    r"completes the proof|this concludes the (?:proof|construction))",
    re.IGNORECASE,
)
RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:?])")
RE_SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")
RE_SPACE_BEFORE_CLOSE = re.compile(r"\s+([)\]}])")
RE_SPACE_AROUND_EQ = re.compile(r"\s*([,=<>])\s*")
RE_TRAILING_PROSE_PUNCT = re.compile(r"[.:]+$")

RE_TEXT_WRAP = re.compile(r"\\(?:text|mathrm|textbf|mathbf|mathit|mbox|operatorname)\{([^{}]*)\}")
RE_VAR_PREFIX = re.compile(r"^[a-z]\s*=\s*(?!.*=)")
RE_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
RE_SIMPLE_FRAC = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
RE_SIMPLE_SQRT = re.compile(r"\\sqrt\{([^{}]+)\}")
RE_SAFE_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
RE_SAFE_SIMPLE_FRAC = re.compile(r"^-?\d+\s*/\s*-?\d+$")
RE_SAFE_SYMPY_CHARS = re.compile(r"^[0-9a-zA-Z+\-*/^().\s]+$")
RE_MCQ_SINGLE = re.compile(r"^\(?([a-e])\)?$")
RE_MCQ_PREFIX = re.compile(r"^\(?([a-e])\)?(?:\s|[:.)\\]|$)")
RE_TRAILING_DEG = re.compile(r"\^\s*\{?\s*\\circ\s*\}?")

_CANON_LATEX = (
    (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"),
    (r"\geqslant", r"\ge"), (r"\geq", r"\ge"),
    (r"\leqslant", r"\le"), (r"\leq", r"\le"),
    (r"\cdot", "*"), (r"\times", "*"),
)


def _canon_latex(s: str) -> str:
    for old, new in _CANON_LATEX:
        s = s.replace(old, new)
    return s


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = RE_INVISIBLE.sub("", unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return RE_MULTI_NEWLINE.sub("\n\n", text).strip()


def norm_ws(s: str) -> str:
    return RE_WS.sub(" ", s.lower()).strip()


def norm_math_safe(s: str) -> str:
    """Normalize display formatting while preserving math operators, signs, punctuation, and symbols."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s).lower()
    for tok in (r"\(", r"\)", r"\[", r"\]", "$$", "$", r"\left", r"\right", r"\displaystyle"):
        s = s.replace(tok, " ")
    s = _canon_latex(s)
    for tok in (r"\,", r"\;", r"\:", r"\ ", "~"):
        s = s.replace(tok, " ")
    s = RE_WS.sub(" ", s.replace(r"\!", "")).strip()
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = RE_SPACE_AFTER_OPEN.sub(r"\1", s)
    s = RE_SPACE_BEFORE_CLOSE.sub(r"\1", s)
    s = RE_SPACE_AROUND_EQ.sub(r"\1", s)
    return RE_TRAILING_PROSE_PUNCT.sub("", s).strip()


def find_all_boxed(text: str) -> list[tuple[str, int, int]]:
    """Return (content, start, end) for every balanced \\boxed{...}."""
    results, marker, pos, n = [], r"\boxed{", 0, len(text)
    while (idx := text.find(marker, pos)) != -1:
        i, depth = idx + len(marker), 1
        while i < n and depth > 0:
            depth += (text[i] == "{") - (text[i] == "}")
            i += 1
        if depth == 0:
            results.append((text[idx + len(marker) : i - 1].strip(), idx, i))
            pos = i
        else:
            pos = idx + len(marker)
    return results


def extract_last_valid_boxed(text: str) -> tuple[str | None, int]:
    for content, start, _ in reversed(find_all_boxed(text)):
        if content.strip() and not RE_INVALID_BOXED.match(content.strip()):
            return content.strip(), start
    return None, -1


def strip_trailing_empty_boxed(solution: str) -> str:
    cur, prev = solution, None
    while cur != prev:
        prev, cur = cur, RE_TRAILING_EMPTY_BOXED.sub("", cur).rstrip()
    return cur


def classify_and_extract(problem: str, solution: str) -> tuple[str, str | None, int, str]:
    """Classify into ('boxed' | 'proof' | 'unboxed_other') and return cleaned solution."""
    ans, pos = extract_last_valid_boxed(solution)
    if ans is not None:
        return "boxed", ans, pos, solution
    cleaned = strip_trailing_empty_boxed(solution)
    if len(cleaned) >= 100 and (RE_PROOF_PROBLEM.search(problem) or RE_PROOF_END.search(cleaned[-300:])):
        return "proof", None, -1, cleaned
    return "unboxed_other", None, -1, cleaned


def norm_answer_str(ans: str) -> str:
    if not isinstance(ans, str):
        return ""
    s = unicodedata.normalize("NFC", ans).strip().lower()
    for tok in (r"\left", r"\right", r"\displaystyle", "$", r"\(", r"\)", r"\[", r"\]"):
        s = s.replace(tok, "")
    s = _canon_latex(s)
    for tok in (r"\,", r"\;", r"\:", r"\ "):
        s = s.replace(tok, "")
    return RE_WS.sub("", s).rstrip(".")


def normalize_answer_for_eval(ans: str) -> str:
    """Richer LaTeX/text normalization for evaluation without changing math semantics."""
    if not isinstance(ans, str):
        return ""
    s = unicodedata.normalize("NFC", ans).strip()
    for _ in range(4):
        s_new = RE_TEXT_WRAP.sub(r"\1", s)
        if s_new == s:
            break
        s = s_new
    s = s.lower()
    for tok in (r"\left", r"\right", r"\displaystyle", r"\$", "$", r"\(", r"\)", r"\[", r"\]"):
        s = s.replace(tok, "")
    s = _canon_latex(s.replace(r"\%", "%"))
    for tok in (r"\quad", r"\qquad", r"\,", r"\;", r"\:", r"\ ", r"\!", "~"):
        s = s.replace(tok, "")
    s = RE_TRAILING_DEG.sub("", s).strip().rstrip(".;:")
    s = RE_THOUSANDS_COMMA.sub("", re.sub(r"\s+", " ", s)).replace(" ", "")
    return RE_VAR_PREFIX.sub("", s)


def _parse_fraction(s: str) -> Fraction | None:
    try:
        if RE_SAFE_NUM.match(s):
            return Fraction(s)
        if m := RE_SIMPLE_FRAC.fullmatch(s):
            num_s, den_s = m.group(1), m.group(2)
            return Fraction(int(num_s), int(den_s)) if int(den_s) != 0 else None
        if RE_SAFE_SIMPLE_FRAC.match(s):
            num_s, den_s = s.split("/", 1)
            return Fraction(int(num_s), int(den_s)) if int(den_s) != 0 else None
    except Exception:
        return None
    return None


def _to_sympy(raw: str, extended: bool = False) -> sp.Expr | None:
    s = normalize_answer_for_eval(raw) if extended else norm_answer_str(raw)
    if not s or len(s) > (80 if extended else 60) or (extended and "%" in s):
        return None
    if (frac := _parse_fraction(s)) is not None:
        return sp.Rational(frac.numerator, frac.denominator)
    s = s.replace(r"\pi", "pi")
    for _ in range(4 if extended else 3):
        s_new = RE_SIMPLE_SQRT.sub(r"sqrt(\1)", RE_SIMPLE_FRAC.sub(r"((\1)/(\2))", s))
        if s_new == s:
            break
        s = s_new
    if "\\" in s or not RE_SAFE_SYMPY_CHARS.match(s):
        return None
    if extended:
        s = re.sub(r"\bln\(", "log(", s)
        s = re.sub(r"(\d)(pi|sqrt\(|exp\(|log\(|sin\(|cos\(|tan\(|[a-z]\b)", r"\1*\2", s)
        s = re.sub(r"(\))(\d|pi|sqrt\(|\(|[a-z]\b)", r"\1*\2", s)
        local_map = {
            "pi": sp.pi, "e": sp.E, "i": sp.I, "sqrt": sp.sqrt,
            "exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        }
    else:
        s = re.sub(r"(\d)(pi|sqrt\()", r"\1*\2", s)
        s = re.sub(r"(\))(\d|pi|sqrt\(|\()", r"\1*\2", s)
        local_map = {"pi": sp.pi, "sqrt": sp.sqrt}
    try:
        expr = sp.sympify(s.replace("^", "**"), locals=local_map, evaluate=True)
        if getattr(expr, "free_symbols", None) and any(len(str(sym)) > 1 for sym in expr.free_symbols):
            return None
        return expr
    except Exception:
        return None


@contextmanager
def _sympy_timeout(seconds: int = 2):
    """Guard SymPy calls against catastrophic simplify() hangs (main thread, POSIX)."""
    if seconds <= 0 or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise(_signum, _frame):
        raise TimeoutError("SymPy evaluation timed out")

    prev_handler = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _sympy_equal(a: str, b: str, extended: bool, timeout_sec: int = 2) -> bool:
    try:
        with _sympy_timeout(timeout_sec):
            ea, eb = _to_sympy(a, extended), _to_sympy(b, extended)
            if ea is None or eb is None:
                return False
            diff = ea - eb
            return diff == 0 or (ea.free_symbols == eb.free_symbols and bool(sp.simplify(diff) == 0))
    except Exception:
        return False


def answers_equivalent(a: str, b: str, cache: dict[tuple[str, str], bool] | None = None) -> bool:
    na, nb = norm_answer_str(a), norm_answer_str(b)
    if na == nb:
        return True
    if not na or not nb:
        return False
    key = ("strict", na, nb) if na <= nb else ("strict", nb, na)
    if cache is not None and key in cache:
        return cache[key]
    eq = _sympy_equal(na, nb, extended=False)
    if cache is not None:
        cache[key] = eq
    return eq


def _split_tuple(s: str) -> list[str] | None:
    if len(s) < 3 or (s[0], s[-1]) not in {("(", ")"), ("[", "]")}:
        return None
    parts, depth, cur = [], 0, []
    for ch in s[1:-1]:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts if len(parts) > 1 and all(parts) else None


def _percent_to_frac(s: str) -> Fraction | None:
    return (_parse_fraction(s[:-1]) / 100) if s.endswith("%") and _parse_fraction(s[:-1]) is not None else None


def answers_equivalent_normalized(
    pred: str,
    gold: str,
    _pipe=None,
    cache: dict[tuple[str, str], bool] | None = None,
) -> bool:
    """Strict match first, then normalized wrappers, percentages, MCQ labels, tuples, and SymPy."""
    if answers_equivalent(pred, gold, cache=cache):
        return True
    na, nb = normalize_answer_for_eval(pred), normalize_answer_for_eval(gold)
    if not na or not nb:
        return False
    if na == nb:
        return True
    key = ("norm", na, nb) if na <= nb else ("norm", nb, na)
    if cache is not None and key in cache:
        return cache[key]

    eq = False
    ma, mb = RE_MCQ_SINGLE.match(na), RE_MCQ_SINGLE.match(nb)
    if (ma and not mb and (m := RE_MCQ_PREFIX.match(nb)) and m.group(1) == ma.group(1)):
        eq = True
    elif (mb and not ma and (m := RE_MCQ_PREFIX.match(na)) and m.group(1) == mb.group(1)):
        eq = True
    elif (na.endswith("%") or nb.endswith("%")):
        fa = _percent_to_frac(na) if na.endswith("%") else _parse_fraction(na)
        fb = _percent_to_frac(nb) if nb.endswith("%") else _parse_fraction(nb)
        if fa is not None and fb is not None:
            eq = fa == fb
    if not eq and (ta := _split_tuple(na)) and (tb := _split_tuple(nb)) and na[0] == nb[0] and len(ta) == len(tb):
        eq = all(answers_equivalent_normalized(x, y, cache=cache) for x, y in zip(ta, tb))
    if not eq:
        eq = _sympy_equal(na, nb, extended=True)

    if cache is not None:
        cache[key] = eq
    return eq


def format_sft_prompt(problem: str) -> str:
    return f"### Problem:\n{problem}\n\n### Solution:\n"


def format_sft_response(solution: str, eos_token: str = EOS_TOKEN) -> str:
    return f"{solution}{eos_token}"


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
