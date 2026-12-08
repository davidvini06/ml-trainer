"""Общие помощники генератора банка: форматирование чисел, спецификации ответов, двойная проверка."""
import json
import math

import numpy as np

# Абсолютная точность ответа по умолчанию; в условии пишем «с точностью до 0,001».
TOL = 1e-3


def _round(x, d):
    v = round(float(x), d)
    if v == 0:
        v = 0.0
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def tex(x, d=4):
    """Число для KaTeX: запятая как десятичный разделитель ({,} — без лишнего пробела)."""
    return _round(x, d).replace(".", "{,}")


def txt(x, d=4):
    """Число для обычного текста и эталонного ответа."""
    return _round(x, d).replace(".", ",")


def tp(x, d=4):
    """Число в скобках, если отрицательное: для произведений и вычитаний (2·(−1), а не 2·−1)."""
    t = tex(x, d)
    return f"({t})" if t.startswith("-") else t


def coef(a, var, d=4):
    """Коэффициент перед переменной: 1·w → w, −1·w → −w."""
    t = tex(a, d)
    return var if t == "1" else ("-" + var if t == "-1" else t + var)


def texvec(v, d=4):
    return "(" + ";\\ ".join(tex(x, d) for x in v) + ")"


def num(label, value, tol=TOL):
    value = float(value)
    assert math.isfinite(value), f"{label}: не число"
    return {"kind": "number", "label": label, "value": value, "tol": tol}


def shape_answer(label, shape):
    return {"kind": "shape", "label": label, "value": None if shape is None else list(shape)}


def choice(options, correct, explain=""):
    assert 0 <= correct < len(options)
    return {"kind": "choice", "options": options, "correct": correct, "explain": explain}


def check(a, b, what, tol=1e-9):
    """Двойная проверка: два независимых способа должны дать одно и то же."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.allclose(a, b, rtol=tol, atol=tol):
        raise AssertionError(f"двойная проверка не сошлась ({what}): {a} vs {b}")


def numgrad(f, x, h=1e-6):
    """Центральная разностная производная — второй способ проверить аналитический градиент."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def problem(statement, answers, hint, steps, chapter):
    return {"statement": statement, "answers": answers, "hint": hint, "steps": steps, "chapter": chapter}


def dump_block(path, problems):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(problems, ensure_ascii=False, separators=(",", ":")))
