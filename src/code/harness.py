# Запуск упражнения: код ученика + автотесты. Используется в браузере (Pyodide, py.worker.ts)
# и в tests/exercises.test.ts (CPython), поэтому только стандартная библиотека.
import io
import json
import sys
import traceback


def _short_tb(exc, filename):
    """Хвост трейсбэка только по коду ученика — без внутренностей харнесса."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == filename]
    lines = [f"  строка {f.lineno}, в {f.name}: {f.line or ''}" for f in frames[-3:]]
    return "\n".join(lines + [f"{type(exc).__name__}: {exc}"])


def run_exercise(user_code, test_code):
    out = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = out
    result = {"error": None, "tests": [], "stdout": ""}
    try:
        ns = {"__name__": "__exercise__", "__user_code__": user_code}
        try:
            exec(compile(user_code, "<твой код>", "exec"), ns)
        except BaseException as e:  # noqa: BLE001 — показываем ученику любую ошибку
            if isinstance(e, KeyboardInterrupt):
                raise
            result["error"] = _short_tb(e, "<твой код>")
            return _finish(result, out, old_stdout)
        before = set(ns)
        exec(compile(test_code, "<тесты>", "exec"), ns)
        tests = [(k, ns[k]) for k in ns if k not in before and k.startswith("test_") and callable(ns[k])]
        for name, fn in tests:
            title = (fn.__doc__ or name).strip()
            try:
                fn()
                result["tests"].append({"name": title, "ok": True, "message": ""})
            except AssertionError as e:
                result["tests"].append({"name": title, "ok": False, "message": str(e) or "assert не прошёл"})
            except NotImplementedError:
                result["tests"].append({"name": title, "ok": False, "message": "функция ещё не написана (NotImplementedError)"})
            except Exception as e:  # noqa: BLE001
                result["tests"].append({"name": title, "ok": False, "message": _short_tb(e, "<твой код>")})
    finally:
        sys.stdout = old_stdout
    return _finish(result, out, old_stdout)


def _finish(result, out, old_stdout):
    sys.stdout = old_stdout
    result["stdout"] = out.getvalue()[-4000:]
    return json.dumps(result, ensure_ascii=False)
