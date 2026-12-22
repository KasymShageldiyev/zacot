import ast

def check_program(code_str: str, sample: CodeSample):
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return False, False
    if not _is_safe_ast(tree):
        return True, False
    def safe_range(*args):
        r = range(*args)
        if len(r) > 200:
            raise ValueError("Range limit exceeded")
        return r
    ns = {}
    safe_builtins = {"range": safe_range, "len": len, "sum": sum, "min": min, "max": max, "abs": abs, "int": int, "str": str, "list": list, "dict": dict}
    try:
        exec(code_str, {"__builtins__": safe_builtins}, ns)
        fn = ns.get(sample.func_name)
        return True, callable(fn) and all(fn(*a) == exp for a, exp in sample.tests)
    except Exception:
        return True, False
