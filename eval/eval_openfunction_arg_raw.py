import re
import argparse
import json
import ast

# -- Utilities ---------------------------------------------------------------

def type_category(node: ast.AST) -> str:
    """Classify AST node into a coarse value-shape category."""
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):   return "bool"
        if v is None:             return "none"
        if isinstance(v, (int, float, complex)): return "number"
        if isinstance(v, str):    return "str"
        return "const"
    if isinstance(node, ast.JoinedStr):   # f-string
        return "str"
    if isinstance(node, ast.List):        return "list"
    if isinstance(node, ast.Tuple):       return "tuple"
    if isinstance(node, ast.Dict):        return "dict"
    if isinstance(node, ast.Set):         return "set"
    if isinstance(node, ast.Name):        return "name"      # identifier like current_location
    if isinstance(node, ast.Attribute):   return "name"      # e.g., obj.attr
    if isinstance(node, ast.Subscript):   return "subscript" # e.g., arr[0]
    if isinstance(node, ast.Call):        return "call"
    if isinstance(node, ast.UnaryOp) or isinstance(node, ast.BinOp):
        return "number_like"              # arithmetic expression
    return "expr"

FUNC_AT_START_RE = re.compile(r'^\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(')

def get_label_func_name(label: str) -> str | None:
    m = FUNC_AT_START_RE.match(label.strip())
    return m.group(1) if m else None

def extract_first_call_to_func(text: str, func_name: str) -> str | None:
    """
    From arbitrary text, extract the first balanced call to `func_name(...)`.
    Returns the full call string, or None if not found/unbalanced.
    """
    pat = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(func_name) + r'\s*\(',
                     flags=re.DOTALL)
    m = pat.search(text)
    if not m:
        return None
    i = m.end() - 1  # position of '('
    # scan forward to match parentheses, handling quotes/brackets/braces
    stack = ['(']
    in_str = False
    str_ch = ''
    esc = False
    j = i + 1
    while j < len(text):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == str_ch:
                in_str = False
        else:
            if ch in ("'", '"'):
                in_str = True
                str_ch = ch
            elif ch in '([{':
                stack.append(ch)
            elif ch in ')]}':
                if not stack:
                    return None
                top = stack.pop()
                if (top, ch) not in [('(', ')'), ('[', ']'), ('{', '}')]:
                    return None
                if not stack:
                    name_start = m.start()
                    return text[name_start:j+1]
        j += 1
    return None  # truncated

def ast_parse_call(call_str: str):
    """
    Parse a function call string into:
      func_name: str
      key_types: dict[param -> type_category]
      has_positional: bool
      has_starargs_or_kwargs: bool
    Returns (None, None, None, None) if parsing fails or not a call.
    """
    # Normalize JSON-like booleans/null for Python AST
    s = re.sub(r'\btrue\b', 'True', call_str, flags=re.IGNORECASE)
    s = re.sub(r'\bfalse\b', 'False', s, flags=re.IGNORECASE)
    s = re.sub(r'\bnull\b', 'None', s, flags=re.IGNORECASE)
    try:
        tree = ast.parse(s.strip(), mode='eval')
    except Exception:
        return None, None, None, None
    expr = tree.body
    if not isinstance(expr, ast.Call):
        return None, None, None, None

    # Get dotted function name
    def name_of(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = name_of(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return None

    func_name = name_of(expr.func)
    if not func_name:
        return None, None, None, None

    # Detect positional and *args/**kwargs
    has_positional = any(not isinstance(a, ast.Starred) for a in expr.args) and len(expr.args) > 0
    has_star = any(isinstance(a, ast.Starred) for a in expr.args)
    has_kwargs_star = any(kw.arg is None for kw in expr.keywords)  # **kwargs present
    has_starargs_or_kwargs = has_star or has_kwargs_star

    # Collect key -> type_category of value
    key_types = {}
    for kw in expr.keywords:
        if kw.arg is None:
            continue
        key_types[kw.arg] = type_category(kw.value)

    return func_name, key_types, has_positional, has_starargs_or_kwargs

# -- Core check --------------------------------------------------------------

def check_openfunction_strict_shape(record) -> bool:
    """
    Strict check:
      - same function name
      - NO positional args, NO *args/**kwargs
      - exact same keyword key set as label
      - each key's value type/shape matches label's (str vs list vs dict, etc.)
    Values themselves are ignored.
    """
    label = record['label']
    pred  = record['predict']

    # Label must be a single clean call; parse it
    lf = get_label_func_name(label)
    if not lf:
        return False

    lf2, l_key_types, l_pos, l_star = ast_parse_call(label)
    if lf2 != lf or l_key_types is None:
        return False

    # Extract the first call to the same function name from prediction text
    call = extract_first_call_to_func(pred, lf)
    if call is None:
        return False

    pf, p_key_types, p_pos, p_star = ast_parse_call(call)
    if pf != lf or p_key_types is None:
        return False
    if p_pos or p_star:
        return False  # disallow positional or *args/**kwargs

    # Keys must match exactly
    if set(p_key_types.keys()) != set(l_key_types.keys()):
        return False

    # Type/shape must match per key
    for k in l_key_types:
        if p_key_types[k] != l_key_types[k]:
            return False

    return True

# -- CLI ---------------------------------------------------------------------

def main(input_file):
    total = 0
    correct = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            if check_openfunction_strict_shape(rec):
                correct += 1
    acc = (correct / total) if total else 0.0
    print(f"Accuracy (strict keys + value shape, no positionals/*args/**kwargs): {correct} / {total} = {acc:.2%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate OpenFunction predictions with strict parameter shapes")
    ap.add_argument("--input_file", type=str, required=True)
    args = ap.parse_args()
    main(args.input_file)
