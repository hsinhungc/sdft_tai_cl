import re
import argparse
import json
import ast

def standardize_function_call(function_call):  
    function_call = re.sub(r'\s+', ' ', function_call.strip())
    function_call = function_call.replace("'", '"').replace(", ", ",")
    return function_call  

def parse_function_call(s: str):
    """Parse function call into (func_name, {param: value_str})."""
    s = standardize_function_call(s)
    m = re.fullmatch(r'([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\((.*)\)', s)
    if not m:
        return None, None
    func, params = m.groups()
    params = params.strip()
    if not params:
        return func, {}
    kv = {}
    depth, start = 0, 0
    items = []
    for i, ch in enumerate(params):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        elif ch == ',' and depth == 0:
            items.append(params[start:i])
            start = i + 1
    items.append(params[start:])
    for it in items:
        if '=' not in it:
            continue
        k, v = it.split('=', 1)
        kv[k.strip()] = v.strip()
    return func, kv

def check_openfunction(predict_data):
    f_ref, kv_ref = parse_function_call(predict_data['label'])
    f_pred, kv_pred = parse_function_call(predict_data['predict'])
    if f_ref is None or f_pred is None:
        return False
    # Compare function names
    if f_ref != f_pred:
        return False
    # Compare argument keys (ignore values)
    return set(kv_ref.keys()) == set(kv_pred.keys())

def main(input_file):
    total_cnt = 0
    correct_cnt = 0
    with open(input_file, "r") as file:
        for line in file:
            predict_data = json.loads(line)
            total_cnt += 1
            if check_openfunction(predict_data):
                correct_cnt += 1
    print(f"Accuracy for openfunction (ignoring values): {correct_cnt} / {total_cnt} = {(correct_cnt / total_cnt):.2%}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OpenFunction results")
    parser.add_argument("--input_file", type=str, help="Input jsonl file")
    args = parser.parse_args()
    main(args.input_file)
