#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


class Result(object):
    def __init__(self, method, folder_name, pair_name, order_tag, path, tasks, acc_matrix, metrics):
        self.method = method
        self.folder_name = folder_name
        self.pair_name = pair_name
        self.order_tag = order_tag
        self.path = path
        self.tasks = tasks
        self.acc_matrix = acc_matrix
        self.metrics = metrics

    @property
    def final_accs(self):
        return [row[-1] for row in self.acc_matrix]

    @property
    def learned_accs(self):
        return [self.acc_matrix[i][i] for i in range(len(self.tasks))]

    @property
    def forgetting(self):
        out = []
        for i, row in enumerate(self.acc_matrix):
            seen = row[i:]
            out.append(max(seen) - seen[-1])
        return out


def parse_args():
    ap = argparse.ArgumentParser(
        description="Summarize continual-learning acc_matrix results under GeRe/ckpts."
    )
    ap.add_argument("--ckpt-root", default="GeRe/ckpts", help="Checkpoint root to scan.")
    ap.add_argument(
        "--contains",
        action="append",
        default=[],
        help="Only include experiment names containing this text. Repeatable.",
    )
    ap.add_argument(
        "--order",
        action="append",
        default=[],
        help="Only include order tags such as order7 or order7_1. Repeatable.",
    )
    ap.add_argument(
        "--show-task-details",
        action="store_true",
        help="Also print per-task final accuracy and forgetting for each matched pair.",
    )
    return ap.parse_args()


def load_result(folder, json_path):
    name = folder.name
    if name.startswith("gere_"):
        method = "gere"
        pair_name = name[len("gere_") :]
    elif name.startswith("sft_"):
        method = "sft"
        pair_name = name[len("sft_") :]
    else:
        return None

    with json_path.open() as f:
        data = json.load(f)

    return Result(
        method=method,
        folder_name=name,
        pair_name=pair_name,
        order_tag=json_path.stem.replace("acc_matrix_", ""),
        path=json_path,
        tasks=data["tasks"],
        acc_matrix=data["acc_matrix"],
        metrics=data["metrics"],
    )


def iter_results(ckpt_root):
    for folder in sorted(p for p in ckpt_root.iterdir() if p.is_dir()):
        for json_path in sorted(folder.glob("acc_matrix_order*.json")):
            result = load_result(folder, json_path)
            if result is not None:
                yield result


def matches_filters(result, contains_filters, order_filters):
    if contains_filters and not all(text in result.folder_name for text in contains_filters):
        return False
    if order_filters and result.order_tag not in order_filters:
        return False
    return True


def format_float(value):
    return f"{value:.3f}"


def make_table(rows, headers):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row):
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([fmt(headers), sep] + [fmt(row) for row in rows])


def summarize_pairs(results):
    grouped = {}
    unpaired = []

    for result in results:
        key = (result.pair_name, result.order_tag)
        grouped.setdefault(key, {})[result.method] = result

    rows = []
    for key in sorted(grouped):
        pair = grouped[key]
        if "gere" not in pair or "sft" not in pair:
            only_method = next(iter(pair))
            unpaired.append(f"{only_method}:{pair[only_method].folder_name}/{pair[only_method].order_tag}")
            continue

        gere = pair["gere"]
        sft = pair["sft"]
        if gere.tasks != sft.tasks:
            task_note = "TASK_MISMATCH"
        else:
            task_note = ",".join(gere.tasks)

        rows.append(
            [
                gere.pair_name,
                gere.order_tag,
                task_note,
                format_float(gere.metrics["AA"]),
                format_float(sft.metrics["AA"]),
                format_float(gere.metrics["AA"] - sft.metrics["AA"]),
                format_float(gere.metrics["AF"]),
                format_float(sft.metrics["AF"]),
                format_float(sft.metrics["AF"] - gere.metrics["AF"]),
                format_float(gere.metrics["BWT"]),
                format_float(sft.metrics["BWT"]),
                format_float(gere.metrics["BWT"] - sft.metrics["BWT"]),
            ]
        )

    return rows, unpaired


def summarize_task_details(results):
    grouped = {}
    for result in results:
        grouped.setdefault((result.pair_name, result.order_tag), {})[result.method] = result

    blocks = []
    for key in sorted(grouped):
        pair = grouped[key]
        if "gere" not in pair or "sft" not in pair:
            continue
        gere = pair["gere"]
        sft = pair["sft"]
        headers = [
            "task",
            "gere_final",
            "sft_final",
            "delta_final",
            "gere_forget",
            "sft_forget",
            "delta_forget",
        ]
        rows = []
        for idx, task in enumerate(gere.tasks):
            gf = gere.final_accs[idx]
            sf = sft.final_accs[idx]
            gfg = gere.forgetting[idx]
            sfg = sft.forgetting[idx]
            rows.append(
                [
                    task,
                    format_float(gf),
                    format_float(sf),
                    format_float(gf - sf),
                    format_float(gfg),
                    format_float(sfg),
                    format_float(sfg - gfg),
                ]
            )
        title = f"[{gere.pair_name} | {gere.order_tag}]"
        blocks.append(title)
        blocks.append(make_table(rows, headers))
    return "\n\n".join(blocks)


def main():
    args = parse_args()
    ckpt_root = Path(args.ckpt_root)
    results = [
        result
        for result in iter_results(ckpt_root)
        if matches_filters(result, args.contains, args.order)
    ]

    if not results:
        raise SystemExit("No matching acc_matrix JSON files found.")

    headers = [
        "experiment",
        "order",
        "tasks",
        "gere_AA",
        "sft_AA",
        "AA_gain",
        "gere_AF",
        "sft_AF",
        "AF_reduction",
        "gere_BWT",
        "sft_BWT",
        "BWT_gain",
    ]
    rows, unpaired = summarize_pairs(results)
    if rows:
        print(make_table(rows, headers))
    else:
        print("No matched GeRe/SFT pairs found for the current filters.")

    if unpaired:
        print("\nUnpaired results:")
        for item in unpaired:
            print(f"- {item}")

    if args.show_task_details and rows:
        print("\nPer-task details:\n")
        print(summarize_task_details(results))


if __name__ == "__main__":
    main()
