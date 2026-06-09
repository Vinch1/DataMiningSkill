#!/usr/bin/env python3
"""Grade data-mining skill eval outputs by checking notebook contents against assertions."""

import json
import re
import sys
import os
import glob


def load_notebook(path):
    """Load a Jupyter notebook and extract code and output text."""
    with open(path, "r") as f:
        nb = json.load(f)

    code_cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            outputs = []
            for out in cell.get("outputs", []):
                if "text" in out:
                    outputs.append("".join(out["text"]))
                elif "data" in out:
                    for mime_type, content in out["data"].items():
                        if isinstance(content, list):
                            outputs.append("".join(content))
                        elif isinstance(content, str):
                            outputs.append(content)
            code_cells.append({"source": source, "outputs": outputs})

    all_code = "\n".join(c["source"] for c in code_cells)
    all_output = "\n".join("\n".join(c["outputs"]) for c in code_cells)
    return all_code, all_output


def check_pattern(text, pattern_str):
    """Check if any pattern in a pipe-separated string matches text."""
    patterns = pattern_str.split("|")
    for p in patterns:
        try:
            if re.search(p, text, re.IGNORECASE | re.DOTALL):
                return True
        except re.error:
            # Treat as literal
            if p.lower() in text.lower():
                return True
    return False


def grade_eval(eval_dir, assertions):
    """Grade a single eval run against its assertions."""
    # Find notebook file
    outputs_dir = os.path.join(eval_dir, "outputs")
    notebooks = glob.glob(os.path.join(outputs_dir, "*.ipynb"))

    results = []

    if not notebooks:
        for assertion in assertions:
            results.append({
                "name": assertion.get("name", ""),
                "text": assertion.get("description", ""),
                "passed": False,
                "evidence": "No notebook file found in outputs directory"
            })
        return results

    notebook_path = notebooks[0]
    try:
        all_code, all_output = load_notebook(notebook_path)
    except Exception as e:
        for assertion in assertions:
            results.append({
                "name": assertion.get("name", ""),
                "text": assertion.get("description", ""),
                "passed": False,
                "evidence": f"Error loading notebook: {e}"
            })
        return results

    for assertion in assertions:
        atype = assertion.get("type", "")
        name = assertion.get("name", "")
        desc = assertion.get("description", "")

        if atype == "file_exists":
            passed = len(notebooks) > 0
            evidence = f"Found notebook: {os.path.basename(notebooks[0])}" if passed else "No notebook found"

        elif atype == "code_contains":
            patterns = assertion.get("patterns", [])
            matches = []
            for p in patterns:
                if check_pattern(all_code, p):
                    matches.append(p)
            passed = len(matches) >= len(patterns)  # all patterns must match
            evidence = f"Matched patterns: {matches}" if matches else f"Patterns not found in code: {patterns}"

        elif atype == "code_not_contains":
            patterns = assertion.get("patterns", [])
            found = []
            for p in patterns:
                if check_pattern(all_code, p):
                    found.append(p)
            passed = len(found) == 0
            evidence = "No forbidden patterns found" if passed else f"Forbidden patterns found: {found}"

        elif atype == "output_contains":
            patterns = assertion.get("patterns", [])
            matches = []
            for p in patterns:
                if check_pattern(all_output, p):
                    matches.append(p)
            passed = len(matches) > 0
            evidence = f"Found in output: {matches}" if matches else f"Patterns not found in output: {patterns}"

        else:
            passed = False
            evidence = f"Unknown assertion type: {atype}"

        results.append({
            "name": name,
            "text": desc,
            "passed": passed,
            "evidence": evidence
        })

    return results


def main():
    workspace = sys.argv[1] if len(sys.argv) > 1 else "data-mining-workspace/iteration-1"
    evals_path = "data-mining/evals/evals.json"

    with open(evals_path) as f:
        evals = json.load(f)

    eval_dirs = {
        "california-housing": ("california-housing-with_skill", "california-housing-without_skill"),
        "wine-quality": ("wine-quality-with_skill", "wine-quality-without_skill"),
        "diabetes-eda": ("diabetes-eda-with_skill", "diabetes-eda-without_skill"),
    }

    all_results = {}

    for eval_entry in evals["evals"]:
        eval_id = eval_entry["id"]
        prompt_short = eval_entry["prompt"][:50].replace(" ", "_").lower()
        assertions = eval_entry.get("assertions", [])

        for config in ["with_skill", "without_skill"]:
            # Find matching directory
            eval_name = None
            for key, (ws, wos) in eval_dirs.items():
                if config == "with_skill" and ws.startswith(prompt_short[:15].replace("_", "")[:10]):
                    eval_name = key
                    break
                elif config == "without_skill" and wos.startswith(prompt_short[:15].replace("_", "")[:10]):
                    eval_name = key
                    break

            # Try direct directory name matching
            possible_dirs = []
            for d in os.listdir(workspace):
                full_path = os.path.join(workspace, d)
                if os.path.isdir(full_path) and config in d:
                    possible_dirs.append(d)

            for d in possible_dirs:
                eval_dir = os.path.join(workspace, d)
                grading_path = os.path.join(eval_dir, "grading.json")

                print(f"\nGrading: {d}")
                results = grade_eval(eval_dir, assertions)

                grading = {
                    "eval_id": eval_id,
                    "config": config,
                    "results": results,
                    "pass_count": sum(1 for r in results if r["passed"]),
                    "total_count": len(results)
                }

                with open(grading_path, "w") as f:
                    json.dump(grading, f, indent=2)

                print(f"  Passed: {grading['pass_count']}/{grading['total_count']}")
                for r in results:
                    status = "PASS" if r["passed"] else "FAIL"
                    print(f"  [{status}] {r['name']}: {r['evidence'][:80]}")


if __name__ == "__main__":
    main()
