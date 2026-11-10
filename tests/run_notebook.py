import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def configure_utf8_stream(stream: object) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tests/run_notebook.py <notebook-path>")

    configure_utf8_stream(sys.stdout)
    configure_utf8_stream(sys.stderr)

    notebook_path = (ROOT / sys.argv[1]).resolve()
    if ROOT not in notebook_path.parents:
        raise SystemExit("notebook path must stay inside the repository")
    with notebook_path.open(encoding="utf-8") as handle:
        notebook = json.load(handle)

    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace = {"__name__": "__main__"}
    original_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            exec(  # noqa: S102 - executes only a validated repository notebook.
                compile(source, f"{notebook_path}:cell-{index}", "exec"),
                namespace,
            )
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
