import json
import os
import unittest
from io import BytesIO, TextIOWrapper
from pathlib import Path

from tests import run_notebook

ROOT = Path(__file__).resolve().parents[1]


def load_notebook(relative_path: str) -> dict:
    path = ROOT / relative_path
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def joined_source(notebook: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def joined_code_source(notebook: dict) -> str:
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )


def compile_code_cells(notebook: dict, relative_path: str) -> None:
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        compile(source, f"{relative_path}:cell-{index}", "exec")


class TextEdaNotebookTests(unittest.TestCase):
    def test_runner_configures_output_for_multilingual_text(self) -> None:
        stream = TextIOWrapper(BytesIO(), encoding="cp1252")
        configure = getattr(run_notebook, "configure_utf8_stream", lambda value: None)

        configure(stream)

        try:
            stream.write("العربية")
            stream.flush()
        except UnicodeEncodeError as exc:
            self.fail(f"runner output stream rejected multilingual text: {exc}")
        self.assertEqual(stream.buffer.getvalue().decode("utf-8"), "العربية")

    def assert_notebook_contract(
        self,
        relative_path: str,
        source_path: str,
        required_terms: tuple[str, ...],
    ) -> None:
        notebook = load_notebook(relative_path)
        self.assertEqual(notebook["nbformat"], 4)
        self.assertGreaterEqual(len(notebook["cells"]), 10)
        source = joined_source(notebook)
        self.assertIn(source_path, source)
        for term in required_terms:
            self.assertIn(term, source)
        code_source = joined_code_source(notebook)
        for forbidden in (
            "librosa",
            "torchaudio",
            "soundfile",
            "audio_metadata.csv",
        ):
            self.assertNotIn(forbidden, code_source)
        compile_code_cells(notebook, relative_path)

    def test_vishguard_notebook_contract(self) -> None:
        self.assert_notebook_contract(
            "notebooks/01_vishguard_text_eda.ipynb",
            "data/vishguard/annotations_with_audio.json",
            (
                "Text completeness",
                "Label and language distributions",
                "Text length",
                "Token frequencies",
                "Annotation distributions and co-occurrence",
                "annotation_summaries",
                "annotation_prevalence",
                "annotation_cooccurrence",
                "Duplicate and leakage checks",
            ),
        )

    def test_aslc448_notebook_contract(self) -> None:
        self.assert_notebook_contract(
            "notebooks/02_aslc448_text_eda.ipynb",
            "data/arabic_scam/arabic_scam_dataset_complete.xlsx",
            (
                "Text completeness",
                "Label, dialect, and category distributions",
                "Text length",
                "Token frequencies",
                "Duplicate and leakage checks",
            ),
        )


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    unittest.main()
