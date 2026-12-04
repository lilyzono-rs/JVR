"""Syntax and structure tests for Python scripts, notebooks, and integration templates."""

import ast
import json
from pathlib import Path
import unittest

from manga_data import ROOT


class NotebooksAndSyntaxTests(unittest.TestCase):
    def test_python_files_parse_cleanly(self):
        for rel in ("manga_data.py", "evaluate.py", "train.py", "windows_checkpoint.py"):
            source = (ROOT / rel).read_text(encoding="utf-8")
            ast.parse(source, filename=rel)

    def test_notebooks_valid_json_and_python_cells(self):
        nb_paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(nb_paths), 2)
        for nb_path in nb_paths:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertIn("cells", nb)
            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                cleaned = "\n".join(
                    line for line in cell.get("source", [])
                    if not line.lstrip().startswith(("!", "%"))
                )
                ast.parse(cleaned, filename=f"{nb_path.name}#cell{idx}")

    def test_integrations_and_docs_present(self):
        self.assertTrue((ROOT / "docs/koharu-lilyzono-contract.md").exists())
        self.assertTrue((ROOT / "integrations/koharu_catalog_entry.rs").exists())
        self.assertTrue((ROOT / "integrations/lilyzono_browser_model.ts").exists())
        self.assertTrue((ROOT / "integrations/MODEL_CARD_TEMPLATE.md").exists())


if __name__ == "__main__":
    unittest.main()
