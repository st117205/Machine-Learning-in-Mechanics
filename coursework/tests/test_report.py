import unittest
from pathlib import Path

from src.models import metrics

ROOT = Path(__file__).resolve().parents[1]


class TestReport(unittest.TestCase):
    def test_titlepage_is_coursework(self):
        text = (ROOT / "report" / "titlepage.tex").read_text(encoding="utf-8")
        self.assertIn("Курсовая работа", text)
        self.assertIn("Коптелов Глеб", text)
        self.assertIn("23.С02мм", text)
        self.assertNotIn("Выпускная квалификационная работа", text)

    def test_generated_latex_has_no_placeholders(self):
        text = (ROOT / "report" / "main.tex").read_text(encoding="utf-8")
        self.assertNotIn("@@", text)
        self.assertIn("SVR", text)
        self.assertIn("МКЭ", text)

    def test_metrics_definitions(self):
        values = metrics([1.0, 2.0], [1.0, 2.0])
        self.assertAlmostEqual(values["rmse"], 0.0)
        self.assertAlmostEqual(values["mae"], 0.0)
        self.assertAlmostEqual(values["r2"], 1.0)
        self.assertAlmostEqual(values["mape"], 0.0)


if __name__ == "__main__":
    unittest.main()
