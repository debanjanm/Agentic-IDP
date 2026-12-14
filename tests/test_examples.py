"""The offline examples keep working: they read the sample documents without any model."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai import doc, ground, registry, validate  # noqa: E402
from examples import check_sample  # noqa: E402

SAMPLES = ROOT / "assets" / "samples"


def test_parse_override_reads_json_or_falls_back_to_text():
    assert check_sample.parse_override("tax_amount=200.55") == ("tax_amount", 200.55)
    assert check_sample.parse_override("vendor=Acme Ltd") == ("vendor", "Acme Ltd")


def test_invoice_label_is_grounded_on_its_page():
    pdf = SAMPLES / "invoice.pdf"
    text = "\n".join(p.text for p in doc.load_pages(pdf))
    label = check_sample.load_label(pdf)
    assert all(ground.grounded(v, text) for v in label.values())


def test_override_makes_a_cross_field_rule_fail():
    label = check_sample.load_label(SAMPLES / "invoice.pdf")
    label.update(tax_amount=20, total_amount=1300)
    failed = validate.check(registry.load("invoice"), label)["failed"]
    assert [f["rule"] for f in failed] == ["subtotal + tax_amount = total_amount"]
