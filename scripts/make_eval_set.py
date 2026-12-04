"""Generate a labelled synthetic eval set: assets/eval/invoices/ and assets/eval/receipts/.

    python scripts/make_eval_set.py            # 20 invoices + 20 receipts, seed 7
    python scripts/make_eval_set.py -n 40 --seed 3

Each PDF has a `.json` label next to it, in the format scripts/eval.py reads. Layouts, date
formats, currencies, line-item counts and distractor numbers (PO numbers, phone numbers, page
counts) vary per document, so the set exercises more than the two hand-made samples. All names
and amounts are invented. Needs: pip install reportlab
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
VENDORS = ["Northwind Supplies Ltd", "Harbor & Pine Logistics", "Lumen Print Works", "Azure Fern Studio",
           "Kestrel Office Goods", "Maple Ridge Hardware", "Orbit Cloud Services", "Tidewater Foods Co",
           "Brightpath Training", "Granite Peak Tools"]
CUSTOMERS = ["Alder Holdings", "Birchwood Clinic", "Cobalt Retail Pvt Ltd", "Delta Mobility", "Evergreen Schools"]
CAFES = ["Corner Cafe", "Blue Lantern Diner", "Fig & Olive", "Quick Mart 24", "Saffron House", "The Daily Loaf"]
ITEMS = ["Paper A4 ream", "Toner cartridge", "Consulting hour", "Cloud hosting", "Training seat", "Safety gloves",
         "Steel bolts (box)", "Courier fee", "Licence renewal", "Maintenance visit"]
FOOD = ["Flat white", "Croissant", "Club sandwich", "Soup of the day", "Sparkling water", "Brownie", "Fries", "Salad"]
CURRENCIES = [("USD", "$"), ("EUR", "EUR "), ("GBP", "GBP "), ("INR", "Rs. ")]
DATE_STYLES = ["%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%b %d, %Y"]


def money(x):
    return f"{x:,.2f}"


def invoice(rng, i, out):
    cur, sym = rng.choice(CURRENCIES)
    vendor, cust = rng.choice(VENDORS), rng.choice(CUSTOMERS)
    number = f"{rng.choice(['INV', 'BL', 'SI'])}-{rng.randint(2023, 2025)}-{rng.randint(10, 9999):04d}"
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 600))
    due = d + timedelta(days=rng.choice([14, 30, 45]))
    fmt = rng.choice(DATE_STYLES)
    rows = [(rng.choice(ITEMS), rng.randint(1, 9), round(rng.uniform(5, 400), 2)) for _ in range(rng.randint(1, 9))]
    sub = round(sum(q * p for _, q, p in rows), 2)
    rate = rng.choice([0, 0.05, 0.1, 0.18, 0.2])
    tax = round(sub * rate, 2)
    total = round(sub + tax, 2)
    tax_id = f"TAX-{rng.randint(100000, 999999)}"

    c = canvas.Canvas(str(out / f"invoice_{i:03}.pdf"), pagesize=A4)
    w, h = A4
    left = rng.random() < 0.5
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h - 60, vendor.upper())
    c.setFont("Helvetica", 9)
    c.drawString(40, h - 75, f"Tax ID: {tax_id}   Tel: +1-555-{rng.randint(1000, 9999)}")
    c.setFont("Helvetica-Bold", 22)
    c.drawString(w - 200 if left else 40, h - 120, "INVOICE")
    c.setFont("Helvetica", 10)
    y = h - 145
    for label, val in [("Invoice No:", number), ("Invoice date:", d.strftime(fmt)), ("Due date:", due.strftime(fmt)),
                       ("PO ref:", f"PO-{rng.randint(1000, 99999)}"), ("Page:", "1 of 1")]:
        c.drawString(w - 220 if left else 40, y, f"{label} {val}")
        y -= 14
    c.drawString(40, h - 190 if not left else h - 145, f"Bill to: {cust}")
    y = h - 270
    c.setFont("Helvetica-Bold", 10)
    c.drawString(40, y, "Description"); c.drawString(300, y, "Qty"); c.drawString(360, y, "Unit"); c.drawString(450, y, "Amount")
    c.setFont("Helvetica", 10)
    for desc, q, p in rows:
        y -= 16
        c.drawString(40, y, desc); c.drawString(300, y, str(q)); c.drawString(360, y, f"{sym}{money(p)}")
        c.drawString(450, y, f"{sym}{money(q * p)}")
    y -= 30
    for label, val in [("Subtotal", sub), (f"Tax ({int(rate * 100)}%)", tax), ("TOTAL DUE", total)]:
        c.drawString(360, y, label); c.drawString(450, y, f"{sym}{money(val)}"); y -= 15
    c.drawString(40, 60, f"Currency: {cur}. Pay within terms. Thank you for your business.")
    c.save()
    label = {"invoice_number": number, "invoice_date": d.isoformat(), "due_date": due.isoformat(),
             "vendor_name": vendor, "customer_name": cust, "currency": cur, "subtotal": sub,
             "tax_amount": tax, "total_amount": total}
    (out / f"invoice_{i:03}.json").write_text(json.dumps(label, indent=2))


def receipt(rng, i, out):
    cur, sym = rng.choice(CURRENCIES)
    name = rng.choice(CAFES)
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 600))
    fmt = rng.choice(DATE_STYLES)
    rows = [(rng.choice(FOOD), rng.randint(1, 3), round(rng.uniform(2, 15), 2)) for _ in range(rng.randint(1, 7))]
    sub = round(sum(q * p for _, q, p in rows), 2)
    tax = round(sub * rng.choice([0, 0.05, 0.08]), 2)
    tip = rng.choice([0, 0, round(sub * 0.1, 2)])
    total = round(sub + tax + tip, 2)
    pay = rng.choice(["Visa", "Cash", "Mastercard", "UPI"])
    time = f"{rng.randint(7, 22):02}:{rng.randint(0, 59):02}"

    h = 260 + 14 * len(rows)
    c = canvas.Canvas(str(out / f"receipt_{i:03}.pdf"), pagesize=(226, h))
    y = h - 25
    c.setFont("Courier-Bold", 12); c.drawCentredString(113, y, name.upper()); y -= 14
    c.setFont("Courier", 8)
    c.drawCentredString(113, y, f"Tel {rng.randint(100, 999)}-{rng.randint(1000, 9999)}  Table {rng.randint(1, 30)}"); y -= 12
    c.drawString(10, y, f"{d.strftime(fmt)}  {time}  Order #{rng.randint(100, 9999)}"); y -= 16
    for desc, q, p in rows:
        c.drawString(10, y, f"{q} x {desc}"); c.drawRightString(216, y, f"{sym}{money(q * p)}"); y -= 12
    y -= 6
    for label, val in [("Subtotal", sub), ("Tax", tax), ("Tip", tip)]:
        if val:
            c.drawString(10, y, label); c.drawRightString(216, y, f"{sym}{money(val)}"); y -= 12
    c.setFont("Courier-Bold", 10)
    c.drawString(10, y, "TOTAL"); c.drawRightString(216, y, f"{sym}{money(total)}"); y -= 16
    c.setFont("Courier", 8); c.drawString(10, y, f"Paid by {pay}")
    c.save()
    label = {"merchant_name": name, "transaction_date": d.isoformat(),
             "transaction_time": time, "currency": cur, "subtotal": sub, "tax_amount": tax,
             "total_amount": total, "payment_method": pay, "items": len(rows)}
    if tip:
        label["tip_amount"] = tip
    (out / f"receipt_{i:03}.json").write_text(json.dumps(label, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20, help="documents per type")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "assets" / "eval"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for kind, fn in (("invoices", invoice), ("receipts", receipt)):
        d = Path(a.out) / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            fn(rng, i, d)
    print(f"wrote {a.n} invoices and {a.n} receipts to {a.out}")


if __name__ == "__main__":
    main()
