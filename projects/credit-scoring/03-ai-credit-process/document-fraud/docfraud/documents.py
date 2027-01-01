"""Synthetic supporting documents (payslips and bank statement summaries) and four ways to forge them.

Every document is a specimen with fictional names and numbers, marked as synthetic on its face. Real identity
documents and real payslips cannot be published, so the detector is developed and measured on these.
"""

import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
SANS, BOLD, MONO, SERIF = (
    str(FONT_DIR / f) for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSerif.ttf")
)
W, H = 620, 820
FORGERIES = ["digit edit", "copy-move", "font mismatch", "splice"]
SYLLABLES = ["ra", "ka", "di", "su", "mo", "ni", "ta", "lo", "wa", "pe", "ri", "an", "to", "ma", "yu", "se"]


def _name(rng, parts=2):
    return " ".join("".join(rng.choice(SYLLABLES, rng.integers(2, 4))).capitalize() for _ in range(parts))


def _money(v):
    return f"{v:,.0f}".replace(",", ".")


@dataclass
class Document:
    image: Image.Image  # greyscale, after the first JPEG save
    kind: str
    amount_box: tuple  # where the key amount is printed (x0, y0, x1, y1)
    amount: int
    value_font_size: int


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("L")


def make(rng: np.random.Generator, kind: str | None = None) -> Document:
    kind = kind or str(rng.choice(["payslip", "bank statement"]))
    img = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(img)
    size = int(rng.integers(15, 18))
    f, fb, fm = ImageFont.truetype(SANS, size), ImageFont.truetype(BOLD, size + 6), ImageFont.truetype(MONO, size)
    employer = _name(rng) + " " + str(rng.choice(["Logistics", "Trading", "Foods", "Textiles", "Services"]))
    person = _name(rng)
    dr.text((40, 36), employer if kind == "payslip" else _name(rng, 1) + " Savings Bank", font=fb, fill=20)
    dr.text((40, 70), "PAYSLIP" if kind == "payslip" else "ACCOUNT STATEMENT SUMMARY", font=f, fill=60)
    dr.line((40, 100, W - 40, 100), fill=120, width=2)
    y = 120
    header = [
        ("Name", person),
        ("ID", f"{rng.integers(10**7, 10**8)}"),
        ("Period", f"{['January', 'February', 'March', 'April', 'May', 'June'][rng.integers(6)]} 2025"),
    ]
    for k, v in header:
        dr.text((40, y), k, font=f, fill=40)
        dr.text((200, y), v, font=f, fill=20)
        y += size + 12
    y += 14
    if kind == "payslip":
        base = int(rng.integers(40, 300)) * 50_000
        lines = [
            ("Basic salary", base),
            ("Transport allowance", int(rng.integers(2, 20)) * 50_000),
            ("Meal allowance", int(rng.integers(2, 20)) * 25_000),
            ("Income tax", -int(base * 0.05)),
            ("Social security", -int(base * 0.03)),
        ]
        total_label = "NET PAY"
    else:
        opening = int(rng.integers(5, 400)) * 100_000
        lines = [
            ("Opening balance", opening),
            ("Total credits", int(rng.integers(20, 300)) * 50_000),
            ("Total debits", -int(rng.integers(10, 250)) * 50_000),
            ("Admin fee", -15_000),
        ]
        total_label = "CLOSING BALANCE"
    for k, v in lines:
        dr.text((40, y), k, font=f, fill=30)
        s = ("-" if v < 0 else "") + _money(abs(v))
        dr.text((W - 60 - dr.textlength(s, font=fm), y), s, font=fm, fill=20)
        y += size + 14
    dr.line((40, y + 4, W - 40, y + 4), fill=120, width=1)
    y += 18
    total = int(sum(v for _, v in lines))
    s = _money(total)
    dr.text((40, y), total_label, font=fb, fill=10)
    x0 = W - 60 - dr.textlength(s, font=fm)
    dr.text((x0, y + 4), s, font=fm, fill=10)
    box = (int(x0) - 2, y + 2, W - 56, y + 6 + size + 4)
    dr.text((40, H - 60), "SPECIMEN: synthetic document for model testing, not a real record", font=f, fill=110)
    # print and scan: slight blur and sensor noise, then a first JPEG save
    img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 0.7))))
    arr = np.asarray(img, float) + rng.normal(0, rng.uniform(1.5, 3.0), (H, W))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return Document(_jpeg(img, rng.integers(80, 96)), kind, box, total, size)


def resave(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """What happens to a genuine file on its way to the lender: opened and saved again, sometimes resized."""
    if rng.random() < 0.3:
        s = rng.uniform(0.9, 1.1)
        img = img.resize((int(W * s), int(H * s))).resize((W, H))
    return _jpeg(img, rng.integers(75, 96))


def forge(doc: Document, how: str, rng: np.random.Generator, donor: Document | None = None) -> Image.Image:
    """Change the key amount. Returns the forged image after the forger saves it again as JPEG."""
    img = doc.image.copy()
    x0, y0, x1, y1 = doc.amount_box
    new = _money(int(doc.amount * rng.uniform(1.5, 3.0)) // 1000 * 1000)
    dr = ImageDraw.Draw(img)
    if how in ("digit edit", "font mismatch"):
        dr.rectangle((x0 - 30, y0, x1, y1), fill=int(rng.integers(245, 256)))
        font = ImageFont.truetype(MONO if how == "digit edit" else SERIF, doc.value_font_size)
        dr.text((x1 - 4 - dr.textlength(new, font=font), y0 + 2), new, font=font, fill=10)
    elif how == "copy-move":
        # copy two digits from another amount line of the same document over the first digits of the total
        src = img.crop((x1 - 60, y0 - 90, x1 - 20, y1 - 90))
        img.paste(src, (x0 + 2, y0))
    elif how == "splice":
        d2 = donor.image.crop(donor.amount_box).resize((x1 - x0, y1 - y0))
        img.paste(d2, (x0, y0))
    return _jpeg(img, rng.integers(75, 96))


def dataset(n_genuine: int, n_per_forgery: int, seed: int = 0):
    """Images, labels (1 = forged) and the forgery type ("genuine" for genuine documents)."""
    rng = np.random.default_rng(seed)
    images, labels, kinds = [], [], []
    for _ in range(n_genuine):
        images.append(resave(make(rng).image, rng) if rng.random() < 0.6 else make(rng).image)
        labels.append(0)
        kinds.append("genuine")
    for how in FORGERIES:
        for _ in range(n_per_forgery):
            doc = make(rng)
            images.append(forge(doc, how, rng, donor=make(rng) if how == "splice" else None))
            labels.append(1)
            kinds.append(how)
    return images, np.array(labels), np.array(kinds)
