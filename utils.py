"""Common helpers: config, derived categories, report export (CSV / Excel / PDF)."""
import io
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]

# Keyword rules. Order matters: the first match wins.
CATEGORY_RULES = [
    ("Christmas & Seasonal", r"CHRISTMAS|XMAS|EASTER|HALLOWEEN|ADVENT|SANTA|SNOW"),
    ("Bags & Storage", r"BAG|BOX|BASKET|STORAGE|TIN\b|JAR|CABINET|DRAWER|CASE"),
    ("Kitchen & Dining", r"MUG|CUP|PLATE|BOWL|TEA|COFFEE|CAKE|BAKING|JUG|BOTTLE|SPOON|LUNCH|NAPKIN|KITCHEN"),
    ("Lighting & Candles", r"CANDLE|LIGHT|LAMP|LANTERN|HOLDER"),
    ("Home Decor", r"HEART|FRAME|SIGN|CLOCK|MIRROR|CUSHION|DOORMAT|HOOK|BUNTING|DECORATION|WREATH|FLOWER"),
    ("Stationery & Craft", r"CARD|WRAP|PAPER|PEN|NOTEBOOK|STICKER|CRAFT|TAPE|CHALK"),
    ("Toys & Kids", r"TOY|GAME|DOLL|CHILD|KIDS|BABY|PUZZLE|SPACEBOY|DOLLY"),
    ("Jewellery & Fashion", r"NECKLACE|BRACELET|EARRING|RING\b|BROOCH|SCARF|PURSE"),
    ("Garden & Outdoor", r"GARDEN|PLANT|PICNIC|UMBRELLA|PARASOL|BIRD"),
]


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def derive_category(descriptions: pd.Series) -> pd.Series:
    """Simple DERIVED category from the description (not part of the dataset)."""
    text = descriptions.fillna("").astype(str).str.upper()
    result = pd.Series("Other", index=text.index, dtype="object")
    for name, pattern in CATEGORY_RULES:
        mask = (result == "Other") & text.str.contains(pattern, regex=True)
        result[mask] = name
    return result


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(sheets: dict) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.head(1_000_000).to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()


def to_pdf_bytes(title: str, sections: dict, max_rows: int = 25) -> bytes:
    """sections = {heading: DataFrame}. Long tables are cut to max_rows."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4))
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"])]
    for heading, df in sections.items():
        story += [Spacer(1, 12), Paragraph(heading, styles["Heading2"])]
        if df.empty:
            story.append(Paragraph("No data.", styles["Normal"]))
            continue
        view = df.head(max_rows).copy()
        for col in view.select_dtypes("float").columns:
            view[col] = view[col].map(lambda v: f"{v:,.2f}")
        rows = [list(map(str, view.columns))]
        rows += [[str(v)[:45] for v in row] for row in view.itertuples(index=False)]
        table = Table(rows, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
        ]))
        story.append(table)
    doc.build(story)
    return buffer.getvalue()
