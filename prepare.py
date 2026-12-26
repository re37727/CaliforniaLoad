"""Optional EIA workbook extraction. main.py uses the archived CSV offline."""

import sys
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://www.eia.gov/electricity/gridmonitor/knownissues/xls/CISO.xlsx"
FIELDS = ["BA", "Local date", "Hour", "Demand forecast", "Demand", "NG: SUN", "NG: WND"]


def extract(path):
    with ZipFile(path) as book:
        strings = [
            "".join(x.itertext()) for x in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        rows = []
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            columns = {}
            for _, row in ET.iterparse(sheet):
                if not row.tag.endswith("}row"):
                    continue
                values = {}
                for cell in row:
                    key = cell.get("r").rstrip("0123456789")
                    if columns and key not in columns:
                        continue
                    value = cell.findtext("{*}v")
                    if value is not None:
                        values[key] = strings[int(value)] if cell.get("t") == "s" else value
                if not columns:
                    columns = {key: val for key, val in values.items() if val in FIELDS}
                    assert set(columns.values()) == set(FIELDS)
                else:
                    rows.append({name: values.get(key) for key, name in columns.items()})
                row.clear()
    data = pd.DataFrame(rows)[FIELDS]
    assert data.BA.eq("CISO").all()
    data = data.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    data.columns = ["date", "end_hour", "forecast", "demand", "solar", "wind"]
    data.date = pd.to_datetime(data.date, origin="1899-12-30", unit="D")
    data = data[data.date.dt.year.between(2019, 2025)]
    print(data.groupby(data.date.dt.year).count())
    print(data.describe().T)
    print("Workbook SHA256", sha256(path.read_bytes()).hexdigest())
    data.to_csv(ROOT / "hourly.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
