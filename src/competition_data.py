"""Official test-label reader; evaluation only, no training dependencies."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import numpy as np
import pandas as pd

TARGET = "Active Power (kW)"
TIME = "Time"

XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_and_verify_test_truth(path: Path, test: pd.DataFrame) -> np.ndarray:
    """Read the first XLSX worksheet without adding an Excel dependency.

    The recovered workbooks retain the released test inputs.  We verify those
    inputs before accepting the final column as the hidden power labels.
    """
    truth = read_first_xlsx_sheet(path)
    if truth.shape != test.shape:
        raise ValueError(
            f"Truth workbook shape {truth.shape} does not match test {test.shape}"
        )
    if str(truth.columns[-1]).strip() != TARGET:
        raise ValueError(f"Truth workbook does not end with {TARGET!r}")
    truth_turbines = pd.to_numeric(truth.iloc[:, 0], errors="raise").astype(int)
    test_turbines = pd.to_numeric(test.iloc[:, 0], errors="raise").astype(int)
    if not np.array_equal(truth_turbines.to_numpy(), test_turbines.to_numpy()):
        raise ValueError("Truth workbook turbine order differs from the released test")
    truth_time = pd.Timestamp("1899-12-30") + pd.to_timedelta(
        pd.to_numeric(truth.iloc[:, 1], errors="raise"), unit="D"
    )
    truth_time = pd.DatetimeIndex(truth_time).round("s")
    if not np.array_equal(truth_time.to_numpy(), test[TIME].to_numpy()):
        raise ValueError("Truth workbook timestamps differ from the released test")
    for index in range(2, test.shape[1] - 1):
        workbook_values = pd.to_numeric(truth.iloc[:, index], errors="coerce").to_numpy()
        released_values = pd.to_numeric(test.iloc[:, index], errors="coerce").to_numpy()
        if not np.allclose(
            workbook_values, released_values, rtol=0.0, atol=1e-12, equal_nan=True
        ):
            raise ValueError(
                f"Truth workbook input column {index + 1} differs from the released test"
            )
    labels = pd.to_numeric(truth.iloc[:, -1], errors="coerce").to_numpy(dtype="float32")
    if not np.isfinite(labels).all():
        raise ValueError("Truth workbook contains missing or nonnumeric power labels")
    return labels


def read_first_xlsx_sheet(path: Path) -> pd.DataFrame:
    """Read scalar cells from the first worksheet of a standard XLSX file."""
    with ZipFile(path) as workbook:
        shared_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        shared = [
            "".join(node.text or "" for node in item.iter(XLSX_NS + "t"))
            for item in shared_root
        ]
        rows: list[list[object]] = []
        with workbook.open("xl/worksheets/sheet1.xml") as worksheet:
            for _, element in ET.iterparse(worksheet, events=("end",)):
                if element.tag != XLSX_NS + "row":
                    continue
                cells: dict[int, object] = {}
                for cell in element.findall(XLSX_NS + "c"):
                    value_node = cell.find(XLSX_NS + "v")
                    value: object = None if value_node is None else value_node.text
                    if value is not None:
                        if cell.attrib.get("t") == "s":
                            value = shared[int(value)]
                        else:
                            try:
                                value = float(value)
                            except ValueError:
                                pass
                    cells[xlsx_column_index(cell.attrib["r"])] = value
                if cells:
                    row = [None] * (max(cells) + 1)
                    for index, value in cells.items():
                        row[index] = value
                    rows.append(row)
                element.clear()
    if not rows:
        raise ValueError(f"No worksheet rows found in {path}")
    width = len(rows[0])
    values = [(row + [None] * width)[:width] for row in rows[1:]]
    return pd.DataFrame(values, columns=rows[0])


def xlsx_column_index(reference: str) -> int:
    match = re.match(r"[A-Z]+", reference)
    if match is None:
        raise ValueError(f"Invalid XLSX cell reference: {reference}")
    value = 0
    for character in match.group():
        value = value * 26 + ord(character) - ord("A") + 1
    return value - 1
