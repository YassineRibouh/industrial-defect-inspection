"""Prepare the official VisA one-class dataset in data/visa."""

from pathlib import Path

from anomalib.data import Visa

if __name__ == "__main__":
    Visa(root=Path("data/visa").resolve(), category="candle").prepare_data()
