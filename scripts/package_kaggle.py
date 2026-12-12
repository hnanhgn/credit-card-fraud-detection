"""Create an offline Kaggle input with only the project code and presets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
target = root / "dist" / "fraud-s6e11.zip"
target.parent.mkdir(exist_ok=True)
with ZipFile(target, "w", compression=ZIP_DEFLATED) as bundle:
    for pattern in (
        "src/fraud/**/*.py",
        "configs/**/*.json",
        "reports/experiments.csv",
        "reports/ensemble.csv",
    ):
        for path in sorted(root.glob(pattern)):
            bundle.write(path, path.relative_to(root))
print(target)
