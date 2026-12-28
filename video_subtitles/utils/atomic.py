from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write(path: Path, text: str) -> None:
    """Replace only after a complete write on the same filesystem."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
