"""Check the fixed numerical assets without training a model."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
if __name__ == '__main__':
    checksums = json.loads((root/'checksums.json').read_text())
    for name, expected in checksums.items():
        path = root/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Missing or changed file: {name}')
    print(f'Verified {len(checksums)} data files.')
