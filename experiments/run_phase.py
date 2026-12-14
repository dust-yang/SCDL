"""Run a phase using experiment-specific modules before shared TempoAnno modules."""
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    variant, phase = sys.argv[1:3]
    folder = Path(__file__).resolve().parent / variant
    shared = folder.parents[1] / 'code'
    sys.path[:0] = [str(folder), str(shared)]
    script = folder / f'{phase}.py'
    if not script.is_file():
        script = shared / f'{phase}.py'
    sys.argv = [str(script), *sys.argv[3:]]
    runpy.run_path(str(script), run_name='__main__')
