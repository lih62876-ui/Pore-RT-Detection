import subprocess,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
for args in [('replay.py','check'),('check_tables.py',)]:
 subprocess.run([sys.executable,'-B',str(base/'evaluation'/args[0]),*args[1:]],check=True)
