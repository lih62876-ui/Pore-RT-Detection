"""Read-only integrity check. Run from any working directory with Python 3.9+."""
from pathlib import Path
from collections import Counter
import csv,hashlib
base=Path(__file__).resolve().parents[1]
def rows(n):
    with (base/n).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def require(test,label):
    if not test:raise ValueError(label)
def sha(f):return hashlib.sha256((base/f).read_bytes()).hexdigest()
lines=(base/"SHA256SUMS_06").read_text().splitlines()
require(len(lines)==26,"batch size")
for line in lines:
    digest,f=line.split("  ",1)
    require(base in (base/f).resolve().parents and sha(f)==digest,f)
logs=rows("logs/training_index_06.csv")
for x in logs:
    if x["file"]:require(sha(x["file"])==x["sha256"] and len(rows(x["file"]))==int(x["epochs"]),x["file"])
require(sum(bool(x["file"]) for x in logs)==53,"log count")
require([(x["arm"],x["seed"]) for x in logs if not x["file"]]==[("B","42")],"gap")
a=rows("data/archive_check_06.csv")
m=rows("checkpoints/weight_check_06.csv")
p=rows("predictions/prediction_check_06.csv")
require(len(a)==32 and all(x["result"]=="file_match" for x in a),"archives")
require(Counter(x["status"] for x in m if x["scope"]!="initialization")==Counter(file_match=2,member_match=7,pending=36),"models")
require(Counter(x["status"] for x in p)==Counter(file_match=84,member_match=27),"predictions")
print("OK: 26 hashes, 53 logs, 32 archive records, 45 final model records, 111 prediction records")
