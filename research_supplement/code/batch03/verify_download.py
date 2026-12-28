"""Run in an extracted GitHub ZIP. Optional argument: the research_supplement directory."""
import hashlib,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected,count in [('SHA256SUMS','37d3a3dc25d402f119e43d7144882aac6a1a6e8f2920773bfabf70272954199f',36),
 ('SHA256SUMS_02','2bd76d61ae2dd1d876af6c748c25a8eb7d9dd330b88c3085f5449171d785eae9',95),
 ('SHA256SUMS_03',None,None)]:
    p=root/name
    if expected and digest(p)!=expected:sys.exit('Different manifest: '+name)
    lines=p.read_text(encoding='utf-8-sig').splitlines()
    if count and len(lines)!=count:sys.exit('Count mismatch: '+name)
    for row in lines:
        checksum,rel=row.split('  ',1)
        path=(root/rel).resolve()
        if root not in path.parents or not path.is_file() or digest(path)!=checksum:sys.exit('Check file: '+rel)
    print('OK',name,len(lines),'files')
