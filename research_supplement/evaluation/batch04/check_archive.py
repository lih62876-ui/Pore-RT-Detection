"""Read only the registered files in a GitHub download or the extracted supplement."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,sys,collections
base=Path(__file__).resolve().parents[2]
def lines(p):
    return [s.split('  ',1) for s in p.read_text(encoding='utf-8-sig').splitlines() if s]
def check(get,exists):
    old=lines(base/'evaluation/batch04/reference.sha256')
    if len(old)!=194:raise ValueError('reference')
    targets=list(old)
    if exists('SHA256SUMS_04'):
        p=base/'SHA256SUMS_04'
        targets.extend(lines(p))
        targets.append((hashlib.sha256(p.read_bytes()).hexdigest(),p.name))
    bad=0
    for want,name in targets:
        if not exists(name): print('MISSING',name);bad+=1
        elif hashlib.sha256(get(name)).hexdigest()!=want: print('DIFFERENT',name);bad+=1
    print('matched',len(targets)-bad,'of',len(targets),'registered files (README excluded)')
    if bad: raise SystemExit(1)
if __name__=='__main__':
    if len(sys.argv)>1:
        with ZipFile(sys.argv[1]) as z:
            names=collections.Counter(z.namelist())
            roots=[n[:-len('SHA256SUMS')] for n in names if n.endswith('/research_supplement/SHA256SUMS') or n=='research_supplement/SHA256SUMS']
            if len(roots)!=1:raise SystemExit('Expected one research_supplement in repository ZIP')
            r=roots[0]
            check(lambda n:z.read(r+n),lambda n:names[r+n]==1)
    else:check(lambda n:(base/n).read_bytes(),lambda n:(base/n).is_file())
