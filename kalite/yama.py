p = "/w/kalite/venv/lib/python3.14/site-packages/comet/models/lru_cache.py"
s = open(p).read()
eski = "from functools import _CacheInfo, _HashedSeq, update_wrapper"
yeni = '''from functools import _CacheInfo, update_wrapper


class _HashedSeq(list):
    """Python 3.14'te functools'tan kaldirildi; 3.13 surumunden alindi."""
    __slots__ = "hashvalue"

    def __init__(self, tup, hash=hash):
        self[:] = tup
        self.hashvalue = hash(tup)

    def __hash__(self):
        return self.hashvalue'''
if eski in s:
    open(p, "w").write(s.replace(eski, yeni)); print("YAMA UYGULANDI")
else:
    print("zaten yamali" if "class _HashedSeq" in s else "SATIR BULUNAMADI")
