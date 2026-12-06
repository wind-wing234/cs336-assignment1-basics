
# cs336_basics/__init__.py
import builtins
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("cs336_basics")
except PackageNotFoundError:
    __version__ = "0.0.0"

# ---- 让本进程所有 open() 默认 UTF-8（等价于 PYTHONUTF8=1）----
_real_open = builtins.open

def _utf8_open(file, mode="r", buffering=-1, encoding=None,
               errors=None, newline=None, closefd=True, opener=None):
    # 只在文本模式且未显式指定编码时强制 UTF-8
    if encoding is None and "b" not in mode:
        encoding = "utf-8"
    return _real_open(file, mode, buffering, encoding, errors,
                      newline, closefd, opener)

# 幂等：防止重复 patch
if not getattr(builtins.open, "_cs336_utf8_patched", False):
    _utf8_open._cs336_utf8_patched = True
    builtins.open = _utf8_open