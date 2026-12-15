# -*- coding: utf-8 -*-
"""测试路径引导：让 `python tests/test_xxx.py` 直接运行时也能 import llm_lab。

pytest 通过 conftest.py 注入 src/；脚本模式不加载 conftest，
因此各测试文件首行统一 `import _path_setup`，由本模块完成注入。
"""
import os
import sys

_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
