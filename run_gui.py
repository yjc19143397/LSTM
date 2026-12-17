# -*- coding: utf-8 -*-
"""无需安装即可运行的 PyQt6 桌面 GUI 入口。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from llm_lab.gui import main

if __name__ == "__main__":
    main()
