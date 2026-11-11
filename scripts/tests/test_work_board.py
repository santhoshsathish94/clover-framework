"""Unittest discovery bridge for `test-work-board.py`."""
import importlib.util
from pathlib import Path
import unittest

_SPEC = importlib.util.spec_from_file_location("test_work_board_impl", Path(__file__).with_name("test-work-board.py"))
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
WorkBoardLifecycle = _MOD.WorkBoardLifecycle
WorkBoardProcesses = _MOD.WorkBoardProcesses

if __name__ == "__main__":
    unittest.main()
