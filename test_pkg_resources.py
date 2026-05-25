#!/usr/bin/env python
import sys
print(f"Python: {sys.executable}")

try:
    import pkg_resources
    print("SUCCESS: pkg_resources imported successfully")
except ModuleNotFoundError as e:
    print(f"ERROR: {e}")
    sys.exit(1)
