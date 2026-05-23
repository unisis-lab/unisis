#!/usr/bin/env python3
"""
Simple import test for Unisis (no physics init; Unity optional via config).
"""

import os
import sys

# Headless CI: do not require Unity TCP / config service for a bare Unisis().
os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from unisis import Unisis

    print("✓ Successfully imported Unisis")

    sim = Unisis(backend="genesis")
    print("✓ Successfully created Unisis instance")

    print("\n✅ All import tests passed!")

except ImportError as e:
    print(f"✗ Import error: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
except Exception as e:
    print(f"✗ Error during test: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
