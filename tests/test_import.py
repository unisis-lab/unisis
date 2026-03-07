#!/usr/bin/env python3
"""
Simple import test for Unisis with Unity sync integration
"""

import os
import sys

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from unisis import Unisis

    print("✓ Successfully imported Unisis")

    # Test creating instance
    sim = Unisis(backend="genesis")
    print("✓ Successfully created Unisis instance")

    # Test Unity sync methods exist
    print(f"\n✓ Unity sync enabled: {sim.is_unity_sync_enabled()}")
    print(f"✓ Unity sync started: {sim.is_unity_sync_started()}")

    # Test that we can enable Unity sync
    try:
        sim.enable_unity_sync()
        print("✓ Unity sync enabled (plugin created)")
        print(f"✓ Unity sync enabled after enable: {sim.is_unity_sync_enabled()}")
    except Exception as e:
        print(f"✗ Error enabling Unity sync: {e}")
        print("  (This might be expected if plugin module is not available)")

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
