#!/usr/bin/env python3
"""
SmolVLA installation script
Automatically installs LeRobot and SmolVLA dependencies
"""

import importlib
import subprocess
import sys


def run_command(cmd, description):
    """Run command and check result"""
    print(f"\n{'=' * 60}")
    print(f"Step: {description}")
    print(f"Command: {cmd}")
    print(f"{'=' * 60}\n")

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"❌ Error: {description} failed")
        print(f"Error output: {result.stderr}")
        return False
    else:
        print(f"✅ Success: {description}")
        if result.stdout:
            print(f"Output: {result.stdout[:500]}")  # Show first 500 chars
        return True


def check_import(module_name, description):
    """Check if module can be imported successfully"""
    print(f"\nChecking: {description}")
    try:
        importlib.import_module(module_name)
        print(f"✅ {description} - import successful")
        return True
    except ImportError as e:
        print(f"❌ {description} - import failed: {e}")
        return False


def main():
    print("=" * 60)
    print("SmolVLA Automated Installation Script")
    print("=" * 60)

    # Step 1: Install LeRobot
    if not run_command("pip install lerobot", "Install LeRobot"):
        print(
            "\n❌ LeRobot installation failed, please check network connection or pip configuration"
        )
        sys.exit(1)

    # Verify LeRobot installation
    if not check_import("lerobot", "LeRobot module"):
        print("\n❌ LeRobot installation verification failed")
        sys.exit(1)

    # Step 2: Install SmolVLA extra dependencies
    if not run_command(
        'pip install "lerobot[smolvla]"', "Install SmolVLA extra dependencies"
    ):
        print(
            "\n⚠️  SmolVLA extra dependencies installation failed, trying to continue..."
        )
        # Don't exit, as it may already be included in lerobot

    # Step 3: Verify key dependencies
    dependencies = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("PIL", "Pillow"),
    ]

    all_ok = True
    for module, desc in dependencies:
        if not check_import(module, desc):
            all_ok = False

    if not all_ok:
        print("\n⚠️  Some dependency checks failed, but may not affect usage")

    print("\n" + "=" * 60)
    print("✅ Installation complete!")
    print("=" * 60)
    print("\nNext step: Run test_smolvla.py to test model loading and inference")


if __name__ == "__main__":
    main()
