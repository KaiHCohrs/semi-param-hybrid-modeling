"""
__init__.py
Created by KaiHCohrs
Description:
# Enter file description
"""

import argparse


def main(argv=None):
    """Main entry point for the package."""
    parser = argparse.ArgumentParser()
    parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
