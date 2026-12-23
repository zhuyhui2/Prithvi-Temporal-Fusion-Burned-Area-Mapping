#!/usr/bin/env python3
"""Run release structure checks without requiring pytest."""

import sys

sys.dont_write_bytecode = True

from test_release_structure import (
    test_external_sample_counts,
    test_model_and_config_counts,
    test_new729_four_file_contract,
)


def main() -> None:
    checks = [
        test_model_and_config_counts,
        test_new729_four_file_contract,
        test_external_sample_counts,
    ]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"PASS all {len(checks)} release checks")


if __name__ == "__main__":
    main()
