#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys

from fspg_train_config import main as scratch_main


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--dataset", choices=("HRSID", "SSDD", "RSDD"), default="HRSID")
    selected, remainder = parser.parse_known_args()
    if any(arg == "--loss_protocol" or arg.startswith("--loss_protocol=") for arg in remainder):
        parser.error("This entry point fixes loss_protocol=paper; omit --loss_protocol")
    defaults = ["--loss_protocol", "paper"]
    for flag, value in (("--architecture_version", "local_v3"),
                        ("--refinement_version", "base_detail")):
        if not any(arg == flag or arg.startswith(flag + "=") for arg in remainder):
            defaults += [flag, value]
    sys.argv = [sys.argv[0], *defaults, *remainder]
    scratch_main(dataset=selected.dataset)


if __name__ == "__main__":
    main()
