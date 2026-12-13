"""The submission's Hugging Face repositories, each pinned to the revision the code reads (stdlib only).

``python hub_repos.py {train,evals,model}`` prints ``<repo> <revision>`` for the shell scripts.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

TRAIN_REPO = "livingweights/appworld-ul-halo-train"
TRAIN_REVISION = "d2a141a9006f728f1b54c38da6d924297eef77a8"
EVALS_REPO = "livingweights/appworld-ul-halo-evals"
EVALS_REVISION = "e15735a3b7592fa74953a2c08856767cd399baa9"
MODEL_REPO = "livingweights/ministral-3-14b-appworld-ul"
MODEL_REVISION = "20de203b1127e7fc07c79704590772eb4d62e9d5"

PINNED = {
    "train": (TRAIN_REPO, TRAIN_REVISION),
    "evals": (EVALS_REPO, EVALS_REVISION),
    "model": (MODEL_REPO, MODEL_REVISION),
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in PINNED:
        sys.stderr.write(f"usage: hub_repos.py {{{','.join(PINNED)}}}\n")
        return 2
    sys.stdout.write(" ".join(PINNED[args[0]]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
