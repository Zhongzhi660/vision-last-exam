"""Recover drawings and strips from pixels. Apply the worked recognition notes."""

import json
import sys
from pathlib import Path

import cv2 as cv
from drawings import reconstruct
from recognize import complete
from restore import photos, recover


def solve(root):
    cv.setNumThreads(1)
    rows = reconstruct(root)
    pictures = recover(root)
    print(len(pictures), "photographs assembled")
    return complete(rows, pictures, photos(root))


if __name__ == "__main__":
    rows = solve(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(rows, separators=(",", ":")) + "\n")
