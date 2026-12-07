"""Gate program for the Astral Age Sprint entry.

Copies the sheet of stills (keyframes.jpg, made from video.mp4 with the
exact commands in RULES.txt) to /output/entry.png and prints that path.
Standard library only.
"""
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "keyframes.jpg"), out)
print(out)
