# AI usage

## Tool

I used Claude Code (Opus 5.5) in VS Code throughout this project.

## What I did

- Wrote the project proposal: the research question (do Marigold's layers keep the true depth or the illusion, and at which layer does the illusion take over), my prediction, the choice of Marigold, and the method of training a linear probe per layer on cue-consistent images and testing it on conflict images.
- Made the design decisions during the project: using both conflict types (same size and farther looks bigger), adding a control probe, rendering the images with a plain-Python ray tracer instead of Blender, using about 1,000 images, using only Marigold's first denoising pass, running everything locally, and leaving out the scenes with no visible floor.


## What Claude did

- **Code.** Wrote all of the code in this repository (`stimuli.py`, `extract.py`, `probe.py`, `plot.py`, `slides.py`, `reproduce.sh`), following my proposal and decisions.
- **Running the experiment.** Downloaded Marigold, rendered the images, and ran the feature extraction, probes and figures on my computer.
- **Repository.** Cleaned up the code for publishing and made the first commits to GitHub.



