# Conditional DETR ResNet-50 object detection pipeline

DIMER pipeline for **Conditional DETR with a ResNet-50 backbone** (`microsoft/conditional-detr-resnet-50`), a DETR variant whose conditional spatial queries in the decoder make training converge faster, trained on COCO 2017 with a sigmoid focal class loss. The pipeline loads the checkpoint only from a digest-verified local snapshot, returns pixel-space boxes with the model's per-class sigmoid score under a caller-owned threshold, and adds a bounded fine-tuning workflow that re-heads it onto a new class vocabulary and exports a SafeTensors adapter.

> **The upstream snapshot is pinned** to Hub commit `8f8795fb7c319c7862d4f4cd699e76bb09cf2593` (pinned 2026-09-25). The manifest records every file's byte size and SHA-256, and each LFS digest matched the Hub's record. A Kaggle T4 default-path run on 2026-09-25 completed only after a manual restart (not a one-pass `Run all`); the review-fix revision (blob `d1c4728430a2`) ran in one pass on a fresh Colab T4 on 2026-10-04 (Colab CLI, no restart, 0 errors); REL12 BYOD exercise pending (see [Release status](#release-status)).

## Upstream alignment

- Model: `microsoft/conditional-detr-resnet-50`
- Revision: `8f8795fb7c319c7862d4f4cd699e76bb09cf2593`
- Upstream weight license: Apache-2.0
- Upstream task: object detection over the COCO 2017 categories (91 label slots, 80 trained with boxes)
- Repository adaptation: bounded gradient fine-tuning of the transformer and heads, with the ResNet-50 backbone frozen by default

## Quick start

```python
from PIL import Image
from conditional_detr_detection_pipeline import ConditionalDetrDetectionPipeline, sign_dataset, split_dataset, SIGN_CLASSES

pipe = ConditionalDetrDetectionPipeline.from_pretrained(allow_download=True)  # stages + verifies weights/conditional-detr-resnet-50
result = pipe.detect(Image.open("street.jpg"), threshold=0.7)      # threshold is caller-owned
for det in result["detections"]:                                   # sorted by score; boxes are xyxy pixels
    print(det["label"], det["box"], round(det["score"], 3))

train, held_out = split_dataset(sign_dataset(40), train_fraction=0.75)
adapter = ConditionalDetrDetectionPipeline.from_pretrained(class_names=SIGN_CLASSES)
print(adapter.evaluate(held_out)["ap50"])                          # baseline
adapter.finetune(train)                                            # 10 epochs, backbone frozen
print(adapter.evaluate(held_out)["ap50"])                          # adapted
adapter.save_artifact("outputs/conditional_detr_adapter.safetensors")
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`, and run `pytest` for the offline test suite (no weights needed; `tests/test_tiny_model.py` builds a tiny random-weight Conditional DETR to exercise fine-tuning, evaluation and adapter reload).

## Pinning the snapshot

The snapshot is pinned (see [Upstream alignment](#upstream-alignment)). To move to a newer upstream commit, from the repository root with network access to huggingface.co:

1. Run `python tools/pin_snapshot.py` (or `--revision <commit>`). It resolves `main` to a commit, downloads the four manifest files at that commit into `weights/conditional-detr-resnet-50/`, checks each LFS file against the Hub's SHA-256, and writes the commit and digests into the manifest and `MODEL_REVISION`.
2. Commit, then run `python tools/build_notebook.py` and commit the regenerated notebook.
3. Update the commit and digests cited in `README.md`, `MODEL_CARD.md`, `STATUS.md`, `docs/WEIGHTS.md`, `tutorials/README.md` and `docs/release-verification.md`.
4. Run `python tools/validate_release_assets.py` and `pytest`. A new pin invalidates any recorded execution, so the status returns to Candidate until the new commit is run.

## Weights layout

```
weights/conditional-detr-resnet-50/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (4 files)
  config.json                # ConditionalDETRForObjectDetection: timm resnet50 backbone, 300 queries, 91 label slots
  preprocessor_config.json   # shorter side 800 px, longer side <= 1333 px, ImageNet normalisation
  model.safetensors          # git-ignored, 174,168,748 bytes
  README.md                  # staged with the weights
```

## Input ceilings and threshold

`MIN_IMAGE_SIDE = 16`, `MAX_IMAGE_SIDE = 4096`, `MAX_DETECTIONS = 300` (the checkpoint's `num_queries`), `LABELS` (91 slots in `id2label` order; the 11 in `UNANNOTATED_LABEL_IDS`, which COCO 2017 never annotated, are all spelled `N/A`), `DETECTION_THRESHOLD = 0.7` (the pinned README example's value). Adaptation datasets hold 1–5,000 records. See `MODEL_CARD.md` for who owns the threshold and what the score means.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/conditional-detr-detection-pipeline/blob/main/tutorials/conditional_detr_detection_colab.ipynb)

`tutorials/conditional_detr_detection_colab.ipynb` is declared `E2E` / `GUIDED` under DIMER Notebook Specification 2.2 and is **standalone** (§4); since 2026-10-03 the tutorial builds its own isolated `uv` Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt` and runs every later cell there, so nothing is installed into the kernel and `Run all` needs no restart (**Linux x86_64 runtimes only**): `tools/build_notebook.py` generates it, and it carries the package modules, the model identity, the manifest and the runtime pins, so it runs without this repository. Its default `Run all` path detects on a drawn COCO scene, probes a blank and a noise image, validates a 40-image drawn sign dataset, measures a baseline, fine-tunes, evaluates the held-out split with COCO-style AP and, separately, what the adapted model returns at the operating threshold 0.7 (nothing, in the recorded runs: its scores stay below about 0.27) and at an adapted threshold chosen on the training split only (0.2164 on CPU: 4 of 5 unseen signs found), runs it on unseen images, and exports and reloads the adapter. BYOD image and dataset branches are off by default. See `tutorials/README.md` and `docs/release-verification.md`.

## Release status

**Candidate.** On branch `deps/transformers-5.20.2` (transformers 5.20.2, not on main) the current blob is `d6322d55` (code commit `88bb19b`, which also applies the padding mask in batches of images of different sizes on 5.x); it passed its default path on a hosted Colab Tesla T4 on 2026-12-10 (16/16 code cells, one pass, no restart, 0 errors; Colab CLI sequential execution, not a browser `Run all`), and every printed metric line equals the 2026-11-07 transformers 4.57.6 run of `c8003de0` and the 2026-12-09 run of `dd05150e`; the tutorial's images all have one size, so that run does not exercise the padding mask (the mixed-size evidence is a CPU probe). The previous blob on this branch, `dd05150e` (commit `ef18c30`), now history (REL14), passed its default path on a hosted Colab Tesla T4 on 2026-12-09 (16/16 code cells, one pass, no restart, 0 errors; Colab CLI sequential execution, not a browser `Run all`), and every printed metric line equals the 2026-11-07 transformers 4.57.6 run of `c8003de0`; the tutorial's images all have one size, so that run is unaffected by the padding-mask fix. The scripted DAT20 refusal was not re-run under 5.20.2, and REL12 and REL2 stay open (see `docs/release-verification.md`). Blob `c8003de0` (main `47d7685`: PR #6, the lock-header text naming pillow 13.0.0), the current blob on main and, on this branch, history since `dd05150e` (REL14), passed on a hosted Colab Tesla T4 on 2026-11-07: its default path (16/16 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `conditional_detr_detection-33`, no traceback, earlier cells clean, VM released), Colab CLI sequential execution, not a browser `Run all` (REL14 for this blob). It differs from `9fcb7f12` only in lock-header text (`git diff 5f35c7d 47d7685 -- tutorials/conditional_detr_detection_colab.ipynb`): the header of `requirements-colab.lock.txt` and its copy in the install cell now name pillow 13.0.0 instead of 11.3.0, so the install cell's `LOCK_SHA256` changed, and the generator revision stamps moved from `671566bc5011` to `09db9999843e`; no locked pin changed. REL12 (the BYOD dataset exercise) and REL2 (a browser `Run all`) stay open for this blob, as does the human review of the guided layer. Blob `9fcb7f12` (main `5f35c7d`: the lock-file upgrades of PRs #4 and #5, pillow 13 among them) was the current blob on 2026-11-03: its default path (16/16 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal passed on a hosted Colab Tesla T4 on 2026-11-02; those runs are history (REL14). Blob `363ecdf5` (code commit `312abd7`), the current blob on 2026-10-26 and 2026-10-29, shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-26 and 2026-10-29 respectively its default path (16/16 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD_IMAGE=True;BYOD_IMAGE_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `conditional_detr_detection-33`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`); those runs, and the hosted runs of earlier blobs, including `d1c4728430a2`, are history (REL14).

History (status of 2026-10-04, blob `d1c4728430a2`): the snapshot was pinned (`8f8795f`); the 2026-09-25 Kaggle T4 default-path run (commit `8824795`, 14/14 code cells) needed a manual restart after the install cell, so it is not a one-pass `Run all` and not promotion evidence; the review-fix revision (uv isolated environment, blob `d1c4728430a2`) ran in one pass on a fresh Colab Tesla T4 on 2026-10-04 (Colab CLI sequential execution, no restart, 0 errors), and the REL12 BYOD exercise was then pending for that blob. Static checks, unit tests and the tiny-model test do not constitute notebook execution evidence; `docs/release-verification.md` defines the release gate.

## Documentation

- `MODEL_CARD.md`: MODEL_CARD_SPEC 1.2 card, provenance, input/output contract.
- `docs/WEIGHTS.md`: weight provenance, pinning and hosting notes.
- `STATUS.md`: release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are Apache-2.0; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
