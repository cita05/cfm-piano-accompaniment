# Conditional Flow Matching for Piano Accompaniment Generation

## Purpose

Local piano accompaniment generation on edge devices. Input: melody and chord annotations. Output: editable MIDI accompaniment. Task formulation: learning the conditional distribution $p_\theta(a \mid m, c)$ over piano rolls through conditional flow matching with minibatch optimal transport pairing and logit-normal time sampling. Inference: 8-step Euler integration with differentiable music-theory scoring guidance. Model: fully convolutional U-Net with 38,769 parameters, trained and evaluated on POP909.

## Contents

```
.
├── POP909/                       melody, piano, chord, and beat annotations
├── symfm/                        model, data, training, and rendering package
├── scripts/                      training entry point (scripts/train.py)
├── outputs/                      training checkpoints (best.pt, last.pt)
├── zh-CN.pdf, en-US.pdf          Chinese and English versions of the paper
├── Illustated-slide-zh-CN.pptx   slide deck
├── requirements.txt              Python dependencies
└── LICENSE                       MIT license
```

## License

This repository is released under the MIT License (see `LICENSE`), following the [POP909 Dataset](https://github.com/music-x-lab/POP909-Dataset) license. The `POP909/` directory contains data redistributed from the official POP909 dataset (Copyright (c) 2020 Music X Lab).

If you use the POP909 dataset, please cite:

```bibtex
@inproceedings{pop909-ismir2020,
    author = {Ziyu Wang* and Ke Chen* and Junyan Jiang and Yiyi Zhang and Maoran Xu and Shuqi Dai and Guxian Bin and Gus Xia},
    title = {POP909: A Pop-song Dataset for Music Arrangement Generation},
    booktitle = {Proceedings of 21st International Conference on Music Information Retrieval, {ISMIR}},
    year = {2020}
}
```
