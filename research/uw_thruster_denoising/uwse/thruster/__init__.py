"""Thruster-noise study (docs/2026-12-10-thruster-denoising-design.md): data preparation.

Modules
-------
layout  source sentence/chirp layout and the train/test split
align   per-block chirp alignment, clock drift and 16 kHz sentence cuts

Torch-free: nothing here may import torch or uwse.train.
"""
