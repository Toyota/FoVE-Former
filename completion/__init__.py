# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""EXPERIMENTAL generative completion for FoVE-Former outputs.

Not part of the paper pipeline and not used for any number reported in the paper. The package re-renders the warped
target pixels (dense backward re-sampling) and completes the expanded region with FLUX.2 (see ``scripts/generative_fill.py
--mode generative`` and the "Experimental" section of the README). Everything except ``flux2`` and ``vlm`` runs on the
CPU with NumPy / OpenCV / SciPy only.
"""
