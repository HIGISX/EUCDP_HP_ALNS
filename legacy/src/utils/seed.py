#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Random seed utilities."""

import random

import numpy as np


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)

