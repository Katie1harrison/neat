import numpy as np
from qldpc.codes import ClassicalCode, HGPCode

from qec.registry import register


@register
def HGPCode_52_4_4():
    """HGPCode_[[52, 4, 4]] — High-rate QLDPC for long-range neutral atoms."""
    # h_x = 1 + x + x**2 (implicit via circulant structure if used)
    M = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=int,
    )
    C = ClassicalCode(matrix=M)
    return HGPCode(C, C)


@register
def HGPCode_65_9_4():
    """HGPCode_[[65, 9, 4]] — High-rate QLDPC for long-range neutral atoms."""
    # h_x = 1 + x + x**3 (implicit via circulant structure if used)
    M = np.array(
        [
            [1, 1, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 1, 0],
            [0, 0, 0, 1, 1, 0, 1],
        ],
        dtype=int,
    )
    C = ClassicalCode(matrix=M)
    return HGPCode(C, C)
