from qldpc.codes import BBCode
from sympy import symbols

from qec.registry import register


@register
def BBCode_18_4_4():
    """BBCode_[[18, 4, 4]] — Tsinghua Dongling Deng; l=3, m=3"""
    x, y = symbols("x y")
    n = 3
    m = 3
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    qecc = BBCode(orders=(n, m), poly_a=poly_a, poly_b=poly_b)

    return qecc


@register
def BBCode_36_4_6():
    """BBCode_[[36, 4, 6]] — Tsinghua Dongling Deng; l=6, m=3"""
    x, y = symbols("x y")
    n, m = 6, 3
    poly_a = x + 1 + y
    poly_b = x**2 + y**2 + y**3
    return BBCode(orders=(n, m), poly_a=poly_a, poly_b=poly_b)
