"""
registry for QECC factories.
"""

import inspect
from pathlib import Path
from qldpc.codes import CSSCode
from qldpc import codes


REGISTRY = {}


def register(func):
    """Decorator to register a QECC factory by 'folder/func' key."""
    func_name = func.__name__

    key = f"{func_name}"
    REGISTRY[key] = func
    return func


@register
def SteaneCode() -> CSSCode:
    # Steane Code: [[7，1，3]]
    return codes.SteaneCode()


@register
def GBCode_18_2_5():
    """GBCode_[[18, 2, 5]]- L=9"""
    L = 9
    a_x = "x + 1"
    b_x = "x^8 + x^4"
    A = create_circulant_matrix_from_string(a_x, L=L, field=2)
    B = create_circulant_matrix_from_string(b_x, L=L, field=2)

    Hx = np.hstack((A, B))
    Hz = np.hstack((B.T, A.T))

    return CSSCode(Hx, Hz)


@register
def GBCode_5():
    L = 5
    a_x = "x^4 + x^2 + x + 1"
    b_x = "x^3 + x^2 + x + 1"
    A = create_circulant_matrix_from_string(a_x, L=L, field=2)
    B = create_circulant_matrix_from_string(b_x, L=L, field=2)

    Hx = np.hstack((A, B))
    Hz = np.hstack((B.T, A.T))

    return CSSCode(Hx, Hz)
