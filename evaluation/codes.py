"""
registry for QECC factories.
"""

from numpy import array
from qldpc import codes
from qldpc.codes import CSSCode, HGPCode, RepetitionCode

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
def Shor():
    # Shor code [[9,1,3]]
    Hx = array([[1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 1, 1, 1]])
    Hz = array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 1],
        ]
    )
    return codes.CSSCode(code_x=Hx, code_z=Hz)


for d in [3, 5, 7, 9, 11, 13, 15, 17, 19]:
    REGISTRY[f"SurfaceCode_{d}"] = lambda d=d: codes.SurfaceCode(d, d)
    
    # hypergraph product code
    REGISTRY[f"HGP_{d}"] = lambda d=d: HGPCode(RepetitionCode(d), RepetitionCode(d))


@register
def color_3d() -> CSSCode:
    # 3D color code [[8,3,2]]
    H_x = array([[1, 1, 1, 1, 1, 1, 1, 1]])
    H_z = array(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 1, 1, 0, 0],
            [1, 0, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ]
    )
    return codes.CSSCode(code_x=H_x, code_z=H_z)

@register
def C4Code():
    # C4 Code [[4,2,2]]
    return codes.C4Code()


@register
def C6Code():
    # C6 Code [[6,2,2]]
    return codes.C6Code()
