from qldpc.codes import BBCode
from sympy import symbols

REGISTRY = {}


def register(func):
    """Decorator to register a QECC factory by 'folder/func' key."""
    func_name = func.__name__

    key = f"{func_name}"
    REGISTRY[key] = func
    return func


@register
def BBCode_72_12_6():
    """BBCode_[[72, 12, 6]] — l=6, m=6"""
    x, y = symbols("x y")
    l, m = 6, 6
    poly_a = x**3 + y + y**2
    poly_b = y**3 + x + x**2
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_90_8_10():
    """BBCode_[[90, 8, 10]] — l=15, m=3"""
    x, y = symbols("x y")
    l, m = 15, 3
    poly_a = x**9 + y + y**2
    poly_b = 1 + x**2 + x**7
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_108_8_10():
    """BBCode_[[108, 8, 10]] — l=9, m=6"""
    x, y = symbols("x y")
    l, m = 9, 6
    poly_a = x**3 + y + y**2
    poly_b = y**3 + x + x**2
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_144_12_12():
    """BBCode_[[144, 12, 12]] — l=12, m=6"""
    x, y = symbols("x y")
    l, m = 12, 6
    poly_a = x**3 + y + y**2
    poly_b = y**3 + x + x**2
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_288_12_18():
    """BBCode_[[288, 12, 18]] — l=12, m=12"""
    x, y = symbols("x y")
    l, m = 12, 12
    poly_a = x**3 + y**2 + y**7
    poly_b = y**3 + x + x**2
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_360_12_le24():
    """BBCode_[[360, 12, <=24]] — l=30, m=6."""
    x, y = symbols("x y")
    l, m = 30, 6
    poly_a = x**9 + y + y**2
    poly_b = y**3 + x**25 + x**26
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)


@register
def BBCode_756_16_le34():
    """BBCode_[[756, 16, <=34]] — l=21, m=18."""
    x, y = symbols("x y")
    l, m = 21, 18
    poly_a = x**3 + y**10 + y**17
    poly_b = y**5 + x**3 + x**19
    return BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)
