from pathlib import Path
from qldpc.codes import CSSCode
import galois
import numpy as np
from sympy import Poly, SympifyError, symbols

REGISTRY = {}


def parse_polynomial(poly_str, field=2):
    """
    Parses a polynomial string and returns a list of coefficients starting
    from the constant term.

    Parameters:
    - poly_str (str): Polynomial expression as a string (e.g., "x^3 + x + 1").
    - field (int, optional): Size of the finite field (default is 2, i.e., GF(2)).

    Returns:
    - list of int: Coefficients from the constant term to the highest degree.
    """
    x = symbols("x")
    try:
        poly = Poly(
            poly_str, x, domain="ZZ"
        )  # Parse the polynomial with integer coefficients
    except SympifyError as e:
        raise ValueError(f"Invalid polynomial string: {poly_str}") from e

    coeff_dict = poly.as_dict()

    # Determine the highest degree using Poly.degree()
    highest_degree = poly.degree()

    # Initialize coefficients list with zeros
    coeffs = [0] * (highest_degree + 1)

    # Populate the coefficients list
    for exp_tuple, coeff in coeff_dict.items():
        # For univariate polynomials, exp_tuple is a single-element tuple
        if len(exp_tuple) != 1:
            raise ValueError("Only univariate polynomials are supported.")
        exp = exp_tuple[0]
        coeffs[exp] = coeff % field  # Ensure coefficients are within the field

    return coeffs


def create_circulant_matrix_from_string(poly_str, L=5, field=2):
    """
    Generates a circulant matrix from a given polynomial string.

    Parameters:
    - poly_str (str): Polynomial expression as a string (e.g., "x^3 + x + 1").
    - L (int, optional): Size of the circulant matrix (default is 5).
    - field (int, optional): Size of the finite field (default is 2, i.e., GF(2)).

    Returns:
    - numpy.ndarray: The generated circulant matrix with elements in GF(field).
    """

    # Parse the polynomial string to get coefficients
    coeffs = parse_polynomial(poly_str, field=field)
    # print(f"Parsed coefficients (constant term first): {coeffs}")

    GF = galois.GF(field)
    a = galois.Poly(coeffs[::-1], field=GF)
    # print(f"P(x) = {a}")

    # Reverse coefficients to start from the constant term
    a_coeffs_full = a.coeffs[::-1]  # Now from constant term to highest degree

    # If the number of coefficients is less than L, pad with zeros
    if len(a_coeffs_full) < L:
        a_coeffs_full = np.concatenate(
            (a_coeffs_full, np.zeros(L - len(a_coeffs_full), dtype=int))
        )
    else:
        a_coeffs_full = a_coeffs_full[:L]

    a_coeffs_full = GF(a_coeffs_full)
    first_row = a_coeffs_full

    A = GF.Zeros((L, L))
    for i in range(L):
        A[i] = np.roll(first_row, i)  # Circularly shift right by i positions

    return A


def parse_poly_pairs(path):
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            a_x, b_x = [p.strip() for p in line.split(",", 1)]
            yield a_x, b_x


def build_css_codes_and_params(path, L=5, field=2):
    results = []
    for a_x, b_x in parse_poly_pairs(path):
        A = create_circulant_matrix_from_string(a_x, L=L, field=field)
        B = create_circulant_matrix_from_string(b_x, L=L, field=field)

        Hx = np.hstack((A, B))
        Hz = np.hstack((B.T, A.T))

        code = CSSCode(Hx, Hz)
        n, k, d = code.get_code_params()
        results.append((a_x, b_x, (n, k, d)))
    return results


# Example usage:
codes = build_css_codes_and_params("len_5_weight_2.txt", L=5)
for a_x, b_x, (n, k, d) in codes:
    print(f"[[{n}, {k}, {d}]]  from  ({a_x}) , ({b_x})")
