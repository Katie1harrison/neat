"""
an extension for cp_model, which support for lex leq
"""

from ortools.sat.python import cp_model


def add_lex_leq(
    model: cp_model,
    lhs: list[cp_model.IntVar],
    rhs: list[cp_model.IntVar],
    name="lex",
):
    """
    This function enforces lexicographic ordering:

    (lhs[0], lhs[1], ..., lhs[n-1]) <=_lex (rhs[0], rhs[1], ..., rhs[n-1])

    Definition:
    A vector lhs is lexicographically less than or equal to rhs if
    either they are identical, or at the first index k where they differ,
    we have lhs[k] < rhs[k].

    Encoding idea:
    - Introduce Boolean variables prefix[i] meaning:
            "all entries lhs[:i] and rhs[:i] are equal"
        By definition, prefix[0] is always True.
    - For each position i:
            If prefix[i] is True, then enforce lhs[i] <= rhs[i].
    - Define eq_i to represent whether lhs[i] == rhs[i].
        Use eq_i together with prefix[i] to define prefix[i+1]:
            prefix[i+1] is True iff prefix[i] is True and eq_i is True.
    - As a result, the constraint correctly propagates the
        lexicographic ordering condition across all positions.

    Return value:
    The function returns prefix[n], which is True if and only if
    the two vectors are completely equal.

    """
    assert len(lhs) == len(rhs)
    n = len(lhs)

    prefix = [
        model.NewBoolVar(f"{name}_pref_{i}") for i in range(n + 1)
    ]
    model.Add(prefix[0] == 1)

    for i in range(n):
        # If all previous components equal, current must satisfy <=
        model.Add(lhs[i] <= rhs[i]).OnlyEnforceIf(prefix[i])

        # eq_i  <->  (lhs[i] == rhs[i])
        eq_i = model.NewBoolVar(f"{name}_eq_{i}")
        model.Add(lhs[i] == rhs[i]).OnlyEnforceIf(eq_i)
        model.Add(lhs[i] != rhs[i]).OnlyEnforceIf(eq_i.Not())

        # prefix[i+1] <-> prefix[i] & eq_i
        # (1) prefix[i+1] => prefix[i] and eq_i
        model.AddImplication(prefix[i + 1], prefix[i])
        model.AddImplication(prefix[i + 1], eq_i)
        # (2) (prefix[i] & eq_i) => prefix[i+1]
        model.AddBoolOr([prefix[i + 1], prefix[i].Not(), eq_i.Not()])

    return prefix[-1]  # true iff the two vectors are completely equal
