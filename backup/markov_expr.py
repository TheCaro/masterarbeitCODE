"""Symbolic computation utilities for the Markov setting from calc_invers.ipynb.

This module provides functions to:
- Build the transition matrix P(beta-independent) given symbols (or numeric values)
- Form M = I - beta*P
- Compute (e1 - e4)^T (I - beta P)^{-1} u efficiently via transposed solve
- Extract and simplify coefficients of the u vector

All functions work with sympy Symbols or numeric values (where symbolic operations degrade to numeric ones).
"""
from __future__ import annotations
import sympy as sp
from typing import List, Dict, Tuple

# Define default symbols (exported for convenience)
beta, pcc, pcn, pnn = sp.symbols('beta pcc pcn pnn', positive=True, real=True)

# Build u symbol vector
u_symbols = sp.symbols('u0:8')


def build_transition_matrix(pcc_=pcc, pcn_=pcn, pnn_=pnn) -> sp.Matrix:
    """Return the 8x8 transition matrix P (not assuming row-stochasticity unless parameters enforce it)."""
    return sp.Rational(1, 3) * sp.Matrix([
        [3*pcc_,     1-pcc_,         1-pcc_,         1-pcc_,         0,            0,            0,            0],
        [pcn_,   2*pcn_+1-pcc_,       0,             0,         1-pcn_,        1-pcn_,           0,            0],
        [pcn_,         0,       2*pcn_+1-pcc_,       0,         1-pcn_,           0,        1-pcn_,           0],
        [pcn_,         0,            0,       2*pcn_+1-pcc_,      0,         1-pcn_,        1-pcn_,           0],
        [0,         pcn_,          pcn_,            0,     pnn_+2*(1-pcn_),      0,            0,        1-pnn_],
        [0,         pcn_,            0,          pcn_,         0,       pnn_+2*(1-pcn_),      0,        1-pnn_],
        [0,           0,          pcn_,          pcn_,         0,            0,       pnn_+2*(1-pcn_),   1-pnn_],
        [0,           0,            0,            0,         0,           pnn_,         pnn_,     pnn_+3*(1-pnn_)],
    ])


def compute_expression(beta_=beta, pcc_=pcc, pcn_=pcn, pnn_=pnn, u: Tuple = u_symbols, simplify_level: str = "basic") -> sp.Expr:
    """Compute (e1 - e4)^T (I - beta P)^{-1} u using a transposed linear solve.

    Parameters
    ----------
    beta_, pcc_, pcn_, pnn_ : sympy Symbol or numeric
        Model parameters.
    u : tuple of length 8
        Symbols or numeric placeholders for the payoff / continuation vector.
    simplify_level : {'none','basic','factor','full'}
        Control how aggressively to simplify (to avoid huge runtimes). 'basic' does light cancellations;
        'factor' additionally factors; 'full' calls sp.simplify (can be expensive).

    Returns
    -------
    sympy Expr
        Linear combination in the entries of u.
    """
    P = build_transition_matrix(pcc_, pcn_, pnn_)
    I = sp.eye(8)
    M = I - beta_ * P
    e1 = sp.Matrix([1,0,0,0,0,0,0,0])
    e4 = sp.Matrix([0,0,0,1,0,0,0,0])
    rhs = e1 - e4
    # Solve transposed system: M.T * y = rhs
    y = M.T.LUsolve(rhs)
    u_vec = sp.Matrix(u)
    expr = (y.T * u_vec)[0]
    if simplify_level == "none":
        return expr
    if simplify_level == "basic":
        # Light structural simplification: expand denominators minimally
        return sp.simplify(expr, rational=False)
    if simplify_level == "factor":
        return sp.factor(sp.simplify(expr, rational=False))
    # 'full'
    return sp.simplify(expr)


def coefficients(expr: sp.Expr, u: Tuple = u_symbols) -> List[sp.Expr]:
    """Return list of coefficients of u_i in expr."""
    return [sp.simplify(expr.coeff(ui)) for ui in u]


def factor_linear(expr: sp.Expr, u: Tuple = u_symbols) -> Dict[str, object]:
    """Produce a structured simplification of expr as linear form in u.

    Returns a dict containing:
    - 'common_factor': gcd of coefficients (if any)
    - 'reduced_coefficients': list of coeff/common_factor
    - 'reconstructed': common_factor * sum(reduced_coefficients[i]*u_i)
    - 'factored': factored version of reconstructed
    """
    coeffs = coefficients(expr, u)
    nonzero = [c for c in coeffs if c != 0]
    if nonzero:
        # Use gcd_list carefully; if coefficients are not polynomial in parameters, fallback
        try:
            common = sp.gcd_list(nonzero)
        except Exception:
            common = 1
    else:
        common = 1
    reduced = [sp.simplify(c/common) for c in coeffs]
    reconstructed = common * sum(reduced[i]*u[i] for i in range(len(u)))
    factored = sp.factor(reconstructed)
    return {
        'common_factor': sp.simplify(common),
        'reduced_coefficients': reduced,
        'reconstructed': sp.simplify(reconstructed),
        'factored': factored,
    }


def inequality(expr: sp.Expr) -> sp.Rel:
    """Return strict inequality expr > 0 as a SymPy relational."""
    return sp.StrictGreaterThan(expr, 0)


def demo():
    """Small demonstration with symbolic output and partial substitution."""
    expr = compute_expression(simplify_level="basic")
    # Only extract coefficients without deep factoring to keep runtime manageable
    coeffs = coefficients(expr)
    print("Koeffizienten (u_i):")
    for i, c in enumerate(coeffs):
        print(f"u{i}: {c}")
    print("\nUngleichung (ohne Faktorisierung):")
    sp.pprint(inequality(expr), use_unicode=True)

    # Example numeric substitution (rational values) for a quick check
    subs_vals = {beta: sp.Rational(9,10), pcc: sp.Rational(3,5), pcn: sp.Rational(2,5), pnn: sp.Rational(4,5)}
    print("\nMit Beispiel-Substitution:")
    sp.pprint(expr.subs(subs_vals), use_unicode=True)


if __name__ == "__main__":
    demo()
