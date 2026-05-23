# Standalone check for symmetric mixed MPEs in the 2-player PD-style example
import numpy as np

# parameters (same as in the notebook)
gamma = 0.9
R, S, T, Pp = 3, 0, 5, 1

# transition matrix function copied from the notebook
def Pbar_numeric(a,b):
    return np.array([
        [a, (1-a)/2, (1-a)/2, 0],
        [a/2, (b + 1 - a)/2, 0, (1-b)/2],
        [a/2, 0, (b + 1 - a)/2, (1-b)/2],
        [0, b/2, b/2, 1-b]
    ])


def compute_deltas(a, b, gamma=gamma):
    P = Pbar_numeric(a, b)
    r = np.array([R, S, T, Pp])
    V = np.linalg.solve(np.eye(4) - gamma * P, r)
    Delta_C = V[0] - V[2]
    Delta_N = V[1] - V[3]
    return Delta_C, Delta_N, V

# Check pure symmetric candidates
pure_candidates = [(0,0), (0,1), (1,0), (1,1)]
print('Pure symmetric candidate checks:')
for a0, b0 in pure_candidates:
    dC, dN, V = compute_deltas(a0, b0)
    br_a = (1 if dC > 1e-12 else (0 if dC < -1e-12 else None))
    br_b = (1 if dN > 1e-12 else (0 if dN < -1e-12 else None))
    consistent = (br_a is None or br_a == a0) and (br_b is None or br_b == b0)
    print(f'  (a,b)={(a0,b0)} -> Delta_C={dC:.6g}, Delta_N={dN:.6g}, BR_a={br_a}, BR_b={br_b}, consistent={consistent}')

# Grid search for interior mixed symmetric solutions
N = 201
tol = 1e-6
mixed_solutions = []
for ia in range(N):
    a = ia / (N - 1)
    for ib in range(N):
        b = ib / (N - 1)
        dC, dN, V = compute_deltas(a, b)
        if abs(dC) < tol and abs(dN) < tol:
            mixed_solutions.append((a, b, dC, dN))

if mixed_solutions:
    print('\nFound symmetric mixed-solution candidates (approx):')
    for a,b,dC,dN in mixed_solutions:
        print(f'  a={a:.4f}, b={b:.4f}, Delta_C={dC:.3e}, Delta_N={dN:.3e}')
else:
    print('\nNo interior symmetric mixed solutions found on a {0}x{0} grid with tol={1}'.format(N, tol))

# Look for near-indifference points if none exact
if not mixed_solutions:
    near = []
    tol2 = 1e-3
    for ia in range(N):
        a = ia / (N - 1)
        for ib in range(N):
            b = ib / (N - 1)
            dC, dN, _ = compute_deltas(a, b)
            if abs(dC) < tol2 and abs(dN) < tol2:
                near.append((a,b,dC,dN))
    if near:
        print('\nNear-indifference points (|Delta| < {0}):'.format(tol2))
        for a,b,dC,dN in near[:20]:
            print(f'  a={a:.4f}, b={b:.4f}, Delta_C={dC:.3e}, Delta_N={dN:.3e}')
    else:
        print('\nNo near-indifference points found (tol2={0})'.format(tol2))

print('\nCONCLUSION:')
if mixed_solutions:
    print(f'  Found {len(mixed_solutions)} symmetric mixed-solution candidate(s) on the grid.')
else:
    print('  No symmetric mixed MPE found on the scanned grid; see pure strategy checks above.')
