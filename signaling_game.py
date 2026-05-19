#!/usr/bin/env python3
"""
Spence Education Signaling Game — Bayesian Open Game (Python)

Mirrors the Haskell open-games DSL structure:
  - Dist[A]          : probability monad  (= Distribution in Haskell)
  - Dist.certainly   : Dirac delta        (= certainly)
  - Dist.uniform     : uniform draw       (= uniform)
  - worker_strat     : Kleisli arrow WorkerType  -> Dist[Education]
  - employer_strat   : Kleisli arrow Education   -> Dist[Wage]
  - bayes_update     : Bayesian belief update (PBE consistency)
  - SignalingGame    : the composed open game

Information structure:
  Worker   observes  own type (private information)
  Employer observes  education ONLY  (type is unobservable)
"""

from __future__ import annotations
from typing import Dict, List, Callable, Tuple, TypeVar
from enum import Enum
import itertools

# ─────────────────────────────────────────────────────────────
# 1. Domain types
# ─────────────────────────────────────────────────────────────

class WorkerType(Enum):
    HighType = "HighType"
    LowType  = "LowType"

class Education(Enum):
    NoEd    = "NoEd"
    College = "College"

class Wage(Enum):
    LowWage  = "LowWage"
    HighWage = "HighWage"

# ─────────────────────────────────────────────────────────────
# 2. Probability monad  Dist[A]
# ─────────────────────────────────────────────────────────────

class Dist:
    """Discrete probability distribution — the probability monad."""

    def __init__(self, weights: Dict):
        total = sum(weights.values())
        assert total > 0, "weights must sum to a positive number"
        self._p: Dict = {k: v / total for k, v in weights.items() if v > 0}

    @classmethod
    def certainly(cls, value) -> "Dist":
        """Dirac delta — `certainly` in Haskell."""
        return cls({value: 1})

    @classmethod
    def uniform(cls, values: List) -> "Dist":
        """Uniform distribution — `uniform` in Haskell."""
        return cls({v: 1 for v in values})

    def bind(self, f: Callable) -> "Dist":
        """Monadic bind  (>>=)."""
        result: Dict = {}
        for x, px in self._p.items():
            for y, py in f(x)._p.items():
                result[y] = result.get(y, 0.0) + px * py
        return Dist(result)

    def expected(self, f: Callable) -> float:
        """E_x[f(x)]"""
        return sum(p * f(x) for x, p in self._p.items())

    def prob(self, x) -> float:
        return self._p.get(x, 0.0)

    def __repr__(self) -> str:
        items = sorted(self._p.items(), key=lambda kv: str(kv[0]))
        parts = [f"{k.value if hasattr(k, 'value') else k}: {v:.4f}" for k, v in items]
        return "{" + ", ".join(parts) + "}"

# ─────────────────────────────────────────────────────────────
# 3. Payoff functions
# ─────────────────────────────────────────────────────────────

def education_cost(t: WorkerType, e: Education) -> float:
    if e == Education.NoEd:
        return 0.0
    return 1.0 if t == WorkerType.HighType else 3.0

def wage_value(w: Wage) -> float:
    return 4.0 if w == Wage.HighWage else 1.0

def worker_payoff(t: WorkerType, e: Education, w: Wage) -> float:
    return wage_value(w) - education_cost(t, e)

def employer_payoff(t: WorkerType, w: Wage) -> float:
    table = {
        (WorkerType.HighType, Wage.HighWage):  2.0,
        (WorkerType.HighType, Wage.LowWage):   0.0,
        (WorkerType.LowType,  Wage.HighWage): -2.0,
        (WorkerType.LowType,  Wage.LowWage):   1.0,
    }
    return table[(t, w)]

# ─────────────────────────────────────────────────────────────
# 4. Strategy types  (Kleisli arrows)
#
#   WorkerStrategy   ≅  WorkerType -> Dist[Education]
#   EmployerStrategy ≅  Education  -> Dist[Wage]
#
#   Pure strategies are built with Dist.certainly
#   (= `certainly` in the Haskell separatingStrategy)
# ─────────────────────────────────────────────────────────────

WorkerStrategy   = Dict[WorkerType, Dist]
EmployerStrategy = Dict[Education,  Dist]


def worker_strat(f: Callable[[WorkerType], Education]) -> WorkerStrategy:
    return {t: Dist.certainly(f(t)) for t in WorkerType}


def employer_strat(f: Callable[[Education], Wage]) -> EmployerStrategy:
    return {e: Dist.certainly(f(e)) for e in Education}

# ─────────────────────────────────────────────────────────────
# 5. Bayesian belief update
#
#   μ(t | e) = σ_W(e | t) · P(t)  /  Σ_{t'} σ_W(e | t') · P(t')
#
#   Off-path (denominator = 0): return prior
#   This is the Bayes consistency requirement of a PBE.
# ─────────────────────────────────────────────────────────────

def bayes_update(prior: Dist, ws: WorkerStrategy, e: Education) -> Dist:
    unnorm = {t: prior.prob(t) * ws[t].prob(e) for t in WorkerType}
    total  = sum(unnorm.values())
    return Dist(unnorm) if total > 0 else prior

# ─────────────────────────────────────────────────────────────
# 6. The Open Game
#
#   Composition:
#     nature               -- draws WorkerType from prior
#       |> worker node     -- observes own type, chooses Education
#       |> employer node   -- observes Education ONLY, chooses Wage
#
#   This matches the opengame DSL block in signalingGame:
#     operation : nature (uniform [HighType, LowType])
#     operation : dependentDecision "Worker" (const [NoEd, College])
#     operation : dependentDecision "Employer" (const [LowWage, HighWage])
# ─────────────────────────────────────────────────────────────

class SignalingGame:
    def __init__(self, prior: Dist):
        self.prior = prior

    # ── 6a. Simulate the game ──────────────────────────────

    def play(self, ws: WorkerStrategy, es: EmployerStrategy) -> Dict:
        """Compute expected payoffs under a strategy profile."""
        worker_ev:   Dict[WorkerType, float] = {t: 0.0 for t in WorkerType}
        employer_ev: Dict[Education,  float] = {e: 0.0 for e in Education}

        for t in WorkerType:
            pt = self.prior.prob(t)
            for e in Education:
                pe = ws[t].prob(e)
                if pe == 0:
                    continue
                for w in Wage:
                    pw = es[e].prob(w)
                    if pw == 0:
                        continue
                    worker_ev[t]   += pe * pw * worker_payoff(t, e, w)
                    employer_ev[e] += pt * pe * pw * employer_payoff(t, w)

        return {"worker": worker_ev, "employer": employer_ev}

    # ── 6b. Best-response functions ─────────────────────────

    def worker_best_response(self, es: EmployerStrategy) -> WorkerStrategy:
        """
        Worker observes own type — no belief update needed.
        BR_t = argmax_e  Σ_w σ_E(w|e) · worker_payoff(t, e, w)
        """
        br: WorkerStrategy = {}
        for t in WorkerType:
            best_e, best_v = None, float("-inf")
            for e in Education:
                v = sum(es[e].prob(w) * worker_payoff(t, e, w) for w in Wage)
                if v > best_v:
                    best_v, best_e = v, e
            br[t] = Dist.certainly(best_e)
        return br

    def employer_best_response(self, ws: WorkerStrategy) -> EmployerStrategy:
        """
        Employer observes education only — Bayesian update required.
        BR_e = argmax_w  E_{μ(·|e)}[employer_payoff(t, w)]
        """
        br: EmployerStrategy = {}
        for e in Education:
            mu = bayes_update(self.prior, ws, e)
            best_w, best_v = None, float("-inf")
            for w in Wage:
                v = mu.expected(lambda t, _w=w: employer_payoff(t, _w))
                if v > best_v:
                    best_v, best_w = v, w
            br[e] = Dist.certainly(best_w)
        return br

    # ── 6c. Perfect Bayesian Equilibrium check ──────────────

    def check_pbe(
        self,
        ws: WorkerStrategy,
        es: EmployerStrategy,
        tol: float = 1e-9,
    ) -> Tuple[bool, List[str]]:
        """
        PBE conditions:
          1. Worker sequential rationality  (for each type)
          2. Employer sequential rationality given Bayesian beliefs
             (beliefs are Bayes-consistent on the equilibrium path;
              off-path beliefs default to prior)
        """
        issues: List[str] = []

        # Worker: check each type's strategy is a best response
        for t in WorkerType:
            cur = sum(
                ws[t].prob(e) * sum(es[e].prob(w) * worker_payoff(t, e, w) for w in Wage)
                for e in Education
            )
            for e_dev in Education:
                v_dev = sum(es[e_dev].prob(w) * worker_payoff(t, e_dev, w) for w in Wage)
                if v_dev > cur + tol:
                    issues.append(
                        f"Worker({t.value}) profitable deviation to {e_dev.value}: "
                        f"{v_dev:.4f} > {cur:.4f}"
                    )

        # Employer: check each education level is handled optimally under beliefs
        for e in Education:
            mu  = bayes_update(self.prior, ws, e)
            cur = mu.expected(
                lambda t, _e=e: sum(es[_e].prob(w) * employer_payoff(t, w) for w in Wage)
            )
            for w_dev in Wage:
                v_dev = mu.expected(lambda t, _w=w_dev: employer_payoff(t, _w))
                if v_dev > cur + tol:
                    issues.append(
                        f"Employer(edu={e.value}, beliefs={mu}) profitable deviation to "
                        f"{w_dev.value}: {v_dev:.4f} > {cur:.4f}"
                    )

        return len(issues) == 0, issues

    # ── 6d. Enumerate all pure-strategy PBEs ────────────────

    def enumerate_pure_pbe(self) -> List[Tuple[WorkerStrategy, EmployerStrategy]]:
        worker_types = list(WorkerType)
        edu_levels   = list(Education)
        equilibria   = []

        for wc in itertools.product(Education, repeat=len(worker_types)):
            ws = {worker_types[i]: Dist.certainly(wc[i]) for i in range(len(worker_types))}
            for ec in itertools.product(Wage, repeat=len(edu_levels)):
                es = {edu_levels[i]: Dist.certainly(ec[i]) for i in range(len(edu_levels))}
                ok, _ = self.check_pbe(ws, es)
                if ok:
                    equilibria.append((ws, es))

        return equilibria

# ─────────────────────────────────────────────────────────────
# 7. Pretty printing helpers
# ─────────────────────────────────────────────────────────────

def _val(d: Dist):
    return list(d._p.keys())[0].value

def fmt_ws(ws: WorkerStrategy) -> str:
    return ", ".join(f"{t.value}→{_val(ws[t])}" for t in WorkerType)

def fmt_es(es: EmployerStrategy) -> str:
    return ", ".join(f"{e.value}→{_val(es[e])}" for e in Education)


def run_check(
    game: SignalingGame,
    name: str,
    ws: WorkerStrategy,
    es: EmployerStrategy,
) -> None:
    bar = "─" * 64
    print(f"\n{bar}")
    print(f"  {name}")
    print(bar)

    print("  Worker strategy  (Kleisli: WorkerType → Dist[Education]):")
    for t in WorkerType:
        print(f"    {t.value:10s}  →  {ws[t]}")

    print("  Employer strategy  (Kleisli: Education → Dist[Wage]):")
    for e in Education:
        print(f"    {e.value:10s}  →  {es[e]}")

    result = game.play(ws, es)
    print("\n  Expected payoffs:")
    for t in WorkerType:
        print(f"    Worker({t.value}):           {result['worker'][t]:.4f}")
    for e in Education:
        print(f"    Employer(obs {e.value}):  {result['employer'][e]:.4f}")

    print("\n  Bayesian beliefs  μ(type | education):")
    for e in Education:
        mu      = bayes_update(game.prior, ws, e)
        on_path = any(ws[t].prob(e) > 0 for t in WorkerType)
        note    = "" if on_path else "  ← off-path (prior used)"
        print(f"    μ(· | {e.value:8s})  =  {mu}{note}")

    ok, issues = game.check_pbe(ws, es)
    print()
    if ok:
        print("  ✓  Perfect Bayesian Equilibrium")
    else:
        print("  ✗  NOT a PBE:")
        for iss in issues:
            print(f"       {iss}")

# ─────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("═" * 64)
    print("  Spence Education Signaling Game")
    print("  Bayesian Open Game — Python Implementation")
    print("═" * 64)

    prior = Dist.uniform([WorkerType.HighType, WorkerType.LowType])
    game  = SignalingGame(prior)

    print(f"\n  Prior:  {prior}")
    print("""
  Payoffs:
    worker_payoff(t, e, w) = wage_value(w) - education_cost(t, e)
      education_cost(HighType, College) = 1
      education_cost(LowType,  College) = 3
      education_cost(*,        NoEd)    = 0
      wage_value(HighWage) = 4,   wage_value(LowWage) = 1

    employer_payoff(t, w):
      (HighType, HighWage) =  2      (HighType, LowWage) =  0
      (LowType,  HighWage) = -2      (LowType,  LowWage) =  1""")

    # ── Separating equilibrium ────────────────────────────────
    # Haskell equivalent:
    #   separatingStrategy =
    #     Kleisli (\t -> certainly (if t == HighType then College else NoEd))
    #     ::- Kleisli (\e -> certainly (if e == College then HighWage else LowWage))
    #     ::- Nil
    sep_ws = worker_strat(
        lambda t: Education.College if t == WorkerType.HighType else Education.NoEd
    )
    sep_es = employer_strat(
        lambda e: Wage.HighWage if e == Education.College else Wage.LowWage
    )
    run_check(game, "Separating Equilibrium  (High→College, Low→NoEd)", sep_ws, sep_es)

    # ── Pooling: both choose NoEd ─────────────────────────────
    pool_ws = worker_strat(lambda t: Education.NoEd)
    pool_es = employer_strat(lambda e: Wage.LowWage)
    run_check(game, "Pooling  (both→NoEd, employer always→LowWage)", pool_ws, pool_es)

    # ── Pooling: both choose College (should fail) ────────────
    col_ws = worker_strat(lambda t: Education.College)
    col_es = employer_strat(lambda e: Wage.LowWage)
    run_check(game, "Pooling  (both→College, employer always→LowWage)", col_ws, col_es)

    # ── Enumerate all pure-strategy PBEs ─────────────────────
    print(f"\n{'═' * 64}")
    print("  Enumerating all pure-strategy Perfect Bayesian Equilibria")
    print(f"{'═' * 64}")

    equilibria = game.enumerate_pure_pbe()
    print(f"\n  Found {len(equilibria)} PBE(s):\n")
    for i, (ws, es) in enumerate(equilibria, 1):
        print(f"  [{i}]  Worker:   {{{fmt_ws(ws)}}}")
        print(f"        Employer: {{{fmt_es(es)}}}")
        print()
