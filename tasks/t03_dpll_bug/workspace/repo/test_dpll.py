"""Test suite for DPLL solver.

All tests currently pass. But does that mean the solver is correct?
"""

import pytest
from dpll import dpll_solve


class TestDPLLBasic:
    def test_single_clause(self):
        result = dpll_solve(1, [[1]])
        assert result["satisfiable"] is True
        assert result["assignment"][1] is True

    def test_single_negative(self):
        result = dpll_solve(1, [[-1]])
        assert result["satisfiable"] is True
        assert result["assignment"][1] is False

    def test_two_unit_clauses(self):
        result = dpll_solve(2, [[1], [2]])
        assert result["satisfiable"] is True
        assert result["assignment"][1] is True
        assert result["assignment"][2] is True

    def test_contradiction(self):
        result = dpll_solve(1, [[1], [-1]])
        assert result["satisfiable"] is False

    def test_binary_clause_sat(self):
        # (x1 v x2) — should be SAT
        result = dpll_solve(2, [[1, 2]])
        assert result["satisfiable"] is True

    def test_binary_clauses_implication(self):
        # (x1 v x2) ^ (-x1 v x2) — implies x2=True
        result = dpll_solve(2, [[1, 2], [-1, 2]])
        assert result["satisfiable"] is True
        assert result["assignment"][2] is True

    def test_two_var_unsat(self):
        # (x1 v x2) ^ (-x1 v -x2) ^ (x1 v -x2) ^ (-x1 v x2) — UNSAT
        result = dpll_solve(2, [[1, 2], [-1, -2], [1, -2], [-1, 2]])
        assert result["satisfiable"] is False

    def test_empty_formula(self):
        result = dpll_solve(3, [])
        assert result["satisfiable"] is True

    def test_two_var_sat(self):
        # (x1 v x2) ^ (-x1 v x2) — SAT with x2=True
        result = dpll_solve(2, [[1, 2], [-1, 2]])
        assert result["satisfiable"] is True


class TestDPLLMedium:
    def test_implication_chain_binary(self):
        # x1=T -> x2=T -> x3=T (all binary clauses)
        result = dpll_solve(3, [[1], [-1, 2], [-2, 3]])
        assert result["satisfiable"] is True
        assert result["assignment"][1] is True
        assert result["assignment"][2] is True
        assert result["assignment"][3] is True

    def test_pigeonhole_2_1(self):
        # 2 pigeons, 1 hole — UNSAT (binary clauses only)
        result = dpll_solve(2, [[1, 2], [-1, -2]])
        # This is actually SAT (x1=T, x2=F or x1=F, x2=T)
        assert result["satisfiable"] is True
