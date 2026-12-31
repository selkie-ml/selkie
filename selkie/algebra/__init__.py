"""Formal IR algebras for Selkie (pure CPU, zero SDK imports, zero chip names).

This package root intentionally stays empty so submodule layering remains exact:
- L1: ``selkie.algebra.fidelity`` (fidelity-indexed stochastic execution algebra)
- L2: ``selkie.algebra.resource_fabric`` (unified resource-residency-coherence fabric)
- L3: ``selkie.algebra.timeline`` (partial-order multi-lane timeline & synthesis)
- L3: ``selkie.algebra.verify`` (joint static safety & soundness verifier)
"""
