"""The forward model: the mechanism compiler, the three INTEGRATORS (fixed-step damped Newton, the axially-dispersed bed's Strang split, and the error-controlled Kvaerno5 bed), gas thermochemistry and the closure algebra, forcing, and the artifact-to-Run bridge. A LIBRARY -- it mints nothing and it returns trajectories, never constants. The integrators share operators on purpose (`adaptive` takes `axial.transport_matrix` verbatim so the two beds are one discretisation), so they are one package and the integrator CHOICE is a hashed parameter of the tools above. The collocation transcription is NOT here: it returns constants, which makes it an estimation method, and it lives with the fitter."""

#: Contract version of this tool/library: bumped only when the invocable
#: surface changes. Output changes are carried by the source digest that the
#: SDK derives automatically; nobody bumps this for a bug fix.
__version__ = "0.3.0"
