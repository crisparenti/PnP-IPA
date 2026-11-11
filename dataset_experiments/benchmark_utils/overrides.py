# Run-time overrides of the solver hyperparameters (grid searches, sensitivity).
# Each solver exposes some config entries as benchopt parameters whose default
# None means "use the config table", e.g.  -s "PnP-IPA[lamb=[100,300],sigma_factor=3]"
from benchopt.stopping_criterion import SufficientProgressCriterion


def resolve_params(defaults, solver, keys):
    """Config hyperparameters with the non-None overrides of `solver` applied."""
    params = dict(defaults)
    for key in keys:
        value = getattr(solver, key, None)
        if value is not None:
            params[key] = value
    return params


class OverridableSolverMixin:
    """Solver name with only the active overrides (e.g. "PnP-IPA" by default).

    Each solver stops on its own tolerance: benchopt's default criterion, which
    stops after 3 evaluations without progress, is disabled. It must be set on
    the solver, not on the objective.
    """
    stopping_criterion = SufficientProgressCriterion(strategy="callback", patience=10**9)  # stopping criterion is disabled, solver must stop on its own tolerance

    def __repr__(self):
        active = {k: v for k, v in self._parameters.items() if v is not None}
        if not active:
            return self.name
        return f"{self.name}[{','.join(f'{k}={active[k]}' for k in sorted(active))}]"
