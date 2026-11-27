"""SOAP adapters for Bilby-based observable fitting."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
import re
from typing import Callable, Mapping, Sequence

import numpy as np
import bilby as _bilby


_BILBY_LIKELIHOOD = _bilby.Likelihood
_OBSERVABLES = {"rv", "fwhm", "bis", "depth", "flux"}
_OUTPUT_ATTRIBUTES = {
    "rv": "rv",
    "fwhm": "ccf_fwhm",
    "bis": "ccf_bis",
    "depth": "ccf_depth",
    "flux": "flux",
}
_PATH_TOKEN = re.compile(r"([A-Za-z_]\w*)|\[(\d+)\]")


@dataclass
class ObservationSet:
    """Measurements sharing a time/phase coordinate and model configuration.

    Parameters
    ----------
    x : array-like
        Observation times or phases. SOAP's phase convention is used by
        SimulationModel; custom models can interpret this coordinate as needed.
    values : mapping
        One-dimensional observed arrays keyed by rv, fwhm, bis, depth, and/or flux.
    errors : mapping, optional
        Per-point standard deviations keyed by observable.
    covariances : mapping, optional
        Full covariance matrices keyed by observable. Supply either errors or
        covariance for each included observable.
    name : str, optional
        Human-readable dataset identifier.
    instrument : str, optional
        Instrument identifier passed to a SimulationModel factory.
    bandpass : object, optional
        User-supplied passband response or configuration.
    metadata : mapping, optional
        Additional model configuration passed to a SimulationModel factory.
    units : mapping, optional
        Target units for unit-bearing model outputs, keyed by observable.
    offsets, jitters : mapping, optional
        Maps observable names to Bilby parameter names for an additive offset
        or a non-negative extra uncertainty term.
    """

    x: np.ndarray
    values: Mapping[str, Sequence[float]]
    errors: Mapping[str, Sequence[float]] | None = None
    covariances: Mapping[str, Sequence[Sequence[float]]] | None = None
    name: str = "dataset"
    instrument: str | None = None
    bandpass: object | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
    units: Mapping[str, object] = field(default_factory=dict)
    offsets: Mapping[str, str] = field(default_factory=dict)
    jitters: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        x_values = self.x.value if hasattr(self.x, "value") else self.x
        x = np.asarray(x_values, dtype=float)
        if x.ndim != 1 or x.size == 0 or np.any(~np.isfinite(x)):
            raise ValueError("Observation coordinates must be a non-empty finite 1D array.")
        if not self.values:
            raise ValueError("At least one observable is required.")

        values = {}
        errors = dict(self.errors or {})
        covariances = dict(self.covariances or {})
        unknown = set(self.values) - _OBSERVABLES
        if unknown:
            raise ValueError(f"Unsupported observables: {sorted(unknown)}")

        for observable, data in self.values.items():
            array = np.asarray(data, dtype=float)
            if array.shape != x.shape or np.any(~np.isfinite(array)):
                raise ValueError(
                    f"{observable} values must be finite and match the coordinate shape."
                )
            values[observable] = array
            if observable in errors and observable in covariances:
                raise ValueError(
                    f"Supply errors or covariance for {observable}, not both."
                )
            if observable not in errors and observable not in covariances:
                raise ValueError(f"No errors or covariance supplied for {observable}.")
            if observable in errors:
                sigma = np.asarray(errors[observable], dtype=float)
                if (
                    sigma.shape != x.shape
                    or np.any(~np.isfinite(sigma))
                    or np.any(sigma <= 0)
                ):
                    raise ValueError(
                        f"{observable} errors must be positive and match the data."
                    )
                errors[observable] = sigma
            if observable in covariances:
                covariance = np.asarray(covariances[observable], dtype=float)
                if (
                    covariance.shape != (x.size, x.size)
                    or np.any(~np.isfinite(covariance))
                    or not np.allclose(
                        covariance, covariance.T, rtol=1e-10, atol=1e-12
                    )
                ):
                    raise ValueError(
                        f"{observable} covariance must be a finite symmetric n×n matrix."
                    )
                try:
                    np.linalg.cholesky(covariance)
                except np.linalg.LinAlgError as exc:
                    raise ValueError(
                        f"{observable} covariance must be positive definite."
                    ) from exc
                covariances[observable] = covariance

        for mapping_name, mapping in (("offsets", self.offsets), ("jitters", self.jitters)):
            if set(mapping) - set(values):
                raise ValueError(
                    f"{mapping_name} may only reference included observables."
                )

        self.x = x
        self.values = values
        self.errors = errors
        self.covariances = covariances
        self.metadata = dict(self.metadata)
        self.units = dict(self.units)
        self.offsets = dict(self.offsets)
        self.jitters = dict(self.jitters)


def _path_parts(path: str) -> list[str | int]:
    """Parse paths such as star.prot or active_regions[0].lon."""
    if not isinstance(path, str) or not path:
        raise ValueError("Parameter paths must be non-empty strings.")
    parts: list[str | int] = []
    position = 0
    for match in _PATH_TOKEN.finditer(path):
        if match.start() != position and path[position:match.start()] != ".":
            raise ValueError(f"Invalid parameter path: {path!r}")
        parts.append(
            match.group(1) if match.group(1) is not None else int(match.group(2))
        )
        position = match.end()
    if position != len(path) or not parts:
        raise ValueError(f"Invalid parameter path: {path!r}")
    return parts


def _set_path_value(obj, path: str, value: float):
    parts = _path_parts(path)
    current = obj
    for part in parts[:-1]:
        current = current[part] if isinstance(part, int) else getattr(current, part)
    final = parts[-1]
    old = current[final] if isinstance(final, int) else getattr(current, final)
    if isinstance(final, int):
        current[final] = value
    else:
        setattr(current, final, value)
    updated = current[final] if isinstance(final, int) else getattr(current, final)
    if hasattr(old, "unit") and not hasattr(updated, "unit"):
        if isinstance(final, int):
            current[final] = value * old.unit
        else:
            setattr(current, final, value * old.unit)


def _numeric_output(value, unit=None) -> np.ndarray:
    if unit is not None and hasattr(value, "to_value"):
        value = value.to_value(unit)
    elif hasattr(value, "value"):
        value = value.value
    return np.asarray(value, dtype=float)


def _ccf_depth(simulation) -> np.ndarray:
    """Derive continuum-relative CCF depth when SOAP output omits it."""
    if getattr(simulation, "_ccf_mode", False):
        profiles = np.asarray(simulation.pixel_tot, dtype=float)
        n_wings = max(1, int(np.ceil(0.1 * profiles.shape[1])))
        wings = np.concatenate((profiles[:, :n_wings], profiles[:, -n_wings:]), axis=1)
        continuum = np.median(wings, axis=1)
        return continuum - np.min(profiles, axis=1)

    correlations = np.asarray(simulation.ccf, dtype=float)
    n_wings = max(1, int(np.ceil(0.1 * correlations.shape[1])))
    wings = np.concatenate(
        (correlations[:, :n_wings], correlations[:, -n_wings:]), axis=1
    )
    continuum = np.median(wings, axis=1)
    peak = np.max(correlations, axis=1)
    return (peak - continuum) / continuum


class SimulationModel:
    """Adapt a SOAP simulation to Bilby's likelihood interface.

    Provide either a factory taking (parameters, dataset) or a baseline SOAP
    simulation to copy at each likelihood evaluation. With a baseline
    simulation, parameter_paths maps Bilby parameter names to SOAP attribute
    paths such as star.prot or active_regions[0].lon. Use a factory for
    parameters that change the instrument, spectrum, or passband setup.

    All requested observables in one ObservationSet are computed from a single
    SOAP calculate_signal call. SOAP currently returns ccf_depth=None, so this
    adapter derives a continuum-relative depth from the CCF profile. Requested
    values control SOAP's skip flags where available; BIS calculation also
    computes FWHM, and depth requires calculating the profile.
    """

    def __init__(
        self,
        simulation_factory: Callable[[Mapping[str, float], ObservationSet], object] | None = None,
        *,
        simulation=None,
        parameter_paths: Mapping[str, str] | None = None,
        template_factory: Callable[[Mapping[str, float], ObservationSet], object] | None = None,
        renormalize_rv: bool = False,
        calculate_kwargs: Mapping[str, object] | None = None,
    ):
        if (simulation_factory is None) == (simulation is None):
            raise ValueError("Provide exactly one of simulation_factory or simulation.")
        self.simulation_factory = simulation_factory
        if simulation is None:
            self._template_simulation = None
        else:
            # Exclude runtime fit state from the simulation copied per likelihood call.
            template = copy(simulation)
            if hasattr(template, "__dict__"):
                template.__dict__ = {
                    key: value
                    for key, value in simulation.__dict__.items()
                    if key not in {"data", "fit"}
                }
            self._template_simulation = deepcopy(template)
        self._template_quiet_profile_cached = False
        self.parameter_paths = dict(parameter_paths or {})
        self.template_factory = template_factory
        self.renormalize_rv = bool(renormalize_rv)
        self.calculate_kwargs = dict(calculate_kwargs or {})

    def __call__(self, parameters: Mapping[str, float], dataset: ObservationSet):
        reuse_quiet_star = (
            self.simulation_factory is None
            and self._quiet_star_is_static(parameters)
        )
        if self.simulation_factory is not None:
            simulation = self.simulation_factory(parameters, dataset)
        else:
            if dataset.bandpass is not None:
                raise ValueError(
                    "Datasets with a bandpass require simulation_factory to apply it."
                )
            if reuse_quiet_star:
                self._cache_static_quiet_star(dataset)
            simulation = deepcopy(self._template_simulation)
            paths = self.parameter_paths or {name: name for name in parameters}
            for parameter_name, path in paths.items():
                if parameter_name in parameters:
                    _set_path_value(simulation, path, parameters[parameter_name])

        requested = set(dataset.values)
        kwargs = {
            "skip_itot": reuse_quiet_star,
            "renormalize_rv": self.renormalize_rv,
        }
        kwargs.update(self.calculate_kwargs)
        # Let the observations control which SOAP diagnostics are calculated.
        kwargs.update(
            skip_itot=reuse_quiet_star,
            skip_rv=not any(name != "flux" for name in requested),
            skip_fwhm="fwhm" not in requested,
            skip_bis="bis" not in requested,
        )
        if "template" not in kwargs:
            if self.template_factory is not None:
                kwargs["template"] = self.template_factory(parameters, dataset)
            elif "template" in dataset.metadata:
                kwargs["template"] = dataset.metadata["template"]

        output = simulation.calculate_signal(dataset.x, **kwargs)
        predictions = {}
        for observable in dataset.values:
            value = getattr(output, _OUTPUT_ATTRIBUTES[observable], None)
            if observable == "depth" and value is None:
                value = _ccf_depth(simulation)
            if value is None:
                raise ValueError(
                    f"SOAP did not produce {observable!r} for dataset {dataset.name!r}."
                )
            predictions[observable] = _numeric_output(
                value, dataset.units.get(observable)
            )
        return predictions

    def _quiet_star_is_static(self, parameters):
        paths = self.parameter_paths or {name: name for name in parameters}
        static_roots = {"star", "pixel", "grid", "inst_reso"}
        return not any(
            path.split(".", 1)[0].split("[", 1)[0] in static_roots
            for path in paths.values()
        )

    def _cache_static_quiet_star(self, dataset):
        """Warm reusable SOAP quiet-star integration when fitted paths allow it.

        ``calculate_signal`` caches the quiet-star profile on the simulation.
        Since the likelihood evaluates a fresh simulation copy each time, keep
        that cache on the template so each copy can reuse it. A fit that varies
        stellar, pixel, or grid settings must calculate the profile for each
        parameter value instead.
        """
        template = self._template_simulation
        needs_profile = any(name != "flux" for name in dataset.values)
        cache_missing = not getattr(template, "itot_cached", False)
        profile_missing = needs_profile and not self._template_quiet_profile_cached
        if cache_missing or profile_missing:
            template.run_itot(
                skip_rv=not needs_profile,
                cache=True,
            )
            self._template_quiet_profile_cached = needs_profile


class SOAPLikelihood(_BILBY_LIKELIHOOD):
    """Bilby likelihood combining SOAP predictions with Gaussian observations.

    Parameters
    ----------
    model : callable
        Called as model(parameters, dataset). It may be a SimulationModel or
        any callable returning a mapping of observable names to predictions.
    datasets : sequence of ObservationSet
        Data sets contributing to the joint log likelihood.
    fixed_parameters : mapping, optional
        Fixed model and nuisance parameters. Free parameters and their priors
        belong in the Bilby PriorDict passed to run_sampler.

    Notes
    -----
    Observation errors are treated as known Gaussian standard deviations.
    Full covariance matrices are supported, with optional diagonal jitter
    variance. Dataset offsets and jitters name parameters supplied by Bilby or
    fixed_parameters.

    Example
    -------
    Define free parameters in a Bilby PriorDict, then choose the sampler in
    bilby.run_sampler::

        likelihood = SOAPLikelihood(model, [observations])
        priors = bilby.core.prior.PriorDict()
        priors["spot_lon"] = bilby.core.prior.Uniform(0, 360)
        result = bilby.run_sampler(
            likelihood, priors, sampler="emcee", nwalkers=40, nsteps=1000
        )
    """

    def __init__(
        self,
        model: Callable[[Mapping[str, float], ObservationSet], object],
        datasets: Sequence[ObservationSet],
        fixed_parameters: Mapping[str, float] | None = None,
    ):
        if not callable(model):
            raise TypeError("model must be callable.")
        if not datasets or any(not isinstance(item, ObservationSet) for item in datasets):
            raise ValueError("datasets must contain at least one ObservationSet.")
        if len({dataset.name for dataset in datasets}) != len(datasets):
            raise ValueError("ObservationSet names must be unique.")

        super().__init__()
        self.model = model
        self.datasets = tuple(datasets)
        self.fixed_parameters = dict(fixed_parameters or {})

    @staticmethod
    def _predictions(output, dataset: ObservationSet) -> Mapping[str, object]:
        if isinstance(output, Mapping):
            return output
        return {
            observable: getattr(output, _OUTPUT_ATTRIBUTES[observable], None)
            for observable in dataset.values
        }

    def log_likelihood(
        self, parameters: Mapping[str, float] | None = None
    ) -> float:
        """Return the joint Gaussian log likelihood for a Bilby parameter draw.

        Bilby supports both explicit parameter passing and the older
        ``likelihood.parameters`` state-based interface. Accepting ``None``
        keeps direct calls through either interface working.
        """
        if parameters is None:
            parameters = self.parameters
        all_parameters = dict(self.fixed_parameters)
        all_parameters.update(parameters)
        required_parameters = {
            parameter_name
            for dataset in self.datasets
            for mapping in (dataset.offsets, dataset.jitters)
            for parameter_name in mapping.values()
        }
        missing_parameters = required_parameters - set(all_parameters)
        if missing_parameters:
            raise ValueError(
                "Dataset offset/jitter parameters are missing from Bilby priors "
                f"and fixed_parameters: {sorted(missing_parameters)}"
            )
        components = []

        try:
            for dataset in self.datasets:
                output = self.model(all_parameters, dataset)
                predictions = self._predictions(output, dataset)
                for observable, observed in dataset.values.items():
                    if observable not in predictions or predictions[observable] is None:
                        return -np.inf
                    predicted = _numeric_output(
                        predictions[observable], dataset.units.get(observable)
                    )
                    if (
                        predicted.shape != observed.shape
                        or np.any(~np.isfinite(predicted))
                    ):
                        return -np.inf

                    offset_name = dataset.offsets.get(observable)
                    if offset_name is not None:
                        predicted = predicted + float(all_parameters[offset_name])
                    residual = observed - predicted

                    jitter_name = dataset.jitters.get(observable)
                    jitter = (
                        0.0
                        if jitter_name is None
                        else float(all_parameters[jitter_name])
                    )
                    if jitter < 0 or not np.isfinite(jitter):
                        return -np.inf

                    if observable in dataset.covariances:
                        covariance = dataset.covariances[observable]
                        if jitter:
                            covariance = covariance + np.eye(observed.size) * jitter**2
                    else:
                        sigma = dataset.errors[observable]
                        covariance = np.diag(sigma**2 + jitter**2)

                    factor = np.linalg.cholesky(covariance)
                    whitened = np.linalg.solve(factor, residual)
                    log_determinant = 2.0 * np.log(np.diag(factor)).sum()
                    components.append(
                        -0.5
                        * (
                            whitened @ whitened
                            + log_determinant
                            + observed.size * np.log(2.0 * np.pi)
                        )
                    )
        except (
            ValueError,
            FloatingPointError,
            OverflowError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ):
            return -np.inf

        return float(np.sum(components))


class SimulationData:
    """Observable measurements attached to a :class:`SOAP.Simulation`.

    Set ``phase`` once, then assign each measured channel a mapping containing
    ``values`` and either ``errors`` or ``covariance``. Optional ``unit``,
    ``offset``, and ``jitter`` entries configure output units and nuisance
    parameters. Unassigned channels are omitted from the fit.

    Example
    -------
    ::

        sim.data.phase = phase
        sim.data.rv = {"values": rv, "errors": rv_error}
        sim.data.flux = {"values": flux, "errors": flux_error}
    """

    def __init__(self, phase=None):
        self.phase = phase
        for observable in _OBSERVABLES:
            setattr(self, observable, None)

    def to_observation_set(self, name="simulation data") -> ObservationSet:
        """Validate the supplied channels and convert them for the likelihood."""
        if self.phase is None:
            raise ValueError("Set sim.data.phase before running a fit.")

        values = {}
        errors = {}
        covariances = {}
        units = {}
        offsets = {}
        jitters = {}
        allowed_keys = {
            "values", "errors", "covariance", "unit", "offset", "jitter"
        }

        for observable in _OBSERVABLES:
            channel = getattr(self, observable)
            if channel is None:
                continue
            if not isinstance(channel, Mapping):
                raise TypeError(
                    f"sim.data.{observable} must be a mapping with 'values' and "
                    "'errors' or 'covariance'."
                )
            unknown = set(channel) - allowed_keys
            if unknown:
                raise ValueError(
                    f"Unsupported fields for sim.data.{observable}: {sorted(unknown)}"
                )
            if "values" not in channel:
                raise ValueError(f"sim.data.{observable} requires a 'values' field.")
            if "errors" in channel and "covariance" in channel:
                raise ValueError(
                    f"Supply errors or covariance for sim.data.{observable}, not both."
                )
            if "errors" not in channel and "covariance" not in channel:
                raise ValueError(
                    f"sim.data.{observable} requires 'errors' or 'covariance'."
                )

            values[observable] = channel["values"]
            if "errors" in channel:
                errors[observable] = channel["errors"]
            else:
                covariances[observable] = channel["covariance"]
            if "unit" in channel:
                units[observable] = channel["unit"]
            if "offset" in channel:
                offsets[observable] = channel["offset"]
            if "jitter" in channel:
                jitters[observable] = channel["jitter"]

        if not values:
            raise ValueError("Assign at least one observable to sim.data.")

        return ObservationSet(
            x=self.phase,
            values=values,
            errors=errors,
            covariances=covariances,
            units=units,
            offsets=offsets,
            jitters=jitters,
            name=name,
        )


class SimulationFit:
    """SOAP-owned configuration and Bilby runner for a simulation fit.

    Priors are dictionaries keyed by Bilby core prior class name, for example
    ``{"type": "Uniform", "minimum": 0, "maximum": 360}``. Set
    ``parameter_paths`` from prior names to SOAP attributes, ``sampler`` to the
    Bilby sampler name, and ``sampler_kwargs`` to that sampler's options.
    ``run`` builds the SOAP model and likelihood, then returns Bilby's result.

    Example
    -------
    ::

        sim.fit.priors = {
            "spot_lon": {"type": "Uniform", "minimum": 0, "maximum": 360}
        }
        sim.fit.sampler = "emcee"
        sim.fit.sampler_kwargs = {"nwalkers": 40, "nsteps": 2000}
        result = sim.fit.run()
    """

    def __init__(self, simulation):
        self.simulation = simulation
        self.priors = {}
        self.parameter_paths = {}
        self.fixed_parameters = {}
        self.calculate_kwargs = {}
        self.sampler = "emcee"
        self.sampler_kwargs = {}
        self.label = "soap_fit"
        self.outdir = "bilby_out"
        self.resume = False
        self.injection_parameters = None
        self.dataset_name = "simulation data"

        self.observations = None
        self.model = None
        self.likelihood = None
        self.result = None

    def _make_priors(self):
        if not isinstance(self.priors, Mapping) or not self.priors:
            raise ValueError("Set sim.fit.priors to a non-empty prior mapping.")

        priors = _bilby.core.prior.PriorDict()
        prior_base = _bilby.core.prior.Prior
        for name, specification in self.priors.items():
            if not isinstance(specification, Mapping):
                raise TypeError(
                    f"Prior for {name!r} must be a mapping with a 'type' field."
                )
            arguments = dict(specification)
            prior_name = arguments.pop("type", None)
            if not isinstance(prior_name, str):
                raise ValueError(f"Prior for {name!r} needs a string 'type'.")
            prior_class = getattr(_bilby.core.prior, prior_name, None)
            if (
                not isinstance(prior_class, type)
                or not issubclass(prior_class, prior_base)
            ):
                raise ValueError(
                    f"{prior_name!r} is not a Bilby core prior class."
                )
            priors[name] = prior_class(**arguments)
        return priors

    def prepare(self):
        """Build the current observation set, model, and likelihood."""
        self.observations = self.simulation.data.to_observation_set(
            name=self.dataset_name
        )
        self.model = SimulationModel(
            simulation=self.simulation,
            parameter_paths=self.parameter_paths,
            calculate_kwargs=self.calculate_kwargs,
        )
        self.likelihood = SOAPLikelihood(
            model=self.model,
            datasets=[self.observations],
            fixed_parameters=self.fixed_parameters,
        )
        return self.likelihood

    def evaluate(self, parameters):
        """Evaluate the SOAP likelihood at one parameter mapping."""
        likelihood = self.prepare()
        return likelihood.log_likelihood(parameters)

    def predict(self, parameters):
        """Return model predictions for the currently assigned observations."""
        if self.model is None or self.observations is None:
            self.prepare()
        return self.model(parameters, self.observations)

    def run(self):
        """Run Bilby's configured sampler and return its result."""
        priors = self._make_priors()
        likelihood = self.prepare()

        reserved = {
            "likelihood", "priors", "sampler", "label", "outdir",
            "resume", "injection_parameters",
        }
        conflicts = reserved & set(self.sampler_kwargs)
        if conflicts:
            raise ValueError(
                "Set these options on sim.fit instead of sampler_kwargs: "
                f"{sorted(conflicts)}"
            )
        self.result = _bilby.run_sampler(
            likelihood=likelihood,
            priors=priors,
            sampler=self.sampler,
            label=self.label,
            outdir=self.outdir,
            resume=self.resume,
            injection_parameters=self.injection_parameters,
            **self.sampler_kwargs,
        )
        return self.result


__all__ = [
    "ObservationSet",
    "SimulationModel",
    "SOAPLikelihood",
    "SimulationData",
    "SimulationFit",
]
