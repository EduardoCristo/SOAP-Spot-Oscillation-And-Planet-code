from inspect import Arguments
import os
import uuid
from glob import glob
from pathlib import Path

import numpy as np
from airvacuumvald import vacuum_to_air
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator
import numba

from .fast_starspot import doppler_shift
from .gaussian import ip_convolution
from .units import U, has_unit, kms, maybe_quantity_input, unit_arange
from .utils import c, read_rdb, sqrt2pi
from numba import float64, int32
from numba.experimental import jitclass

def set_object_attributes(object, attrs):
    """
    Set (possibly multiple) attributes of a given object, taking care of each
    attribute's units, if it has them.
    """
    for k, v in attrs.items():
        try:
            old = getattr(object, k)
            if has_unit(old):
                setattr(object, k, v << old.unit)
            else:
                setattr(object, k, v)
        except AttributeError:
            print(f'attribute "{k}" does not exist')

# Number of coefficients required per law
_LD_LAW_NCOEFFS = {
    0: 1,  # linear
    1: 2,  # quadratic
    2: 2,  # square root
    3: 2,  # logarithmic
    4: 2,  # exponential
    5: 4,  # Claret non-linear
}

_LD_LAW_NAMES = {
    0: "linear",
    1: "quadratic",
    2: "square root",
    3: "logarithmic",
    4: "exponential",
    5: "Claret non-linear",
}

class Star:
    """
    A star object holding stellar parameters.

    Args:
        prot (float):
            Stellar rotation period [days]. If differential rotation is on, this is
            the rotation period at the equator.
        incl (float):
            Inclination of the rotational axis [degrees].
        diffrotB (float, optional):
            Coefficient for latitudinal differential rotation (sin^2 term).
        diffrotC (float, optional):
            Coefficient for latitudinal differential rotation (sin^4 term).
        cb1 (float, optional):
            Absolute value of the convective blueshift (m/s).
        coeffs (array-like, optional):
            Coefficient(s) of the limb-darkening law.
        law (int, optional):
            Limb-darkening law type. Can be 0 for linear, 1 for quadratic, 2 for square root, 3 for logarithmic, 4 for exponential, 5 for Claret's non-linear law.
        radius (float, optional):
            Stellar radius [R_sun].
        mass (float, optional):
            Stellar mass [M_sun].
        teff (float, optional):
            Effective temperature of the star [K].
        start_psi (float, optional):
            Starting phase [in units of rotation period].
    
    Properties:
        vrot (astropy.Quantity):
            Rotation velocity of the star at the equator, calculated from prot and radius.
    
    Methods:
        set_vrot_units(units):
            Set the units for the vrot property.
        set(**kwargs):
            Set attributes of the star, taking care of units and validating limb-darkening coefficients if law or coeffs are changed.
    
    Raises:
        ValueError: If the number of limb-darkening coefficients does not match the selected law.
    """

    @maybe_quantity_input(
        prot=U.day, incl=U.deg, teff=U.K, radius=U.R_sun, mass=U.M_sun
    )
    def __init__(
        self,
        prot=25,
        incl=90,
        diffrotB=0,
        diffrotC=0,
        cb1=0,
        coeffs=[0.29, 0.34],
        law=1,
        radius=1,
        mass=1,
        teff=5778,
        start_psi=0,
    ):

        self.prot = prot
        self.incl = incl
        self.diffrotB, self.diffrotC = diffrotB, diffrotC
        self.cb1 = cb1
        self.coeffs = coeffs
        self.law = law
        self.start_psi = start_psi
        self.radius = radius
        self.mass = mass
        self.teff = teff
        # default units for vrot
        self._vrot_units = kms

        self._validate_ld()  # ← validate at construction time

    def _validate_ld(self):
        """Check that coeffs length matches the selected limb-darkening law."""
        if self.law not in _LD_LAW_NCOEFFS:
            raise ValueError(
                f"Unknown limb-darkening law: {self.law}. "
                f"Valid laws are: {list(_LD_LAW_NCOEFFS.keys())}"
            )
        required = _LD_LAW_NCOEFFS[self.law]
        given = len(self.coeffs)
        if given != required:
            raise ValueError(
                f"Law {self.law} ({_LD_LAW_NAMES[self.law]}) requires "
                f"{required} coefficient(s), but {given} were given: {self.coeffs}"
            )

    def __setattr__(self, name, value):
        try:
            old = getattr(self, name)
            if has_unit(old):
                super().__setattr__(name, value << old.unit)
            else:
                super().__setattr__(name, value)
        except AttributeError:
            super().__setattr__(name, value)
        # Re-validate whenever law or coeffs changes after construction
        if name in ("law", "coeffs"):
            try:
                self._validate_ld()
            except AttributeError:
                pass  # coeffs or law not yet set during __init__
        # try to update self.vrot
        try:
            _ = self.vrot
        except AttributeError:
            pass

    def set_vrot_units(self, units):
        self._vrot_units = units

    def __setattr__(self, name, value):
        try:
            old = getattr(self, name)
            if has_unit(old):
                super().__setattr__(name, value << old.unit)
            else:
                super().__setattr__(name, value)
        except AttributeError:
            super().__setattr__(name, value)
        # try to update self.vrot
        try:
            _ = self.vrot
        except AttributeError:
            pass

    @property
    def vrot(self):
        """Rotation velocity of the star at the equator"""
        vrot = (2 * np.pi * self.radius) / (self.prot)
        vrot <<= self._vrot_units
        try:  # update CCFs vrot
            self._ccf.vrot = vrot
            self._ccf_active_region.vrot = vrot
        except AttributeError:
            pass
        return vrot

    def __repr__(self):
        pars = (
            f"prot={self.prot}; incl={self.incl}; radius={self.radius}; "
            f"mass={self.mass}; teff={self.teff:.0f}; diffrotB={self.diffrotB}; "
            f"diffrotC={self.diffrotC}; cb1={self.cb1}; law={self.law, _LD_LAW_NAMES[self.law]}; "
            f"coeffs={self.coeffs}; start_psi={self.start_psi}"
        )
        return "SOAP.Star(%s)" % pars


    def set(self, **kwargs):
        set_object_attributes(self, kwargs)
        self._validate_ld()  # ← validate when setting attributes

class ActiveRegion:
    """
    Represents an active region (spot or facula) on a stellar surface.

    Attributes:
        lon (float or astropy.Quantity): Longitude of the active region.
        lat (float or astropy.Quantity): Latitude of the active region.
        size (float): Size of the active region.
        active_region_type (int): 0 for spot, 1 for plage.
        temp_diff (float or astropy.Quantity): Temperature difference [K].
        check (bool): Whether the region is active.
        coeffs (array-like): Limb-darkening coefficients for the active region.
        law (int): Limb-darkening law type for the active region.

    Methods:
        random(ARtype="spot"): Create a random active region of the specified type.
        set(**kwargs): Set attributes of the active region.
        get_size(t): Get the size of the active region as a function of time.

    Properties:
        type (str): Active region type, either "spot" or "plage".
        size_area_visible_hemisphere (float): Size of the active region in area of the visible hemisphere.

    Raises:
        ValueError: If active_region_type is not 0/1 or "spot"/"plage".
    """
    _temperature_differences = {"spot": 663 * U.K, "plage": 250 * U.K}
    _default_temp_diff = True

    @maybe_quantity_input(lon=U.deg, lat=U.deg, temp_diff=U.K)
    def __init__(
        self, lon, lat, size, active_region_type=0, temp_diff=None, check=True,coeffs=None,law=None
    ):
        self.lon = lon
        self.lat = lat
        self.size = size
        self.check = check
        self.coeffs=coeffs
        self.law=law

        if active_region_type in (0, 1):
            self.active_region_type = active_region_type
        elif active_region_type in ("spot", "plage"):
            self.active_region_type = {"spot": 0, "plage": 1}[active_region_type]
        else:
            raise ValueError('active_region_type should be 0/1 or "spot"/"plage"')

        if temp_diff is None:
            self.temp_diff = self._temperature_differences[self.type]
        else:
            self._default_temp_diff = False
            self.temp_diff = temp_diff

    def __repr__(self):
        pars = f"{self.type}; lon={self.lon:.2f}; lat={self.lat:.2f};"

        if isinstance(self.size, float):
            pars += " size=%.2f" % self.size
        elif isinstance(self.size, np.ndarray):
            pars += " size=array"
        elif callable(self.size):
            pars += " size=f(t)"

        return "SOAP.ActReg(%s)" % pars

    @classmethod
    def random(cls, ARtype="spot"):
        AR = cls(
            check=1,
            lon=np.random.uniform(0, 360),
            lat=np.random.normal(0, 30),
            size=np.random.uniform(0, 0.2),
            active_region_type=ARtype,
        )
        return AR

    @property
    def size_area_visible_hemisphere(self):
        """Size of the active region, in area of the visible hemisphere"""
        # S1 = area_AR / area_visible_hemisphere
        #    = pi*(size*Rstar)**2/(2*pi*Rstar**2) = size**2/2
        try:
            return self.size**2 / 2.0
        except:
            return np.nan

    @size_area_visible_hemisphere.setter
    def size_area_visible_hemisphere(self, value):
        self.size = np.sqrt(2 * value)

    @property
    def type(self):
        """Active region type, 'spot' or 'plage'"""
        if self.active_region_type == 0:
            return "spot"
        elif self.active_region_type == 1:
            return "plage"

    @type.setter
    def type(self, type):
        if isinstance(type, str):
            type = type.lower()
            if type == "spot":
                self.active_region_type = 0
            elif type == "plage":
                self.active_region_type = 1

        elif isinstance(type, int):
            msg = "ARs can only be of type 0 (spot) or 1 (plage)"
            assert type in (0, 1), msg
            self.active_region_type = type
        else:
            raise ValueError('Provide type=0/1 or "spot"/"plage"')

        if self._default_temp_diff:
            self.temp_diff = self._temperature_differences[self.type]

    def set(self, **kwargs):
        set_object_attributes(self, kwargs)

    def get_size(self, t):
        return triangular(t, Amax=self.Amax, tmax=self.tmax, lifetime=self.lifetime)


class Ring:
    """Ring of the planet

    Args:
        fi (float):
            Ring inner radius (must be >= 1)
        fe (float):
            Ring outer radius (must be >= 1 and >= fi)
        ir (float):
            Projected inclination of ring wrt to the skyplane [degrees].
            90 for an edge-on ring, 0 for face on
        theta (float):
            Projected ring tilt [degrees]. 90 means that the image of the ring in
            perpendicular to the orbit in the plane of the sky.
    """

    @maybe_quantity_input(ir=U.deg, theta=U.deg)
    def __init__(self, fi, fe, ir, theta):
        if fe < fi:
            raise ValueError("Outer radius must be larger than inner radius")

        self.fi = fi
        self.fe = fe
        self.ir = ir
        self.theta = theta

    def __repr__(self):
        if self.fi == self.fe or (self.fe <= 1.0 and self.fi <= 1.0):
            return "no ring"

        pars = f"fi={self.fi}; fe={self.fe}; ir={self.ir}; theta={self.theta}"
        return f"SOAP.Ring({pars})"

    def set(self, **kwargs):
        for k, v in kwargs.items():
            try:
                getattr(self, k)
                setattr(self, k, v)
            except AttributeError:
                print(f'attribute "{k}" does not exist')


class Planet:
    """A planet (which may have rings)

    Args:
        P (float):
            Orbital period [day]
        a (float):
            Semi-major axis [stellar radius]
        Rp (float):
            Planet radius [stellar radius]
        Mp (float, optional):
            Planet mass [Earth mass]
        e (float, optional):
            Eccentricity of the orbit. Default is 0
        w (float, optional):
            Argument of periastron [degree]. w=0 means periastron is on the yz
            plane, w=90 means it is in front of the observer. Default is 90
        ip (float, optional):
            Inclination of the orbital plane [degree]. Default is 90
        lbda (float):
            Projected spin-orbit misalignment angle [degree]. Default is 0
        t0 (float):
            Time of periastron passage [day]. Default is 0
    """

    @maybe_quantity_input(
        P=U.day,
        a=U.solRad,
        Rp=U.solRad,
        Mp=U.earthMass,
        w=U.deg,
        ip=U.deg,
        lbda=U.deg,
        t0=U.day,
    )
    def __init__(self, P, a, Rp, Mp=None, e=0.0, w=90.0, ip=90.0, lbda=0.0, t0=0.0):
        self.P = P
        self.t0 = t0
        self.e = e
        self.w = w
        self.ip = ip
        self.lbda = lbda
        self.a = a << U.solRad
        self.Rp = Rp
        self.Mp = Mp

        self.ring = None

    def add_ring(self, fi=1.0, fe=1.0, ir=0.0, theta=0.0):
        """
        Add a ring to this planet.

        Args:
            fi (float, optional [default: 1.0]):
                Ring inner radius
            fe (float, optional [default: 1.0]):
                Ring outer radius
            ir (float, optional [default: 0.0]):
                Projected inclination of ring wrt to the skyplane [degrees].
                90 for an edge-on ring, 0 for face on
            theta (float, optional [default: 0.0]):
                Projected ring tilt [degrees]. 90 means that the image of the ring in
                perpendicular to the orbit in the plane of the sky.
        """

        self.ring = Ring(fi, fe, ir, theta)

    def remove_ring(self):
        self.ring = None

    @property
    def has_ring(self):
        if self.ring is not None:
            if self.ring.fe > self.ring.fi and self.ring.fe > 1.0:
                return True
        return False

    @maybe_quantity_input(stellar_mass=U.M_sun)
    def semi_amplitude(self, stellar_mass=1.0, unit=kms):
        if self.Mp is None:
            raise ValueError("no planet mass defined")
        from astropy.constants import G

        f = (2 * np.pi * G / self.P) ** (1 / 3)
        Mratio = self.Mp / (self.Mp + stellar_mass) ** (2 / 3)
        self.K = f * Mratio / np.sqrt((1 - self.e**2))
        self.K <<= unit
        return self.K

    @maybe_quantity_input(stellar_mass=U.M_sun)
    def rv_curve(self, time, stellar_mass=1.0, unit=kms):
        if self.Mp is None:
            raise ValueError("no planet mass defined")

        from .keplerian import keplerian

        # calculate semi-amplitude
        self.semi_amplitude(stellar_mass)

        rv_kep = keplerian(
            time,
            self.P.value,
            self.K.value,
            self.e,
            np.deg2rad(self.w.value),
            self.t0.value,
            0.0,
        )
        return rv_kep * unit

    def __repr__(self):
        if self.Rp == 0:
            return "no planet (to enable, set planet.Rp > 0)"

        pars = (
            f"P={self.P}; t0={self.t0}; e={self.e}; w={self.w}; "
            f"ip={self.ip}; lbda={self.lbda}; a={self.a}, Rp={self.Rp}"
        )

        if self.ring:  # and self.ring.fi != self.ring.fe:
            ring_pars = f"fi={self.ring.fi}, fe={self.ring.fe}, ir={self.ring.ir}, theta={self.ring.theta}"
            return f"SOAP.Planet({pars})\n\t\tring({ring_pars})"
        else:
            return f"SOAP.Planet({pars})"

    def __setattr__(self, name, value):
        try:
            old = getattr(self, name)
            if has_unit(old):
                super().__setattr__(name, value << old.unit)
            else:
                super().__setattr__(name, value)
        except AttributeError:
            super().__setattr__(name, value)

    def set(self, **kwargs):
        set_object_attributes(self, kwargs)


def _normalize_ccf_to_continuum(profile):
    """Normalize a downward CCF using the median of its upper decile."""
    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim != 1 or profile.size == 0 or np.any(~np.isfinite(profile)):
        raise ValueError("CCF profiles must be finite, non-empty 1D arrays.")
    continuum_cut = np.percentile(profile, 90.0)
    continuum = np.median(profile[profile >= continuum_cut])
    if not np.isfinite(continuum) or continuum <= 0:
        raise ValueError("Cannot normalize a CCF with a non-positive continuum.")
    return profile / continuum


class CCF:
    """
    Initialize the CCF object.

    Args:
        rv (array-like):
            Radial velocity array where the CCF is defined [km/s or astropy unit].
        intensity (array-like):
            CCF intensity array, or ``(n_mu, n_rv)`` profiles when ``mu`` is
            supplied.
        normalize (bool, optional):
            If True, normalize the CCF to its continuum, estimated from the
            median of the upper 10% of the RV samples. The RV grid should
            include continuum samples outside the absorption trough. Default
            is True.
    convolved (bool, optional):
        If True, indicates that the CCF is already convolved with the instrumental profile. Default is False.
        mu (array-like, optional):
            Coordinates for a 2D CCF grid with shape ``(n_mu, n_rv)``. When
            provided, ``intensity`` is stored as a μ-dependent profile grid.

    Attributes:
        rv (array-like):
            Radial velocity array.
        intensity (array-like):
            Normalized or raw CCF intensity array.
            Indicates if the CCF is convolved.
        n (int):
            Number of points in the CCF.
        step (float):
            Step size between consecutive RV points.
        width (float):
            Maximum absolute value of RV, representing the CCF width.
        _rv_units (astropy.units.Unit):
            Units of the RV array.
        _vrot (astropy.units.Quantity):
            Rotational velocity, initialized to zero.
    """
    # is this a CCF?
    _ccf: bool = True

    @maybe_quantity_input(rv=kms)
    def __init__(self, rv, intensity, normalize=True, convolved=False, mu=None):

        self.rv = rv
        intensity = np.asarray(intensity, dtype=np.float64)
        if intensity.ndim == 1:
            if mu is not None:
                raise ValueError("mu is only valid for a grid of CCF profiles.")
            if normalize:
                self.intensity = _normalize_ccf_to_continuum(intensity)
            else:
                self.intensity = intensity
            self.intensity_grid = None
            self.mu = None
        elif intensity.ndim == 2:
            if mu is None:
                raise ValueError("A 2D CCF grid requires its mu coordinates.")
            mu = np.asarray(mu, dtype=np.float64)
            if mu.ndim != 1 or mu.size != intensity.shape[0]:
                raise ValueError("mu must contain one coordinate per CCF profile.")
            if np.any(~np.isfinite(mu)) or np.any(np.diff(mu) <= 0):
                raise ValueError("mu values must be finite and strictly increasing.")
            if intensity.shape[1] != len(rv):
                raise ValueError("Each CCF profile must match the RV grid length.")
            if normalize:
                intensity = np.ascontiguousarray(
                    [_normalize_ccf_to_continuum(profile) for profile in intensity]
                )
            self.intensity_grid = np.ascontiguousarray(intensity)
            self.mu = np.ascontiguousarray(mu)
            self.intensity = self.intensity_grid[self.mu.size // 2].copy()
        else:
            raise ValueError("CCF intensity must be a 1D profile or 2D mu grid.")
        self.convolved = convolved
        self.n = len(self.rv)  # Number of points of the CCF
        self.step = self.rv[1] - self.rv[0]
        #! is this correct? it assumes a symmetric CCF?
        self.width = np.max(np.abs(self.rv))
        self._rv_units = rv.unit
        self._vrot = 0.0 * self._rv_units

    @property
    def vrot(self):
        """Rotation velocity of the star to which the CCF is associated"""
        return self._vrot

    @vrot.setter
    def vrot(self, value):
        self._vrot = value

    @property
    def n_v(self):
        """
        Total number of RV bins in the CCF after considering a stellar rotation
        velocity equal to vrot
        """
        # The CCF is assumed to have a rotational velocity equal to 0 because it
        # is taken in the stellar disk center. To consider rotation when
        # simulating the emerging spectrum on the limb of the star (velocity
        # different from 0), we have to extrapolate outside of the range
        # [-self.width, self.width]. This is done by calculating self.n_v which
        # is the number of additional RV bins required to consider a stellar
        # rotation of star.vrot

        # self.n_v must by an odd integer so that we have as many values on the
        # positive side of the CCF as on the negative one (because 0 is present)
        r = np.round(((1.1 * self.vrot) / self.step) * 2)
        if r % 2 == 0:
            return int(self.n + r)
        else:
            return int(self.n + r + 1)

    @property
    def v_interval(self):
        # self.v_interval gives the difference in radial velocity
        # between the minimum and maximum values of the CCF,
        # once the extrapolation is done
        # self.n_v gives the number of points of the extrapolated CCF.
        # (self.n_v-1) gives the number of intervals,
        # which is then multiplied by the sampling of the CCF
        # self.step to give self.v_interval
        return self.step * (self.n_v - 1) / 2.0

    def plot(self, ax=None, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(1, 1)
        if self.intensity_grid is None:
            ax.plot(self.rv, self.intensity, label=str(self), **kwargs)
        else:
            for mu, profile in zip(self.mu, self.intensity_grid):
                ax.plot(self.rv, profile, label=f"μ={mu:g}", **kwargs)
        ax.set(ylabel="CCF", xlabel=f"RV [{self._rv_units}]")

    @property
    def profiles_by_mu(self):
        """CCF profiles as ``(n_mu, n_rv)`` plus their μ coordinates.

        A single CCF is represented by one row at μ=0.5 so simulations can
        use the same interpolation interface for single profiles and grids.
        """
        if self.intensity_grid is not None:
            return self.intensity_grid, self.mu
        return self.intensity[None, :], np.array([0.5], dtype=np.float64)


class CCFGrid(CCF):
    """A CCF profile grid indexed by projected disk-center angle μ.

    Parameters
    ----------
    rv : array-like
        Shared radial-velocity grid.
    intensity : array-like, shape (n_mu, n_rv)
        One CCF profile per μ coordinate.
    mu : array-like
        Strictly increasing μ coordinates, with one value per profile.
    normalize, convolved
        Passed to :class:`CCF`.
    """

    def __init__(self, rv, intensity, mu, normalize=True, convolved=False):
        super().__init__(
            rv, intensity, normalize=normalize, convolved=convolved, mu=mu
        )

    def at_mu(self, mu):
        """Linearly interpolate the CCF at μ, clamping beyond grid endpoints."""
        if not np.isfinite(mu):
            raise ValueError("mu must be finite.")
        profile = _blend_rows(
            float(mu), self.mu, np.ascontiguousarray(self.intensity_grid)
        )
        return CCF(self.rv, profile, normalize=False, convolved=self.convolved)


class solarCCF(CCF):
    
    """ 
    Solar CCF obtained by cross-correlation with a G2 mask (Pepe+2002), which spectra was obtained with the FTS spectrograph, for the quiet Sun (Wallace+1998) or a sunspot umbra(Wallace+1995).
    Source: https://nso.edu/data/historical-archive/

    Args:
        vrot(float):
            Rotation velocity of the star (used to select a wider CCF window)
        active_region (bool, default False):
            Get the CCF for the active region instead of the quiet Sun
    
    Attributes:
        rv (array-like):
            Radial velocity array where the CCF is defined [km/s].
        intensity (array-like):
            CCF intensity array.
        n (int):
            Number of points in the CCF.
        step (float):
            Step size between consecutive RV points.
        width (float):
            Maximum absolute value of RV, representing the CCF width.
    """

    @maybe_quantity_input(vrot=kms)
    def __init__(self, vrot, active_region=False):
        this_dir = os.path.dirname(__file__)
        if vrot < 10 * kms:
            f = "CCF_solar_spectrum_G2_FTS_reso_not_evenly_sampled_in_freq.rdb"
            file = os.path.join(this_dir, "solarCCFs", f)
        else:
            f = "CCF_solar_spectrum_G2_FTS_reso_not_evenly_sampled_in_freq_extra_large_low_resolution.rdb"
            file = os.path.join(this_dir, "solarCCFs", f)

        data_solar_ccf = read_rdb(file)
        rv_ccf = data_solar_ccf["vrad"].copy()
        if active_region:
            intensity_ccf = data_solar_ccf["CCF_spot"].copy()
        else:
            intensity_ccf = data_solar_ccf["CCF"].copy()
        self.active_region = active_region

        super().__init__(rv_ccf, intensity_ccf, convolved=False)
        self.vrot = vrot

    def __repr__(self):
        which = "sunspot" if self.active_region else "quiet Sun"
        return f"solarCCF(FTS, {which})"


class gaussianCCF(CCF):
    """
    A local stellar CCF modeled by a Gaussian profile, which is a common approximation. The Gaussian is defined by its depth and FWHM, and is centered at a given radial velocity. The CCF is defined over a window of RV values, with a specified step size.

    Args:
        depth (float):
            Amplitude of the CCF, between 0 and 1
        fwhm (float):
            Full width at half maximum of the CCF [km/s]
        RV (float):
            Radial velocity where the CCF is centered [km/s]
        window (float):
            The CCF is defined between -window and +window [km/s]
        step (float):
            Radial velocity step of the CCF [km/s]
        convolved (bool, optional):
            Whether the CCF is already convolved with the instrumental
            profile.

    Attributes:
        rv (array-like):
            Radial velocity array where the CCF is defined [km/s].
        intensity (array-like):
            CCF intensity array.
        n (int):
            Number of points in the CCF.
        step (float):
            Step size between consecutive RV points [km/s].
    """

    @maybe_quantity_input(fwhm=kms, RV=kms, window=kms, step=kms)
    def __init__(
        self, depth=0.56, fwhm=2.5, RV=0.0, window=20, step=0.1, convolved=True
    ):
        """
        Args:
            depth (float):
                Amplitude of the CCF, between 0 and 1
            fwhm (float):
                Full width at half maximum of the CCF [km/s]
            RV (float):
                Radial velocity where the CCF is centered [km/s]
            window (float):
                The CCF is defined between -window and +window [km/s]
            step (float):
                Radial velocity step of the CCF [km/s]
            convolved (bool, optional):
                Whether the CCF is already convolved with the instrumental
                profile.
        """
        self._depth = depth
        self._fwhm = fwhm
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        rv_ccf = unit_arange(RV - window, RV + window + step, step)
        intensity_ccf = -depth * np.exp(-((rv_ccf - RV) ** 2) / (2 * sigma**2)) + 1
        super().__init__(rv_ccf, intensity_ccf, convolved=convolved)

    def __repr__(self):
        # which = 'sunspot' if self.active_region else 'quiet Sun'
        pars = f"depth={self._depth:.3f}, fwhm={self._fwhm:.3f}"
        return f"gaussianCCF({pars})"

spectrum_attr_spec = [("wave", float64[:]), ("flux_arr", float64[:]), ("n", int32)]


@jitclass(spectrum_attr_spec)
class SpectrumNumba:
    def __init__(self, wave, flux):
        self.n = wave.size
        self.wave = wave
        self.flux_arr = flux

    def flux(self, μ: float = 0.0):
        return self.flux_arr


from numba import objmode, typed, typeof, types

spectrum2d_attr_spec = [
    ("wave", float64[:]),
    ("flux2d", float64[:, :]),
    ("n", int32),
    ("μ", float64[:])
]

@numba.njit
def _find_interval(x, grid):
    # Return i such that grid[i] <= x <= grid[i+1], clamped to [0, len-2]
    n = grid.size
    if x <= grid[0]:
        return 0
    if x >= grid[n-2]:
        return n - 2
    lo = 0
    hi = n - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        if grid[mid] <= x:
            lo = mid + 1
        else:
            hi = mid - 1
    i = hi
    if i < 0:
        i = 0
    if i > n - 2:
        i = n - 2
    return i

@numba.njit
def _blend_rows(mu, mu_grid, flux_mu_wave):
    # flux_mu_wave shape: (M_mu, N_wave) == flux2d.T
    # linear interpolation along μ, returning one spectrum of length N_wave
    if mu <= mu_grid[0]:
        return flux_mu_wave[0].copy()
    if mu >= mu_grid[-1]:
        return flux_mu_wave[-1].copy()
    i = _find_interval(mu, mu_grid)
    mu0 = mu_grid[i]
    mu1 = mu_grid[i+1]
    t = (mu - mu0) / (mu1 - mu0)
    return (1.0 - t) * flux_mu_wave[i] + t * flux_mu_wave[i+1]

@jitclass(spectrum2d_attr_spec)
class SpectrumNumbaInterpolated:
    def __init__(self, wave, flux2d, μ):
        self.n = wave.size
        self.wave = wave
        self.flux2d = flux2d
        self.μ = μ

    def flux(self, mu=0.0):
        # identical boundary policy as before (no extrapolation)
        if mu < np.min(self.μ):
            return self.flux2d[:, 0]
        return _blend_rows(mu, self.μ, self.flux2d.T)


class Spectrum:
    """ 
    A class representing a spectrum, with wavelength and flux arrays, and methods to manipulate them.

    Args:
        wave (array-like):
            Wavelength array of the spectrum [Angstrom].
        flux (array-like):
            Flux array of the spectrum, same shape as wave.
        step (float, optional):
            Step size for the CCF, in km/s. Default is 0.5 km/s.

    """
    # is this a CCF?
    _ccf: bool = False

    def __init__(self, wave: np.ndarray, flux: np.ndarray, step=0.5) -> None:
        self.wave = wave
        self.flux = flux
        self._rv_units = kms
        self.step = step
        self._vrot = 0.0

    @property
    def n(self):
        return self.wave.size

    @property
    def vrot(self):
        """Rotation velocity of the star"""
        return self._vrot

    @property
    def n_v(self):
        """
        Total number of RV bins in the CCF after considering a stellar rotation
        velocity equal to self.vrot.
        """
        # The CCF is assumed to have a rotational velocity equal to 0 because it
        # is taken in the stellar disk center. To consider rotation when
        # simulating the emerging spectrum on the limb of the star (velocity
        # different from 0), we have to extrapolate outside of the range
        # [-self.width, self.width]. This is done by calculating self.n_v which
        # is the number of additional RV bins required to consider a stellar
        # rotation of star.vrot

        # self.n_v must by an odd integer so that we have as many values on the
        # positive side of the CCF as on the negative one (because 0 is present)
        r = np.round(((1.1 * self.vrot) / self.step) * 2)
        if r % 2 == 0:
            return int(self.n + r)
        else:
            return int(self.n + r + 1)

    @property
    def v_interval(self):
        # self.v_interval gives the difference in radial velocity
        # between the minimum and maximum values of the CCF,
        # once the extrapolation is done
        # self.n_v gives the number of points of the extrapolated CCF.
        # (self.n_v-1) gives the number of intervals,
        # which is then multiplied by the sampling of the CCF
        # self.step to give self.v_interval
        return self.step * (self.n_v - 1) / 2.0

    def __call__(self, *args, **kwargs):
        return self.flux

    def plot(self, ax=None, thin=100, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        if self.flux.ndim == 1:
            kwargs.setdefault("color", "k")

        if self.flux.shape[0] > 50000:
            ax.plot(self.wave[::thin], self.flux[::thin], **kwargs)
        else:
            ax.plot(self.wave, self.flux, **kwargs)
        ax.set(xlabel=r"wavelength [$\AA$]", ylabel="flux")
        return fig, ax

    def doppler_shift(self, rv: float, inplace=False):
        shifted = doppler_shift(self.wave, self.flux, rv)
        if inplace:
            self.flux = shifted
        else:
            return shifted

    def interpolate_to(self, wave, inplace=False, **kwargs):
        # interpolate this spectrum to wavelengths `wave`
        interpolated = np.interp(wave, self.wave, self.flux)
        if inplace:
            self.flux = interpolated
            self.wave = wave
        else:
            return interpolated

    def convolve_to(self, R, inplace=False):
        if self.flux.ndim == 2:
            flux = np.zeros_like(self.flux)
            for i in range(self.flux.shape[1]):
                _, f = ip_convolution(self.wave, self.flux[:, i], R)
                flux[:, i] = f
        else:
            _, flux = ip_convolution(self.wave, self.flux, R)

        if inplace:
            self.flux = flux
        else:
            return flux

    def resample(self, every, inplace=False):
        wave = self.wave[::every]
        flux = self.flux[::every]
        if inplace:
            self.wave = wave
            self.flux = flux
        else:
            return wave, flux

    def to_numba(self):
        return SpectrumNumba(self.wave.astype(float), self.flux.astype(float))

    @classmethod
    def random(cls, min_wave: float = 6000.0, max_wave: float = 6010.0):
        # define high-level parameters, especially including spectrograph parameters
        R = 135000  # resolution
        SNR = 100.0  # s/n ratio in the continuum
        continuum_ivar = SNR**2  # inverse variance of the noise in the continuum
        sigma_x = 1.0 / R  # LSF sigma in x units
        Delta_x = 1.0 / (3.0 * R)  # pixel spacing
        x_min = np.log(min_wave)  # minimum ln wavelength
        x_max = np.log(max_wave)  # maximum ln wavelength
        lines_per_x = (
            2.0e4  # mean density (Poisson rate) of lines per unit ln wavelength
        )
        ew_max_x = 3.0e-5  # maximum equivalent width in x units
        ew_power = 5.0  # power parameter in EW maker
        # set up the true line list for the true spectral model
        x_margin = 1.0e6 / c.value  # hoping no velocities are bigger than 1000 km/s
        x_range = (
            x_max - x_min + 2.0 * x_margin
        )  # make lines in a bigger x range than the data range
        nlines = np.random.poisson(
            x_range * lines_per_x
        )  # set the total number of lines
        line_xs = (x_min - x_margin) + x_range * np.random.uniform(size=nlines)
        # give those lines equivalent widths from a power-law distribution
        line_ews = ew_max_x * np.random.uniform(size=nlines) ** ew_power

        xs = np.arange(x_min, x_max, Delta_x)
        true_doppler = 0.0
        ys, y_ivars = Spectrum._noisy_true_spectrum(
            xs, true_doppler, continuum_ivar, line_xs, line_ews, sigma_x
        )
        # y_ivars_empirical = Spectrum._ivar(ys, continuum_ivar)
        return cls(np.exp(xs), ys)

    @staticmethod
    def _oned_gaussian(dxs, sigma):
        return np.exp(-0.5 * dxs**2 / sigma**2) / (sqrt2pi * sigma)

    @staticmethod
    def _true_spectrum(xs, doppler, lxs, ews, sigma):
        g = Spectrum._oned_gaussian(xs[:, None] - doppler - lxs[None, :], sigma)
        return np.exp(-1.0 * np.sum(ews[None, :] * g, axis=1))

    @staticmethod
    def _ivar(ys, continuum_ivar):
        return continuum_ivar / ys

    @staticmethod
    def _noisy_true_spectrum(xs, doppler, continuum_ivar, lxs, ews, sigma):
        ys_true = Spectrum._true_spectrum(xs, doppler, lxs, ews, sigma)
        y_ivars = Spectrum._ivar(ys_true, continuum_ivar)
        ys = ys_true + np.random.normal(size=xs.shape) / np.sqrt(y_ivars)
        return ys, y_ivars


class solarFTS(Spectrum):
    """
    Solar spectrum obtained with the FTS spectrograph, for the quiet Sun (Wallace+1998) or a sunspot umbra(Wallace+1995).
    Source: https://nso.edu/data/historical-archive/

    Args:
        spot (bool, optional):
            If True, get the spectrum for a sunspot. If False, get the spectrum for the quiet Sun. Default is False.
        wave_range (tuple of float, optional):
            Wavelength range to get the spectrum, in Angstrom. Default is (3500, 7500).
        resolution (float, optional):
            If not None, convolve the spectrum to this resolution. Default is None (no convolution).
        air_wave (bool, optional):
            If True, convert the wavelengths from vacuum to air. Default is True.
    """

    def __init__(
        self, spot=False, wave_range=(3500, 7500), resolution=None, air_wave=True
    ) -> None:
        here = os.path.dirname(__file__)
        if spot:
            file = os.path.join(here, "../data/sunspot_FTS.npy")
        else:
            file = os.path.join(here, "../data/quiet_sun_FTS.npy")

        wave, flux = np.load(file)

        if air_wave:
            wave = vacuum_to_air(wave)

        mask = (wave > wave_range[0]) & (wave < wave_range[1])
        wave = wave[mask]
        flux = flux[mask]

        if resolution is not None:
            from scipy.ndimage.filters import gaussian_filter1d

            # resolution R = λ / Δλ => Δλ = λ / R
            inst_profile_sig = np.median(wave) / resolution
            # inst_profile_sig = inst_profile_FWHM / (2 * np.sqrt(2 * np.log(2)))
            flux = gaussian_filter1d(flux, inst_profile_sig)

        super().__init__(wave, flux)
        self.wave_range = wave_range

class Spec_mu(Spectrum):
    """
    A class representing local input spectra defined on a grid of μ values, with wavelength and flux arrays, and methods to manipulate them. 
    The grid of spectra will be linearly interpolated to get the spectrum at any μ value between 0 and 1. 
    Near the limb (μ close to 0), the spectra are set to match the smallest μ value spectrum. 
    Near the disk center (μ close to 1), the spectra can be extrapolated by taking the spectrum at the largest μ value. 
    The spectra must be defined on the same wavelength grid for all μ values.
    
    Args:
        mu_array (array-like):
            Array of μ values where the spectrum is defined, between 0 and 1.
        wavelength (array-like):
            Wavelength array of the spectrum [Angstrom]. Must be the same for all μ values.
        spectra (array-like):
            Array of spectra for each μ value.
        wave_range (tuple of float, optional):
            Wavelength range to get the spectrum, in Angstrom. Default is (4198, 7998).
        air_wave (bool, optional):
            If True, convert the wavelengths from vacuum to air. Default is True.

    Attributes:
        μ (array-like):
            Array of μ values where the spectrum is defined, between 0 and 1.
        wave (array-like):
            Wavelength array of the spectrum [Angstrom].
        flux (array-like):
            Flux array of the spectrum, same shape as wave.
    Outputs:
        A Spectrum object that can be called with a μ value to get the corresponding spectrum, and that can be interpolated to other wavelengths or convolved to other resolutions.
    """
    def __init__(self,
                 mu_array,
                 wavelength,
                 spectra,
                 wave_range=None,
                 air_wave=True
                 ):
        self.μ = mu_array
        wave=wavelength
        flux=spectra

        # wave cuts
        if wave_range is not None:
            mask = (wave > wave_range[0]) & (wave < wave_range[1])
            wave = wave[mask]
            flux = flux[mask]
        else:
            None
            wave = wave
            flux = flux

        nan_check = np.isnan(flux).any()
        # if nan_check:
        #     # remove NaNs
        #     nan_mask = np.zeros_like(wave, dtype=bool)
        #     for i,f in enumerate(flux.T):
        #         flux.T[i]=f/np.max(flux.T[i])

        #     for f in flux.T:
        #         nan_mask = np.logical_or(nan_mask, np.isnan(f))
        #     wave = wave[~nan_mask]
        #     flux = flux[~nan_mask, :]

        # conversions
        wave = wave.astype(float)
        flux = flux.astype(float)

        super().__init__(wave, flux)
        self.wave_range = wave_range
        self.interpolate()

    def interpolate(self):
        self.interp = RegularGridInterpolator((self.μ, self.wave), self.flux.T)

    def __call__(self, mu: float):
        xi = np.c_[np.full(self.wave.size, mu), self.wave]
        return self.interp(xi)

    def to_numba(self):
        return SpectrumNumbaInterpolated(
            self.wave.astype(float), self.flux.astype(float),self.μ.astype(float)
        )

class solarIAGatlas(Spectrum):
    """
    A class representing the Goettingen Solar Atlas, with wavelength and flux arrays, and methods to manipulate them.
    The grid of spectra is linearly interpolated to get the spectrum at any μ value between 0 and 1. 
    Near the limb (μ close to 0), the spectra are set to match the smallest μ value spectrum. 
    Near the disk center (μ close to 1), the spectra can be extrapolated by taking the spectrum at the largest μ value.
    Default: μ = [0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 1]
    Source: http://www.astro.physik.uni-goettingen.de/research/solar-lib/

    Args:
        wave_range (tuple of float, optional):
            Wavelength range to get the spectrum, in Angstrom. Default is (4198, 7998).
        air_wave (bool, optional):
            If True, convert the wavelengths from vacuum to air. Default is True.
    
    Attributes:
        μ (array-like):
            Array of μ values where the spectrum is defined, between 0 and 1.
        wave (array-like):
            Wavelength array of the spectrum [Angstrom].
        flux (array-like):
            Flux array of the spectrum, same shape as wave.
    
    Outputs:
        A Spectrum object that can be called with a μ value to get the corresponding spectrum, and that can be interpolated to other wavelengths or convolved to other resolutions.     
    """
    def __init__(self, wave_range=(4198, 7998), air_wave=True):
        here = os.path.dirname(__file__)
        files = sorted(glob(os.path.join(here, "../data/IAGatlas/*.fits")))

        # need to download the atlas
        if len(files) < 14:
            from .utils import download_goettingen_solar_atlas

            download_goettingen_solar_atlas()

        self.μ = np.array([float(f.split("mu")[1][:-5]) for f in files])
        self.atlas_files = files

        wave_file = os.path.join(here, "../data/IAGatlas/wave.npy")
        if os.path.exists(wave_file):
            wave = np.load(wave_file)
        else:
            wave = fits.getdata(files[0])[0]
            np.save(wave_file, wave)

        flux_file = os.path.join(here, "../data/IAGatlas/flux.npy")
        if os.path.exists(flux_file):
            flux = np.load(flux_file)
        else:
            flux = np.array([fits.getdata(f)[1] for f in files]).T
            np.save(flux_file, flux)

        if air_wave:
            wave = vacuum_to_air(wave)

        # wave cuts
        mask = (wave > wave_range[0]) & (wave < wave_range[1])
        wave = wave[mask]
        flux = flux[mask]

        # remove NaNs
        nan_mask = np.zeros_like(wave, dtype=bool)
        for f in flux.T:
            nan_mask = np.logical_or(nan_mask, np.isnan(f))
        wave = wave[~nan_mask]
        flux = flux[~nan_mask, :]

        # conversions
        wave = wave.astype(float)
        flux = flux.astype(float)

        super().__init__(wave, flux)
        self.wave_range = wave_range
        self.interpolate()

    def interpolate(self):
        self.interp = RegularGridInterpolator((self.μ, self.wave), self.flux.T)

    def __call__(self, mu: float):
        xi = np.c_[np.full(self.wave.size, mu), self.wave]
        return self.interp(xi)

    def to_numba(self):
        return SpectrumNumbaInterpolated(
            self.wave.astype(float), self.flux.astype(float),self.μ.astype(float)
        )


class PHOENIX(Spectrum):
    """
    A class representing a PHOENIX spectrum, with wavelength and flux arrays, and methods to manipulate them.

    Args:
        ar (bool, optional):
            If True, get the spectrum for a spot (with a contrast in temperature). If False, get the spectrum for the quiet photosphere. Default is False.
        wave_range (tuple of float, optional):
            Wavelength range to get the spectrum, in Angstrom. Default is (3500, 7500).
        resolution (float, optional):
            If not None, convolve the spectrum to this resolution. Default is None (no convolution).
        teff (float, optional):
            Effective temperature of the star in Kelvin. Default is 5780 K (solar).
        logg (float, optional):
            Surface gravity of the star in cgs. Default is 4.4 (solar).
        Z (float, optional):
            Metallicity of the star. Default is 0.012 (solar).
        St_alpha (float, optional):
            Alpha element abundance of the star. Default is 0 (solar).
        contrast (float, optional):
            Temperature contrast of the spot in Kelvin. Default is 0 K (no contrast).
        normalize (bool, optional):
            If True, normalize the spectrum by fitting a linear continuum to the 10% highest flux points in the spectrum. Default is False.
        cache (bool, optional):
            If True, save the spectrum to a file and load it if the same parameters are used again. Default is True.
    
    Attributes:
        wave (array-like):
            Wavelength array of the spectrum [Angstrom].
        flux (array-like):
            Flux array of the spectrum, same shape as wave.
    """
    def __init__(
        self,
        ar=False,
        wave_range=(3500, 7500),
        resolution=None,
        teff=5780,
        logg=4.4,
        Z=0.012,
        St_alpha=0,
        contrast=0,
        normalize=False,
        cache=True,
    ) -> None:
        if cache == True:
            read_dict = None
            directory = Path().resolve()
            matching_files = [
                f.name
                for f in directory.iterdir()
                if f.is_file()
                and f.name.startswith("spectrum")
                and f.name.endswith("npz")
            ]
            prop_dict = {
                "ar": ar,
                "wave_range": wave_range,
                "resolution": resolution,
                "teff": teff,
                "logg": logg,
                "Z": Z,
                "St_alpha": St_alpha,
                "contrast": contrast,
                "normalize": normalize,
                "cache": cache,
            }
            if len(matching_files) == 0:
                pass
            else:
                for saved_spec in matching_files:
                    data = np.load(saved_spec, allow_pickle=True)
                    flux_read = data["flux"]
                    wave_read = data["wavelength"]
                    read_dict = data["prop_dict"]
                    if prop_dict == read_dict:
                        flux = flux_read
                        wave = wave_read
                        super().__init__(wave, flux)
                        return None
                    else:
                        pass
        else:
            pass
        from expecto import get_spectrum

        if ar:
            spectrum = get_spectrum(
                T_eff=teff + contrast, log_g=logg, Z=Z, alpha=St_alpha
            )
        else:
            spectrum = get_spectrum(T_eff=teff, log_g=logg, Z=Z, alpha=St_alpha)
        # Read the spectrum
        wave = vacuum_to_air((spectrum.wavelength.value).astype(float))
        flux = (spectrum.flux.value).astype(float)

        mask_0 = (wave > wave_range[0]) & (wave < wave_range[1])

        flux = flux[mask_0]
        wave = wave[mask_0]
        if normalize:
            n = len(flux)
            # Compute 10% of the points in the spectrum
            n_10percent = int(n * 0.1)

            # From the 10% of the points in the spectrum compute the 99 percentile in flux
            mask_thresh_1 = flux[:n_10percent] >= np.percentile(flux[:n_10percent], 99)
            mask_thresh_2 = flux[-n_10percent:] >= np.percentile(
                flux[-n_10percent:], 99
            )

            # Compute the respective points in flux and wavelength
            percent_continuum_flux = np.concatenate(
                (flux[:n_10percent][mask_thresh_1], flux[-n_10percent:][mask_thresh_2])
            )
            percent_continuum_wave = np.concatenate(
                (wave[:n_10percent][mask_thresh_1], wave[-n_10percent:][mask_thresh_2])
            )

            # Fit the points with a first degree polynomial
            slope_coefs = np.polyfit(percent_continuum_wave, percent_continuum_flux, 1)
            slope_spectrum = slope_coefs[0] * wave + slope_coefs[1]

            # Correct the continuum
            flux = flux / slope_spectrum
        else:
            None

        if resolution is not None:
            from scipy.ndimage.filters import gaussian_filter1d

            # resolution R = λ / Δλ => Δλ = λ / R
            inst_profile_sig = np.median(wave) / resolution
            # inst_profile_sig = inst_profile_FWHM / (2 * np.sqrt(2 * np.log(2)))
            flux = gaussian_filter1d(flux, inst_profile_sig)
        if cache == True:
            np.savez(
                "spectrum" + str(uuid.uuid4()) + ".npz",
                wavelength=wave,
                flux=flux,
                prop_dict=prop_dict,
            )
        else:
            pass
        super().__init__(wave, flux)


from functools import partial

from scipy.stats import lognorm, norm, truncnorm, uniform


class distribution_sum:
    def __init__(self, *dists, weights=None):
        self.dists = dists
        self.n = len(dists)

        if weights is not None:
            if not isinstance(weights, (list, tuple, np.ndarray)):
                raise ValueError("weights should be list, tuple, or ndarray")
            if len(weights) != self.n:
                raise ValueError("Wrong number of weights")
            self.weights = weights / np.sum(weights)
        else:
            self.weights = [1.0 / self.n] * self.n

    def rvs(self, *args, **kwargs):
        choice = np.random.choice(np.arange(self.n), p=self.weights)
        return self.dists[choice].rvs(*args, **kwargs)


class ActiveRegionEvolution:
    """
    This class holds information about the evolution of active regions over the
    stellar magnitic cycle.
    
    Args:
        tref (float, optional):
            Reference time for the active region evolution, in years. Default is 0.0.
        isolated_spots_fraction (float, optional):
            Fraction of active regions that are isolated spots (as opposed to groups of spots). Default is 0.4.
    """

    def __init__(self, tref=0.0, isolated_spots_fraction=0.4):
        self.tref = tref

        self.isolated_spots_fraction = isolated_spots_fraction

        # LATITUDE ##

        # # option 1
        # mu, s = 15.1, 7.3
        # a, b = (-90 - mu) / s, (90 - mu) / s
        # self.latitude_distribution = truncnorm(a, b, loc=mu, scale=s)

        # from Perger+2020 https://arxiv.org/abs/2012.01862
        self.latitude_distribution = distribution_sum(
            uniform(-35, 30), uniform(5, 30)
        )

        # LONGITUDE ##

        # # uniform, all longitudes
        # self.longitude_distribution = uniform(-180, 180)

        # active longitude
        self.longitude_distribution = norm(180, 60)

        self.spot_size_distributions = {
            "isolated": lognorm(s=2.14, loc=46.51),
            "groups": lognorm(s=2.49, loc=90.24),
        }

        self.decay_rate_distributions = {
            "isolated": lognorm(s=0.806, loc=2.619),
            "groups": lognorm(s=0.869, loc=3.373),
        }

    def get_lifetime(self, A0, D):
        """
        Calculate the spot lifetime, A0 / D, where A0 is the maximum spot area,
        D is the average decay rate
        """
        return A0 / D

    def generate_spots(self, N=1, time_range=(0, 25)):
        spots = []
        for _ in range(N):
            if np.random.rand() < self.isolated_spots_fraction:
                artype = "isolated"
            else:
                artype = "groups"

            tmax = np.random.uniform(*time_range)
            A0 = self.spot_size_distributions[artype].rvs()
            s = self.msh2size(A0)
            D = self.decay_rate_distributions[artype].rvs()
            lifetime = self.get_lifetime(A0, D)

            lat = self.latitude_distribution.rvs()
            lon = self.longitude_distribution.rvs()

            AR = ActiveRegion(lon, lat, s, 0)
            AR.Amax = s
            AR.tmax = tmax
            AR.lifetime = lifetime
            AR.size = (
                AR.get_size
            )  # partial(triangular, Amax=s, tmax=tmax, lifetime=lifetime)
            spots.append(AR)

        return spots

    def build_interval_tree(self, spots):
        from intervaltree import IntervalTree

        tree = IntervalTree()
        for spot in spots:
            w1, w2 = triangular(
                None, spot.size, spot.tmax, spot.lifetime, return_visible_window=True
            )
            tree[w1:w2] = spot
        return tree

    def msh2size(self, msh):
        """Convert millionth of solar hemisphere (MSH) to linear size of spot"""
        return np.sqrt(2 * 1e-6 * msh)


def triangular(t, Amax, tmax, lifetime, factor=0.1, return_visible_window=False):
    """Linear growth and decay law for active region size

    Arguments
    ---------
    t : float or array
        Time at which to calculate the size
    Amax : float
        Maximum size of the active region
    tmax : float
        Time at which the active region has the maximum size
    lifetime : float
        Total lifetime of the active region
    factor : float, default 0.1
        The active region grows for factor*lifetime and then decays for
        (1-factor)*lifetime
    return_visible_window : bool, default False
        Just return the window when the spot is visible
    """
    if return_visible_window:
        return tmax - factor * lifetime, tmax + (1 - factor) * lifetime

    a = tmax - factor * lifetime
    b = tmax + (1 - factor) * lifetime
    c = tmax
    t = np.atleast_1d(t)

    m1 = t < a

    m2 = ~m1 & (t < c)
    f2 = 2 * (t - a) / ((b - a) * (c - a))

    m3 = ~m1 & ~m2 & (t <= b)
    f3 = 2 * (b - t) / ((b - a) * (b - c))

    pdf = m2 * f2 + m3 * f3
    return Amax * (b - a) * pdf / 2


class CCFFromSpectra(CCF):
    """Build SOAP CCF profile(s) from one spectrum or a μ-grid of spectra.

    Parameters
    ----------
    spectrum : Spectrum or (wave, flux)
        Input spectrum. A SOAP spectrum object must expose one-dimensional
        ``wave`` and either one-dimensional ``flux`` or a two-dimensional
        ``flux`` grid. For a grid, SOAP objects conventionally store
        ``flux.shape == (n_wave, n_mu)`` and provide the matching ``μ`` or
        ``mu`` coordinate. A ``(wave, flux)`` pair accepts either grid layout:
        ``(n_mu, n_wave)`` or ``(n_wave, n_mu)``. Wavelengths must be finite,
        strictly increasing, and expressed in the same units and wavelength
        medium as the template or mask. Flux values must be finite.
    instrument : str or dict, optional
        Optional instrument label or configuration. A string is saved as
        metadata in ``instrument``; it does not load instrument data. A dict
        may provide ``name``, ``resolution``, ``mask``, ``template``,
        ``rv_range``, and ``rv_step``. Non-``None`` keyword values for
        ``mask``, ``template``, and ``resolution`` take precedence over the
        corresponding dict entries. If present, ``rv_range`` and ``rv_step``
        in the dict replace the corresponding keyword/default values.
    mask : (wave, weight) or dict, optional
        Weighted line mask for a weighted-mask CCF. Supply either a pair of
        matching one-dimensional arrays or a dict with ``wave`` and
        ``weight`` keys. Mask wavelengths must use the same units and
        wavelength medium as the input spectrum; weights must be finite.
        Exactly one of ``mask`` and ``template`` must be supplied (directly
        or through ``instrument``).
    template : Spectrum or (wave, flux), optional
        One-dimensional template spectrum for a template-based CCF. It may be
        a spectrum object with ``wave`` and ``flux`` attributes or a pair of
        arrays. It must use the same wavelength units and medium as the input
        spectrum. If ``resolution`` is set, the input spectrum is convolved
        here, so supply a template already sampled and broadened at the
        desired resolution. With ``resolution=None``, no wavelength-space
        instrumental convolution is done by this class.
    rv_range : tuple, optional
        Velocity sampling in km/s: ``(minimum, maximum)`` or
        ``(minimum, maximum, step)``. The maximum is exclusive, as with
        ``numpy.arange``. The resulting grid must contain at least three
        points. The default is ``(-20, 20)``; when only endpoints are given,
        ``rv_step`` sets the step.
    rv_step : float, optional
        Positive velocity step in km/s. Used when ``rv_range`` contains only
        its endpoints; a three-element ``rv_range`` supplies its own step.
    resolution : int, optional
        Positive resolving power ``R = λ / Δλ`` used to convolve each input
        spectrum before cross-correlation. The template is not convolved by
        this class. ``None`` leaves the input spectra unconvolved and marks
        the returned CCF as unconvolved, allowing a later simulation to apply
        its instrumental profile.
    mu : array-like, optional
        One-dimensional, finite, strictly increasing μ coordinate for a 2D
        spectrum grid supplied as arrays. It must have one value per profile.
        A single 1D spectrum must not be given μ coordinates. For a spectrum
        object, coordinates are read from its ``μ`` or ``mu`` attribute when
        this argument is omitted. μ is the projected center-to-limb
        coordinate (usually from 0 at the limb to 1 at disk center).
    normalize : bool, optional
        Normalize each resulting CCF to its continuum, estimated from the
        upper 10% of its RV samples. The RV grid should include continuum
        wings outside the absorption trough. Defaults to True. This is in
        addition to the continuum normalization applied to the input spectra
        before cross-correlation.

    Returns
    -------
    CCFFromSpectra
        A CCF object. A single spectrum produces one profile; a spectrum grid
        produces one profile per μ, all on the shared ``rv`` grid.

    Attributes
    ----------
    rv : astropy.units.Quantity
        Radial-velocity sampling in km/s.
    rv_grid : numpy.ndarray
        The same velocity samples as plain floating-point values in km/s.
    wave : numpy.ndarray
        Validated input wavelength samples.
    mu : numpy.ndarray or None
        Strictly increasing μ coordinates for a grid, or ``None`` for a
        single spectrum.
    ccfs : numpy.ndarray, shape (1, n_rv) or (n_mu, n_rv)
        Final CCF intensity profile(s). A single profile is stored as one row;
        grid rows follow increasing μ.
    ccf : numpy.ndarray
        Alias for ``intensity`` for a single profile or ``intensity_grid`` for
        a μ-grid, retained as a convenient direct CCF representation.
    intensity, intensity_grid : numpy.ndarray
        Inherited CCF fields. ``intensity`` is the single profile (or the
        middle-μ profile for a grid); ``intensity_grid`` is ``None`` for one
        profile and the full ``(n_mu, n_rv)`` array for a grid.
    instrument, resolution, convolved, normalize :
        Configuration metadata and processing flags.

    Processing
    ----------
    Each input spectrum is optionally convolved at ``resolution`` and then
    divided by a linear continuum fit to its brightest 1% of samples. With a
    template, the code cross-correlates the non-negative absorption depths
    ``max(1 - flux, 0)`` of the input and template, removes the outer-RV-wing
    overlap background, and scales by the total template line depth. Matching
    absorption lines therefore form a downward CCF trough with continuum near
    one. With a mask, the weighted-mask CCF routine is used instead. Finally,
    ``normalize=True`` normalizes each profile from the upper 10% of its RV
    samples. This last step assumes the RV range contains continuum wings.

    Notes
    -----
    Input spectra and templates are continuum-normalized before template
    cross-correlation. Template CCFs use absorption-line depths and point
    downward, matching SOAP's CCF convention; the weighted-mask routine
    already returns that orientation. Use :meth:`at_mu` to extract or linearly
    interpolate one profile from a grid; values outside the supplied μ range
    are clamped to the nearest endpoint. A returned profile is a standard
    :class:`CCF` and can be supplied as ``pixel`` or ``pixel_ar`` to
    :class:`SOAP.Simulation`. A full grid passed as ``pixel`` is interpolated
    at each stellar surface element's projected μ. The optional :mod:`iCCF`
    package is only needed when calling :meth:`indicators`.

    Examples
    --------
    Build a single CCF from a spectrum object and a matching template::

        ccf = SOAP.CCFFromSpectra(
            quiet_spectrum,
            template=(quiet_spectrum.wave, quiet_spectrum.flux),
            rv_range=(-30.0, 30.5, 0.5),
            resolution=None,
        )
        ccf.plot()

    Build a μ-dependent grid from ``spec_mu`` (whose ``flux`` is shaped
    ``(n_wave, n_mu)`` and carries its μ coordinates)::

        ccf_grid = SOAP.CCFFromSpectra(
            spec_mu,
            template=(spec_mu.wave, spec_mu.flux[:, 0]),
            rv_range=(-30.0, 30.5, 0.5),
            resolution=None,
        )
        profile_at_half = ccf_grid.at_mu(0.5)
        # ccf_grid.ccfs has shape (n_mu, n_rv)
    """

    def __init__(
        self,
        spectrum,
        instrument=None,
        mask=None,
        template=None,
        rv_range=(-20.0, 20.0),
        rv_step=0.5,
        resolution=None,
        mu=None,
        normalize=True,
    ):
        config = instrument if isinstance(instrument, dict) else {}
        self.instrument = config.get("name") if config else instrument
        mask = mask if mask is not None else config.get("mask")
        template = template if template is not None else config.get("template")
        resolution = resolution if resolution is not None else config.get("resolution")
        rv_range = config.get("rv_range", rv_range)
        rv_step = config.get("rv_step", rv_step)

        if (mask is None) == (template is None):
            raise ValueError("Provide exactly one of `mask` or `template`.")
        if resolution is not None and (not np.isfinite(resolution) or resolution <= 0):
            raise ValueError("resolution must be a positive resolving power.")

        if len(rv_range) == 3:
            rv_min, rv_max, rv_step = rv_range
        elif len(rv_range) == 2:
            rv_min, rv_max = rv_range
        else:
            raise ValueError("rv_range must be (min, max) or (min, max, step).")
        if not np.isfinite(rv_step) or rv_step <= 0 or rv_max <= rv_min:
            raise ValueError("Require rv_max > rv_min and a positive rv_step.")
        self.rv_min = float(rv_min)
        self.rv_max = float(rv_max)
        self.rv_step = float(rv_step)
        self.rv_grid = np.arange(float(rv_min), float(rv_max), float(rv_step))
        if self.rv_grid.size < 3:
            raise ValueError("The RV grid must contain at least three points.")
        self.rv = self.rv_grid * kms
        self.resolution = resolution
        self.convolved = resolution is not None
        self.normalize = bool(normalize)

        wave, flux, mu_grid = self._read_spectrum(spectrum, mu)
        self.wave = wave
        self.mu = mu_grid
        if resolution is not None:
            flux = np.ascontiguousarray(
                [ip_convolution(wave, profile, int(resolution))[1] for profile in flux],
                dtype=np.float64,
            )
        flux = np.ascontiguousarray(
            [self._normalize_spectrum_continuum(wave, profile) for profile in flux],
            dtype=np.float64,
        )

        if mask is not None:
            mask_wave, mask_weight = self._read_mask(mask)
            self.ccfs = self._ccf_from_mask(
                wave, flux, mask_wave, mask_weight
            )
        else:
            template_wave, template_flux = self._read_template(template)
            template_flux = self._normalize_spectrum_continuum(
                template_wave, template_flux
            )
            self.ccfs = self._ccf_from_template(
                wave, flux, template_wave, template_flux
            )

        ccf_input = self.ccfs if self.mu is not None else self.ccfs[0]
        CCF.__init__(
            self,
            self.rv,
            ccf_input,
            normalize=self.normalize,
            convolved=self.convolved,
            mu=self.mu,
        )
        self.ccfs = (
            self.intensity_grid
            if self.intensity_grid is not None
            else self.intensity[None, :]
        )
        self.ccf = self.intensity_grid if self.intensity_grid is not None else self.intensity

    @staticmethod
    def _read_spectrum(spectrum, mu):
        if isinstance(spectrum, (tuple, list)) and len(spectrum) == 2:
            wave, flux = spectrum
        else:
            if not hasattr(spectrum, "wave") or not hasattr(spectrum, "flux"):
                raise TypeError("spectrum must expose `wave` and `flux` arrays.")
            wave, flux = spectrum.wave, spectrum.flux
            if mu is None:
                mu = getattr(spectrum, "μ", getattr(spectrum, "mu", None))

        wave = np.ascontiguousarray(np.asarray(wave, dtype=np.float64))
        flux = np.asarray(flux, dtype=np.float64)
        if wave.ndim != 1 or wave.size < 3:
            raise ValueError("wavelength must be a 1D array with at least 3 points.")
        if np.any(~np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
            raise ValueError("wavelength values must be finite and strictly increasing.")

        if flux.ndim == 1:
            flux = flux[None, :]
            if mu is not None:
                raise ValueError("mu coordinates were supplied for a single spectrum.")
            mu_grid = None
        elif flux.ndim == 2:
            if mu is None:
                raise ValueError("A 2D spectrum grid must provide μ coordinates.")
            mu_grid = np.ascontiguousarray(np.asarray(mu, dtype=np.float64))
            if mu_grid.ndim != 1 or mu_grid.size < 1:
                raise ValueError("mu must be a one-dimensional coordinate array.")
            if flux.shape[1] == wave.size and flux.shape[0] == mu_grid.size:
                pass
            elif flux.shape[0] == wave.size and flux.shape[1] == mu_grid.size:
                flux = flux.T
            else:
                raise ValueError(
                    "Grid flux shape must match wavelength and mu dimensions."
                )
            if np.any(~np.isfinite(mu_grid)) or np.any(np.diff(mu_grid) <= 0):
                raise ValueError("mu values must be finite and strictly increasing.")
        else:
            raise ValueError("flux must be a 1D spectrum or a 2D spectrum grid.")

        if np.any(~np.isfinite(flux)):
            raise ValueError("Spectrum flux must contain only finite values.")
        return wave, np.ascontiguousarray(flux), mu_grid

    @staticmethod
    def _read_mask(mask):
        if isinstance(mask, dict):
            try:
                mask_wave, mask_weight = mask["wave"], mask["weight"]
            except KeyError as exc:
                raise ValueError("Mask dictionaries need `wave` and `weight` keys.") from exc
        else:
            try:
                mask_wave, mask_weight = mask
            except (TypeError, ValueError) as exc:
                raise ValueError("mask must be a (wave, weight) pair or dict.") from exc

        mask_wave = np.ascontiguousarray(np.asarray(mask_wave, dtype=np.float64))
        mask_weight = np.ascontiguousarray(np.asarray(mask_weight, dtype=np.float64))
        if mask_wave.ndim != 1 or mask_weight.shape != mask_wave.shape:
            raise ValueError("Mask wavelengths and weights must be matching 1D arrays.")
        if mask_wave.size < 1 or np.any(~np.isfinite(mask_wave)):
            raise ValueError("Mask wavelengths must be finite and non-empty.")
        if np.any(np.diff(mask_wave) <= 0):
            raise ValueError("Mask wavelengths must be strictly increasing.")
        if np.any(~np.isfinite(mask_weight)):
            raise ValueError("Mask weights must be finite.")
        return mask_wave, mask_weight

    @staticmethod
    def _read_template(template):
        if isinstance(template, (tuple, list)) and len(template) == 2:
            wave, flux = template
        else:
            if not hasattr(template, "wave") or not hasattr(template, "flux"):
                raise TypeError("template must expose `wave` and `flux` arrays.")
            wave, flux = template.wave, template.flux
        wave = np.ascontiguousarray(np.asarray(wave, dtype=np.float64))
        flux = np.ascontiguousarray(np.asarray(flux, dtype=np.float64))
        if wave.ndim != 1 or flux.ndim != 1 or flux.shape != wave.shape:
            raise ValueError("Template wavelength and flux must be matching 1D arrays.")
        if wave.size < 3 or np.any(~np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
            raise ValueError("Template wavelengths must be finite and increasing.")
        if np.any(~np.isfinite(flux)):
            raise ValueError("Template flux must contain only finite values.")
        return wave, flux

    @staticmethod
    def _normalize_spectrum_continuum(wave, flux):
        """Divide a spectrum by a linear continuum fit to its top 1% samples."""
        n_continuum = max(2, int(np.ceil(0.01 * flux.size)))
        continuum_indices = np.argpartition(flux, -n_continuum)[-n_continuum:]
        continuum_fit = np.polyfit(
            wave[continuum_indices], flux[continuum_indices], deg=1
        )
        continuum = np.polyval(continuum_fit, wave)
        if np.any(~np.isfinite(continuum)) or np.any(continuum <= 0):
            raise ValueError("Could not fit a positive spectral continuum.")
        return flux / continuum

    def _ccf_from_mask(self, wave, flux_grid, mask_wave, mask_weight):
        from .fast_starspot import calculate_ccf_with_mask

        rv_m_s = np.array(
            [self.rv_min * 1e3, self.rv_max * 1e3, self.rv_step * 1e3],
            dtype=np.float64,
        )
        profiles = []
        for flux in flux_grid:
            rv_m_s_out, profile, _ = calculate_ccf_with_mask(
                wave, flux, mask_wave, mask_weight, rv_m_s
            )
            if rv_m_s_out.size != self.rv_grid.size:
                raise RuntimeError("Mask CCF velocity grid differs from requested grid.")
            profiles.append(profile)
        return np.ascontiguousarray(profiles, dtype=np.float64)

    def _ccf_from_template(self, wave, flux_grid, template_wave, template_flux):
        from .fast_starspot import calculate_ccf

        template_line_depth = np.maximum(1.0 - template_flux, 0.0)
        template_weight = np.sum(template_line_depth)
        if not np.isfinite(template_weight) or template_weight <= 0:
            raise ValueError("The template has no absorption lines to cross-correlate.")

        rv_min = self.rv_min * 1e3
        # calculate_ccf internally uses arange(rvmin, rvmax + rvstep, rvstep),
        # so provide the last requested sample rather than the exclusive bound.
        rv_max = self.rv_grid[-1] * 1e3
        rv_step = self.rv_step * 1e3
        profiles = []
        for flux in flux_grid:
            line_depth = np.maximum(1.0 - flux, 0.0)
            rv_m_s_out, line_correlation = calculate_ccf(
                wave,
                line_depth,
                template_wave,
                template_line_depth,
                rvmin=rv_min,
                rvmax=rv_max,
                rvstep=rv_step,
            )
            if rv_m_s_out.size != self.rv_grid.size:
                raise RuntimeError("Template CCF velocity grid differs from requested grid.")
            # Remove the line-overlap background measured in the outer RV
            # wings, then divide by total template line weight. The resulting
            # continuum is 1 and aligned absorption lines make a downward dip.
            n_wing = max(1, int(np.ceil(0.1 * line_correlation.size)))
            wing_correlation = np.concatenate(
                (line_correlation[:n_wing], line_correlation[-n_wing:])
            )
            continuum = np.median(wing_correlation)
            profiles.append(
                1.0 - (line_correlation - continuum) / template_weight
            )
        return np.ascontiguousarray(profiles, dtype=np.float64)

    def at_mu(self, mu=None):
        """Return the CCF at ``mu`` as a SOAP :class:`CCF` object.

        For a single input spectrum, omit ``mu``. For a μ grid, interpolation
        is linear between adjacent CCFs and clamps outside the tabulated grid.
        """
        if self.mu is None:
            if mu is not None:
                raise ValueError("mu is only valid when the input is a spectrum grid.")
            profile = self.ccfs[0]
        else:
            if mu is None or not np.isfinite(mu):
                raise ValueError("Provide a finite mu value for a spectrum grid.")
            profile = _blend_rows(
                float(mu), self.mu, np.ascontiguousarray(self.ccfs)
            )
        return CCF(self.rv, profile, normalize=False, convolved=self.convolved)

    def indicators(self, mu=None, **kwargs):
        """Measure line-profile indicators with :class:`iCCF.Indicators`."""
        from iCCF import Indicators

        ccf = self.at_mu(mu)
        return Indicators(self.rv_grid.copy(), ccf.intensity.copy(), **kwargs)
