from copy import deepcopy as dpcy
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes
from matplotlib.animation import FuncAnimation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Polygon, Wedge
from SOAP.fast_starspot import ld, ar_init, ar_phase,ar_area
from SOAP.utils import planet_gradient_2, star_gradient, star_gradient_flux,transgrad, transit_durations

# Set font size for plots
matplotlib.rc("font", size=16)

def ld_masked(ys, zs, coeffs, law):
    n = len(ys)
    mu_out = np.empty(n)
    I_out  = np.empty(n)
    for i in range(n):
        mu_out[i], I_out[i] = ld(ys[i], zs[i], coeffs, law)
    return mu_out, I_out

def visualize(sim, out, plot_type, lim=None, ref_wave=None, plot_lims=None, show_data=True):
    # Phases and basic outputs
    psi = out.psi
    flux = out.flux.value
    if sim.has_planet:
        psi_i = dpcy(out.psi) * sim.star.prot / sim.planet.P
        xyz = sim.xyzplanet
        y, z = np.array(xyz).T[1:]
    else:
        psi_i = out.psi

    # Grid resolution, geometry, and arrays (match animate)
    grid_res = 0.003
    Vsini = (2 * np.pi * sim.star.radius.value * 696340) / (sim.star.prot.value * 24 * 3600)
    i = np.radians(sim.star.incl.value)

    ys = np.linspace(-1.5, 1.5, int(max(2, 1.0 / grid_res)))
    zs = np.linspace(-1.5, 1.5, int(max(2, 1.0 / grid_res)))
    val = np.nan * np.zeros((len(ys), len(zs)))
    alpha = np.nan * np.zeros((len(ys), len(zs)))

    # Stellar surface velocities + limb darkening (match animate)
    sin_i = np.sin(i)
    cos_i = np.cos(i)
    Y, Z = np.meshgrid(ys, zs)
    r2 = Y**2 + Z**2
    mask = r2 <= 1.0

    r_cos = np.sqrt(1.0 - r2[mask])
    latitude = Z[mask] * sin_i + r_cos * cos_i
    delta_z = Vsini * (1.0 - sim.star.diffrotB * latitude**2 - sim.star.diffrotC * latitude**4)
    delta = Y[mask] * delta_z * sin_i + (sim.star.cb1 / 1000) * r_cos

    val[mask] = delta
    alpha[mask] = ld_masked(Y[mask], Z[mask], np.array(sim.star.coeffs, dtype=np.float64), sim.star.law)[1]

    # Figure and axes (match relative sizes to animate)
    if show_data:
        fig, axs = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.35]}, constrained_layout=True)
    else:
        fig, axs = plt.subplots(1, 2, figsize=(8, 6), gridspec_kw={"width_ratios": [1, 0.0001]}, constrained_layout=True)

    # Choose plot data based on plot_type (align semantics with animate)
    if plot_type == "rv":
        rv = out.rv.value
        data_to_plot = val
        points_to_plot = rv * 1000
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient
    elif plot_type == "flux":
        data_to_plot = alpha
        points_to_plot = flux
        color_label = "Local normalized flux"
        cmap_s = star_gradient_flux
    elif plot_type == "tr":
        data_to_plot = val
        # Use sim.pixel_trans as in animate; plot as Absorption (%) on right
        points_to_plot = sim.pixel_trans
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient
    elif plot_type == "shadow":
        data_to_plot = val
        points_to_plot = sim.master_out_fw - sim.integrated_spectra_fw
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient
    else:
        raise ValueError("Invalid plot_type. Choose 'rv', 'flux', 'tr', or 'shadow'.")

    # Extent/origin consistent with animate
    extent = (-1.5, 1.5, -1.5, 1.5)
    origin = "upper"

    # Left: base star image
    im_star = axs[0].imshow(data_to_plot, cmap=cmap_s, extent=extent, origin=origin)
    axs[0].set_aspect("equal")
    axs[0].set_xlabel(r"$R_{\star}$")
    axs[0].set_ylabel(r"$R_{\star}$")

    # Planet phases and mask, consistent with animate
    if sim.has_planet:
        tr_dur,tr_ingress_egress = transit_durations(sim)
        planet_phases = psi_i
        phase_mask = np.logical_or(planet_phases < -1.1 * tr_dur / 2, planet_phases > 1.1 * tr_dur / 2)
    else:
        planet_phases = psi_i
        # No planet: use inner half range for color normalization similar to animate's no-planet branch
        phase_mask = np.zeros_like(planet_phases, dtype=bool)

    # Draw the transit chord if planet present
    if sim.has_planet:
        chord_line, = axs[0].plot(y, z, "--k")
    else:
        None
        #chord_line, = axs[0].plot([], [], "--k")
    axs[0].set_xlim(-1.5, 1.5)
    axs[0].set_ylim(-1.5, 1.5)
    # Draw smooth vector annuli along the visible transit chord.
    artists_planet = []
    if sim.has_planet and np.any(~phase_mask):
        sel = np.arange(len(psi))[~phase_mask]
        cmap = planet_gradient_2
        vmin_phase = np.min(planet_phases[~phase_mask])
        vmax_phase = np.max(planet_phases[~phase_mask])
        norm = Normalize(vmin=vmin_phase, vmax=vmax_phase)
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        for i_frame, idx in enumerate(sel):
            cx, cy = sim.xyzplanet[idx][1], -sim.xyzplanet[idx][2]
            ring = Wedge(
                (cx, cy), sim.planet.Rp.value, 0, 360,
                width=0.2 * sim.planet.Rp.value,
                facecolor=cmap(norm(planet_phases[idx])),
                edgecolor="none", alpha=0.9, zorder=3,
            )
            axs[0].add_patch(ring)
            artists_planet.append(ring)

        # Spots consistent with animate: draw once per phase overlay if desired
        if len(sim.active_regions) != 0:
            # Use the first unmasked phase to position spots (static snapshot choice)
            for idx0 in sel:
                for j in sim.active_regions:
                    spot = ar_init(j.size, (j.lon).value, (j.lat).value, (sim.star.incl).value, 40)
                    ar_phase_position = ar_phase(spot, (sim.star.incl).value, out.psi[idx0])
                    if j.active_region_type == 0:
                        facecolor = "black"
                    else:
                        facecolor = "yellow"
                    polygon = Polygon(
                        np.array([ar_phase_position[:, 1], ar_phase_position[:, 2]]).T,
                        closed=True,
                        facecolor=facecolor,
                    )
                    axs[0].add_patch(polygon)

    # Right panel behavior consistent with animate
    cmap_phase = planet_gradient_2
    if show_data:
        if plot_type in ("tr", "shadow") and sim.has_planet and np.any(~phase_mask):
            if sim._ccf_mode==False:
                x_array=sim.pixel.wave
                x_ref=ref_wave
                xlabel=r"$\lambda$+" + str(ref_wave) + "(" + r"$\AA$" + ")" if ref_wave != 0 else r"$\lambda$"+ "(" + r"$\AA$" + ")"
            else:
                x_array=sim.pixel.rv.value
                x_ref=ref_wave
                xlabel="RV " + str(ref_wave) + "(" + "km/s" + ")" if ref_wave != 0 else "RV " + "(" + "km/s" + ")"
            # Set up phase-colored series
            vmin_phase = np.min(planet_phases[~phase_mask])
            vmax_phase = np.max(planet_phases[~phase_mask])
            norm = Normalize(vmin=vmin_phase, vmax=vmax_phase)

            x_right = x_array - x_ref if x_ref is not None else x_array * 0.0
            for i_frame, idx in enumerate(np.where(~phase_mask)[0]):
                color_i = cmap_phase(norm(planet_phases[idx]))
                if plot_type == "tr":
                    ydat = (1 - points_to_plot[idx]) * 100
                    axs[1].plot(x_right, ydat, color=color_i, alpha=0.9)
                    axs[1].set_ylabel("Absorption (%)")
                else:
                    ydat = points_to_plot[idx]
                    axs[1].plot(x_right, ydat, color=color_i, alpha=0.9)
                    axs[1].set_ylabel("Flux")
            axs[1].set_xlabel(xlabel)
            if lim is not None:
                axs[1].set_xlim(lim[0] - (ref_wave or 0.0), lim[1] - (ref_wave or 0.0))
            else:
                axs[1].set_xlim(np.min(x_array), np.max(x_array))
            if plot_lims is not None:
                axs[1].set_ylim(plot_lims[0], plot_lims[1])
            sm2 = ScalarMappable(cmap=cmap_phase, norm=norm)
            sm2.set_array([])
            cb2 = fig.colorbar(sm2, ax=axs[1], orientation="vertical", fraction=0.05, pad=0.04)
            cb2.set_label("Orbital Phase", rotation=270, labelpad=16)
        else:
            # RV/flux time series or no-planet
            if plot_type == "rv":
                axs[1].set_ylabel("RV [m/s]")
            elif plot_type == "flux":
                axs[1].set_ylabel("Flux")
            # Scatter all points in black plus highlight in color if planet phases exist
            axs[1].plot(psi_i[phase_mask], points_to_plot[phase_mask], "o", color="k")
            axs[1].axvspan(-tr_dur/2., tr_dur/2., alpha=0.1, color='orange')
            axs[1].axvspan(-tr_ingress_egress/2., tr_ingress_egress/2., alpha=0.1, color='orange')
            if sim.has_planet and np.any(~phase_mask):
                vmin_phase = np.min(planet_phases[~phase_mask])
                vmax_phase = np.max(planet_phases[~phase_mask])
                norm = Normalize(vmin=vmin_phase, vmax=vmax_phase)

                # Plot all points with corresponding colors
                colors = cmap_phase(norm(psi_i[~phase_mask]))
                axs[1].scatter(psi_i[~phase_mask], points_to_plot[~phase_mask], marker="o", color=colors, zorder=5, edgecolor='k')

                sm2 = ScalarMappable(cmap=cmap_phase, norm=norm)
                sm2.set_array([])
                cb2 = fig.colorbar(sm2, ax=axs[1], orientation="vertical", fraction=0.05, pad=0.04)
                cb2.set_label("Orbital Phase", rotation=270, labelpad=16)
            axs[1].set_xlabel("Orbital Phase")
    else:
        axs[1].set_axis_off()

    # Left colorbar consistent with animate
    cb1 = fig.colorbar(im_star, ax=axs[0], orientation="vertical", fraction=0.05, pad=0.04)
    cb1.set_label(color_label, rotation=270, labelpad=16)

    # Optional: add the same stellar latitude/longitude guides as in animate
    latitudes = [-60, -30, 0, 30, 60]
    for lat in latitudes:
        y_lat, z_lat, mask_lat = latitude_circle(lat, np.pi/2 - i)
        plot_visible_arcs(axs[0], y_lat, z_lat, mask_lat, color='k', linestyle='--', linewidth=0.5, alpha=0.7)
    longitudes = [-120, -150, -90, -60, -30, 0, 30, 60, 90, 120, 150, 180]
    for lon in longitudes:
        y_lon, z_lon = longitude_line(lon, np.pi/2 - i)
        mask_line = y_lon**2 + z_lon**2 <= 1.0
        axs[0].plot(y_lon[mask_line], z_lon[mask_line], color='k', linestyle=':', linewidth=0.5, alpha=0.7)

    # Global layout pads similar to animate
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, hspace=0.02, wspace=0.02)

def animate_visualization(
    sim, out, plot_type, lim, ref_wave, plot_lims,
    interval=100, repeat=True, frame_step=1, master_spectrum=None
):
    """
    Animate stellar surface and spectra.

    Parameters
    ----------
    plot_type : {"rv", "flux", "tr", "shadow", "spectrum"}
        Select the animated series shown next to the stellar surface.
        ``"spectrum"`` requires a spectrum-mode simulation after
        :meth:`SOAP.Simulation.calculate_signal`; it updates the disk-integrated
        spectrum at each output phase.
    master_spectrum : Spectrum, (wave, flux), or array-like, optional
        Static reference spectrum used to divide each simulated spectrum in
        spectrum mode. A spectrum object must expose one-dimensional ``wave``
        and ``flux`` arrays; a pair supplies those arrays directly. A
        one-dimensional flux array is interpreted on ``sim.pixel.wave``.
        Differently sampled reference spectra are interpolated onto the
        simulation wavelength grid and must cover its full range. Only used
        with ``plot_type="spectrum"``.

    Active regions use the original SOAP ar_init()/ar_phase()
    geometry. They are rendered as rasterized masks with imshow;
    no Polygon/Patch objects are used.
    """

    if isinstance(frame_step, (bool, np.bool_)) or not isinstance(
        frame_step, (int, np.integer)
    ) or frame_step < 1:
        raise ValueError("frame_step must be a positive integer")

    psi = np.asarray(out.psi)
    flux = out.flux.value

    # ======================================================================
    # Basic quantities
    # ======================================================================

    if sim.has_planet:

        psi_i = dpcy(out.psi) * sim.star.prot / sim.planet.P

        xyz = sim.xyzplanet
        y, z = np.array(xyz).T[1:]

    else:

        psi_i = psi

    # ======================================================================
    # Stellar grid
    # ======================================================================

    # Use the simulation raster resolution; a 10x increase multiplies the
    # memory and per-frame pixel work by 100.
    grid_res = 1 / sim.grid

    Vsini = (
        2
        * np.pi
        * sim.star.radius.value
        * 696340
        / (sim.star.prot.value * 24 * 3600)
    )

    i = np.radians(
        sim.star.incl.value
    )

    ys = np.linspace(
        -1.5,
        1.5,
        int(max(2, 1.0 / grid_res))
    )

    zs = np.linspace(
        -1.5,
        1.5,
        int(max(2, 1.0 / grid_res))
    )

    # The spot raster is drawn in a roughly 600 px-wide panel. A much larger
    # mask adds substantial per-frame work without improving the displayed
    # result, so keep it near screen resolution with modest oversampling.
    overlay_size = min(max(len(ys), 600), 900)
    spot_ys = np.linspace(-1.5, 1.5, overlay_size)
    spot_zs = np.linspace(-1.5, 1.5, overlay_size)
    spot_y_grid, spot_z_grid = np.meshgrid(spot_ys, spot_zs)
    spot_mask = spot_y_grid**2 + spot_z_grid**2 <= 1.0

    Y, Z = np.meshgrid(
        ys,
        zs
    )

    # ======================================================================
    # Stellar surface
    # ======================================================================

    val = np.nan * np.zeros_like(Y)
    alpha = np.nan * np.zeros_like(Y)

    sin_i = np.sin(i)
    cos_i = np.cos(i)

    r2 = Y**2 + Z**2

    mask = r2 <= 1.0

    r_cos = np.sqrt(
        1.0 - r2[mask]
    )

    latitude = (
        Z[mask] * sin_i
        + r_cos * cos_i
    )

    delta_z = Vsini * (
        1.0
        - sim.star.diffrotB * latitude**2
        - sim.star.diffrotC * latitude**4
    )

    delta = (
        Y[mask] * delta_z * sin_i
        + (sim.star.cb1 / 1000.0) * r_cos
    )

    val[mask] = delta

    alpha[mask] = ld_masked(
        Y[mask],
        Z[mask],
        np.array(
            sim.star.coeffs,
            dtype=np.float64
        ),
        sim.star.law
    )[1]

    # ======================================================================
    # Data to plot
    # ======================================================================

    if plot_type == "rv":

        data_to_plot = val
        points_to_plot = out.rv.value * 1000
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient

    elif plot_type == "flux":

        data_to_plot = alpha
        points_to_plot = flux
        color_label = "Local normalized flux"
        cmap_s = star_gradient_flux

    elif plot_type == "tr":

        data_to_plot = val
        points_to_plot = sim.pixel_trans
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient

    elif plot_type == "shadow":

        data_to_plot = val
        points_to_plot = (
            sim.master_out_fw
            - sim.integrated_spectra_fw
        )
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient

    elif plot_type == "spectrum":

        if sim._ccf_mode:
            raise ValueError("plot_type='spectrum' requires a spectrum-mode simulation.")
        if not hasattr(sim, "pixel_tot"):
            raise ValueError("Run calculate_signal before animating spectra.")
        data_to_plot = val
        points_to_plot = np.asarray(sim.pixel_tot)
        if points_to_plot.ndim != 2 or points_to_plot.shape[0] != len(psi):
            raise ValueError("The simulated spectrum time series must have shape (n_phase, n_wave).")
        if master_spectrum is None:
            master_wave = master_flux = None
        elif hasattr(master_spectrum, "wave") and hasattr(master_spectrum, "flux"):
            master_wave = np.asarray(master_spectrum.wave, dtype=float)
            master_flux = np.asarray(master_spectrum.flux, dtype=float)
        elif isinstance(master_spectrum, dict):
            try:
                master_wave = np.asarray(master_spectrum["wave"], dtype=float)
                master_flux = np.asarray(master_spectrum["flux"], dtype=float)
            except KeyError as exc:
                raise ValueError("master_spectrum dictionaries need 'wave' and 'flux'.") from exc
        elif isinstance(master_spectrum, (tuple, list)) and len(master_spectrum) == 2:
            master_wave = np.asarray(master_spectrum[0], dtype=float)
            master_flux = np.asarray(master_spectrum[1], dtype=float)
        else:
            master_flux = np.asarray(master_spectrum, dtype=float)
            master_wave = np.asarray(sim.pixel.wave, dtype=float)
        if master_spectrum is not None:
            if (
                master_wave.ndim != 1
                or master_flux.ndim != 1
                or master_wave.shape != master_flux.shape
                or master_wave.size < 2
                or np.any(~np.isfinite(master_wave))
                or np.any(~np.isfinite(master_flux))
                or np.any(np.diff(master_wave) <= 0)
                or np.any(master_flux <= 0)
            ):
                raise ValueError("master_spectrum must contain matching finite 1D wavelengths and positive fluxes.")
            simulation_wave = np.asarray(sim.pixel.wave, dtype=float)
            if master_wave[0] > simulation_wave[0] or master_wave[-1] < simulation_wave[-1]:
                raise ValueError("master_spectrum must cover the full simulation wavelength range.")
            master_flux = np.interp(simulation_wave, master_wave, master_flux)
            points_to_plot = points_to_plot / master_flux[None, :]
        color_label = "Local RV (km/s)"
        cmap_s = star_gradient

    elif master_spectrum is not None:

        raise ValueError("master_spectrum is only supported with plot_type='spectrum'.")

    else:

        raise ValueError(
            "Invalid plot_type. "
            "Choose 'rv', 'flux', 'tr', 'shadow', or 'spectrum'."
        )

    # ======================================================================
    # Transit
    # ======================================================================

    tr_dur, tr_ingress_egress = transit_durations(
        sim
    )

    if sim.has_planet:

        planet_phases = psi_i

        phase_mask = np.logical_or(
            planet_phases < -1.1 * tr_dur / 2,
            planet_phases > 1.1 * tr_dur / 2
        )

    else:

        planet_phases = psi

        phase_mask = np.zeros(
            len(psi),
            dtype=bool
        )

    # ======================================================================
    # Planet
    # ======================================================================

    cmap = planet_gradient_2

    if sim.has_planet and np.any(~phase_mask):

        vmin_phase = np.min(
            planet_phases[~phase_mask]
        )

        vmax_phase = np.max(
            planet_phases[~phase_mask]
        )

    else:

        vmin_phase = np.min(
            planet_phases
        )

        vmax_phase = np.max(
            planet_phases
        )

        if vmin_phase == vmax_phase:

            vmin_phase -= 1
            vmax_phase += 1

    norm = Normalize(
        vmin=vmin_phase,
        vmax=vmax_phase
    )

    sm = ScalarMappable(
        cmap=cmap,
        norm=norm
    )

    sm.set_array([])

    if sim.has_planet and plot_type != "spectrum":
        animation_indices = np.arange(len(psi))[~phase_mask]
    else:
        animation_indices = np.arange(len(psi))

    # Rendering fewer frames makes notebook HTML generation much faster,
    # especially when active-region masks are recalculated each frame.
    sel = animation_indices[::frame_step]

    # ======================================================================
    # ACTIVE REGIONS
    # ======================================================================

    # Keep the original SOAP construction.
    #
    # ar_init() defines the active-region geometry.
    # ar_phase() rotates/projects the geometry.
    #
    # Active regions are rasterized; the planet is drawn as a vector annulus.

    spots = []

    for j in sim.active_regions:

        spot = ar_init(
            j.size,
            j.lon.value,
            j.lat.value,
            sim.star.incl.value,
            600
        )

        spots.append(
            (
                spot,
                j.active_region_type
            )
        )

    # ======================================================================
    # Figure
    # ======================================================================

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(16, 6),
        gridspec_kw={
            "width_ratios": [1, 1.35]
        },
        constrained_layout=True
    )

    extent = (
        -1.5,
        1.5,
        -1.5,
        1.5
    )

    # IMPORTANT:
    #
    # The stellar coordinates have Z increasing upwards.
    # Therefore imshow must use origin="lower".
    #
    origin = "lower"

    # ======================================================================
    # Stellar image
    # ======================================================================

    im_star = axs[0].imshow(
        data_to_plot,
        cmap=cmap_s,
        extent=extent,
        origin=origin
    )

    axs[0].set_aspect("equal")

    axs[0].set_xlabel(
        r"$R_{\star}$"
    )

    axs[0].set_ylabel(
        r"$R_{\star}$"
    )

    # ======================================================================
    # Planet
    # ======================================================================

    if sim.has_planet:

        first_planet_idx = sel[0] if len(sel) else 0
        first_planet_phase = (
            cmap(norm(planet_phases[first_planet_idx]))
            if len(sel)
            else cmap(0.5)
        )
        cx, cy = xyz[first_planet_idx][1], -xyz[first_planet_idx][2]
        im_planet = Wedge(
            (cx, cy),
            sim.planet.Rp.value,
            0,
            360,
            width=0.2 * sim.planet.Rp.value,
            facecolor=first_planet_phase,
            edgecolor="none",
            alpha=0.9,
            zorder=5,
        )
        axs[0].add_patch(im_planet)

        chord_line, = axs[0].plot(
            y,
            z,
            "--k"
        )

    # ======================================================================
    # Latitude lines
    # ======================================================================

    latitudes = [
        -60,
        -30,
        0,
        30,
        60
    ]

    for lat in latitudes:

        y_lat, z_lat, mask_lat = latitude_circle(
            lat,
            np.pi / 2 - i
        )

        plot_visible_arcs(
            axs[0],
            y_lat,
            z_lat,
            mask_lat,
            color="k",
            linestyle="--",
            linewidth=0.5,
            alpha=0.7
        )

    # ======================================================================
    # Longitude lines
    # ======================================================================

    longitudes = [
        -120,
        -150,
        -90,
        -60,
        -30,
        0,
        30,
        60,
        90,
        120,
        150,
        180
    ]

    for lon in longitudes:

        y_lon, z_lon = longitude_line(
            lon,
            np.pi / 2 - i
        )

        mask_line = (
            y_lon**2
            + z_lon**2
            <= 1.0
        )

        axs[0].plot(
            y_lon[mask_line],
            z_lon[mask_line],
            color="k",
            linestyle=":",
            linewidth=0.5,
            alpha=0.7
        )

    axs[0].set_xlim(
        -1.5,
        1.5
    )

    axs[0].set_ylim(
        -1.5,
        1.5
    )

    # ======================================================================
    # Active-region raster images
    # ======================================================================

    spot_images = []

    for spot, active_region_type in spots:

        ar_data = np.zeros(
            (
                len(spot_zs),
                len(spot_ys),
                4
            ),
            dtype=np.uint8
        )

        # Original colours
        if active_region_type == 0:

            # Spot
            ar_data[:, :, 0:3] = 0

        else:

            # Facula
            ar_data[:, :, 0:3] = 255

        ar_data[:, :, 3] = 0

        im_spot = axs[0].imshow(
            ar_data,
            extent=extent,
            origin=origin,
            interpolation="bilinear",
            zorder=4
        )

        spot_images.append(
            im_spot
        )

    # ======================================================================
    # Rasterise SOAP active-region geometry
    # ======================================================================

    def make_spot_image(
        spot,
        active_region_type,
        phase
    ):
        """
        Render a SOAP active region as a filled, single-colour raster.

        The geometry is obtained directly from ar_phase(). The returned
        points are treated as an ordered boundary.

        The planet is drawn separately as a vector annulus.

        For regions crossing the stellar limb, the visible active-region
        boundary is closed by following the stellar limb between the two
        intersection points before filling.
        """

        # ==============================================================
        # SOAP projected active-region geometry
        # ==============================================================

        spp = np.asarray(
            ar_phase(
                spot,
                sim.star.incl.value,
                phase
            )
        )

        if spp.ndim != 2 or spp.shape[1] < 3:

            return np.zeros(
                (
                    len(spot_zs),
                    len(spot_ys),
                    4
                ),
                dtype=np.uint8
            )

        # ==============================================================
        # Coordinates of the COMPLETE active-region boundary
        # ==============================================================

        x_all = spp[:, 1]
        z_all = spp[:, 2]

        finite = (
            np.isfinite(x_all)
            &
            np.isfinite(z_all)
        )

        x_all = x_all[finite]
        z_all = z_all[finite]

        visibility = spp[finite, 0] > 0

        if len(x_all) < 3:

            return np.zeros(
                (
                    len(spot_zs),
                    len(spot_ys),
                    4
                ),
                dtype=np.uint8
            )

        # ==============================================================
        # Stellar limb
        # ==============================================================

        # Raster boundary on the stellar image grid.

        boundary = np.zeros(
            (
                len(spot_zs),
                len(spot_ys)
            ),
            dtype=bool
        )

        x_scale = 1.0 / (spot_ys[1] - spot_ys[0])
        z_scale = 1.0 / (spot_zs[1] - spot_zs[0])
        min_step = min(abs(spot_ys[1] - spot_ys[0]), abs(spot_zs[1] - spot_zs[0]))

        # ==============================================================
        # Helper: put a line between two projected points into raster
        # ==============================================================

        def raster_line(
            x0,
            z0,
            x1,
            z1
        ):

            distance = np.sqrt(
                (x1 - x0)**2
                + (z1 - z0)**2
            )

            n = max(
                2,
                int(
                    2.5
                    * distance
                    / min_step
                )
            )

            xx = np.linspace(
                x0,
                x1,
                n
            )

            zz = np.linspace(
                z0,
                z1,
                n
            )

            ix = np.rint((xx - spot_ys[0]) * x_scale).astype(int)

            iz = np.rint((zz - spot_zs[0]) * z_scale).astype(int)

            valid = (
                (ix >= 0)
                &
                (ix < len(spot_ys))
                &
                (iz >= 0)
                &
                (iz < len(spot_zs))
            )

            boundary[
                iz[valid],
                ix[valid]
            ] = True

        # ==============================================================
        # Draw the active-region boundary
        # ==============================================================
        #
        # Keep the point order returned by ar_phase().
        n_points = len(x_all)

        for k in range(
            n_points
        ):

            k1 = (
                k + 1
            ) % n_points

            # Only draw the segment if both endpoints are visible.
            #
            # Invisible parts of the boundary are behind the stellar
            # limb and must not be used to close the visible region.
            if (
                visibility[k]
                and visibility[k1]
            ):

                raster_line(
                    x_all[k],
                    z_all[k],
                    x_all[k1],
                    z_all[k1]
                )

        # ==============================================================
        # Find transitions between visible and invisible boundary
        # ==============================================================
        #
        # These are the points where the active region intersects the
        # stellar limb.
        #
        # ==============================================================

        transitions = []

        for k in range(
            n_points
        ):

            k1 = (
                k + 1
            ) % n_points

            if visibility[k] != visibility[k1]:

                # ------------------------------------------------------
                # Interpolate the intersection with r = 1
                # ------------------------------------------------------

                x0 = x_all[k]
                z0 = z_all[k]

                x1 = x_all[k1]
                z1 = z_all[k1]

                r0 = np.sqrt(
                    x0**2 + z0**2
                )

                r1 = np.sqrt(
                    x1**2 + z1**2
                )

                denominator = (
                    r1 - r0
                )

                if abs(denominator) > 1e-12:

                    t = (
                        1.0 - r0
                    ) / denominator

                    t = np.clip(
                        t,
                        0.0,
                        1.0
                    )

                    xi = (
                        x0
                        + t * (x1 - x0)
                    )

                    zi = (
                        z0
                        + t * (z1 - z0)
                    )

                else:

                    # Fallback: closest point to limb
                    t = 0.5

                    xi = (
                        x0
                        + t * (x1 - x0)
                    )

                    zi = (
                        z0
                        + t * (z1 - z0)
                    )

                # Normalize exactly onto the limb
                rr = np.sqrt(
                    xi**2 + zi**2
                )

                if rr > 0:

                    xi /= rr
                    zi /= rr

                transitions.append(
                    (
                        xi,
                        zi
                    )
                )

        # ==============================================================
        # Close the boundary along the stellar limb
        # ==============================================================

        if len(transitions) >= 2:

            x0, z0 = transitions[0]
            x1, z1 = transitions[1]

            # ----------------------------------------------------------
            # Angular positions on stellar limb
            # ----------------------------------------------------------

            theta0 = np.arctan2(
                z0,
                x0
            )

            theta1 = np.arctan2(
                z1,
                x1
            )

            # ----------------------------------------------------------
            # There are two possible arcs between the intersections.
            #
            # We want the arc that corresponds to the visible part of
            # the active region.
            #
            # Try both directions and select the shorter one.
            # ----------------------------------------------------------

            dtheta = (
                theta1
                - theta0
            )

            dtheta = (
                dtheta + np.pi
            ) % (
                2 * np.pi
            ) - np.pi

            n_limb = max(
                10,
                int(
                    abs(dtheta)
                    / min_step
                    * 2
                )
            )

            theta = np.linspace(
                theta0,
                theta0 + dtheta,
                n_limb
            )

            x_limb = np.cos(
                theta
            )

            z_limb = np.sin(
                theta
            )

            for k in range(
                len(theta) - 1
            ):

                raster_line(
                    x_limb[k],
                    z_limb[k],
                    x_limb[k + 1],
                    z_limb[k + 1]
                )

        # ==============================================================
        # Close small gaps in the sampled boundary
        # ==============================================================

        boundary = binary_dilation(
            boundary,
            iterations=1
        )

        # ==============================================================
        # Fill the enclosed region
        # ==============================================================

        mask_ar = binary_fill_holes(
            boundary
        )

        # ==============================================================
        # Restrict to stellar disk
        # ==============================================================

        mask_ar &= spot_mask

        # ==============================================================
        # RGBA image
        # ==============================================================

        rgba = np.zeros(
            (
                len(spot_zs),
                len(spot_ys),
                4
            ),
            dtype=np.uint8
        )

        # ==============================================================
        # ORIGINAL ACTIVE-REGION COLOUR
        # ==============================================================

        if active_region_type != 0:
            # Faculae are yellow; spots remain black from zero initialization.
            rgba[:, :, 0] = 255
            rgba[:, :, 1] = 255

        # Completely opaque
        rgba[:, :, 3] = mask_ar.astype(np.uint8) * 255

        return rgba

    # ======================================================================
    # Initial active-region position
    # ======================================================================

    initial_idx = (
        sel[0]
        if sim.has_planet
        else 0
    )

    initial_phase = out.psi[
        initial_idx
    ]

    for (
        im_spot,
        (spot, active_region_type)
    ) in zip(
        spot_images,
        spots
    ):

        im_spot.set_data(
            make_spot_image(
                spot,
                active_region_type,
                initial_phase
            )
        )

    # ======================================================================
    # Right axis
    # ======================================================================

    right_artists = []

    if plot_type in (
        "tr",
        "shadow",
        "spectrum",
    ):

        if sim._ccf_mode == False:

            x_array = sim.pixel.wave

        else:

            x_array = sim.pixel.rv

        if plot_type == "tr":

            x_right = (
                x_array
                - ref_wave
            )

            if np.any(~phase_mask):

                y0 = (
                    1
                    - points_to_plot[
                        ~phase_mask
                    ][0]
                ) * 100

            else:

                y0 = np.zeros_like(
                    x_right
                )

            line_spec, = axs[1].plot(
                x_right,
                y0,
                color=(
                    cmap(
                        norm(
                            planet_phases[
                                ~phase_mask
                            ][0]
                        )
                    )
                    if np.any(~phase_mask)
                    else cmap(0.5)
                ),
                alpha=0.9
            )

            axs[1].set_ylabel(
                "Absorption (%)"
            )

        elif plot_type == "shadow":

            x_right = (
                x_array
                - ref_wave
            )

            if np.any(~phase_mask):

                y0 = points_to_plot[
                    ~phase_mask
                ][0]

            else:

                y0 = np.zeros_like(
                    x_right
                )

            line_spec, = axs[1].plot(
                x_right,
                y0,
                color=(
                    cmap(
                        norm(
                            planet_phases[
                                ~phase_mask
                            ][0]
                        )
                    )
                    if np.any(~phase_mask)
                    else cmap(0.5)
                ),
                alpha=0.9
            )

            axs[1].set_ylabel(
                "Flux"
            )

        else:

            x_right = x_array
            y0 = points_to_plot[sel[0]]
            line_spec, = axs[1].plot(
                x_right,
                y0,
                color="C0",
                alpha=0.9,
                label=("Phase spectrum / master" if master_spectrum is not None else "Phase spectrum"),
            )
            if master_spectrum is not None:
                reference_line, = axs[1].plot(
                    x_right,
                    np.ones_like(x_right),
                    color="k",
                    linestyle="--",
                    linewidth=1,
                    alpha=0.6,
                )
                right_artists.append(reference_line)
                axs[1].set_ylabel("Flux / master spectrum")
            else:
                axs[1].set_ylabel("Normalized flux")

        if plot_type == "spectrum":
            axs[1].set_xlabel(r"Wavelength [$\AA$]")
            spectrum_min = np.nanmin(points_to_plot)
            spectrum_max = np.nanmax(points_to_plot)
            spectrum_margin = max((spectrum_max - spectrum_min) * 0.05, 1e-6)
            if plot_lims:
                axs[1].set_ylim(plot_lims[0], plot_lims[1])
            else:
                axs[1].set_ylim(
                    spectrum_min - spectrum_margin,
                    spectrum_max + spectrum_margin,
                )
        else:
            axs[1].set_xlabel(
                r"$\lambda$+"
                + str(ref_wave)
                + "("
                + r"$\AA$"
                + ")"
            )

        if lim and plot_type == "spectrum":
            axs[1].set_xlim(lim[0], lim[1])
        elif lim:

            axs[1].set_xlim(
                lim[0] - ref_wave,
                lim[1] - ref_wave
            )

        else:

            axs[1].set_xlim(
                np.min(x_array),
                np.max(x_array)
            )

        if plot_lims and plot_type != "spectrum":

            axs[1].set_ylim(
                plot_lims[0],
                plot_lims[1]
            )

        right_artists.append(
            line_spec
        )

    else:

        if sim.has_planet:

            pts_all, = axs[1].plot(
                psi_i,
                points_to_plot,
                "o",
                color="k"
            )

            axs[1].axvspan(
                -tr_dur / 2,
                tr_dur / 2,
                alpha=0.1,
                color="orange"
            )

            axs[1].axvspan(
                -tr_ingress_egress / 2,
                tr_ingress_egress / 2,
                alpha=0.1,
                color="orange"
            )

            idx0 = np.where(
                ~phase_mask
            )[0][0]

            curr, = axs[1].plot(
                [psi_i[idx0]],
                [points_to_plot[idx0]],
                "o",
                color=cmap(
                    norm(
                        psi_i[
                            ~phase_mask
                        ][0]
                    )
                ),
                markeredgecolor="k"
            )

            axs[1].set_xlabel(
                "Orbital Phase"
            )

        else:

            pts_all, = axs[1].plot(
                psi,
                points_to_plot,
                "o",
                color="gray"
            )

            curr, = axs[1].plot(
                [psi[0]],
                [points_to_plot[0]],
                "o",
                color="k"
            )

            axs[1].set_xlabel(
                "Rotational Phase"
            )

        if plot_type == "rv":

            axs[1].set_ylabel(
                "RV [m/s]"
            )

        elif plot_type == "flux":

            axs[1].set_ylabel(
                "Flux"
            )

        right_artists.extend(
            [
                pts_all,
                curr
            ]
        )

    # ======================================================================
    # Colorbars
    # ======================================================================

    cb1 = fig.colorbar(
        im_star,
        ax=axs[0],
        orientation="vertical",
        fraction=0.05,
        pad=0.04
    )

    cb1.set_label(
        color_label,
        rotation=270,
        labelpad=16
    )

    if sim.has_planet:

        cb2 = fig.colorbar(
            sm,
            ax=axs[1],
            orientation="vertical",
            fraction=0.05,
            pad=0.04
        )

        cb2.set_label(
            "Orbital Phase",
            rotation=270,
            labelpad=16
        )

    fig.set_constrained_layout_pads(
        w_pad=0.02,
        h_pad=0.02,
        hspace=0.02,
        wspace=0.02
    )

    # ======================================================================
    # Artists
    # ======================================================================

    if sim.has_planet:

        artists_left = (
            [
                im_star,
                im_planet,
                chord_line
            ]
            + spot_images
        )

    else:

        artists_left = (
            [im_star]
            + spot_images
        )

    artists_right = right_artists

    all_artists = (
        artists_left
        + artists_right
    )

    # ======================================================================
    # Init
    # ======================================================================

    def init():

        return all_artists

    # ======================================================================
    # Update
    # ======================================================================

    def update(frame):

        # --------------------------------------------------------------
        # Current stellar phase
        # --------------------------------------------------------------

        idx = sel[frame]

        current_phase = out.psi[
            idx
        ]

        # --------------------------------------------------------------
        # Planet
        # --------------------------------------------------------------

        if sim.has_planet:

            planet_idx = sel[frame]
            im_planet.set_center(
                (xyz[planet_idx][1], -xyz[planet_idx][2])
            )
            im_planet.set_facecolor(
                cmap(norm(planet_phases[planet_idx]))
            )

        # ==============================================================
        # ACTIVE REGIONS
        # ==============================================================

        for (
            im_spot,
            (spot, active_region_type)
        ) in zip(
            spot_images,
            spots
        ):

            im_spot.set_data(
                make_spot_image(
                    spot,
                    active_region_type,
                    current_phase
                )
            )

        # ==============================================================
        # Spectrum
        # ==============================================================

        if plot_type in (
            "tr",
            "shadow",
            "spectrum",
        ):

            data_frame = np.searchsorted(animation_indices, idx)

            if plot_type == "tr":

                ydat = (
                    1
                    - points_to_plot[
                        ~phase_mask
                    ][data_frame]
                ) * 100

            elif plot_type == "shadow":

                ydat = points_to_plot[
                    ~phase_mask
                ][data_frame]

            else:

                ydat = points_to_plot[idx]

            line_spec.set_ydata(
                ydat
            )

            if plot_type in ("tr", "shadow"):
                line_spec.set_color(
                    cmap(
                        norm(
                            planet_phases[
                                ~phase_mask
                            ][data_frame]
                        )
                    )
                )

        else:

            if not sim.has_planet:

                artists_right[1].set_data(
                    [psi[idx]],
                    [points_to_plot[idx]]
                )

            else:

                artists_right[1].set_data(
                    [psi_i[idx]],
                    [points_to_plot[idx]]
                )

                artists_right[1].set_color(
                    cmap(
                        norm(
                            psi_i[idx]
                        )
                    )
                )

        if sim.has_planet:

            cb2.update_normal(
                sm
            )

        return all_artists

    # ======================================================================
    # Animation
    # ======================================================================

    if sim.has_planet:

        ani = FuncAnimation(
            fig,
            update,
            frames=len(sel),
            init_func=init,
            interval=interval,
            repeat=repeat,
            blit=True
        )

    else:

        ani = FuncAnimation(
            fig,
            update,
            frames=len(sel),
            init_func=init,
            interval=interval,
            repeat=repeat,
            blit=True
        )

    plt.close(fig)

    return ani

def plot_stellar_map(
    sim,
    n_grid=600,
    figsize=(12, 5),
    ax=None,
    show_grid=True
):
    """
    Plot a static rectangular longitude-latitude map of the stellar
    surface with the active regions.

    The projection is equirectangular:
        x -> longitude
        y -> latitude

    The active-region geometry is generated using SOAP's ar_init().
    Since ar_init() includes the stellar inclination rotation, that
    rotation is removed before converting the coordinates to the
    intrinsic stellar longitude/latitude system.

    Active-region numbering follows exactly the order of
    sim.active_regions.

    Parameters
    ----------
    sim : SOAP simulation object

    n_grid : int
        Resolution used to rasterise the active regions.

    figsize : tuple
        Figure size.

    ax : matplotlib.axes.Axes, optional
        Existing axis.

    show_grid : bool
        Show longitude/latitude grid.

    Returns
    -------
    fig, ax
    """

    # ======================================================================
    # Figure
    # ======================================================================

    if ax is None:

        fig, ax = plt.subplots(
            figsize=figsize,
            constrained_layout=True
        )

    else:

        fig = ax.figure

    # ======================================================================
    # Longitude / latitude grid
    # ======================================================================

    lon_grid = np.linspace(
        -180.0,
        180.0,
        n_grid
    )

    lat_grid = np.linspace(
        -90.0,
        90.0,
        n_grid
    )

    LON, LAT = np.meshgrid(
        lon_grid,
        lat_grid
    )

    # ======================================================================
    # Stellar background
    # ======================================================================

    star_map = np.zeros_like(
        LON
    )

    ax.imshow(
        star_map,
        extent=[
            -180,
            180,
            -90,
            90
        ],
        origin="lower",
        aspect="auto",
        cmap="Greys",
        vmin=0,
        vmax=1
    )

    # ======================================================================
    # Inclination correction
    #
    # ar_init() applies:
    #
    #     R_y(pi/2 - inclination)
    #
    # after the longitude/latitude rotations.
    #
    # We undo this rotation before converting the coordinates to
    # longitude and latitude.
    # ======================================================================

    inclination = np.radians(
        sim.star.incl.value
    )

    b2 = (
        np.pi / 2.0
        - inclination
    )

    cos_b2 = np.cos(
        b2
    )

    sin_b2 = np.sin(
        b2
    )

    # ======================================================================
    # Active regions
    #
    # IMPORTANT:
    #
    # This is the original ordering convention.
    #
    # sim.active_regions[0] -> ID 1
    # sim.active_regions[1] -> ID 2
    # ...
    # ======================================================================

    spots = []

    for j in sim.active_regions:

        spot = ar_init(
            j.size,
            j.lon.value,
            j.lat.value,
            sim.star.incl.value,
            600
        )

        spots.append(
            (
                spot,
                j.active_region_type
            )
        )

    # ======================================================================
    # Plot each active region
    # ======================================================================

    for spot_id, (
        j,
        (spot, active_region_type)
    ) in enumerate(
        zip(
            sim.active_regions,
            spots
        ),
        start=1
    ):

        # --------------------------------------------------------------
        # SOAP geometry
        # --------------------------------------------------------------

        xyz = np.asarray(
            spot
        )

        if (
            xyz.ndim != 2
            or xyz.shape[1] < 3
        ):
            continue

        # --------------------------------------------------------------
        # Coordinates returned by ar_init()
        # --------------------------------------------------------------

        x_obs = xyz[:, 0]
        y_obs = xyz[:, 1]
        z_obs = xyz[:, 2]

        # ==================================================================
        # Remove inclination rotation
        # ==================================================================

        x = (
            cos_b2 * x_obs
            - sin_b2 * z_obs
        )

        y = y_obs

        z = (
            sin_b2 * x_obs
            + cos_b2 * z_obs
        )

        # ==================================================================
        # Valid points
        # ==================================================================

        r = np.sqrt(
            x**2
            + y**2
            + z**2
        )

        valid = (
            np.isfinite(x)
            &
            np.isfinite(y)
            &
            np.isfinite(z)
            &
            (r > 0)
        )

        x = x[valid]
        y = y[valid]
        z = z[valid]
        r = r[valid]

        if len(x) < 3:
            continue

        # ==================================================================
        # Intrinsic stellar longitude / latitude
        # ==================================================================

        lon = np.degrees(
            np.arctan2(
                y,
                x
            )
        )

        lat = np.degrees(
            np.arcsin(
                np.clip(
                    z / r,
                    -1.0,
                    1.0
                )
            )
        )

        # ==================================================================
        # Raster boundary
        # ==================================================================

        boundary = np.zeros(
            (
                len(lat_grid),
                len(lon_grid)
            ),
            dtype=bool
        )

        # ==================================================================
        # Raster line
        # ==================================================================

        def raster_line(
            lon1,
            lat1,
            lon2,
            lat2
        ):

            # ----------------------------------------------------------
            # Handle longitude wrapping
            # ----------------------------------------------------------

            dlon = lon2 - lon1

            if dlon > 180:

                lon2 -= 360

            elif dlon < -180:

                lon2 += 360

            # ----------------------------------------------------------
            # Number of interpolation points
            # ----------------------------------------------------------

            distance = np.sqrt(
                (
                    lon2 - lon1
                )**2
                +
                (
                    lat2 - lat1
                )**2
            )

            n = max(
                2,
                int(
                    3.0
                    * distance
                    / min(
                        abs(
                            lon_grid[1]
                            - lon_grid[0]
                        ),
                        abs(
                            lat_grid[1]
                            - lat_grid[0]
                        )
                    )
                )
            )

            llon = np.linspace(
                lon1,
                lon2,
                n
            )

            llat = np.linspace(
                lat1,
                lat2,
                n
            )

            # ----------------------------------------------------------
            # Wrap longitude back to [-180, 180]
            # ----------------------------------------------------------

            llon = (
                (
                    llon + 180
                ) % 360
                - 180
            )

            # ----------------------------------------------------------
            # Convert to pixel indices
            # ----------------------------------------------------------

            ix = np.rint(
                (
                    llon
                    - lon_grid[0]
                )
                /
                (
                    lon_grid[1]
                    - lon_grid[0]
                )
            ).astype(int)

            iy = np.rint(
                (
                    llat
                    - lat_grid[0]
                )
                /
                (
                    lat_grid[1]
                    - lat_grid[0]
                )
            ).astype(int)

            valid_line = (
                (ix >= 0)
                &
                (ix < len(lon_grid))
                &
                (iy >= 0)
                &
                (iy < len(lat_grid))
            )

            boundary[
                iy[valid_line],
                ix[valid_line]
            ] = True

        # ==================================================================
        # Draw boundary
        # ==================================================================

        n_points = len(lon)

        for k in range(
            n_points
        ):

            k1 = (
                k + 1
            ) % n_points

            raster_line(
                lon[k],
                lat[k],
                lon[k1],
                lat[k1]
            )

        # ==================================================================
        # Fill active region
        # ==================================================================

        boundary = binary_dilation(
            boundary,
            iterations=1
        )

        mask_ar = binary_fill_holes(
            boundary
        )

        # ==================================================================
        # RGBA image
        # ==================================================================

        rgba = np.zeros(
            (
                len(lat_grid),
                len(lon_grid),
                4
            ),
            dtype=float
        )

        if active_region_type == 0:

            # ----------------------------------------------------------
            # Spot
            # ----------------------------------------------------------

            rgba[:, :, 0] = 0.0
            rgba[:, :, 1] = 0.0
            rgba[:, :, 2] = 0.0

        else:

            # ----------------------------------------------------------
            # Facula
            # ----------------------------------------------------------

            rgba[:, :, 0] = 1.0
            rgba[:, :, 1] = 1.0
            rgba[:, :, 2] = 0.0

        rgba[:, :, 3] = (
            mask_ar.astype(float)
        )

        ax.imshow(
            rgba,
            extent=[
                -180,
                180,
                -90,
                90
            ],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            zorder=3
        )

        # ==================================================================
        # Active-region centroid
        # ==================================================================

        lon_rad = np.radians(
            lon
        )

        lat_rad = np.radians(
            lat
        )

        # Spherical centroid.
        # This avoids problems when the region crosses ±180°.

        x_centroid = np.mean(
            np.cos(lat_rad)
            * np.cos(lon_rad)
        )

        y_centroid = np.mean(
            np.cos(lat_rad)
            * np.sin(lon_rad)
        )

        z_centroid = np.mean(
            np.sin(lat_rad)
        )

        lon_centroid = np.degrees(
            np.arctan2(
                y_centroid,
                x_centroid
            )
        )

        lat_centroid = np.degrees(
            np.arctan2(
                z_centroid,
                np.sqrt(
                    x_centroid**2
                    + y_centroid**2
                )
            )
        )

        # ==================================================================
        # Identification
        # ==================================================================

        ax.text(
            lon_centroid,
            lat_centroid,
            str(spot_id),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
            zorder=10,
            bbox=dict(
                boxstyle="circle,pad=0.20",
                facecolor="black",
                edgecolor="white",
                linewidth=0.8
            )
        )

    # ======================================================================
    # Grid
    # ======================================================================

    if show_grid:

        ax.set_xticks(
            np.arange(
                -180,
                181,
                30
            )
        )

        ax.set_yticks(
            np.arange(
                -90,
                91,
                30
            )
        )

        ax.grid(
            True,
            linestyle=":",
            linewidth=0.5,
            alpha=0.5
        )

    # ======================================================================
    # Formatting
    # ======================================================================

    ax.set_xlim(
        -180,
        180
    )

    ax.set_ylim(
        -90,
        90
    )

    ax.set_xlabel(
        r"Longitude [$^\circ$]"
    )

    ax.set_ylabel(
        r"Latitude [$^\circ$]"
    )

    return fig, ax

def plot_stellar_projection(
    sim,
    phase=0.0,
    orientation="horizontal",
    plot_type="flux",
    figsize=None,
    show_grid=True
):
    """
    Plot static observer-dependent projections of the stellar surface
    for one or multiple rotational phases.

    Active-region identification follows exactly the order of
    sim.active_regions:

        sim.active_regions[0] -> 1
        sim.active_regions[1] -> 2
        sim.active_regions[2] -> 3
        ...

    Parameters
    ----------
    sim : SOAP simulation object

    phase : float or array-like
        Stellar rotational phase(s) to plot.

    orientation : {"horizontal", "vertical"}
        Arrangement of the stellar projections.

    plot_type : {"flux", "rv"}
        Quantity used to colour the stellar photosphere.

    figsize : tuple, optional
        Figure size. If None, chosen automatically.

    show_grid : bool
        Plot stellar latitude/longitude grid.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axs : numpy.ndarray
        Array containing the axes.
    """

    # ======================================================================
    # Phases
    # ======================================================================

    phases = np.atleast_1d(
        np.asarray(
            phase,
            dtype=np.float64
        )
    )

    if phases.size == 0:
        raise ValueError(
            "phase cannot be empty."
        )

    if orientation not in (
        "horizontal",
        "vertical"
    ):
        raise ValueError(
            "orientation must be 'horizontal' or 'vertical'."
        )

    if plot_type not in (
        "flux",
        "rv"
    ):
        raise ValueError(
            "plot_type must be 'flux' or 'rv'."
        )

    n_phases = len(phases)

    # ======================================================================
    # Stellar quantities
    # ======================================================================

    grid_res = 1 / sim.grid

    Vsini = (
        2
        * np.pi
        * sim.star.radius.value
        * 696340
        / (
            sim.star.prot.value
            * 24
            * 3600
        )
    )

    i = np.radians(
        sim.star.incl.value
    )

    sin_i = np.sin(i)
    cos_i = np.cos(i)

    # ======================================================================
    # Stellar grid
    # ======================================================================

    n_grid = int(
        max(
            2,
            1.0 / grid_res
        )
    )

    ys = np.linspace(
        -1.5,
        1.5,
        n_grid
    )

    zs = np.linspace(
        -1.5,
        1.5,
        n_grid
    )

    overlay_size = min(3 * n_grid, 2400)
    spot_ys = np.linspace(-1.5, 1.5, overlay_size)
    spot_zs = np.linspace(-1.5, 1.5, overlay_size)
    spot_y_grid, spot_z_grid = np.meshgrid(spot_ys, spot_zs)
    spot_mask = spot_y_grid**2 + spot_z_grid**2 <= 1.0

    Y, Z = np.meshgrid(
        ys,
        zs
    )

    r2 = (
        Y**2
        + Z**2
    )

    star_mask = (
        r2 <= 1.0
    )

    # ======================================================================
    # Stellar surface quantities
    # ======================================================================

    val = (
        np.nan
        * np.zeros_like(Y)
    )

    alpha = (
        np.nan
        * np.zeros_like(Y)
    )

    r_cos = np.sqrt(
        1.0
        - r2[star_mask]
    )

    latitude = (
        Z[star_mask] * sin_i
        + r_cos * cos_i
    )

    delta_z = Vsini * (
        1.0
        - sim.star.diffrotB * latitude**2
        - sim.star.diffrotC * latitude**4
    )

    delta = (
        Y[star_mask]
        * delta_z
        * sin_i
        + (
            sim.star.cb1
            / 1000.0
        )
        * r_cos
    )

    val[star_mask] = delta

    alpha[star_mask] = ld_masked(
        Y[star_mask],
        Z[star_mask],
        np.array(
            sim.star.coeffs,
            dtype=np.float64
        ),
        sim.star.law
    )[1]

    # ======================================================================
    # Background quantity
    # ======================================================================

    if plot_type == "rv":

        data_to_plot = val
        cmap_s = star_gradient
        color_label = "Local RV (km/s)"

    else:

        data_to_plot = alpha
        cmap_s = star_gradient_flux
        color_label = "Local normalized flux"

    # ======================================================================
    # Figure layout
    # ======================================================================

    if orientation == "horizontal":

        if figsize is None:
            figsize = (
                5.0 * n_phases,
                5.2
            )

        fig, axs = plt.subplots(
            1,
            n_phases,
            figsize=figsize,
            squeeze=False,
            sharey=True,
            constrained_layout=True
        )

    else:

        if figsize is None:
            figsize = (
                5.2,
                5.0 * n_phases
            )

        fig, axs = plt.subplots(
            n_phases,
            1,
            figsize=figsize,
            squeeze=False,
            sharex=True,
            constrained_layout=True
        )

    axs = np.asarray(
        axs
    ).flatten()

    extent = (
        -1.5,
        1.5,
        -1.5,
        1.5
    )

    # ======================================================================
    # Active regions
    #
    # IMPORTANT:
    #
    # The index is taken DIRECTLY from sim.active_regions.
    # Nothing is sorted or re-indexed.
    # ======================================================================

    active_regions = []

    for index in range(
        len(sim.active_regions)
    ):

        j = sim.active_regions[index]

        spot = ar_init(
            j.size,
            j.lon.value,
            j.lat.value,
            sim.star.incl.value,
            600
        )

        active_regions.append(
            (
                index,
                j,
                spot
            )
        )

    # ======================================================================
    # Active-region rasterisation
    # ======================================================================

    def make_spot_image(
        spp,
        active_region_type
    ):

        if (
            spp.ndim != 2
            or spp.shape[1] < 3
        ):

            return np.zeros(
                (
                    len(spot_zs),
                    len(spot_ys),
                    4
                ),
                dtype=np.uint8
            )

        # --------------------------------------------------------------
        # Projected coordinates
        # --------------------------------------------------------------

        x_all = spp[:, 1]
        z_all = spp[:, 2]

        finite = (
            np.isfinite(x_all)
            &
            np.isfinite(z_all)
        )

        x_all = x_all[finite]
        z_all = z_all[finite]

        visibility = (
            spp[finite, 0] > 0
        )

        if len(x_all) < 3:

            return np.zeros(
                (
                    len(spot_zs),
                    len(spot_ys),
                    4
                ),
                dtype=np.uint8
            )

        # --------------------------------------------------------------
        # Boundary
        # --------------------------------------------------------------

        boundary = np.zeros(
            (
                len(spot_zs),
                len(spot_ys)
            ),
            dtype=bool
        )

        x_scale = 1.0 / (spot_ys[1] - spot_ys[0])
        z_scale = 1.0 / (spot_zs[1] - spot_zs[0])
        min_step = min(abs(spot_ys[1] - spot_ys[0]), abs(spot_zs[1] - spot_zs[0]))

        # --------------------------------------------------------------
        # Raster line
        # --------------------------------------------------------------

        def raster_line(
            x0,
            z0,
            x1,
            z1
        ):

            distance = np.sqrt(
                (x1 - x0)**2
                + (z1 - z0)**2
            )

            n = max(
                2,
                int(
                    2.5
                    * distance
                    / min_step
                )
            )

            xx = np.linspace(
                x0,
                x1,
                n
            )

            zz = np.linspace(
                z0,
                z1,
                n
            )

            ix = np.rint((xx - spot_ys[0]) * x_scale).astype(int)

            iz = np.rint((zz - spot_zs[0]) * z_scale).astype(int)

            valid = (
                (ix >= 0)
                &
                (ix < len(spot_ys))
                &
                (iz >= 0)
                &
                (iz < len(spot_zs))
            )

            boundary[
                iz[valid],
                ix[valid]
            ] = True

        # --------------------------------------------------------------
        # Visible boundary
        # --------------------------------------------------------------

        n_points = len(x_all)

        for k in range(
            n_points
        ):

            k1 = (
                k + 1
            ) % n_points

            if (
                visibility[k]
                and visibility[k1]
            ):

                raster_line(
                    x_all[k],
                    z_all[k],
                    x_all[k1],
                    z_all[k1]
                )

        # --------------------------------------------------------------
        # Limb intersections
        # --------------------------------------------------------------

        transitions = []

        for k in range(
            n_points
        ):

            k1 = (
                k + 1
            ) % n_points

            if (
                visibility[k]
                != visibility[k1]
            ):

                x0 = x_all[k]
                z0 = z_all[k]

                x1 = x_all[k1]
                z1 = z_all[k1]

                r0 = np.sqrt(
                    x0**2
                    + z0**2
                )

                r1 = np.sqrt(
                    x1**2
                    + z1**2
                )

                denominator = (
                    r1 - r0
                )

                if abs(
                    denominator
                ) > 1e-12:

                    t = (
                        1.0 - r0
                    ) / denominator

                    t = np.clip(
                        t,
                        0.0,
                        1.0
                    )

                else:

                    t = 0.5

                xi = (
                    x0
                    + t * (x1 - x0)
                )

                zi = (
                    z0
                    + t * (z1 - z0)
                )

                rr = np.sqrt(
                    xi**2
                    + zi**2
                )

                if rr > 0:

                    xi /= rr
                    zi /= rr

                transitions.append(
                    (
                        xi,
                        zi
                    )
                )

        # --------------------------------------------------------------
        # Close visible region along stellar limb
        # --------------------------------------------------------------

        if len(transitions) >= 2:

            x0, z0 = transitions[0]
            x1, z1 = transitions[1]

            theta0 = np.arctan2(
                z0,
                x0
            )

            theta1 = np.arctan2(
                z1,
                x1
            )

            dtheta = (
                theta1
                - theta0
            )

            dtheta = (
                dtheta
                + np.pi
            ) % (
                2 * np.pi
            ) - np.pi

            n_limb = max(
                10,
                int(
                    abs(dtheta)
                    / min_step
                    * 2
                )
            )

            theta = np.linspace(
                theta0,
                theta0 + dtheta,
                n_limb
            )

            x_limb = np.cos(
                theta
            )

            z_limb = np.sin(
                theta
            )

            for k in range(
                len(theta) - 1
            ):

                raster_line(
                    x_limb[k],
                    z_limb[k],
                    x_limb[k + 1],
                    z_limb[k + 1]
                )

        # --------------------------------------------------------------
        # Fill active region
        # --------------------------------------------------------------

        boundary = binary_dilation(
            boundary,
            iterations=1
        )

        mask_ar = binary_fill_holes(
            boundary
        )

        mask_ar &= spot_mask

        # --------------------------------------------------------------
        # RGBA
        # --------------------------------------------------------------

        rgba = np.zeros(
            (
                len(spot_zs),
                len(spot_ys),
                4
            ),
            dtype=np.uint8
        )

        if active_region_type == 0:

            rgba[:, :, 0] = 0.0
            rgba[:, :, 1] = 0.0
            rgba[:, :, 2] = 0.0

        else:

            rgba[:, :, 0] = 255
            rgba[:, :, 1] = 255
            rgba[:, :, 2] = 0.0

        rgba[:, :, 3] = mask_ar.astype(np.uint8) * 255

        return rgba

    # ======================================================================
    # Plot each phase
    # ======================================================================

    for panel_index, (
        ax,
        current_phase
    ) in enumerate(
        zip(
            axs,
            phases
        )
    ):

        current_phase = float(
            current_phase
        )

        # --------------------------------------------------------------
        # Stellar disk
        # --------------------------------------------------------------

        im_star = ax.imshow(
            data_to_plot,
            cmap=cmap_s,
            extent=extent,
            origin="lower"
        )

        # --------------------------------------------------------------
        # Active regions
        # --------------------------------------------------------------

        projected_regions = []

        for index, j, spot in active_regions:

            spp = np.asarray(
                ar_phase(
                    spot,
                    sim.star.incl.value,
                    current_phase
                )
            )

            ar_image = make_spot_image(
                spp,
                j.active_region_type
            )

            projected_regions.append(spp)

            ax.imshow(
                ar_image,
                extent=extent,
                origin="lower",
                interpolation="bilinear",
                zorder=4
            )

        # ==================================================================
        # Active-region identification
        # ==================================================================

        for (index, j, spot), spp in zip(
            active_regions,
            projected_regions
        ):

            # ----------------------------------------------------------
            # IMPORTANT:
            #
            # The displayed ID is ONLY the original index of the
            # active region in sim.active_regions.
            # ----------------------------------------------------------

            spot_id = index + 1

            # ----------------------------------------------------------
            # Project this exact active region
            # ----------------------------------------------------------

            if (
                spp.ndim != 2
                or spp.shape[1] < 3
            ):
                continue

            # ----------------------------------------------------------
            # Visible points
            # ----------------------------------------------------------

            visible = (
                spp[:, 0] > 0
            )

            visible &= np.isfinite(
                spp[:, 1]
            )

            visible &= np.isfinite(
                spp[:, 2]
            )

            if not np.any(
                visible
            ):
                continue

            # ----------------------------------------------------------
            # Projected centroid
            # ----------------------------------------------------------

            x_centre = np.mean(
                spp[visible, 1]
            )

            z_centre = np.mean(
                spp[visible, 2]
            )

            # ----------------------------------------------------------
            # Identification
            # ----------------------------------------------------------

            ax.text(
                x_centre,
                z_centre,
                str(spot_id),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="white",
                zorder=10,
                bbox=dict(
                    boxstyle="circle,pad=0.20",
                    facecolor="black",
                    edgecolor="white",
                    linewidth=0.8
                )
            )

        # ==================================================================
        # Stellar grid
        # ==================================================================

        if show_grid:

            latitudes = [
                -60,
                -30,
                0,
                30,
                60
            ]

            for lat in latitudes:

                y_lat, z_lat, mask_lat = latitude_circle(
                    lat,
                    np.pi / 2 - i
                )

                plot_visible_arcs(
                    ax,
                    y_lat,
                    z_lat,
                    mask_lat,
                    color="k",
                    linestyle="--",
                    linewidth=0.5,
                    alpha=0.7
                )

            # --------------------------------------------------------------
            # Longitude lines
            # --------------------------------------------------------------

            longitudes = [
                -150,
                -120,
                -90,
                -60,
                -30,
                0,
                30,
                60,
                90,
                120,
                150,
                180
            ]

            for lon in longitudes:

                y_lon, z_lon = longitude_line(
                    lon,
                    np.pi / 2 - i
                )

                mask_line = (
                    y_lon**2
                    + z_lon**2
                    <= 1.0
                )

                ax.plot(
                    y_lon[mask_line],
                    z_lon[mask_line],
                    color="k",
                    linestyle=":",
                    linewidth=0.5,
                    alpha=0.7
                )

        # ==================================================================
        # Formatting
        # ==================================================================

        ax.set_xlim(
            -1.1,
            1.1
        )

        ax.set_ylim(
            -1.1,
            1.1
        )

        ax.set_aspect(
            "equal"
        )

        ax.set_title(
            f"$\\phi = {current_phase:.2f}$"
        )

        # ==================================================================
        # Shared axes
        # ==================================================================

        if orientation == "horizontal":

            ax.set_xlabel(
                r"$R_{\star}$"
            )

            if panel_index == 0:

                ax.set_ylabel(
                    r"$R_{\star}$"
                )

            else:

                ax.tick_params(
                    axis="y",
                    which="both",
                    left=False,
                    labelleft=False
                )

        else:

            ax.set_ylabel(
                r"$R_{\star}$"
            )

            if panel_index == n_phases - 1:

                ax.set_xlabel(
                    r"$R_{\star}$"
                )

            else:

                ax.tick_params(
                    axis="x",
                    which="both",
                    bottom=False,
                    labelbottom=False
                )

    # ======================================================================
    # Common colourbar
    # ======================================================================

    cb = fig.colorbar(
        im_star,
        ax=axs,
        fraction=0.025,
        pad=0.02
    )

    cb.set_label(
        color_label
    )

    return fig, axs

def latitude_circle(lat_deg, i_rad, npoints=500):
    phi = np.radians(lat_deg)
    theta = np.linspace(0, 2 * np.pi, npoints)

    x0 = np.cos(phi) * np.cos(theta)
    y0 = np.cos(phi) * np.sin(theta)
    z0 = np.full_like(theta, np.sin(phi))

    x = np.cos(i_rad) * x0 + np.sin(i_rad) * z0
    y = y0
    z = -np.sin(i_rad) * x0 + np.cos(i_rad) * z0

    mask = (x > 0) & (y**2 + z**2 <= 1.0)

    return y, z, mask

def longitude_line(lon_deg, i_rad, npoints=200):
    lam = np.radians(lon_deg)
    phi = np.linspace(-np.pi/2, np.pi/2, npoints)

    x0 = np.cos(phi) * np.cos(lam)
    y0 = np.cos(phi) * np.sin(lam)
    z0 = np.sin(phi)

    x = np.cos(i_rad) * x0 + np.sin(i_rad) * z0
    y = y0
    z = -np.sin(i_rad) * x0 + np.cos(i_rad) * z0

    mask = (x > 0) & (y**2 + z**2 <= 1.0)
    return y[mask], z[mask]


def plot_visible_arcs(ax, y, z, mask, **plot_kwargs):
    """Plot continuous arcs of points where mask=True on ax, avoid connecting gaps."""
    if len(y) == 0:
        return

    mask_int = mask.astype(int)
    diffs = np.diff(mask_int)

    # Start and end indices of True segments
    starts = np.where(diffs == 1)[0] + 1
    ends = np.where(diffs == -1)[0] + 1

    # Handle edges if line starts or ends with True
    if mask[0]:
        starts = np.insert(starts, 0, 0)
    if mask[-1]:
        ends = np.append(ends, len(mask))

    # Plot each segment separately to avoid spurious lines
    for start, end in zip(starts, ends):
        ax.plot(y[start:end], z[start:end], **plot_kwargs)

def plot_absorption_map(sim,psi, absorption_spec,λ,cmap=transgrad):

    """
    Plot the absorption spectrum as a color map over wavelength and orbital phase,
    with transit duration and ingress/egress duration lines annotated.

    Parameters:
    sim                 : simulation object
        The simulation object containing stellar and planetary parameters.
    psi                 : array-like
        Stellar rotation phase array.
    absorption_spec     : 2D array
        Absorption data to be plotted (shape matches meshgrid of wavelength and orbital phase).
    λ                   : array-like with 2 elements
        Wavelength limits [min, max] for plot x-axis.
    cmap                : matplotlib colormap
        Colormap for the absorption spectrum.

    Returns:
    fig, ax : matplotlib Figure and Axes
        The figure and axis containing the plot.
    """

    tr_dur, tr_ingress_egress = transit_durations(sim)
    sim_pixel_wave = sim.pixel.wave
    # Convert rotation phases to planetary orbital phases
    psi_planet=(psi*sim.star.prot/sim.planet.P).value
    # Create meshgrid for plotting 2D array
    X, Y = np.meshgrid(sim_pixel_wave, psi_planet)
    fig, ax = plt.subplots(figsize=(14,7))

    # Normalize with center at zero for cyan-white-red style gradient
    norm = TwoSlopeNorm(vmin=np.min(absorption_spec), vcenter=0, vmax=np.max(absorption_spec))
    im = ax.pcolormesh(X, Y, absorption_spec, cmap=cmap, norm=norm, shading='auto')

    # Plot horizontal lines for transit durations in orbital phase
    ax.plot(λ, [-tr_dur/2, -tr_dur/2], '-k')
    ax.plot(λ, [tr_dur/2, tr_dur/2], '-k')
    ax.plot(λ, [-tr_ingress_egress/2, -tr_ingress_egress/2], '--k')
    ax.plot(λ, [tr_ingress_egress/2, tr_ingress_egress/2], '--k')

    ax.set_xlim(λ[0], λ[1])
    ax.set_xlabel("Wavelength "+"("+r"$\AA$"+")")
    ax.set_ylabel("Orbital Phase")

    # Colorbar creation and positioning next to the plot
    sm = ScalarMappable(cmap=im.get_cmap())
    sm.set_clim(np.min(absorption_spec), np.max(absorption_spec))
    sm.set_array([])  # Required for colorbar

    # Get figure and image axes position
    image_position = im.axes.get_position()

    # Define new axes for colorbar slightly to the right
    colorbar_width = image_position.width * 0.03  # small width relative to plot
    cax = fig.add_axes([image_position.x1 + 0.011, image_position.y0,
                        colorbar_width, image_position.height])

    # Add colorbar with label
    fig.colorbar(sm, cax=cax, label="Absorption (%)")

    return fig, ax


def plot_shadow_map(sim,psi,x_lim=None,cmap=transgrad):

    """
    Plot the absorption spectrum as a color map over wavelength and orbital phase,
    with transit duration and ingress/egress duration lines annotated.

    Parameters:
    sim                 : simulation object
        The simulation object containing stellar and planetary parameters.
    psi                 : array-like
        Stellar rotation phase array.
    absorption_spec     : 2D array
        Absorption data to be plotted (shape matches meshgrid of wavelength and orbital phase).
    x_lim                   : array-like with 2 elements
        Wavelength or RV limits [min, max] for plot x-axis.
    cmap                : matplotlib colormap
        Colormap for the absorption spectrum.

    Returns:
    fig, ax : matplotlib Figure and Axes
        The figure and axis containing the plot.
    """


    local_spectra=sim.master_out_fw - sim.integrated_spectra_fw
    tr_dur, tr_ingress_egress = transit_durations(sim)

    # Convert rotation phases to planetary orbital phases
    psi_planet=(psi*sim.star.prot/sim.planet.P).value
    # Create meshgrid for plotting 2D array
    fig, ax = plt.subplots(figsize=(14,7))

    if sim._ccf_mode:
        x_array=sim.pixel.rv.value
        ax.set_xlabel("RV "+"(km/s)")
    else:
        x_array=sim.pixel.wave
        ax.set_xlabel("Wavelength "+"("+r"$\AA$"+")")


    X, Y = np.meshgrid(x_array, psi_planet)

    if x_lim:
        None
    else:
        x_lim=[np.min(x_array), np.max(x_array)]


    ax.set_xlim(x_lim[0], x_lim[1])

    flim=np.max(local_spectra)

    im = ax.pcolormesh(X, Y, local_spectra, cmap="jet", vmin=0, vmax=flim)

    # Plot horizontal lines for transit durations in orbital phase
    ax.plot(x_lim, [-tr_dur/2, -tr_dur/2], '-w')
    ax.plot(x_lim, [tr_dur/2, tr_dur/2], '-w')
    ax.plot(x_lim, [-tr_ingress_egress/2, -tr_ingress_egress/2], '--k')
    ax.plot(x_lim, [tr_ingress_egress/2, tr_ingress_egress/2], '--k')
    ax.set_ylabel("Orbital Phase")

    # Colorbar creation and positioning next to the plot
    sm = ScalarMappable(cmap=im.get_cmap())
    sm.set_clim(np.min(local_spectra), np.max(local_spectra))
    sm.set_array([])  # Required for colorbar

    # Get figure and image axes position
    image_position = im.axes.get_position()

    # Define new axes for colorbar slightly to the right
    colorbar_width = image_position.width * 0.03  # small width relative to plot
    cax = fig.add_axes([image_position.x1 + 0.011, image_position.y0,
                        colorbar_width, image_position.height])

    # Add colorbar with label
    fig.colorbar(sm, cax=cax, label="Flux")

    return fig, ax
