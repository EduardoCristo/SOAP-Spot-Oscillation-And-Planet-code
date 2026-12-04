:::SOAP.Simulation

## Activity profile channels

After `calculate_signal()`, the simulation stores the normalized,
disk-integrated profiles in `pixel_flux`, `pixel_bconv`, and `pixel_tot` at
each phase. These are full profiles, not isolated profile differences:

- `pixel_flux` applies the active-region brightness contrast while retaining
  the quiet-surface velocity field, including the quiet `cb1` shift.
- `pixel_bconv` replaces the quiet convectively shifted contribution over each
  active region with the active-region profile calculated without the
  additional `cb1` shift. It omits the active-region intensity contrast, so
  the brightness contrast factor is excluded, while the supplied
  active-region profile shape remains part of the channel.
- `pixel_tot` applies both the brightness contrast and the active-region
  velocity treatment. It is the combined activity profile; a modeled planetary
  transit also affects this profile.

SOAP forms these profiles by starting from the quiet-star profile and
subtracting the difference between the quiet and active-region contributions.
Consequently, `pixel_bconv` is used to measure the convective channel's RV; it
is not itself an additive RV correction. The corresponding measured RVs are
available as `rv_flux`, `rv_bconv`, and `rv` (the total RV) in the returned
output.
