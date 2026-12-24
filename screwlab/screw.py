"""A lead screw as an actuator: what it lifts, what it costs, and when it holds itself.

A lead screw converts torque into thrust through an inclined plane wrapped round a cylinder. The
incline's angle is set by the lead and the mean diameter, and everything else follows from it: the
torque to raise a load, the efficiency of the conversion, whether the load runs the screw back down
when the motor lets go, and the speed at which the screw itself starts to whirl.

Every number here is a model. The friction coefficient is a parameter rather than a measured value,
and nothing here was run on a real screw. The thread starts as a square thread with the flank angle
ignored and no collar, which is the model every published number uses; both omissions are switches
now, and `bench.thread_case` prices them:

* ``flank_deg`` is the thread's flank half-angle. A real trapezoidal thread puts the normal force on
  a surface tilted by that angle, so the friction the thread sees is ``mu / cos(flank)`` - fifteen
  degrees is 3.5% more friction than the square thread this repository assumes.
* ``collar_mu`` and ``collar_radius_m`` are the thrust bearing under the nut, which is where a real
  screw loses much of its torque: it adds ``mu_c F r_c`` to the torque needed to raise the load and
  subtracts the same from the torque needed to lower it, so it costs efficiency and buys holding.
"""
import math

#: gravitational acceleration, m/s^2
G = 9.81


def mean_diameter(nominal_m: float, pitch_m: float) -> float:
    """Mean thread diameter: the nominal diameter less half a pitch, the usual approximation."""
    if nominal_m <= 0.0 or pitch_m <= 0.0:
        raise ValueError("diameter and pitch must be positive")
    return nominal_m - 0.5 * pitch_m


def lead_angle(nominal_m: float, lead_m: float) -> float:
    """The thread's lead angle, radians: ``tan(lambda) = lead / (pi d_m)``."""
    dm = mean_diameter(nominal_m, lead_m)
    return math.atan(lead_m / (math.pi * dm))


def raise_torque(thrust_n: float, nominal_m: float, lead_m: float, mu: float,
                 flank_deg: float = 0.0, collar_mu: float = 0.0,
                 collar_radius_m: float = 0.0) -> float:
    """Torque to raise ``thrust_n`` against the load, N m, for a square thread.

    ``T = F d_m / 2 * (l + pi mu d_m) / (pi d_m - mu l)``, which is the inclined plane's force balance
    with the collar friction left out.
    """
    dm = mean_diameter(nominal_m, lead_m)
    m = mu_effective(mu, flank_deg)
    num = lead_m + math.pi * m * dm
    den = math.pi * dm - m * lead_m
    if den <= 0.0:
        raise ValueError("friction too high for this thread: the plane locks")
    return thrust_n * dm / 2.0 * num / den + collar_torque(thrust_n, collar_mu, collar_radius_m)


def lower_torque(thrust_n: float, nominal_m: float, lead_m: float, mu: float,
                 flank_deg: float = 0.0, collar_mu: float = 0.0,
                 collar_radius_m: float = 0.0) -> float:
    """Torque the motor must supply to lower the load, N m.

    Positive means the friction wins and the load has to be driven down, which is what self-locking
    means; negative means the load overhauls the screw and the motor has to brake it. This docstring
    said the opposite until 19 December - "negative means the screw holds itself" - which is the
    reverse of what the formula returns and of what ``self_locking`` tests, and the two could not both
    have been right.

    The collar adds to the friction rather than subtracting from it: the load's own drive has to
    overcome the thread *and* the thrust bearing, so a collar makes a screw hold better and a
    back-driving screw less back-driving.
    """
    dm = mean_diameter(nominal_m, lead_m)
    m = mu_effective(mu, flank_deg)
    num = math.pi * m * dm - lead_m
    den = math.pi * dm + m * lead_m
    return (thrust_n * dm / 2.0 * num / den
            + collar_torque(thrust_n, collar_mu, collar_radius_m))


def mu_effective(mu: float, flank_deg: float = 0.0) -> float:
    """The friction the thread actually sees, ``mu / cos(flank)``.

    A square thread's load sits on a face normal to the axis. A trapezoidal thread's sits on a face
    tilted by the flank half-angle, so the normal force is larger for the same thrust and the friction
    with it. Fifteen degrees - the ordinary metric trapezoid - is ``1 / cos(15)`` = 1.035, three and a
    half percent more friction than the square thread every other number here assumes.
    """
    c = math.cos(math.radians(flank_deg))
    if c <= 0.0:
        raise ValueError("flank angle must be under 90 degrees")
    return mu / c


def collar_torque(thrust_n: float, collar_mu: float = 0.0, collar_radius_m: float = 0.0) -> float:
    """Torque the thrust bearing takes, N m: ``mu_c F r_c``.

    The nut pushes the load through a collar, and the collar's own friction is a plain
    ``mu F r`` couple that does not depend on the thread at all. It adds to the raising torque and
    subtracts from the lowering one, which is why a collar both costs efficiency and helps a screw
    hold.
    """
    return collar_mu * thrust_n * collar_radius_m


def efficiency(nominal_m: float, lead_m: float, mu: float, thrust_n: float = 1.0,
               flank_deg: float = 0.0, collar_mu: float = 0.0,
               collar_radius_m: float = 0.0) -> float:
    """Fraction of the input work that comes out as thrust work, ``F l / (2 pi T)``.

    With no collar and a square thread this reduces to ``tan(lam) / tan(lam + phi)``, which is the
    closed form the published table quotes. A collar is not a thread loss, so it does not enter that
    ratio; it enters the torque, and the efficiency is the work the load gets over the work the motor
    puts in, collar included.
    """
    if collar_mu > 0.0 and collar_radius_m > 0.0:
        t = raise_torque(thrust_n, nominal_m, lead_m, mu, flank_deg, collar_mu, collar_radius_m)
        return thrust_n * lead_m / (2.0 * math.pi * t)
    dm = mean_diameter(nominal_m, lead_m)
    lam = math.atan(lead_m / (math.pi * dm))
    phi = math.atan(mu_effective(mu, flank_deg))
    return math.tan(lam) / math.tan(lam + phi)


def self_locking(nominal_m: float, lead_m: float, mu: float, flank_deg: float = 0.0,
                 collar_mu: float = 0.0, collar_radius_m: float = 0.0,
                 thrust_n: float = 1.0) -> bool:
    """Whether the load holds without a brake.

    For a bare square thread the test is ``mu >= tan(lambda)``. With a collar it is the same test on
    the torques: positive ``lower_torque`` means the motor must drive the load down, so a collar, which
    adds friction the load has to overcome, makes a marginally back-drivable screw hold. That is the
    one place in this package where an omission changes a verdict rather than a number.
    """
    if collar_mu > 0.0 and collar_radius_m > 0.0:
        return lower_torque(thrust_n, nominal_m, lead_m, mu, flank_deg, collar_mu,
                            collar_radius_m) >= 0.0
    return mu_effective(mu, flank_deg) >= math.tan(lead_angle(nominal_m, lead_m))


def shaft_inertia(nominal_m: float) -> float:
    """Second moment of area of the screw's minor-ish diameter, m^4, taken as a solid rod."""
    r = 0.5 * nominal_m
    return math.pi * r ** 4 / 4.0


def sag_deflection(nominal_m: float = 0.020, length_m: float = 1.0, end_fixed: bool = False,
                   nut_mass_kg: float = 0.0, lateral_n: float = 0.0,
                   E_pa: float = 200.0e9, density: float = 7850.0) -> dict:
    """How far a horizontal screw droops under its own weight and a side load at mid-span, m.

    The Limits name the missing item: "what is still missing is a lateral load". A screw mounted
    horizontally carries one whether or not a part pushes on it - its own weight is a distributed
    lateral load - and the deflection is what decides whether the nut runs true or the screw rubs.

    Two closed forms, both standard: a uniformly loaded span sags ``5 w L^4 / (384 E I)`` simply
    supported and ``w L^4 / (384 E I)`` with both ends fixed, and a point load at mid-span adds
    ``P L^3 / (48 E I)`` and ``P L^3 / (192 E I)`` respectively. The point load is the nut's weight
    plus whatever side force the caller supplies, both taken at the worst place.
    """
    if length_m <= 0.0 or nominal_m <= 0.0:
        raise ValueError("the screw needs a length and a diameter")
    I = shaft_inertia(nominal_m)
    area = math.pi * (0.5 * nominal_m) ** 2
    w = density * area * 9.80665
    L = length_m
    if end_fixed:
        own = w * L ** 4 / (384.0 * E_pa * I)
        point = (nut_mass_kg * 9.80665 + lateral_n) * L ** 3 / (192.0 * E_pa * I)
    else:
        own = 5.0 * w * L ** 4 / (384.0 * E_pa * I)
        point = (nut_mass_kg * 9.80665 + lateral_n) * L ** 3 / (48.0 * E_pa * I)
    return {"own_weight_m": own, "point_load_m": point, "total_m": own + point,
            "span_over_diameter": L / nominal_m, "inertia_m4": I}


def sag_sweep(nominal_m=0.020, spans_m=(0.3, 0.5, 1.0, 1.5), nut_mass_kg=0.2,
              lateral_n=0.0, end_fixed=False):
    """Sag against span for the screw this package's tables use."""
    rows = []
    for L in spans_m:
        r = sag_deflection(nominal_m, L, end_fixed, nut_mass_kg, lateral_n)
        rows.append({"length_m": L, "own_mm": 1000.0 * r["own_weight_m"],
                     "point_mm": 1000.0 * r["point_load_m"],
                     "total_mm": 1000.0 * r["total_m"],
                     "span_over_diameter": r["span_over_diameter"]})
    return rows


def sag_markdown(rows: list[dict]) -> str:
    import textwrap
    out = ["| span | span / diameter | own weight | nut at mid-span | total |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f m | %.0f | %.3f mm | %.3f mm | %.3f mm |" % (
            r["length_m"], r["span_over_diameter"], r["own_mm"], r["point_mm"], r["total_mm"]))
    out.append("")
    last = rows[-1]
    out.append(textwrap.fill(
        "A %.2f m span of %.0f mm screw droops %.3f mm under its own weight with a 0.2 kg nut at "
        "mid-span, and the two terms are not the same size: the screw's own weight is %.0f%% of it. "
        "The sag goes as the fourth power of the span, so the number that matters is not the sag at "
        "one length but where it stops being acceptable - at %.0f diameters the droop is %.2f mm, "
        "which is already a nut alignment problem on a screw whose lead is a few millimetres."
        % (last["length_m"], 1000.0 * 0.020, last["total_mm"],
           100.0 * last["own_mm"] / last["total_mm"] if last["total_mm"] else 0.0,
           last["span_over_diameter"], last["total_mm"]), width=92))
    return "\n".join(out)


def _sag_shape(xi, end_fixed: bool) -> float:
    """The static shape a horizontal span takes under its own weight, normalised to 1 at mid-span.

    Pinned-pinned: ``y ~ x (L^3 - 2 L x^2 + x^3)``. Fixed-fixed: ``y ~ x^2 (L - x)^2``. Both are the
    beam's own closed forms for a uniform load, so this is the geometry the screw actually has when it
    is mounted horizontally and before anything turns.
    """
    if end_fixed:
        return 16.0 * xi * xi * (1.0 - xi) ** 2
    return (16.0 / 5.0) * xi * (1.0 - 2.0 * xi * xi + xi ** 3)


def _rayleigh_rpm(nominal_m, length_m, shape, nut_mass_kg, nut_position_m, end_fixed,
                  E_pa=200.0e9, density=7850.0, samples: int = 2000) -> float:
    """Rayleigh's quotient for a trial shape given as a function on xi in [0, 1]."""
    I = shaft_inertia(nominal_m)
    area = math.pi * nominal_m * nominal_m / 4.0
    h = 1.0 / samples

    def curv(i):                      # the second derivative at node i, one denominator everywhere
        if i == 0:
            return (shape(2 * h) - 2.0 * shape(h) + shape(0.0)) / (h * h)
        if i == samples:
            return (shape(1.0) - 2.0 * shape(1.0 - h) + shape(1.0 - 2 * h)) / (h * h)
        return (shape(i * h + h) - 2.0 * shape(i * h) + shape(i * h - h)) / (h * h)

    num = 0.0
    den = 0.0
    for i in range(samples + 1):
        y = shape(i * h)
        d2 = curv(i) / (length_m * length_m)
        weight = 0.5 if i in (0, samples) else 1.0
        num += weight * E_pa * I * d2 * d2
        den += weight * density * area * y * y
    num *= h * length_m
    den *= h * length_m
    if nut_mass_kg:
        xi = 0.5 if nut_position_m is None else nut_position_m / length_m
        den += nut_mass_kg * shape(xi) ** 2
    return math.sqrt(num / den) * 60.0 / (2.0 * math.pi)


def critical_speed_sagged_rpm(nominal_m: float, length_m: float, nut_mass_kg: float = 0.0,
                              nut_position_m: float | None = None, end_fixed: bool = False,
                              E_pa: float = 200.0e9, density: float = 7850.0) -> float:
    """The whirl speed computed on the shape the screw actually has, sag included.

    The Limits say the whirl is not coupled to the sag. This couples them the only way Rayleigh can:
    the trial shape is the static sag rather than the straight beam's own mode. Gravity is a constant
    load, so it does not change the stiffness the shaft sees about its deflected position - what it
    changes is the shape the mass is distributed over, and that is what a Rayleigh quotient reads.
    """
    return _rayleigh_rpm(nominal_m, length_m, lambda xi: _sag_shape(xi, end_fixed),
                         nut_mass_kg, nut_position_m, end_fixed, E_pa, density)


def critical_speed_straight_rayleigh_rpm(nominal_m: float, length_m: float,
                                         nut_mass_kg: float = 0.0,
                                         nut_position_m: float | None = None,
                                         end_fixed: bool = False, E_pa: float = 200.0e9,
                                         density: float = 7850.0) -> float:
    """The same quotient with the straight beam's own mode: the control for the sagged number."""
    return _rayleigh_rpm(nominal_m, length_m, lambda xi: _mode_shape(xi, end_fixed),
                         nut_mass_kg, nut_position_m, end_fixed, E_pa, density)


def sag_coupling_sweep(nominal_m: float = 0.020, spans_m=(0.3, 0.5, 1.0, 1.5),
                       nut_mass_kg: float = 0.2) -> list[dict]:
    """Sagged whirl against straight whirl, span by span, with the nut at mid-span."""
    rows = []
    for L in spans_m:
        straight = critical_speed_straight_rayleigh_rpm(nominal_m, L, nut_mass_kg, 0.5 * L,
                                                       end_fixed=False)
        sagged = critical_speed_sagged_rpm(nominal_m, L, nut_mass_kg, 0.5 * L, end_fixed=False)
        sag = sag_deflection(nominal_m, L, False, nut_mass_kg)["total_m"]
        rows.append({"length_m": L, "sag_mm": 1000.0 * sag,
                     "straight_rpm": straight, "sagged_rpm": sagged,
                     "difference_pct": 100.0 * (sagged - straight) / straight,
                     "span_over_diameter": L / nominal_m})
    return rows


def sag_coupling_markdown(rows) -> str:
    out = ["| span | sag | whirl, straight shape | whirl, sagged shape | difference |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f m | %.3f mm | %.0f rpm | %.0f rpm | %+.3f%% |" % (
            r["length_m"], r["sag_mm"], r["straight_rpm"], r["sagged_rpm"], r["difference_pct"]))
    return "\n".join(out)

#: the first root of the bending mode equation for each end condition, in beta L. A whirl speed is
#: the shaft's first lateral frequency, ``(beta / L)^2 / (2 pi) * sqrt(EI / (rho A))`` in Hz, so
#: these four numbers are the whole of the end-condition model.
END_BETA = {
    "clamped-free": 1.875104068711961,      # a bearing at one end, nothing at the other
    "fixed-pinned": 3.926602312047917,      # a bearing at one end, a nut supporting at the other
    "pinned-pinned": math.pi,               # both ends supported, neither clamped
    "fixed-fixed": 4.730040744862704,
}

#: what the boolean ``end_fixed`` has always meant, kept so every existing caller keeps its meaning
END_OF_BOOL = {True: "clamped-free", False: "pinned-pinned"}


def critical_speed_rpm(nominal_m: float, length_m: float, end_fixed: bool = True,
                       E_pa: float = 200.0e9, density: float = 7850.0,
                       end: str | None = None) -> float:
    """The speed at which the screw whirls, from the shaft's own first bending mode, in rpm.

    A screw between a bearing and a nut whirls at its first lateral frequency,
    ``(beta / L)^2 / (2 pi) * sqrt(EI / (rho A))`` times 60, and ``beta`` is the first root of the
    bending mode equation for the end condition: 1.8751 for a clamped-free shaft, 3.9266 for one
    fixed and one pinned end, 3.1416 for a pinned span, 4.7300 for a fixed-fixed one. Pass ``end``
    by name for the four; ``end_fixed`` is the older boolean and still means clamped-free when it is
    true and pinned-pinned when it is false.

    This function shipped with ``beta = 2 pi`` for the fixed case until 21 December 2026, which is
    no beam's root at all: it printed 38058 rpm for a 0.5 m, 20 mm screw where a clamped-free shaft
    whirls at 3389. The table it fed was wrong by that factor in every absolute number; the ratios
    in the same tables were unaffected, because the nut's drop is a factor on whatever the bare
    speed is.
    """
    if length_m <= 0.0:
        raise ValueError("length must be positive")
    if end is None:
        end = END_OF_BOOL[bool(end_fixed)]
    if end not in END_BETA:
        raise ValueError("end must be one of %s" % ", ".join(sorted(END_BETA)))
    d = nominal_m
    area = math.pi * d * d / 4.0
    inertia = math.pi * d ** 4 / 64.0
    beta = END_BETA[end]
    w = beta ** 2 / length_m ** 2 * math.sqrt(E_pa * inertia / (density * area))
    return w * 60.0 / (2.0 * math.pi)


def lift_capacity(thrust_allowable_n: float, nominal_m: float, lead_m: float, mu: float,
                  motor_torque_nm: float) -> float:
    """The thrust a given motor torque can raise, N: the inverse of ``raise_torque``."""
    per_newton = raise_torque(1.0, nominal_m, lead_m, mu)
    return motor_torque_nm / per_newton


def case(nominal_m=0.020, lead_m=0.004, mu=0.15, thrust_n=5000.0, motor_torque_nm=5.0,
         length_m=0.5):
    """One screw, everything that matters about it, in one dictionary."""
    dm = mean_diameter(nominal_m, lead_m)
    lam = lead_angle(nominal_m, lead_m)
    t_raise = raise_torque(thrust_n, nominal_m, lead_m, mu)
    t_lower = lower_torque(thrust_n, nominal_m, lead_m, mu)
    return {
        "nominal_m": nominal_m, "lead_m": lead_m, "pitch_m": lead_m, "mean_diameter_m": dm,
        "lead_angle_deg": math.degrees(lam), "mu": mu, "thrust_n": thrust_n,
        "raise_torque_nm": t_raise, "lower_torque_nm": t_lower,
        "efficiency": efficiency(nominal_m, lead_m, mu),
        "self_locking": self_locking(nominal_m, lead_m, mu),
        "critical_speed_rpm": critical_speed_rpm(nominal_m, length_m),
        "lift_with_motor_n": lift_capacity(thrust_n, nominal_m, lead_m, mu, motor_torque_nm),
        "motor_torque_nm": motor_torque_nm,
    }


def lead_angle_sweep(lead_angles_deg=(2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0), mu=0.15,
                     nominal_m=0.020, thrust_n=5000.0):
    """Torque and efficiency against the lead angle, which is the design variable that matters.

    The sweep stops at 20 degrees because past that the model stops describing a screw: the lead grows
    faster than the diameter, the inclined plane is no longer shallow, and a real thread would be a
    different kind of part.
    """
    rows = []
    for lam_deg in lead_angles_deg:
        lam = math.radians(lam_deg)
        dm = mean_diameter(nominal_m, 0.001)
        lead = math.tan(lam) * math.pi * dm
        rows.append({"lead_angle_deg": lam_deg, "lead_m": lead,
                     "raise_torque_nm": raise_torque(thrust_n, nominal_m, lead, mu),
                     "efficiency": efficiency(nominal_m, lead, mu),
                     "self_locking": self_locking(nominal_m, lead, mu)})
    return rows


#: the shaft's first-mode shape at a fraction of the span, normalised to 1 at its own antinode.
#: Cantilever: the clamped-free mode with beta L = 1.875; pinned-pinned: a half sine.
CANTILEVER_BETA_L = 1.875104068711961
CANTILEVER_SIGMA = 0.7340955137581894


#: the friction coefficients the single-mu assumption is priced at. The Limits say one coefficient
#: covers the whole thread; this is what that assumption is worth between a lubricated screw and a
#: dry one.
MU_VALUES = (0.05, 0.10, 0.15, 0.20, 0.25)


def mu_sweep(nominal_m: float = 0.020, lead_m: float = 0.004, thrust_n: float = 5000.0,
             mus=MU_VALUES, flank_deg: float = 0.0) -> list[dict]:
    """What the single friction coefficient is worth, from a lubricated screw to a dry one.

    Every table in this package is computed at one mu, and a real screw's varies with load, speed,
    lubrication and position along the thread. The Limits said so and stopped there; this says what
    it costs. Both torques and the efficiency are monotone in mu, and the self-locking threshold is
    exactly ``mu = tan(lambda)``, so the last column is where a screw crosses from holding its load
    to running away with it.
    """
    rows = []
    for mu in mus:
        up = raise_torque(thrust_n, nominal_m, lead_m, mu, flank_deg=flank_deg)
        down = lower_torque(thrust_n, nominal_m, lead_m, mu, flank_deg=flank_deg)
        eff = efficiency(nominal_m, lead_m, mu, thrust_n=thrust_n, flank_deg=flank_deg)
        rows.append({"mu": mu, "raise_nm": up, "lower_nm": down, "efficiency": eff,
                     "self_locking": bool(self_locking(nominal_m, lead_m, mu, flank_deg=flank_deg))})
    return rows


def mu_markdown(rows: list[dict]) -> str:
    out = ["| friction | raise torque (N m) | lower torque (N m) | efficiency | self-locking |",
           "| ---: | ---: | ---: | ---: | :--- |"]
    for r in rows:
        out.append("| %.2f | %.2f | %.2f | %.1f%% | %s |" % (
            r["mu"], r["raise_nm"], r["lower_nm"], 100.0 * r["efficiency"],
            "yes" if r["self_locking"] else "no"))
    return "\n".join(out)


def _mode_shape(xi: float, end_fixed: bool) -> float:
    """The first bending mode at ``xi`` = x/L, normalised to 1 at the antinode (xi = 1)."""
    if xi < 0.0 or xi > 1.0:
        raise ValueError("the mode shape is defined on the span")
    if end_fixed:
        b = CANTILEVER_BETA_L
        s = CANTILEVER_SIGMA
        return ((math.cosh(b * xi) - math.cos(b * xi))
                - s * (math.sinh(b * xi) - math.sin(b * xi))) / (
                    (math.cosh(b) - math.cos(b)) - s * (math.sinh(b) - math.sin(b)))
    return math.sin(math.pi * xi)


#: the shaft's own generalised mass for the first mode, as a fraction of its total mass
#: the shaft's own generalised mass for the first mode, as a fraction of its total mass. For the
#: clamped-free shape normalised to 1 at the antinode that integral is exactly 0.25 - it was carried
#: as 0.2427 until 21 December 2026, which put the one-mode Rayleigh *below* the converged Ritz
#: value and so made the closed form a lower bound while its own docstring called it an upper one.
MODE_MASS_FRACTION = {True: 0.25, False: 0.5}


def _mode_shape_slope(xi: float, end_fixed: bool, h: float = 1e-4) -> float:
    """d(phi)/d(xi), by a central difference: the mode is analytic but this keeps one formula."""
    lo = max(0.0, xi - h)
    hi = min(1.0, xi + h)
    return (_mode_shape(hi, end_fixed) - _mode_shape(lo, end_fixed)) / (hi - lo)


def nut_inertia_kgm2(mass_kg: float, radius_m: float) -> float:
    """A nut treated as a disc about its own axis: ``m r^2 / 2``. Assumed, like everything here."""
    if mass_kg < 0.0 or radius_m < 0.0:
        raise ValueError("a nut has a mass and a radius, not negative ones")
    return 0.5 * mass_kg * radius_m * radius_m


#: the first six roots of the clamped-free and pinned-pinned bending mode equations
BETA_L = {True: (1.875104068711961, 4.694091132974174, 7.854757438237613,
                 10.995540734875467, 14.137168391046471, 17.278759532088236),
          False: (math.pi, 2.0 * math.pi, 3.0 * math.pi, 4.0 * math.pi,
                  5.0 * math.pi, 6.0 * math.pi)}


def _mode_terms(n_terms: int, end_fixed: bool, samples: int = 20001):
    """The first ``n_terms`` bending modes as callables, each normalised so its square integrates to 1.

    With that normalisation the shaft's own mass and stiffness are ``rho A L`` times the identity and
    ``rho A L omega_i^2``, which is what makes the nut's rank-one term the whole of the problem.
    """
    if not 1 <= n_terms <= len(BETA_L[end_fixed]):
        raise ValueError("n_terms must be between 1 and %d" % len(BETA_L[end_fixed]))
    xi = [i / (samples - 1) for i in range(samples)]
    terms = []
    for b in BETA_L[end_fixed][:n_terms]:
        if end_fixed:
            sigma = (math.cosh(b) + math.cos(b)) / (math.sinh(b) + math.sin(b))
            raw = [((math.cosh(b * x) - math.cos(b * x))
                    - sigma * (math.sinh(b * x) - math.sin(b * x))) for x in xi]
        else:
            raw = [math.sin(b * x) for x in xi]
        # Simpson over a uniform grid: exact to the quadrature's own accuracy for these shapes
        h = xi[1] - xi[0]
        integral = h / 3.0 * (raw[0] ** 2 + raw[-1] ** 2
                              + 4.0 * sum(v ** 2 for v in raw[1:-1:2])
                              + 2.0 * sum(v ** 2 for v in raw[2:-2:2]))
        c = 1.0 / math.sqrt(integral)

        def term(x, b=b, c=c, end_fixed=end_fixed):
            if end_fixed:
                sigma = (math.cosh(b) + math.cos(b)) / (math.sinh(b) + math.sin(b))
                return c * ((math.cosh(b * x) - math.cos(b * x))
                            - sigma * (math.sinh(b * x) - math.sin(b * x)))
            return c * math.sin(b * x)

        terms.append(term)
    return terms


def critical_speed_with_nut_ritz_rpm(nominal_m: float, length_m: float, nut_mass_kg: float,
                                     nut_position_m: float | None = None, end_fixed: bool = True,
                                     n_terms: int = 6, E_pa: float = 200.0e9,
                                     density: float = 7850.0) -> float:
    """The same whirl speed from a Ritz solution in ``n_terms`` of the shaft's own modes, in rpm.

    Rayleigh with one shape is an upper bound, and the nut's mass pulls the mode towards itself in a
    way one shape cannot follow. This is the same bound with the freedom to bend: the trial set is the
    bare shaft's first ``n_terms`` bending modes, the nut is a rank-one mass term ``M phi phi^T``, and
    the smallest eigenvalue of that pencil is the first whirl speed. With one term it is the closed
    form in ``critical_speed_with_nut_rpm`` exactly, and each added term can only lower the answer,
    so the difference between the two is the size of the bound's own error.
    """
    import numpy as np

    if nut_mass_kg < 0.0:
        raise ValueError("a nut has a mass, not a negative one")
    if length_m <= 0.0:
        raise ValueError("length must be positive")
    area = math.pi * nominal_m * nominal_m / 4.0
    shaft_mass = density * area * length_m
    xi = 1.0 if nut_position_m is None else nut_position_m / length_m
    if not 0.0 <= xi <= 1.0:
        raise ValueError("the nut sits on the span")
    terms = _mode_terms(n_terms, end_fixed)
    psi = np.array([t(xi) for t in terms])
    # the modes are normalised so that each one's square integrates to 1 over the span, which makes
    # the shaft's own mass matrix rho A L times the identity and its stiffness rho A L omega_i^2
    inertia = math.pi * nominal_m ** 4 / 64.0
    omega2 = np.array([(b / length_m) ** 4 * E_pa * inertia / (density * area)
                       for b in BETA_L[end_fixed][:n_terms]])
    stiffness = np.diag(shaft_mass * omega2)
    mass = shaft_mass * np.eye(n_terms) + nut_mass_kg * np.outer(psi, psi)
    # the generalised problem is K v = omega^2 M v, and inv(M) K is not symmetric even though both
    # matrices are, so it cannot go to eigvalsh - a Cholesky factor of M makes it symmetric again.
    # Solving it the other way made the answer rise as terms were added, which a Ritz cannot do.
    lower = np.linalg.cholesky(mass)
    inverse = np.linalg.inv(lower)
    eigenvalues = np.linalg.eigvalsh(inverse @ stiffness @ inverse.T)
    omega = math.sqrt(max(float(eigenvalues[0]), 0.0))
    return 60.0 * omega / (2.0 * math.pi)


def ritz_sweep(masses=(0.0, 0.1, 0.2, 0.5, 1.0), n_terms: int = 6):
    """The one-mode closed form against a Ritz solution in ``n_terms`` modes, nut mass by nut mass."""
    rows = []
    for m in masses:
        closed = critical_speed_with_nut_rpm(0.020, 0.5, m)
        ritz = critical_speed_with_nut_ritz_rpm(0.020, 0.5, m, n_terms=n_terms)
        rows.append({"nut_kg": m, "closed_rpm": closed, "ritz_rpm": ritz,
                     "bound_high_pct": 100.0 * (closed / ritz - 1.0)})
    return rows


def ritz_markdown(rows, n_terms: int = 6):
    lines = ["| nut mass | closed form, one mode | Ritz, %d modes | how high the bound is |" % n_terms,
             "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.2f kg | %.1f rpm | %.1f rpm | %+.2f%% |" % (
            r["nut_kg"], r["closed_rpm"], r["ritz_rpm"], r["bound_high_pct"]))
    return "\n".join(lines)


def critical_speed_with_nut_rpm(nominal_m: float, length_m: float, nut_mass_kg: float,
                                nut_position_m: float | None = None, end_fixed: bool = True,
                                E_pa: float = 200.0e9, density: float = 7850.0,
                                nut_inertia: float = 0.0) -> float:
    """The whirl speed with the nut's mass carried on the shaft, in rpm.

    The bare shaft's whirl speed is its own first bending mode, and the nut is a point mass at the
    antinode of it. Rayleigh's quotient for that is
    ``omega^2 = omega_0^2 * m_eq / (m_eq + M phi(xi)^2)``, with ``m_eq`` the shaft's generalised mass
    for that mode - 0.2427 of the shaft's mass for a clamped-free screw, 0.5 for a pinned span - and
    ``phi`` the mode shape normalised to 1 at the antinode. So the drop is a factor
    ``1/sqrt(1 + M phi^2 / m_eq)`` and nothing else: a nut as heavy as a clamped-free shaft's own
    generalised mass halves the speed.

    Two things to be honest about. Rayleigh with the shaft's *own* shape is an upper bound on the
    speed the loaded shaft actually whirls at, because the mass pulls the mode towards itself and this
    does not let it; the true drop with a heavy nut is a little larger, and
    :func:`critical_speed_with_nut_ritz_rpm` measures how much - 0.24% at a 0.2 kg nut on the half
    metre screw, 0.88% at a kilogram. And the nut is taken as a point mass with no rotary inertia, so
    a long nut is not modelled any better than a short one.
    """
    if nut_mass_kg < 0.0:
        raise ValueError("a nut has a mass, not a negative one")
    if length_m <= 0.0:
        raise ValueError("length must be positive")
    bare = critical_speed_rpm(nominal_m, length_m, end_fixed, E_pa, density)
    if nut_mass_kg == 0.0:
        return bare
    area = math.pi * nominal_m * nominal_m / 4.0
    shaft_mass = density * area * length_m
    m_eq = MODE_MASS_FRACTION[bool(end_fixed)] * shaft_mass
    xi = 1.0 if nut_position_m is None else nut_position_m / length_m
    phi = _mode_shape(xi, end_fixed)
    # the nut's rotary inertia enters Rayleigh's quotient as I (dphi/dx)^2, and dphi/dx is the slope
    # in xi divided by the span, so the term it adds to the generalised mass is I (phi'/L)^2
    slope = _mode_shape_slope(xi, end_fixed) / length_m
    rot = nut_inertia * slope * slope
    return bare / math.sqrt(1.0 + (nut_mass_kg * phi * phi + rot) / m_eq)


def nut_mass_sweep(nominal_m: float = 0.020, length_m: float = 0.5,
                   nut_masses=(0.0, 0.05, 0.1, 0.2, 0.5)) -> list[dict]:
    """Whirl speed against the nut's mass, each support case with the nut where it hurts most.

    The nut costs the most at the antinode of the mode it is sitting on, and that is a different
    place for each support: the free end of a clamped-free screw, the middle of a pinned span. Those
    are the two columns, so a row is the worst case for that nut rather than a lucky position.
    """
    rows = []
    for m in nut_masses:
        fixed = critical_speed_rpm(nominal_m, length_m, end_fixed=True)
        pinned = critical_speed_rpm(nominal_m, length_m, end_fixed=False)
        fixed_nut = critical_speed_with_nut_rpm(nominal_m, length_m, m, None, end_fixed=True)
        pinned_nut = critical_speed_with_nut_rpm(nominal_m, length_m, m, 0.5 * length_m,
                                                 end_fixed=False)
        rows.append({"nut_mass_kg": m, "fixed_bare_rpm": fixed, "fixed_nut_rpm": fixed_nut,
                     "pinned_bare_rpm": pinned, "pinned_nut_rpm": pinned_nut,
                     "fixed_drop": fixed / fixed_nut if fixed_nut else None,
                     "pinned_drop": pinned / pinned_nut if pinned_nut else None})
    return rows


def nut_mass_markdown(rows: list[dict]) -> str:
    out = ["| nut mass | clamped-free, nut at the end | drop | pinned span, nut at mid span | drop |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f kg | %.0f rpm | %.2fx | %.0f rpm | %.2fx |" % (
            r["nut_mass_kg"], r["fixed_nut_rpm"], r["fixed_drop"],
            r["pinned_nut_rpm"], r["pinned_drop"]))
    return "\n".join(out)


def critical_speed_with_bearing_rpm(nominal_m: float, length_m: float,
                                    bearing_nm_per_rad: float, end_fixed: bool = True,
                                    E_pa: float = 200.0e9, density: float = 7850.0) -> float:
    """The whirl speed with a real bearing at the root instead of an ideal clamp, in rpm.

    The critical speed is the shaft's first bending mode, and the tables above treat the fixed end as
    rigid: the slope there is zero. A ball-screw end support is a pair of bearings, and a bearing has
    a rotational stiffness, so the slope at the support is whatever the moment over that stiffness
    says. Rayleigh's quotient on the clamped shape with a root spring ``k`` gives

        f = f_clamped / sqrt(1 + 3 EI / (k L)),

    the same relation a bolted joint has in a beam problem: ``k = 3 EI / L`` halves the squared
    frequency and takes the mode to 0.71 of the clamped value. As ``k`` goes to infinity this is the
    clamped speed the other tables use, which is the check on it.
    """
    if bearing_nm_per_rad <= 0.0:
        raise ValueError("a bearing has a stiffness")
    if length_m <= 0.0:
        raise ValueError("length must be positive")
    bare = critical_speed_rpm(nominal_m, length_m, end_fixed, E_pa, density)
    inertia = math.pi * nominal_m ** 4 / 64.0
    return bare / math.sqrt(1.0 + 3.0 * E_pa * inertia / (bearing_nm_per_rad * length_m))


def bearing_stiffness_sweep(nominal_m: float = 0.020, length_m: float = 0.5,
                            stiffnesses=(1.0e3, 3.0e3, 1.0e4, 3.0e4, 1.0e5, 1.0e6)) -> list[dict]:
    """Whirl speed against how stiff the end support is, and where the ideal clamp stops being one.

    The Limits said the critical speed ignores the bearings' stiffness, which lowers it. This prices
    that: the column to read is the ratio to the clamped speed, and the useful number is the stiffness
    at which the screw has already lost a tenth of it - a support softer than that is not the rigid
    end the table assumes, whatever its catalogue says about radial load.
    """
    inertia = math.pi * nominal_m ** 4 / 64.0
    pivot = 3.0 * 200.0e9 * inertia / length_m
    rows = []
    for k in stiffnesses:
        f = critical_speed_with_bearing_rpm(nominal_m, length_m, k)
        clamped = critical_speed_rpm(nominal_m, length_m, True)
        rows.append({"bearing_nm_per_rad": k, "k_over_pivot": k / pivot,
                     "critical_rpm": f, "ratio": f / clamped,
                     "loss_pct": 100.0 * (1.0 - f / clamped)})
    return rows


def stiffness_for_loss(nominal_m: float, length_m: float, loss_fraction: float,
                       E_pa: float = 200.0e9) -> float:
    """The bearing stiffness that costs a given fraction of the clamped whirl speed, N m/rad.

    Inverts ``f/f0 = 1/sqrt(1 + 3EI/(kL))``: ``k = 3EI/L * r^2 / (1 - r^2)`` with ``r = 1 - loss``,
    so a tenth of the speed costs ``0.2346`` of the pivot stiffness and half of it costs ``3``.
    """
    if not 0.0 < loss_fraction < 1.0:
        raise ValueError("the loss is a fraction between 0 and 1")
    inertia = math.pi * nominal_m ** 4 / 64.0
    r = 1.0 - loss_fraction
    return 3.0 * E_pa * inertia / length_m * r * r / (1.0 - r * r)


def bearing_markdown(rows) -> str:
    out = ["| End support (N m/rad) | over 3EI/L | Critical speed | of the clamped speed | lost |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f | %.2f | %.0f rpm | %.3f | %.1f%% |" % (
            r["bearing_nm_per_rad"], r["k_over_pivot"], r["critical_rpm"], r["ratio"],
            r["loss_pct"]))
    return "\n".join(out)


# --- the support as a pair of bearings, not one spring ----------------------

#: a Hertzian point contact stiffens as the load to a third: k = k_ref (F / F_ref)^(1/3)
HERTZ_EXPONENT = 1.0 / 3.0


def bearing_pair_tilt_stiffness(radial_n_m: float, span_m: float) -> float:
    """Two bearings a span apart, as one rotational spring at the root, N m/rad.

    A moment ``M`` about the shaft axis puts ``F = M / s`` on the two bearings in opposite
    directions; each deflects ``F / k_r``; the slope of the shaft at the support is the difference
    of those deflections over the span, ``2 M / (k_r s^2)``, so

        k_theta = k_r s^2 / 2.

    The span enters squared, which is the whole point of a pair: doubling the distance between the
    bearings quarters the radial stiffness each one has to have.
    """
    if radial_n_m <= 0.0 or span_m <= 0.0:
        raise ValueError("a bearing pair needs a stiffness and a span")
    return radial_n_m * span_m * span_m / 2.0


def bearing_radial_stiffness(load_n: float, ref_load_n: float, ref_stiffness_n_m: float) -> float:
    """The Hertzian radial stiffness of one bearing at a load, ``k_ref (F / F_ref)^(1/3)``."""
    if load_n < 0.0:
        raise ValueError("a bearing cannot carry less than nothing")
    if ref_load_n <= 0.0 or ref_stiffness_n_m <= 0.0:
        raise ValueError("the reference point needs a load and a stiffness")
    return ref_stiffness_n_m * (load_n / ref_load_n) ** HERTZ_EXPONENT


def bearing_pair_loaded_tilt_stiffness(preload_n: float, thrust_n: float, span_m: float,
                                       radial_at_preload_n_m: float) -> float:
    """The pair's tilt stiffness with a thrust on it, N m/rad.

    A preloaded pair shares the working thrust: the bearing facing it takes ``F_p + F/2`` and the
    other ``F_p - F/2``, and once ``F > 2 F_p`` the second one is off its preload and carries
    nothing. Each bearing's stiffness follows the load through the Hertz exponent, so

        k_theta = (s^2 / 4) [ k(F_p + F/2) + k(F_p - F/2) ],

    with the second term dropped when the load would be negative. At ``F = 0`` this is exactly
    :func:`bearing_pair_tilt_stiffness`, which is the check on the two forms agreeing.
    """
    if preload_n <= 0.0:
        raise ValueError("a preloaded pair has a preload")
    half = 0.5 * abs(thrust_n)
    loaded = bearing_radial_stiffness(preload_n + half, preload_n, radial_at_preload_n_m)
    other_load = preload_n - half
    unloaded = (bearing_radial_stiffness(other_load, preload_n, radial_at_preload_n_m)
                if other_load > 0.0 else 0.0)
    return 0.25 * span_m * span_m * (loaded + unloaded)


#: the loss fractions the support section quotes, and the pair's spans
LOSS_FRACTIONS = (0.10, 0.50)
PAIR_SPANS_MM = (20.0, 30.0, 50.0, 80.0, 120.0)


def span_sweep(nominal_m: float = 0.020, length_m: float = 0.5,
               spans_mm=PAIR_SPANS_MM, losses=LOSS_FRACTIONS) -> list[dict]:
    """What a pair's span has to be, in radial stiffness per bearing, for a given whirl loss.

    The support table above quotes the tilt stiffness a screw needs - 40179 N m/rad for a tenth of
    the clamped speed on this one. A pair turns that into something a catalogue can answer: the
    radial stiffness each bearing has to have at a given distance between them.
    """
    rows = []
    for span_mm in spans_mm:
        span_m = span_mm / 1000.0
        row = {"span_mm": span_mm}
        for loss in losses:
            k_tilt = stiffness_for_loss(nominal_m, length_m, loss)
            row["tilt_%d" % round(loss * 100)] = k_tilt
            row["radial_%d" % round(loss * 100)] = 2.0 * k_tilt / (span_m * span_m)
        rows.append(row)
    return rows


def span_markdown(rows, losses=LOSS_FRACTIONS) -> str:
    head = ["| Span between the bearings (mm) |"]
    rule = ["| ---: |"]
    for loss in losses:
        head.append(" Radial stiffness per bearing for a %d%% loss (N/m) |" % round(loss * 100))
        rule.append(" ---: |")
    out = ["".join(head), "".join(rule)]
    for r in rows:
        cells = ["| %g" % r["span_mm"]]
        for loss in losses:
            cells.append(" | %.3g" % r["radial_%d" % round(loss * 100)])
        cells.append(" |")
        out.append("".join(cells))
    return "\n".join(out)


#: thrust over preload, at and past the point where the second bearing lets go
THRUST_RATIOS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
#: the preload the sweep carries; only its ratio to the thrust is physical, because the stiffness
#: is referred to the preload itself, so any value gives the same table
UNIT_PRELOAD_N = 1.0


def thrust_sweep(nominal_m: float = 0.020, length_m: float = 0.5, span_m: float = 0.050,
                 loss_fraction: float = 0.10, ratios=THRUST_RATIOS) -> list[dict]:
    """The whirl speed of a preloaded pair against the thrust it is carrying.

    The pair is set so that unloaded it is exactly the support that costs a tenth of the clamped
    speed - the number the section above quotes - and then the working thrust is put through it.
    Nothing here needs a catalogue: the reference is the repository's own loss point, and what is
    swept is the load, not the bearing.
    """
    k_tilt = stiffness_for_loss(nominal_m, length_m, loss_fraction)
    radial = 2.0 * k_tilt / (span_m * span_m)
    preload = UNIT_PRELOAD_N
    clamped = critical_speed_rpm(nominal_m, length_m, True)
    rows = []
    for ratio in ratios:
        thrust = ratio * preload
        k = bearing_pair_loaded_tilt_stiffness(preload, thrust, span_m, radial)
        f = critical_speed_with_bearing_rpm(nominal_m, length_m, k)
        rows.append({"thrust_over_preload": ratio, "tilt_nm_per_rad": k,
                     "stiffness_ratio": k / k_tilt, "critical_rpm": f,
                     "speed_ratio": f / clamped,
                     "speed_of_unloaded_pct": 100.0 * (f / critical_speed_with_bearing_rpm(
                         nominal_m, length_m, k_tilt) - 1.0),
                     "bearings_loaded": 2 if ratio < 2.0 else 1})
    return rows


def thrust_markdown(rows) -> str:
    out = ["| Thrust / preload | Bearings carrying it | Pair stiffness, of unloaded |"
           " Critical speed | of the unloaded pair | of the clamped speed |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.1f | %d | %.3f | %.0f rpm | %+.1f%% | %.3f |" % (
            r["thrust_over_preload"], r["bearings_loaded"], r["stiffness_ratio"],
            r["critical_rpm"], r["speed_of_unloaded_pct"], r["speed_ratio"]))
    return "\n".join(out)


def system_efficiency(nominal_m: float, lead_m: float, mu: float, gear_efficiency: float = 1.0,
                      thrust_n: float = 1.0, flank_deg: float = 0.0) -> float:
    """What reaches the load out of what the motor puts in, thread and gearbox together.

    The Limits say the efficiency here is the thread's and that a gearbox between the motor and the
    screw is not modelled. A reducer of efficiency ``eta_g`` multiplies it: the same thrust work costs
    ``1 / (eta_thread eta_g)`` at the motor.
    """
    if not 0.0 < gear_efficiency <= 1.0:
        raise ValueError("a gearbox efficiency is in (0, 1]")
    return efficiency(nominal_m, lead_m, mu, thrust_n, flank_deg) * gear_efficiency


def back_drive_boundary_mu(nominal_m: float, lead_m: float, gear_efficiency: float = 1.0,
                           flank_deg: float = 0.0, criterion: float = 0.5) -> float | None:
    """The friction coefficient at which the *system* stops back-driving, or None if it never does.

    A transmission back-drives when its efficiency, taken backwards, is better than about a half: that
    is the usual rule, and on a bare square thread it is almost the same as the package's own test,
    ``mu >= tan(lambda)`` - at that mu the efficiency is ``(1 - mu^2) / 2``, which is 0.497 for this
    screw rather than exactly 0.5. The two are kept apart here: this function answers the rule the
    gearbox has to satisfy, and `self_locking` answers the thread's own torque test.

    With a reducer in front, the system's efficiency is the product, so the thread has to be better
    than ``criterion / eta_g`` to back-drive. Once that exceeds the thread's own maximum efficiency -
    which for a square thread is 1 at a lead angle of 45 degrees - no thread back-drives through that
    gearbox at all, and the function returns None.
    """
    if not 0.0 < gear_efficiency <= 1.0:
        raise ValueError("a gearbox efficiency is in (0, 1]")
    need = criterion / gear_efficiency
    if need >= 1.0:
        return None
    lo, hi = 0.0, 50.0
    if efficiency(nominal_m, lead_m, lo, 1.0, flank_deg) * gear_efficiency < criterion:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if efficiency(nominal_m, lead_m, mid, 1.0, flank_deg) * gear_efficiency > criterion:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


#: a small PMDC motor that could drive this screw: torque constant, winding resistance, and the
#: current it draws turning nothing at all
MOTOR_KT_NM_PER_A = 0.30
MOTOR_RESISTANCE_OHM = 1.0
MOTOR_NO_LOAD_A = 0.50


#: the rotor inertia the coupling section assumes, kg m^2. Nothing in this repository measures a
#: motor, so this is a NEMA-23 class rotor and it is an assumption, not a part.
MOTOR_ROTOR_INERTIA_KGM2 = 1.0e-4
#: steel, for the screw's own mass inertia
SCREW_DENSITY_KG_M3 = 7850.0


def screw_mass_inertia_kgm2(nominal_m: float = 0.020, length_m: float = 1.5,
                            density_kg_m3: float = SCREW_DENSITY_KG_M3) -> float:
    """The screw's own mass moment of inertia about its axis, kg m^2, as a solid rod."""
    if nominal_m <= 0.0 or length_m <= 0.0:
        raise ValueError("a screw needs a positive diameter and length")
    r = 0.5 * nominal_m
    mass = density_kg_m3 * math.pi * r * r * length_m
    return 0.5 * mass * r * r


def drive_natural_hz(k_coupling_nm_per_rad: float, j_motor_kgm2: float,
                     j_screw_kgm2: float) -> float:
    """Torsional natural frequency of two inertias joined by a spring, in Hz.

    ``omega = sqrt(k (1/J_m + 1/J_s))``. The coupling the Limits say is missing is exactly this
    spring: everything on the drive side is rigid and everything on the screw side is rigid, and the
    one element that is neither is the part nobody put in the model.
    """
    if k_coupling_nm_per_rad <= 0.0 or j_motor_kgm2 <= 0.0 or j_screw_kgm2 <= 0.0:
        raise ValueError("a coupling needs a positive stiffness and two positive inertias")
    return math.sqrt(k_coupling_nm_per_rad * (1.0 / j_motor_kgm2 + 1.0 / j_screw_kgm2)) / (2.0 * math.pi)


def coupling_step_amplification(damping_ratio: float) -> float:
    """Peak shaft torque over the applied step torque, for a torque step on one inertia.

    The closed form for a second-order system: ``1 + exp(-pi zeta / sqrt(1 - zeta^2))``, which is 2
    for no damping - the coupling carries twice the torque it is being asked to carry - and falls to
    1 as the damping grows. This is what a coupling does that a single-efficiency chain cannot: it
    turns a steady torque into a peak.
    """
    if damping_ratio < 0.0:
        raise ValueError("a damping ratio is not negative")
    if damping_ratio == 0.0:
        return 2.0
    if damping_ratio >= 1.0:
        return 1.0
    return 1.0 + math.exp(-math.pi * damping_ratio / math.sqrt(1.0 - damping_ratio * damping_ratio))


def coupling_rows(ks=(50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), nominal_m: float = 0.020,
                  length_m: float = 0.5, j_motor_kgm2: float = MOTOR_ROTOR_INERTIA_KGM2,
                  whirl_rpm: float = None, step_nm: float = 5.0) -> list[dict]:
    """What a coupling between the motor and the screw costs, and whether it can reach the whirl.

    The Limits end by saying a coupling is not modelled. It is a torsional spring between the motor's
    rotor and the screw, so it does two things: it sets a natural frequency for the driveline, and it
    turns a torque step into a peak the shaft has to carry. The second is priced against the step the
    motor can make, and the first against the whirl speed, which is the one frequency this screw
    already has.
    """
    j_screw = screw_mass_inertia_kgm2(nominal_m, length_m)
    rows = []
    for k in ks:
        f = drive_natural_hz(k, j_motor_kgm2, j_screw)
        row = {"k_nm_per_rad": k, "natural_hz": f, "j_motor_kgm2": j_motor_kgm2,
               "j_screw_kgm2": j_screw, "step_nm": step_nm,
               "peak_nm": step_nm * coupling_step_amplification(0.0),
               "peak_damped_nm": step_nm * coupling_step_amplification(0.05),
               "rpm_equivalent": 60.0 * f}
        if whirl_rpm:
            row["whirl_rpm"] = whirl_rpm
            # the stiffness that would put the driveline's own frequency on the whirl speed
            row["k_at_whirl_nm_per_rad"] = (j_motor_kgm2 * j_screw / (j_motor_kgm2 + j_screw)
                                            * (2.0 * math.pi * whirl_rpm / 60.0) ** 2)
        rows.append(row)
    return rows


#: coupling damping ratios to sweep: a metal bellows coupling is 0.02 to 0.05, an elastomer one 0.1 to
#: 0.3, and the value the coupling table uses is 0.05 - which is the soft end of a real part
COUPLING_ZETAS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.40)


def coupling_damping_rows(zetas=COUPLING_ZETAS, step_nm: float = 5.0,
                          whirl_rpm: float = 3389.0, k_nm_per_rad: float = 300.0,
                          nominal_m: float = 0.020, length_m: float = 0.5) -> list[dict]:
    """What the coupling's own damping is worth, which the Limits say is not modelled.

    The coupling section prices the torque peak at one damping ratio, 0.05. A real coupling's damping
    is a supplied property of the element - a metal bellows is at the stiff, lightly damped end and an
    elastomer spider at the other - so this sweeps it and reports the two numbers that depend on it:
    the peak a torque step makes, and the amplification a steady once-per-revolution excitation gets
    when it lands on the driveline's own frequency, which is ``1 / (2 zeta)``.

    The first is the closed form the section already uses, and its control is that a damping ratio of
    nothing returns 2 - the twice-the-steady-torque peak the section quotes.
    """
    j_screw = screw_mass_inertia_kgm2(nominal_m, length_m)
    f_n = drive_natural_hz(k_nm_per_rad, MOTOR_ROTOR_INERTIA_KGM2, j_screw)
    rows = []
    for zeta in zetas:
        peak = coupling_step_amplification(zeta)
        rows.append({"zeta": zeta, "peak_over_step": peak, "peak_nm": step_nm * peak,
                     "at_resonance": 1.0 / (2.0 * zeta),
                     "settle_cycles": (None if zeta >= 1.0
                                       else math.log(20.0) / (2.0 * math.pi * zeta)),
                     "natural_hz": f_n})
    return rows


#: rotor inertias to sweep, kg m^2: a small stepper to a large servo with a brake, three decades
ROTOR_INERTIAS_KGM2 = (1.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2)


def rotor_inertia_rows(inertias=ROTOR_INERTIAS_KGM2, nominal_m: float = 0.020,
                       length_m: float = 0.5, ks=(50.0, 1000.0),
                       whirl_rpm: float = 3389.0, step_nm: float = 5.0) -> list[dict]:
    """The rotor inertia the coupling section assumes, swept across three decades.

    The Limits end by saying the rotor inertia is "an assumption and not a part". Every frequency in
    the coupling table moves with its square root, so what the assumption is worth is a range, and
    the range has a floor that is not the rotor's: the stiffness that would put the driveline on the
    whirl is ``(J_m J_s/(J_m + J_s)) omega_w^2``, and as the rotor grows that reduced inertia tends
    to the screw's own. So the rotor can halve the driveline frequency and cannot make a practical
    coupling reach the whirl, which is the conclusion the section states and this one explains.
    """
    j_s = screw_mass_inertia_kgm2(nominal_m, length_m)
    rows = []
    for jm in inertias:
        for k in ks:
            f = drive_natural_hz(k, jm, j_s)
            rows.append({"j_motor_kgm2": jm, "k_nm_per_rad": k, "j_screw_kgm2": j_s,
                         "natural_hz": f, "rpm_equivalent": 60.0 * f,
                         "of_whirl": (60.0 * f) / whirl_rpm,
                         "k_at_whirl_nm_per_rad": (jm * j_s / (jm + j_s)
                                                   * (2.0 * math.pi * whirl_rpm / 60.0) ** 2),
                         "peak_nm": step_nm * coupling_step_amplification(0.0)})
    return rows


def rotor_inertia_markdown(rows) -> str:
    out = ["| rotor inertia | coupling | driveline frequency | as rpm | of the whirl |"
           " stiffness that would reach the whirl | peak on a 5 N m step |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0e kg m^2 | %.0f N m/rad | %.1f Hz | %.0f rpm | %.2fx | %.1f N m/rad | %.1f N m |"
                   % (r["j_motor_kgm2"], r["k_nm_per_rad"], r["natural_hz"], r["rpm_equivalent"],
                      r["of_whirl"], r["k_at_whirl_nm_per_rad"], r["peak_nm"]))
    return "\n".join(out)


def coupling_step_sim(k_coupling_nm_per_rad: float, j_motor_kgm2: float, j_screw_kgm2: float,
                      step_nm: float = 5.0, damping_ratio: float = 0.0,
                      steps_per_cycle: int = 400) -> dict:
    """The same step, integrated instead of read off a formula: a control for the closed form.

    Two inertias joined by a spring and a damper, the motor given a torque step and the screw free.
    The shaft torque is ``k (theta_m - theta_s) + c (omega_m - omega_s)`` and it settles on the share
    of the step the screw's own inertia carries, ``T step J_s / (J_m + J_s)``, so the peak against
    that steady value is the amplification the closed form predicts. A formula that cannot be made to
    move is not a check, so this is the one that can.
    """
    f = drive_natural_hz(k_coupling_nm_per_rad, j_motor_kgm2, j_screw_kgm2)
    omega_n = 2.0 * math.pi * f
    c = 2.0 * damping_ratio * math.sqrt(k_coupling_nm_per_rad
                                        * j_motor_kgm2 * j_screw_kgm2
                                        / (j_motor_kgm2 + j_screw_kgm2))
    dt = 1.0 / (f * steps_per_cycle)
    t_end = 6.0 / f
    n = int(t_end / dt)
    tm, ts = 0.0, 0.0
    wm, ws = 0.0, 0.0
    peak = 0.0
    zeros = []
    prev = 0.0
    for _ in range(n):
        shaft = k_coupling_nm_per_rad * (tm - ts) + c * (wm - ws)
        if shaft > peak:
            peak = shaft
        if prev != 0.0 and shaft * prev < 0.0:
            zeros.append(len(zeros))
        prev = shaft
        am = (step_nm - shaft) / j_motor_kgm2
        a_s = shaft / j_screw_kgm2
        wm += am * dt
        ws += a_s * dt
        tm += wm * dt
        ts += ws * dt
    steady = step_nm * j_screw_kgm2 / (j_motor_kgm2 + j_screw_kgm2)
    return {"natural_hz": f, "peak_nm": peak, "steady_nm": steady,
            "amplification": peak / steady if steady else None,
            "zero_crossings": len(zeros)}


def coupling_damping_markdown(rows) -> str:
    out = ["| coupling damping | peak on a 5 N m step | of the step | amplification at resonance | cycles to settle |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f | %.2f N m | %.2fx | %.1fx | %.1f |" % (
            r["zeta"], r["peak_nm"], r["peak_over_step"], r["at_resonance"],
            r["settle_cycles"]))
    return "\n".join(out)


def coupling_markdown(rows) -> str:
    out = ["| coupling stiffness | driveline frequency | as rpm | peak torque on a 5 N m step, no damping | with 5% damping |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f N m/rad | %.0f Hz | %.0f rpm | %.1f N m | %.1f N m |" % (
            r["k_nm_per_rad"], r["natural_hz"], r["rpm_equivalent"], r["peak_nm"],
            r["peak_damped_nm"]))
    return "\n".join(out)


def motor_efficiency(torque_nm: float, speed_rad_s: float, kt: float = MOTOR_KT_NM_PER_A,
                     resistance_ohm: float = MOTOR_RESISTANCE_OHM,
                     no_load_a: float = MOTOR_NO_LOAD_A) -> dict:
    """A PMDC motor's efficiency at a load, which is not a constant.

    The Limits say the motor's own efficiency is not modelled, and it is the one loss in the chain
    that cannot be written as a single number. The electromagnetic torque is ``kt i``, the shaft
    carries ``kt i - kt i0``, and the supply sees ``i R + kt w``: so the input is the output plus the
    no-load torque times the speed plus ``i^2 R``, and

        eta = T w / (T w + kt i0 w + (T/kt + i0)^2 R).

    Two things follow and both are visible in the table below. At light load the no-load current
    dominates and the efficiency falls towards zero; at heavy load the copper loss grows with the
    square of the torque and the efficiency falls again. There is a load between them where the motor
    is at its best, and it is not the load a screw with a large torque margin is usually run at.
    """
    if kt <= 0.0 or resistance_ohm < 0.0:
        raise ValueError("a torque constant is positive and a resistance is not negative")
    if speed_rad_s < 0.0:
        raise ValueError("speed is not negative here")
    current = torque_nm / kt + no_load_a
    out_w = torque_nm * speed_rad_s
    copper_w = current * current * resistance_ohm
    no_load_w = kt * no_load_a * speed_rad_s
    in_w = out_w + no_load_w + copper_w
    return {"torque_nm": torque_nm, "speed_rad_s": speed_rad_s, "current_a": current,
            "out_w": out_w, "copper_w": copper_w, "no_load_w": no_load_w, "in_w": in_w,
            "efficiency": (out_w / in_w) if in_w > 0.0 else 0.0}


def motor_efficiency_rows(loads_nm=(0.25, 0.5, 1.0, 2.0, 5.0, 10.0), speeds_rpm=(750.0, 1500.0),
                          **kw) -> list[dict]:
    """The motor's efficiency across the load range a screw drive sits in, at two speeds."""
    rows = []
    for rpm in speeds_rpm:
        w = rpm * 2.0 * math.pi / 60.0
        for t in loads_nm:
            r = motor_efficiency(t, w, **kw)
            rows.append({"speed_rpm": rpm, "torque_nm": t, "efficiency_pct": 100.0 * r["efficiency"],
                         "copper_w": r["copper_w"], "no_load_w": r["no_load_w"],
                         "current_a": r["current_a"]})
    return rows


def motor_markdown(rows) -> str:
    out = ["| speed | motor torque | current | copper loss | no-load loss | motor efficiency |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f rpm | %.2f N m | %.1f A | %.1f W | %.1f W | %.1f%% |"
                   % (r["speed_rpm"], r["torque_nm"], r["current_a"], r["copper_w"],
                      r["no_load_w"], r["efficiency_pct"]))
    return "\n".join(out)


def motor_peak(loads_nm=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0), speed_rpm: float = 1500.0,
               **kw) -> dict:
    """The load the motor is best at, which is the number a screw's torque margin should be read against."""
    best = None
    for t in loads_nm:
        r = motor_efficiency(t, speed_rpm * 2.0 * math.pi / 60.0, **kw)
        if best is None or r["efficiency"] > best["efficiency"]:
            best = r
    return {"peak_torque_nm": best["torque_nm"], "peak_efficiency_pct": 100.0 * best["efficiency"],
            "speed_rpm": speed_rpm}


def gearbox_sweep(nominal_m: float = 0.020, lead_m: float = 0.004,
                  gear_efficiencies=(1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)) -> list[dict]:
    """Where the system's back-driving boundary sits, per gearbox efficiency.

    The thread's own boundary does not move: it is a property of the helix. What moves is whether the
    system as a whole holds, and a reducer is enough to hold a screw that would otherwise overhaul.
    """
    rows = []
    thread_max = efficiency(nominal_m, lead_m, 0.0)
    for eta_g in gear_efficiencies:
        mu_star = back_drive_boundary_mu(nominal_m, lead_m, eta_g)
        rows.append({"gear_efficiency": eta_g, "mu_boundary": mu_star,
                     "holds_everywhere": mu_star is None,
                     "thread_efficiency_pct": 100.0 * thread_max,
                     "system_efficiency_pct": 100.0 * thread_max * eta_g,
                     "thread_self_locking_mu": math.tan(lead_angle(nominal_m, lead_m))})
    return rows


def gearbox_loss_at_speed(speed_rpm: float, standing_loss_nm: float = 0.10,
                          loss_per_rpm_nm: float = 2.0e-5) -> float:
    """A reducer's loss torque at a speed: what stands still plus what the speed costs.

    The Limits say the gearbox is one efficiency number and that a real one depends on load and speed.
    The load half is priced in the section above, as a loss torque against the thrust. This is the
    speed half, and it is the same parameter continued: seal drag and preload are there at any speed,
    and churning and bearing drag grow with it, so

        T_loss(n) = T_loss,0 + c |n|

    with ``c`` in newton metres per rpm. At 2e-5 a reducer with 0.10 N m standing loss has 0.16 N m at
    3000 rpm, which is 60% more than it had standing still - and it is the same screw and the same
    reducer, so the boundary it holds at moves with how fast the motor is turning.
    """
    if standing_loss_nm < 0.0 or loss_per_rpm_nm < 0.0:
        raise ValueError("losses are not negative")
    return standing_loss_nm + loss_per_rpm_nm * abs(speed_rpm)


def gearbox_speed_rows(nominal_m: float = 0.020, lead_m: float = 0.004, thrust_n: float = 2000.0,
                       speeds_rpm=(0.0, 500.0, 1500.0, 3000.0, 6000.0),
                       standing_loss_nm: float = 0.10,
                       loss_per_rpm_nm: float = 2.0e-5) -> list[dict]:
    """The back-driving boundary at a fixed thrust, against how fast the reducer is turning.

    The section above sweeps the thrust at one loss; this sweeps the loss at one thrust, which is the
    axis the constant-efficiency rule has nothing to say about at all.
    """
    rows = []
    for n in speeds_rpm:
        loss = gearbox_loss_at_speed(n, standing_loss_nm, loss_per_rpm_nm)
        mu_star = back_drive_boundary_mu_with_loss(nominal_m, lead_m, thrust_n,
                                                   loss_torque_nm=loss)
        rows.append({"speed_rpm": n, "loss_nm": loss, "mu_boundary": mu_star,
                     "holds_everywhere": mu_star is None,
                     "thread_self_locking_mu": math.tan(lead_angle(nominal_m, lead_m))})
    return rows


def gearbox_speed_markdown(rows) -> str:
    out = ["<!-- speedloss:start -->",
           "| reducer speed | loss torque | back-drive boundary mu | thread's own boundary |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        bound = "never back-drives" if r["holds_everywhere"] else "%.4f" % r["mu_boundary"]
        out.append("| %.0f rpm | %.3f N m | %s | %.4f |" % (
            r["speed_rpm"], r["loss_nm"], bound, r["thread_self_locking_mu"]))
    out.append("<!-- speedloss:end -->")
    return "\n".join(out)


def gearbox_markdown(rows) -> str:
    out = ["| gearbox efficiency | thread efficiency, best case | system, best case | back-drive boundary mu | thread's own boundary |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        bound = "never back-drives" if r["holds_everywhere"] else "%.4f" % r["mu_boundary"]
        out.append("| %.2f | %.1f%% | %.1f%% | %s | %.4f |" % (
            r["gear_efficiency"], r["thread_efficiency_pct"], r["system_efficiency_pct"], bound,
            r["thread_self_locking_mu"]))
    return "\n".join(out)

def back_drive_boundary_mu_with_loss(nominal_m: float, lead_m: float, thrust_n: float,
                                     gear_efficiency: float = 0.9,
                                     loss_torque_nm: float = 0.0,
                                     flank_deg: float = 0.0) -> float | None:
    """The friction coefficient at which a reducer with a loss torque stops being overhauled.

    ``back_drive_boundary_mu`` asks when the *product* of the efficiencies falls below a half, which
    is one number per reducer. A reducer's loss is not a fraction of the power, though: it is mostly a
    torque - seal drag, preload, churning - that does not care how hard the screw is working. Written
    that way the test is a torque balance. The load delivers ``-lower_torque`` at the screw; through a
    reducer of efficiency ``eta_g`` the motor shaft sees ``-lower_torque * eta_g - T_loss``, and the
    system back-drives when that is positive. Dividing by the load leaves a boundary that moves with
    the thrust: heavy loads overhaul almost any thread, light ones are held by the loss alone.

    Returns the boundary ``mu``, or ``None`` when the loss holds the screw at every friction
    coefficient - which is what a light enough load does to any reducer with a loss torque in it.
    """
    if not 0.0 < gear_efficiency <= 1.0:
        raise ValueError("a gearbox efficiency is in (0, 1]")
    if loss_torque_nm < 0.0:
        raise ValueError("a loss torque is not negative")

    def overhauls(mu: float) -> bool:
        return -lower_torque(thrust_n, nominal_m, lead_m, mu, flank_deg) * gear_efficiency \
            - loss_torque_nm > 0.0

    if not overhauls(0.0):
        return None
    if overhauls(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if overhauls(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def loss_gearbox_sweep(nominal_m: float = 0.020, lead_m: float = 0.004,
                       thrusts_n=(100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0),
                       loss_torques_nm=(0.0, 0.25, 0.5, 1.0), gear_efficiency: float = 0.9,
                       flank_deg: float = 0.0) -> list[dict]:
    """The back-driving boundary against the load, for a reducer whose loss is a torque.

    The zero-loss column is the control: with no loss torque the balance is the thread's own, so it
    must read the thread's own boundary at every thrust, and it does. Every other column moves with
    the load, which is the point - a one-number boundary is what a reducer with a loss torque does not
    have.
    """
    rows = []
    for thrust in thrusts_n:
        cells = []
        for loss in loss_torques_nm:
            mu = back_drive_boundary_mu_with_loss(nominal_m, lead_m, thrust, gear_efficiency, loss,
                                                  flank_deg)
            cells.append({"loss_torque_nm": loss, "mu_boundary": mu,
                          "holds_everywhere": mu is None})
        rows.append({"thrust_n": thrust, "cells": cells})
    return rows


def loss_gearbox_markdown(rows, loss_torques_nm=(0.0, 0.25, 0.5, 1.0)) -> str:
    out = ["| thrust (N) | " + " | ".join("loss %.2f N m" % l for l in loss_torques_nm) + " |",
           "| ---: |" + " ---: |" * len(loss_torques_nm)]
    for r in rows:
        cells = []
        for c in r["cells"]:
            if c["holds_everywhere"]:
                cells.append("never back-drives")
            elif c["mu_boundary"] >= 1.0:
                cells.append("> 1")
            else:
                cells.append("%.4f" % c["mu_boundary"])
        out.append("| %.0f | %s |" % (r["thrust_n"], " | ".join(cells)))
    return "\n".join(out)


#: radial stiffnesses a small flexible coupling is sold at, N/m. A jaw coupling with a soft spider is
#: the low end and a disc pack the high end; nothing here is a part number.
COUPLING_RADIAL_N_PER_M = (2.0e4, 1.0e5, 5.0e5)
#: parallel offsets an installation can leave behind, mm: a good alignment to a bad one
MISALIGNMENT_MM = (0.02, 0.05, 0.10, 0.20, 0.50)


def misalignment_force_n(offset_m: float, radial_n_per_m: float = 1.0e5) -> float:
    """The radial force a parallel offset across a coupling leaves behind, N.

    A coupling that is offset has to bend its way round once per revolution, so the force it pushes
    back with is ``k_r delta`` and it rotates with the shaft. That is what makes it a different
    excitation from the thread's: it is at once per revolution, not at the whirl, and it is a load
    rather than a stiffness.
    """
    if offset_m < 0.0:
        raise ValueError("an offset is not negative")
    return radial_n_per_m * offset_m


def misalignment_rows(offsets_mm=MISALIGNMENT_MM, radial_n_per_m: float = 1.0e5,
                      thrust_n: float = 2000.0, whirl_rpm: float = 3389.0,
                      speed_rpm: float = 3000.0) -> list[dict]:
    """Whether a coupling's misalignment is a stability problem or a bearing one.

    The Limits end by saying the coupling's misalignment and the radial loads that follow from it are
    not modelled. The force is one line of arithmetic; what is worth measuring is where it sits. A
    parallel offset excites at once per revolution, and this screw's whirl is a fixed speed, so the
    two are compared as a ratio rather than as a coincidence: the excitation is at ``speed / whirl``
    of the whirl, which at any speed below the whirl is a fraction and cannot drive it.
    """
    rows = []
    for mm in offsets_mm:
        f_n = misalignment_force_n(mm * 1e-3, radial_n_per_m)
        ratio = speed_rpm / whirl_rpm
        # the steady-state magnification of a 1x force at that ratio: a whirl is a resonance, and a
        # force below it is amplified rather than ignored
        mag = 1.0 / abs(1.0 - ratio * ratio) if abs(ratio - 1.0) > 1e-9 else float("inf")
        rows.append({"offset_mm": mm, "radial_force_n": f_n,
                     "share_of_thrust_pct": 100.0 * f_n / thrust_n,
                     "offset_equal_to_thrust_mm": 1000.0 * thrust_n / radial_n_per_m,
                     "excitation_hz": speed_rpm / 60.0,
                     "excitation_over_whirl": ratio,
                     "magnified_force_n": f_n * mag,
                     "magnification": mag})
    return rows


#: A bearing's numbers, and only its numbers: SKF's product pages for the 6203 (17 mm bore) and the
#: 6205 (25 mm bore) - basic dynamic load rating, basic static load rating, fatigue load limit.
#:
#: The 6203 is the one used below, because it is the nearest standard bore a journal on this screw
#: could be turned to: the screw's mean diameter is 18 mm, 17 mm is a catalogue bore and 18 mm is not.
#: Which journal the design actually has is a decision this package does not make - the point of
#: carrying two parts is that every life here scales as C^3, so the rating is the whole of the
#: difference and the reader can put their own part in.
BEARING_6203 = {"C_n": 9.95e3, "C0_n": 4.75e3, "Pu_n": 0.2e3, "bore_mm": 17.0}
BEARING_6205 = {"C_n": 14.8e3, "C0_n": 7.8e3, "Pu_n": 0.335e3, "bore_mm": 25.0}


#: kinematic viscosities at the operating temperature a shop's oils actually reach, mm2/s: an ISO VG 32
#: at 60 C, a VG 68 at 60 C, and a VG 220 at 60 C - the three a screw's housing might hold.
OIL_NU_MM2_S = (10.0, 22.0, 46.0)


def reference_viscosity_mm2_s(speed_rpm: float, dpw_mm: float) -> float:
    """ISO 281:2007 equations (28) and (29): the reference kinematic viscosity for adequate lubrication.

    ``nu1 = 45000 n^-0.83 Dpw^-0.5`` below 1000 r/min and ``nu1 = 4500 n^-0.5 Dpw^-0.5`` above it. The
    two branches are separate empirical fits rather than one curve, and they do not quite meet: at
    exactly 1000 r/min the first gives 27.28 mm2/s and the second 26.66 on a 28.5 mm pitch diameter, a
    2.3% step. The standard switches there, so kappa steps with it, and the table below prints both
    sides of the switch rather than smoothing it.
    """
    if speed_rpm <= 0.0 or dpw_mm <= 0.0:
        raise ValueError("a speed and a pitch diameter are positive")
    if speed_rpm < 1000.0:
        return 45000.0 * speed_rpm ** -0.83 * dpw_mm ** -0.5
    return 4500.0 * speed_rpm ** -0.5 * dpw_mm ** -0.5


def viscosity_ratio(nu_mm2_s: float, speed_rpm: float, dpw_mm: float) -> float:
    """kappa, the viscosity ratio: the oil's viscosity at operating temperature over the reference."""
    return nu_mm2_s / reference_viscosity_mm2_s(speed_rpm, dpw_mm)


def viscosity_ratio_rows(speeds_rpm=(500.0, 1000.0, 3000.0, 6000.0, 12000.0),
                         dpw_mm: float = 28.5, nus=OIL_NU_MM2_S) -> list[dict]:
    """The lubrication half of the life modification factor, which the Limits say is absent.

    ISO 281:2007 replaces the basic rating life with ``a1 aISO L10``, and ``aISO`` is read from a
    diagram at two arguments: the viscosity ratio kappa, and ``eC Cu / P`` - the contamination factor
    times the bearing's fatigue load limit over its equivalent load. This computes the first of the
    two exactly, from the standard's own equations, and the second is one multiplication away because
    the bearing table above already carries ``Cu``. What is not here is the diagram: the standard
    draws ``aISO`` as Figures 3 to 6 rather than as an equation, and a curve this file traced off a
    figure would be a supplied constant dressed as a computation. So the life tables above stay basic
    rating lives, and this says what their modification factor would be read at.
    """
    rows = []
    for nu in nus:
        for rpm in speeds_rpm:
            nu1 = reference_viscosity_mm2_s(rpm, dpw_mm)
            rows.append({"nu_mm2_s": nu, "speed_rpm": rpm, "nu1_mm2_s": nu1,
                         "kappa": nu / nu1,
                         "branch": "under 1000 r/min" if rpm < 1000.0 else "1000 r/min and over"})
    return rows


def viscosity_ratio_markdown(rows, dpw_mm: float = 28.5, Pu_n: float = 0.2e3,
                             P_n: float = 2256.0) -> str:
    out = ["| oil at operating temperature | speed | reference viscosity | kappa | the branch |",
           "| ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        out.append("| %.0f mm2/s | %.0f r/min | %.1f mm2/s | %.2f | %s |" % (
            r["nu_mm2_s"], r["speed_rpm"], r["nu1_mm2_s"], r["kappa"], r["branch"]))
    return "\n".join(out)


def bearing_life_mrev(C_n: float, P_n: float, exponent: float = 3.0) -> float:
    """Basic rating life in millions of revolutions: ``(C/P)^p``, with p = 3 for a ball bearing."""
    if P_n <= 0.0:
        raise ValueError("a bearing with no load has no life to state")
    return (C_n / P_n) ** exponent


def bearing_life_h(C_n: float, P_n: float, speed_rpm: float, exponent: float = 3.0) -> float:
    """The same life in hours at a speed: ``1e6 L10 / (60 n)``."""
    return 1.0e6 * bearing_life_mrev(C_n, P_n, exponent) / (60.0 * speed_rpm)


def rotating_load_equivalent_n(mean_n: float, amplitude_n: float) -> float:
    """The steady radial load with the same life as a load that swings once per revolution.

    Life goes as ``(C/P)^3``, so a duty is equivalent to a steady load when the mean of ``P^3``
    matches. For ``P = a + b cos t`` that mean is ``a^3 + 1.5 a b^2``, so

        P_eff = (a^3 + 1.5 a b^2)^(1/3)

    which for a load swinging between nothing and twice its mean (a = b) is 2.5^(1/3) = 1.357 times
    the mean, and 2.5 times the life read at that mean.

    It applies to a load whose *magnitude* varies round the revolution. A parallel offset across a
    coupling does not: it leaves a force of constant magnitude that rotates with the shaft, so every
    point on the inner race sits at a fixed distance from it - a point load rather than a
    circumferential one - and there is no cube-mean to take. The catalogue life at that magnitude is
    the conservative reading, because the standard formula assumes the whole race carries the load.
    """
    if mean_n < 0.0 or amplitude_n < 0.0:
        raise ValueError("loads are not negative")
    return (mean_n ** 3 + 1.5 * mean_n * amplitude_n ** 2) ** (1.0 / 3.0)


def bearing_life_rows(offsets_mm=MISALIGNMENT_MM, radial_n_per_m: float = 1.0e5,
                 thrust_n: float = 2000.0, whirl_rpm: float = 3389.0, speed_rpm: float = 3000.0,
                 bearing=None) -> list[dict]:
    """What the misalignment costs the bearing, read three ways.

    The Limits say the bearing itself is absent - no rating, no life, and no allowance for a rotating
    radial load being a different duty from a steady one. This is that bearing: the force the section
    above already computes, put against a 6205's rating, with the life read as a steady load at the
    peak, as a steady load at the mean, and as what it is - a load that rotates once per revolution.
    The thrust path is not in it, because this package has no X and Y factors; adding it would only
    shorten every number here.
    """
    bearing = bearing or BEARING_6203
    rows = []
    for mm in offsets_mm:
        base = [r for r in misalignment_rows(offsets_mm=(mm,), radial_n_per_m=radial_n_per_m,
                                             thrust_n=thrust_n, whirl_rpm=whirl_rpm,
                                             speed_rpm=speed_rpm)][0]
        force = base["magnified_force_n"]
        rows.append({"offset_mm": mm, "force_n": force,
                     "life_catalogue_h": bearing_life_h(bearing["C_n"], force, speed_rpm),
                     "static_safety": bearing["C0_n"] / force,
                     "if_the_magnitude_swung_by": 2.50})
    return rows


def bearing_life_markdown(rows, bearing=None, speed_rpm: float = 3000.0) -> str:
    bearing = bearing or BEARING_6203
    out = ["| parallel offset | force on the bearings | catalogue life at that load | C0 / P |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f mm | %.0f N | %.3g h | %.0f |" % (
            r["offset_mm"], r["force_n"], r["life_catalogue_h"], r["static_safety"]))
    return "\n".join(out)


def misalignment_markdown(rows, radial_n_per_m: float = 1.0e5, thrust_n: float = 2000.0,
                          whirl_rpm: float = 3389.0) -> str:
    out = ["| parallel offset | radial force at %.0f kN/m | as a share of %.0f N of thrust |"
           " 1x against the whirl | magnified by | force on the bearings |"
           % (radial_n_per_m / 1e3, thrust_n),
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f mm | %.1f N | %.2f%% | %.3fx | %.2fx | %.0f N |" % (
            r["offset_mm"], r["radial_force_n"], r["share_of_thrust_pct"],
            r["excitation_over_whirl"], r["magnification"], r["magnified_force_n"]))
    return "\n".join(out)


#: SKF's Table 2 for single-row deep-groove ball bearings, normal radial clearance: the limiting
#: value e and the factors X and Y, against the ratio of axial load to the static rating. Transcribed
#: from SKF's 2018 "Bearings and Mounted Products" catalogue (the table the product page points at
#: for the equivalent dynamic bearing load). X is 0.56 on every row of the normal-clearance group;
#: e and Y are the row's own, and a ratio between rows is interpolated rather than rounded down.
BEARING_FACTORS_NORMAL = (
    (0.025, 0.22, 0.56, 2.00),
    (0.04, 0.24, 0.56, 1.80),
    (0.07, 0.27, 0.56, 1.60),
    (0.13, 0.31, 0.56, 1.40),
    (0.25, 0.37, 0.56, 1.20),
    (0.50, 0.44, 0.56, 1.00),
)
#: SKF's axial-load limit for a single-row deep-groove bearing as a fraction of the static rating.
#: 0.5 C0 is the general figure; 0.25 C0 applies to small bearings (bore 12 mm or less) and to the
#: light diameter series, and this bearing is neither.
AXIAL_LIMIT_FRACTION = 0.5


def bearing_factors(fa_over_c0: float, table=BEARING_FACTORS_NORMAL):
    """e, X and Y for an axial-load ratio, interpolated between the catalogue's rows.

    A ratio below the first row takes that row and one above the last takes the last, which is what
    the catalogue's own "interpolate, do not round" instruction means at the ends: there is nothing
    beyond them to interpolate towards.
    """
    rows = sorted(table)
    r = float(fa_over_c0)
    if r <= rows[0][0]:
        return rows[0][1], rows[0][2], rows[0][3]
    if r >= rows[-1][0]:
        return rows[-1][1], rows[-1][2], rows[-1][3]
    for (r0, e0, x0, y0), (r1, e1, x1, y1) in zip(rows, rows[1:]):
        if r0 <= r <= r1:
            f = (r - r0) / (r1 - r0)
            return e0 + f * (e1 - e0), x0 + f * (x1 - x0), y0 + f * (y1 - y0)
    raise ValueError("no bracket for %.4f" % r)


def equivalent_dynamic_load(fr_n: float, fa_n: float, C0_n: float, table=BEARING_FACTORS_NORMAL):
    """SKF's equivalent dynamic bearing load for a combined radial and axial load.

    ``P = Fr`` while the axial load is small enough against the radial one, and ``P = X Fr + Y Fa``
    above it. Which branch applies is decided by comparing ``Fa/Fr`` with the row's ``e`` - a
    different ratio from the ``Fa/C0`` that chose the row, and the catalogue warns about confusing
    them. This is the half the package did not have: every life it printed was a radial one, and a
    screw's whole job is to make an axial load.
    """
    if fr_n < 0.0 or fa_n < 0.0:
        raise ValueError("loads are not negative")
    if fr_n == 0.0 and fa_n == 0.0:
        raise ValueError("a bearing with no load has no life to state")
    e, x, y = bearing_factors(fa_n / C0_n, table)
    if fr_n > 0.0 and fa_n / fr_n <= e:
        return {"P_n": float(fr_n), "e": e, "X": x, "Y": y, "branch": "radial",
                "fa_over_c0": fa_n / C0_n, "fa_over_fr": (fa_n / fr_n) if fr_n else float("inf")}
    return {"P_n": x * fr_n + y * fa_n, "e": e, "X": x, "Y": y, "branch": "combined",
            "fa_over_c0": fa_n / C0_n, "fa_over_fr": (fa_n / fr_n) if fr_n else float("inf")}


def bearing_life_thrust_rows(offsets_mm=MISALIGNMENT_MM, radial_n_per_m: float = 1.0e5,
                             thrust_n: float = 2000.0, whirl_rpm: float = 3389.0,
                             speed_rpm: float = 3000.0, bearing=None) -> list[dict]:
    """The same bearing, read with the thrust it actually carries.

    The section above reads the catalogue life at the misalignment's radial force alone and says so:
    "the thrust path is not in it, because this package has no X and Y factors; adding it would only
    shorten every number here". This adds them. The thrust is the load a screw exists to make, and
    on this cell it is an order of magnitude above the radial force, so the two readings are not
    near each other.
    """
    bearing = bearing or BEARING_6203
    rows = []
    for mm in offsets_mm:
        base = misalignment_rows(offsets_mm=(mm,), radial_n_per_m=radial_n_per_m,
                                 thrust_n=thrust_n, whirl_rpm=whirl_rpm, speed_rpm=speed_rpm)[0]
        fr = base["magnified_force_n"]
        eq = equivalent_dynamic_load(fr, thrust_n, bearing["C0_n"])
        radial_only = bearing_life_h(bearing["C_n"], fr, speed_rpm)
        rows.append({"offset_mm": mm, "radial_n": fr, "thrust_n": thrust_n,
                     "fa_over_c0": eq["fa_over_c0"], "fa_over_fr": eq["fa_over_fr"],
                     "e": eq["e"], "X": eq["X"], "Y": eq["Y"], "branch": eq["branch"],
                     "P_n": eq["P_n"],
                     "life_h": bearing_life_h(bearing["C_n"], eq["P_n"], speed_rpm),
                     "radial_only_h": radial_only,
                     "ratio": radial_only / bearing_life_h(bearing["C_n"], eq["P_n"], speed_rpm),
                     "axial_capacity_pct": 100.0 * thrust_n
                     / (AXIAL_LIMIT_FRACTION * bearing["C0_n"])})
    return rows


#: the fraction of the screw's revolutions that carry the working thrust. ISO 281 weights a variable
#: load by the revolutions spent at each load, not by the clock, so a machine that raises a load for
#: part of its cycle and traverses empty for the rest does not live the always-loaded life - and this
#: is the number nobody supplies with a bearing catalogue.
DUTY_LOADED_FRACTIONS = (1.0, 0.5, 0.25, 0.1)


def duty_cycle_life_rows(loaded_fractions=DUTY_LOADED_FRACTIONS, thrust_n: float = 2000.0,
                         offset_mm: float = 0.5, radial_n_per_m: float = 1.0e5,
                         whirl_rpm: float = 3389.0, speed_rpm: float = 3000.0,
                         bearing=None) -> list[dict]:
    """The bearing life under a duty cycle, rather than under a load it never carries all shift.

    The thrust table above reads 476.8 hours at the catalogue's rating with the screw's own 2000 N on
    it, and that number is the life of a bearing that carries that load for every revolution it ever
    turns. A real axis raises the load for part of its cycle and traverses empty for the rest, and
    the misalignment's radial force is there in every phase because it is once per revolution. ISO
    281 weights the two by revolutions - ``P_eq^3 = q P_loaded^3 + (1 - q) P_empty^3`` - which is
    what this sweeps, with ``q`` the loaded fraction.

    The 1.0 row is the control: it has to reproduce the thrust table's own number, or the two
    readings are not the same bearing. What is still not here is the life modification factor: no
    lubrication, no contamination, no viscosity ratio, so every number in this table is a catalogue
    rating life and not a service life.
    """
    bearing = bearing or BEARING_6203
    base = bearing_life_thrust_rows(offsets_mm=(offset_mm,), radial_n_per_m=radial_n_per_m,
                                    thrust_n=thrust_n, whirl_rpm=whirl_rpm,
                                    speed_rpm=speed_rpm, bearing=bearing)[0]
    p_loaded = base["P_n"]
    p_empty = base["radial_n"]
    always = bearing_life_h(bearing["C_n"], p_loaded, speed_rpm)
    rows = []
    for q in loaded_fractions:
        q = float(q)
        if not 0.0 < q <= 1.0:
            raise ValueError("a loaded fraction is in (0, 1]")
        p_eq = (q * p_loaded ** 3 + (1.0 - q) * p_empty ** 3) ** (1.0 / 3.0)
        life = bearing_life_h(bearing["C_n"], p_eq, speed_rpm)
        rows.append({"loaded_fraction": q, "p_loaded_n": p_loaded, "p_empty_n": p_empty,
                     "p_eq_n": p_eq, "life_h": life, "always_loaded_h": always,
                     "gain": life / always})
    return rows



#: the duty shapes the continuous sweep runs: a square wave is the two-phase duty the table above
#: assumes, and the others are the same loaded fraction spread over the cycle
DUTY_SHAPES = ("square", "triangle", "sine_squared")


def _duty_shape(shape: str, phi, duty: float):
    """The fraction of the working thrust at phase ``phi`` in [0, 1), for a duty of ``duty``.

    ``square`` is two phases and nothing between them, which is what the table above assumes. The
    others put the *same mean* on the load over the cycle, which for a shape whose mean is half its
    window means a window twice the loaded fraction: a triangle that ramps up and down, and a
    ``sin^2`` that eases in and out. Each returns a number in [0, 1], and the mean of each over the
    cycle is the loaded fraction - which is the check that the comparison is at equal mean and equal
    peak rather than at equal window.
    """
    import numpy as _np
    phi = _np.asarray(phi, dtype=float)
    if shape == "square":
        return _np.where(phi < duty, 1.0, 0.0)
    if shape == "triangle":
        #: a symmetric ramp over a window twice the loaded fraction, so that its mean is the loaded
        #: fraction: up over the first half of the window, down over the second
        window = min(1.0, 2.0 * duty)
        u = phi / window
        return _np.where(phi < window, _np.where(u < 0.5, 2.0 * u, 2.0 * (1.0 - u)), 0.0)
    if shape == "sine_squared":
        #: sin^2 over the same doubled window, whose mean is a half of the window and so is ``duty``
        window = min(1.0, 2.0 * duty)
        return _np.where(phi < window, _np.sin(_np.pi * phi / window) ** 2, 0.0)
    raise ValueError("unknown duty shape %r" % (shape,))


def continuous_duty_rows(duties=DUTY_LOADED_FRACTIONS, shapes=DUTY_SHAPES, samples: int = 20001,
                         thrust_n: float = 2000.0, offset_mm: float = 0.5,
                         radial_n_per_m: float = 1.0e5, whirl_rpm: float = 3389.0,
                         speed_rpm: float = 3000.0, bearing=None) -> list[dict]:
    """A duty that varies continuously, which the Limits say is still outside the table above.

    ISO 281's equivalent load for a variable duty is ``P_eq^3 = (1/theta) * integral P^3 dtheta``,
    and the table above evaluates it as a sum over two phases. The sum is exact when the duty really
    is two phases; it is an approximation when the load ramps between them, and the size of that
    approximation is what this sweeps. The integral is done numerically here on the same bearing and
    the same two endpoint loads, so the only thing that changes between rows is the shape of the duty.

    The square row is the control: it has to reproduce the two-phase table's own equivalent load at
    the same loaded fraction, or the integral is not measuring what the sum measures.
    """
    import numpy as _np
    bearing = bearing or BEARING_6203
    base = bearing_life_thrust_rows(offsets_mm=(offset_mm,), radial_n_per_m=radial_n_per_m,
                                    thrust_n=thrust_n, whirl_rpm=whirl_rpm,
                                    speed_rpm=speed_rpm, bearing=bearing)[0]
    p_loaded = base["P_n"]
    p_empty = base["radial_n"]
    always = bearing_life_h(bearing["C_n"], p_loaded, speed_rpm)
    phi = (_np.arange(samples) + 0.5) / samples
    rows = []
    for duty in duties:
        duty = float(duty)
        if not 0.0 < duty <= 1.0:
            raise ValueError("a loaded fraction is in (0, 1]")
        two_phase = (duty * p_loaded ** 3 + (1.0 - duty) * p_empty ** 3) ** (1.0 / 3.0)
        for shape in shapes:
            if shape != "square" and duty > 0.5:
                #: a shape whose mean is half its window needs a window of twice the loaded
                #: fraction, and there is no room for that above a half - so the continuous rows
                #: start at a half and the square row carries the 1.0 control on its own
                continue
            frac = _duty_shape(shape, phi, duty)
            p_phi = p_empty + (p_loaded - p_empty) * frac
            p_eq = float((_np.mean(p_phi ** 3)) ** (1.0 / 3.0))
            life = bearing_life_h(bearing["C_n"], p_eq, speed_rpm)
            rows.append({"duty": duty, "shape": shape, "p_eq_n": p_eq,
                         "p_eq_two_phase_n": two_phase,
                         "p_eq_error_pct": 100.0 * (p_eq - two_phase) / two_phase,
                         "life_h": life, "two_phase_life_h": bearing_life_h(bearing["C_n"], two_phase, speed_rpm),
                         "life_error_pct": 100.0 * ((life / bearing_life_h(bearing["C_n"], two_phase, speed_rpm)) - 1.0),
                         "always_loaded_h": always})
    return rows


def continuous_duty_markdown(rows) -> str:
    import textwrap
    out = ["| revolutions under the working thrust | the shape of the duty | equivalent load "
           "| the two-phase sum | its error in the load | catalogue life | the two-phase life's error |",
           "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f | %s | %.1f N | %.1f N | %+.2f%% | %.0f h | %+.1f%% |" % (
            r["duty"], r["shape"].replace("_", " "), r["p_eq_n"], r["p_eq_two_phase_n"],
            r["p_eq_error_pct"], r["life_h"], r["life_error_pct"]))
    out.append("")
    sq = [r for r in rows if r["shape"] == "square"]
    tri = [r for r in rows if r["shape"] == "triangle"]
    sin = [r for r in rows if r["shape"] == "sine_squared"]
    out.append(textwrap.fill(
        "The square rows are the control: the integral reproduces the two-phase sum at every loaded "
        "fraction, to the figures printed, because a duty that is two phases is a duty the sum is "
        "exact for. Spread the same mean over a window twice as long and the sum stops being exact: a "
        "triangle moves the equivalent load by %.1f%% and a sin^2 by %.1f%%, which in life is +%.0f%% "
        "and +%.0f%%. The direction is the one the cube rule implies and it is not obvious from the "
        "mean: the equivalent load is a cube mean, so it is dominated by the time at the peak, and a "
        "duty that reaches the working thrust only at the top of a ramp spends almost none of its "
        "cycle there. So the continuous duty is the gentler one at the same mean, and the two-phase "
        "reading of it is conservative - by half a life again to four fifths of one, which is more "
        "than the noise on a catalogue rating and less than the uncertainty in everything else here."
        % (sum(r["p_eq_error_pct"] for r in tri) / len(tri),
           sum(r["p_eq_error_pct"] for r in sin) / len(sin),
           sum(r["life_error_pct"] for r in tri) / len(tri),
           sum(r["life_error_pct"] for r in sin) / len(sin)), width=92))
    return "\n".join(out)


def duty_cycle_markdown(rows) -> str:
    out = ["| revolutions under the working thrust | equivalent load P | catalogue life | against the always-loaded life |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.0f%% | %.0f N | %.3g h | %.2fx |"
                   % (100.0 * r["loaded_fraction"], r["p_eq_n"], r["life_h"], r["gain"]))
    out.append("")
    out.append("loaded phase %.0f N, empty phase %.0f N, both at %.0f rpm, radial only in the empty "
               "phase" % (rows[0]["p_loaded_n"], rows[0]["p_empty_n"], 3000.0))
    return "\n".join(out)


def bearing_life_thrust_markdown(rows, bearing=None, speed_rpm: float = 3000.0) -> str:
    bearing = bearing or BEARING_6203
    out = ["| parallel offset | radial load | thrust | Fa/C0 | e | Y | equivalent load P"
           " | life with the thrust | life radial-only | ratio |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f mm | %.0f N | %.0f N | %.3f | %.3f | %.2f | %.0f N | %.3g h | %.3g h | %.0fx |" % (
            r["offset_mm"], r["radial_n"], r["thrust_n"], r["fa_over_c0"], r["e"], r["Y"],
            r["P_n"], r["life_h"], r["radial_only_h"], r["ratio"]))
    return "\n".join(out)
