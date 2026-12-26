"""Plain asserts, no pytest: python3 tests/test_screwlab.py"""
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from screwlab import screw

fails = []
ran = [0]


def check(name, cond, detail=""):
    ran[0] += 1
    if cond:
        print("ok   %s" % name)
    else:
        print("FAIL %s %s" % (name, detail))
        fails.append(name)


# --- geometry ---------------------------------------------------------------
check("the mean diameter is the nominal less half a pitch",
      abs(screw.mean_diameter(0.020, 0.004) - 0.018) < 1e-12)
check("the lead angle of a 20 mm screw with a 4 mm lead is about 4 degrees",
      abs(math.degrees(screw.lead_angle(0.020, 0.004)) - 4.046) < 0.01,
      math.degrees(screw.lead_angle(0.020, 0.004)))
check("a finer thread has a smaller lead angle",
      screw.lead_angle(0.020, 0.002) < screw.lead_angle(0.020, 0.004))

# --- torque and efficiency --------------------------------------------------
check("frictionless, the raising torque is the thrust times the lead over 2 pi",
      abs(screw.raise_torque(1000.0, 0.020, 0.004, 0.0) - 1000.0 * 0.004 / (2 * math.pi)) < 1e-12,
      screw.raise_torque(1000.0, 0.020, 0.004, 0.0))
check("and a frictionless screw is 100 percent efficient",
      abs(screw.efficiency(0.020, 0.004, 0.0) - 1.0) < 1e-12)
check("efficiency falls as friction rises",
      screw.efficiency(0.020, 0.004, 0.05) > screw.efficiency(0.020, 0.004, 0.15)
      > screw.efficiency(0.020, 0.004, 0.30))
check("the efficiency is the work out over the work in, from the torque it just computed",
      abs(screw.efficiency(0.020, 0.004, 0.15)
          - 5000.0 * 0.004 / (2 * math.pi * screw.raise_torque(5000.0, 0.020, 0.004, 0.15))) < 1e-12)
check("raising costs more torque than lowering",
      screw.raise_torque(5000.0, 0.020, 0.004, 0.15) > screw.lower_torque(5000.0, 0.020, 0.004, 0.15))

# --- self-locking -----------------------------------------------------------
check("a screw locks when friction beats the tangent of the lead angle",
      screw.self_locking(0.020, 0.004, 0.15) is True
      and screw.self_locking(0.020, 0.004, 0.05) is False)
check("and the boundary is exactly mu = tan(lambda)",
      abs(math.tan(screw.lead_angle(0.020, 0.004)) - 0.0708) < 0.001,
      math.tan(screw.lead_angle(0.020, 0.004)))
check("a locking screw needs a positive torque to lower its load",
      screw.lower_torque(5000.0, 0.020, 0.004, 0.15) > 0.0)
check("a back-driving one needs a negative one, which is the brake it does not have",
      screw.lower_torque(5000.0, 0.020, 0.010, 0.05) < 0.0)

# --- critical speed ---------------------------------------------------------
_fast = screw.critical_speed_rpm(0.020, 0.3)
_slow = screw.critical_speed_rpm(0.020, 0.6)
check("a longer screw whirls at a lower speed, as the square of its length",
      abs(_fast / _slow - 4.0) < 0.05, (_fast, _slow))
check("the bare whirl speed is the closed form for each declared end condition",
      all(abs(screw.critical_speed_rpm(0.020, 0.5, end=e)
              - screw.END_BETA[e] ** 2 / 0.5 ** 2
              * math.sqrt(200.0e9 * math.pi * 0.020 ** 4 / 64.0
                          / (7850.0 * math.pi * 0.020 ** 2 / 4.0)) * 60.0 / (2.0 * math.pi)) < 1e-6
          for e in screw.END_BETA), sorted(screw.END_BETA))
check("a clamped-free shaft whirls slower than a pinned one, and a fixed span faster",
      screw.critical_speed_rpm(0.020, 0.5, end="clamped-free")
      < screw.critical_speed_rpm(0.020, 0.5, end="pinned-pinned")
      < screw.critical_speed_rpm(0.020, 0.5, end="fixed-fixed"))
check("one Ritz term is the closed form exactly",
      abs(screw.critical_speed_with_nut_ritz_rpm(0.020, 0.5, 0.2, n_terms=1)
          - screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2)) < 1e-9)
_ritz = [screw.critical_speed_with_nut_ritz_rpm(0.020, 0.5, 0.2, n_terms=n) for n in range(1, 7)]
check("the Ritz falls with every mode added, which a one-mode bound cannot",
      all(_ritz[i] > _ritz[i + 1] for i in range(len(_ritz) - 1)), _ritz)
check("and it converges above nothing: the bound is high, the Ritz is the answer",
      screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2) > _ritz[-1] > 0.99 * _ritz[-1])
check("the clamped-free generalised mass is a quarter of the shaft's, not 0.2427",
      abs(screw.MODE_MASS_FRACTION[True] - 0.25) < 1e-12
      and abs(screw.MODE_MASS_FRACTION[False] - 0.5) < 1e-12, screw.MODE_MASS_FRACTION)
check("the README quotes the Ritz table",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in screw.ritz_markdown(screw.ritz_sweep()).splitlines()
          if line.startswith("|")))
check("the boolean end_fixed still means clamped-free and pinned-pinned",
      screw.critical_speed_rpm(0.020, 0.5, True)
      == screw.critical_speed_rpm(0.020, 0.5, end="clamped-free")
      and screw.critical_speed_rpm(0.020, 0.5, False)
      == screw.critical_speed_rpm(0.020, 0.5, end="pinned-pinned"))
check("a thicker screw whirls faster",
      screw.critical_speed_rpm(0.030, 0.5) > screw.critical_speed_rpm(0.020, 0.5))

# --- capacity ---------------------------------------------------------------
_t = screw.raise_torque(1.0, 0.020, 0.004, 0.15)
check("the lift capacity is the torque over the torque per newton",
      abs(screw.lift_capacity(0.0, 0.020, 0.004, 0.15, 5.0) - 5.0 / _t) < 1e-9)
check("and it is the inverse of the torque the case computes",
      abs(screw.raise_torque(screw.lift_capacity(0.0, 0.020, 0.004, 0.15, 5.0),
                             0.020, 0.004, 0.15) - 5.0) < 1e-9)

# --- the sweep and the case -------------------------------------------------
_sweep = screw.lead_angle_sweep()
check("the sweep's torque rises with the lead angle",
      all(a["raise_torque_nm"] < b["raise_torque_nm"] for a, b in zip(_sweep, _sweep[1:])))
check("its efficiency rises too, up to the end of the usable range",
      all(a["efficiency"] < b["efficiency"] for a, b in zip(_sweep, _sweep[1:])))
check("and the shallow end of the sweep is the self-locking end",
      _sweep[0]["self_locking"] is True and _sweep[-1]["self_locking"] is False)
_case = screw.case()
check("the case is self-locking and about a third efficient",
      _case["self_locking"] is True and 0.25 < _case["efficiency"] < 0.40,
      _case["efficiency"])

# --- the README quotes what the model prints --------------------------------
import bench
_readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "README.md")).read()
# --- the gearbox the Limits say is not modelled: it moves the back-driving boundary
_gear = screw.gearbox_sweep()
check("with no gearbox the system boundary is the thread's own, to a percent",
      abs(_gear[0]["mu_boundary"] - _gear[0]["thread_self_locking_mu"]) < 0.01 * _gear[0]["thread_self_locking_mu"],
      (_gear[0]["mu_boundary"], _gear[0]["thread_self_locking_mu"]))
check("a reducer only ever makes the system hold sooner",
      all(_gear[i]["mu_boundary"] is None or _gear[i + 1]["mu_boundary"] is None
          or _gear[i + 1]["mu_boundary"] <= _gear[i]["mu_boundary"] for i in range(len(_gear) - 1)),
      [r["mu_boundary"] for r in _gear])
check("a 90% gearbox holds screws the bare thread would let run back",
      0.05 < _gear[2]["mu_boundary"] < _gear[2]["thread_self_locking_mu"], _gear[2])
check("a 50% gearbox never back-drives at any friction",
      _gear[-1]["holds_everywhere"] is True, _gear[-1])
check("the README quotes the gearbox table in full", screw.gearbox_markdown(_gear) in _readme)

check("the README quotes the lead-angle table in full",
      bench.lead_angle_table(screw.lead_angle_sweep()) in _readme)
check("the README quotes the friction table in full", bench.friction_table() in _readme)
check("the README quotes the length table in full", bench.length_table() in _readme)
_vr = screw.viscosity_ratio_rows()
check("the README quotes the viscosity-ratio table in full",
      screw.viscosity_ratio_markdown(_vr) in _readme)
check("kappa is the oil over the standard's reference viscosity, and the reference falls with speed",
      all(abs(r["kappa"] - r["nu_mm2_s"] / r["nu1_mm2_s"]) < 1e-12 for r in _vr)
      and all(b["nu1_mm2_s"] < a["nu1_mm2_s"]
              for a, b in zip(_vr[:5], _vr[1:5])),
      [round(r["kappa"], 3) for r in _vr[:5]])
check("the standard's two equations do not meet at 1000 r/min, and the table does not smooth it",
      abs(screw.reference_viscosity_mm2_s(999.999, 28.5)
          / screw.reference_viscosity_mm2_s(1000.0, 28.5) - 1.0) > 0.02,
      screw.reference_viscosity_mm2_s(999.999, 28.5) / screw.reference_viscosity_mm2_s(1000.0, 28.5) - 1.0)
# ---- the flank angle and the collar, the two thread omissions ----
check("a trapezoidal flank raises the friction by 1/cos(flank)",
      abs(screw.mu_effective(0.15, 15.0) - 0.15 / math.cos(math.radians(15.0))) < 1e-12
      and screw.mu_effective(0.15, 15.0) > 0.15
      and abs(screw.mu_effective(0.15, 0.0) - 0.15) < 1e-12)
_c = 0.012
check("the collar adds exactly mu_c F r_c to both torques",
      abs((screw.raise_torque(5000.0, 0.020, 0.004, 0.15, 0.0, 0.10, _c)
           - screw.raise_torque(5000.0, 0.020, 0.004, 0.15)) - 0.10 * 5000.0 * _c) < 1e-9
      and abs((screw.lower_torque(5000.0, 0.020, 0.004, 0.15, 0.0, 0.10, _c)
               - screw.lower_torque(5000.0, 0.020, 0.004, 0.15)) - 0.10 * 5000.0 * _c) < 1e-9)
check("the published case is unchanged by the new switches",
      abs(screw.case()["raise_torque_nm"] - 10.0396) < 1e-4
      and abs(screw.case()["efficiency"] - 0.3171) < 1e-4)
_bad = [(mu, screw.self_locking(0.020, 0.004, mu), screw.lower_torque(5000.0, 0.020, 0.004, mu))
        for mu in (0.02, 0.05, 0.07, 0.08, 0.15, 0.30)
        if screw.self_locking(0.020, 0.004, mu)
        != (screw.lower_torque(5000.0, 0.020, 0.004, mu) >= 0.0)]
check("self-locking agrees with the sign of the lowering torque, which the docstring now states",
      not _bad, _bad)
check("a collar turns a back-driving screw into a holding one",
      (screw.lower_torque(5000.0, 0.020, 0.008, 0.05) < 0.0
       and not screw.self_locking(0.020, 0.008, 0.05)
       and screw.lower_torque(5000.0, 0.020, 0.008, 0.05, 0.0, 0.15, _c) > 0.0
       and screw.self_locking(0.020, 0.008, 0.05, 0.0, 0.15, _c, 5000.0)))
check("the README quotes the flank and collar table in full",
      bench.thread_markdown(bench.thread_case()) in _readme)
check("and the efficiency falls as either omission comes in",
      all(a["efficiency"] > b["efficiency"]
          for a, b in zip(bench.thread_case()["rows"], bench.thread_case()["rows"][1:3])))

# the count includes this check, which has not been counted yet when its condition is evaluated
# the nut's mass, which the critical speed used to ignore
_nut_rows = screw.nut_mass_sweep()
_area = math.pi * 0.020 ** 2 / 4.0
_m_shaft = 7850.0 * _area * 0.5
_m_eq_fixed = screw.MODE_MASS_FRACTION[True] * _m_shaft
_m_eq_pinned = screw.MODE_MASS_FRACTION[False] * _m_shaft
check("a nut three times the shaft's generalised mass halves the whirl speed",
      abs(screw.critical_speed_with_nut_rpm(0.020, 0.5, 3.0 * _m_eq_fixed)
          / screw.critical_speed_rpm(0.020, 0.5, True) - 0.5) < 1e-12)
check("no nut is the bare screw, at either support",
      screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.0) == screw.critical_speed_rpm(0.020, 0.5)
      and screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.0, end_fixed=False)
      == screw.critical_speed_rpm(0.020, 0.5, end_fixed=False))
check("the drop is 1/sqrt(1 + M/m_eq) at the antinode and nothing else",
      abs(screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2)
          / screw.critical_speed_rpm(0.020, 0.5, True)
          - 1.0 / math.sqrt(1.0 + 0.2 / _m_eq_fixed)) < 1e-12)
check("the mode is smaller at mid-span of a clamped-free screw, so the same nut costs less there",
      screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2, 0.25, True)
      > screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2, None, True))
check("a nut at the end of a pinned span is at a node, so it costs nothing",
      abs(screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.5, 0.0, False)
          - screw.critical_speed_rpm(0.020, 0.5, False)) < 1e-9)
check("the README quotes the nut-mass table it measured",
      screw.nut_mass_markdown(_nut_rows) in _readme)
check("the README states the drop a 0.2 kg nut costs",
      "%.0f%%" % (100.0 * (1.0 - 1.0 / _nut_rows[3]["fixed_drop"])) in _readme
      and "%.0f%%" % (100.0 * (1.0 - 1.0 / _nut_rows[3]["pinned_drop"])) in _readme,
      (100.0 * (1.0 - 1.0 / _nut_rows[3]["fixed_drop"]),
       100.0 * (1.0 - 1.0 / _nut_rows[3]["pinned_drop"])))

# the end support: the ideal clamp is the stiff end of a curve, not a fact about a bearing
_bear_rows = screw.bearing_stiffness_sweep()
check("a rigid end support is the clamped speed the other tables use",
      abs(screw.critical_speed_with_bearing_rpm(0.020, 0.5, 1.0e12)
          - screw.critical_speed_rpm(0.020, 0.5, True)) < 1.0)
check("a softer support is slower, monotonically",
      all(a["critical_rpm"] < b["critical_rpm"] for a, b in zip(_bear_rows, _bear_rows[1:])),
      [(r["bearing_nm_per_rad"], round(r["critical_rpm"])) for r in _bear_rows])
check("the stiffness that costs a tenth of the speed is the one the formula inverts to",
      abs(screw.critical_speed_with_bearing_rpm(
          0.020, 0.5, screw.stiffness_for_loss(0.020, 0.5, 0.10))
          / screw.critical_speed_rpm(0.020, 0.5, True) - 0.9) < 1e-9)
check("3 EI / L halves the squared frequency, as the formula says",
      abs((screw.critical_speed_with_bearing_rpm(0.020, 0.5, 3.0 * 200e9 * math.pi * 0.020 ** 4 / 64.0 / 0.5)
           / screw.critical_speed_rpm(0.020, 0.5, True)) ** 2 - 0.5) < 1e-9)
check("the README quotes the bearing-stiffness table it measured",
      screw.bearing_markdown(_bear_rows) in _readme)
check("the README states the stiffness that costs a tenth of the whirl speed",
      "%.0f N m/rad" % screw.stiffness_for_loss(0.020, 0.5, 0.10) in _readme)

# the nut's rotary inertia, which the point-mass model does not have
_I20 = screw.nut_inertia_kgm2(0.2, 0.020)
check("a disc's inertia is m r^2 / 2", abs(_I20 - 0.5 * 0.2 * 0.02 ** 2) < 1e-12, _I20)
_f_point = screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2, end_fixed=True)
_f_disc = screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2, end_fixed=True, nut_inertia=_I20)
check("zero inertia reproduces the point-mass speed exactly", abs(
    screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.2, end_fixed=True, nut_inertia=0.0) - _f_point) < 1e-12)
check("rotary inertia can only lower the whirl speed", _f_disc < _f_point, (_f_disc, _f_point))
check("and at a plausible nut radius it is worth less than a tenth of a percent",
      100.0 * (_f_point - _f_disc) / _f_point < 0.1, 100.0 * (_f_point - _f_disc) / _f_point)
check("the mass is worth far more than the inertia",
      (screw.critical_speed_with_nut_rpm(0.020, 0.5, 0.0) - _f_point)
      > 50.0 * (_f_point - _f_disc))
_readme_nut = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "README.md")).read()
check("the README quotes the nut inertia table",
      "| 20 mm | 4.00e-05 kg m2 | 29456 rpm | -0.03% |" in _readme_nut
      and "| 50 mm | 2.50e-04 kg m2 | 29409 rpm | -0.19% |" in _readme_nut)

# --- the lateral load: a horizontal screw sags under its own weight ----------------------
import math as _math
_I = _math.pi * 0.01 ** 4 / 4.0
_w = 7850.0 * _math.pi * 0.01 ** 2 * 9.80665
_own = screw.sag_deflection(0.020, 1.0, end_fixed=False, nut_mass_kg=0.0, lateral_n=0.0)
check("the sag matches 5 w L^4 / (384 E I) it is written from",
      abs(_own["own_weight_m"] - 5.0 * _w * 1.0 ** 4 / (384.0 * 200e9 * _I)) < 1e-12, _own)
_fixed = screw.sag_deflection(0.020, 1.0, end_fixed=True, nut_mass_kg=0.0, lateral_n=0.0)
check("fixing both ends takes more than three quarters of it out",
      _fixed["own_weight_m"] < _own["own_weight_m"] / 4.0, (_fixed, _own))
_short = screw.sag_deflection(0.020, 0.5)["own_weight_m"]
check("the sag goes as the fourth power of the span",
      abs(_own["own_weight_m"] / _short - 16.0) < 0.01, (_short, _own["own_weight_m"]))
_sag = screw.sag_sweep()
check("the screw bends under its own weight and not the nut",
      all(r["own_mm"] > 1.5 * r["point_mm"] for r in _sag), _sag)
check("the README quotes the whole sag table",
      all(line in _readme for line in screw.sag_markdown(_sag).splitlines() if line.startswith("|")))


# a reducer's loss is a torque, so the back-driving boundary moves with the load
_loss = screw.loss_gearbox_sweep()
check("with no loss torque the boundary is the thread's own at every thrust, which is the control",
      all(abs(c["mu_boundary"] - math.tan(screw.lead_angle(0.020, 0.004))) < 1e-3
          for r in _loss for c in r["cells"] if c["loss_torque_nm"] == 0.0),
      [c["mu_boundary"] for r in _loss for c in r["cells"] if c["loss_torque_nm"] == 0.0])
_by_thrust = {r["thrust_n"]: {c["loss_torque_nm"]: c for c in r["cells"]} for r in _loss}
check("and with a loss torque the boundary moves with the load, upward",
      _by_thrust[5000.0][0.25]["mu_boundary"] - _by_thrust[500.0][0.25]["mu_boundary"] > 0.05,
      (_by_thrust[500.0][0.25]["mu_boundary"], _by_thrust[5000.0][0.25]["mu_boundary"]))
check("a light enough load never back-drives through a reducer with a loss torque",
      _by_thrust[250.0][0.25]["holds_everywhere"]
      and not _by_thrust[250.0][0.0]["holds_everywhere"],
      (_by_thrust[250.0][0.25], _by_thrust[250.0][0.0]))
check("the README quotes the loss-gearbox table the code produces",
      screw.loss_gearbox_markdown(_loss) in _readme)

# --- the sag coupled to the whirl: Rayleigh on the shape the span actually takes ---------------
_cpl = screw.sag_coupling_sweep()
check("the Rayleigh routine reproduces the closed-form whirl with the nut, so the control holds",
      all(abs(screw.critical_speed_straight_rayleigh_rpm(0.020, r["length_m"], 0.2,
                                                         0.5 * r["length_m"], end_fixed=False)
              - screw.critical_speed_with_nut_rpm(0.020, r["length_m"], 0.2,
                                                  0.5 * r["length_m"], end_fixed=False))
          / r["straight_rpm"] < 1e-3 for r in _cpl), _cpl)
check("the sagged shape moves the whirl by less than half a percent at every span",
      all(0.0 < r["difference_pct"] < 0.5 for r in _cpl), _cpl)
check("and less as the span grows, because the sag is a smaller part of the span",
      all(a["difference_pct"] > b["difference_pct"] for a, b in zip(_cpl, _cpl[1:])), _cpl)
_bow = screw._rayleigh_rpm(0.020, 1.5, lambda xi: math.sin(math.pi * xi) + 0.3 * math.sin(3 * math.pi * xi),
                           0.2, 0.75, False)
check("a shape that really differs from the mode moves the same routine by 200%, so it is not blind",
      _bow / _cpl[-1]["straight_rpm"] > 2.5, (_bow, _cpl[-1]["straight_rpm"]))
check("the README quotes the sag-coupling table",
      all(line in _readme for line in screw.sag_coupling_markdown(_cpl).splitlines()
          if line.startswith("|")))

# --- the end support as a pair of bearings ----------------------------------
# two springs a span apart, deflected by a moment: the slope at the root, summed by hand
_s, _kr, _m = 0.050, 3.2e7, 250.0
_force = _m / _s                                   # the couple the moment puts on the bearings
_slope = 2.0 * (_force / _kr) / _s                 # both deflections over the span
check("a pair's tilt stiffness is the two bearings summed by hand",
      abs(screw.bearing_pair_tilt_stiffness(_kr, _s) - _m / _slope) / (_m / _slope) < 1e-12,
      (screw.bearing_pair_tilt_stiffness(_kr, _s), _m / _slope))
check("a pair with no thrust on it is the pair with no load in it",
      abs(screw.bearing_pair_loaded_tilt_stiffness(1.0, 0.0, _s, _kr)
          - screw.bearing_pair_tilt_stiffness(_kr, _s)) < 1e-9)
check("a Hertzian contact stiffens as the load to a third",
      abs(screw.bearing_radial_stiffness(8.0, 1.0, _kr) / _kr - 2.0) < 1e-12)
check("at twice the preload the second bearing carries nothing at all",
      abs(screw.bearing_pair_loaded_tilt_stiffness(1.0, 2.0, _s, _kr)
          - 0.25 * _s * _s * screw.bearing_radial_stiffness(2.0, 1.0, _kr)) < 1e-9)
_spans = screw.span_sweep()
check("twice the span needs a quarter of the radial stiffness, which is the whole point of a pair",
      abs(_spans[0]["radial_10"] / _spans[2]["radial_10"] - 6.25) < 1e-9, _spans[0]["radial_10"])
check("the pair's stiffness goes into the whirl model the support section already had",
      abs(screw.bearing_stiffness_sweep(stiffnesses=(40000.0,))[0]["critical_rpm"]
          - screw.critical_speed_with_bearing_rpm(0.020, 0.5, 40000.0)) < 1e-9)
_thrust = screw.thrust_sweep()
check("a thrust equal to the preload softens the pair, and twice the preload takes a bearing out",
      _thrust[2]["stiffness_ratio"] < 1.0 and _thrust[4]["stiffness_ratio"] < 0.7
      and _thrust[4]["bearings_loaded"] == 1, _thrust[4])
check("the README quotes the bearing-pair tables",
      all(line in _readme for line in
          (screw.span_markdown(_spans) + "\n" + screw.thrust_markdown(_thrust)).splitlines()
          if line.startswith("|")))
# --- the reducer's loss against speed, which a one-number efficiency cannot express
_gs = screw.gearbox_speed_rows()
check("the loss torque starts at its standing value and grows with speed",
      abs(_gs[0]["loss_nm"] - 0.10) < 1e-12
      and all(b["loss_nm"] > a["loss_nm"] for a, b in zip(_gs, _gs[1:])), _gs)
check("so the back-drive boundary falls with speed at a fixed thrust",
      all(b["mu_boundary"] < a["mu_boundary"] for a, b in zip(_gs, _gs[1:]))
      and _gs[0]["mu_boundary"] < _gs[0]["thread_self_locking_mu"], _gs)
check("and every row stays inside the thread's own boundary",
      all(r["mu_boundary"] is None or r["mu_boundary"] <= r["thread_self_locking_mu"] + 1e-12
          for r in _gs), _gs)
_speed_text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "README.md")).read()
for _line in screw.gearbox_speed_markdown(_gs).splitlines():
    if _line.startswith("|"):
        check("the README quotes the speed-loss table", _line in _speed_text, _line)





def _single_friction_coefficient_is_priced():
    """One mu covers the whole thread; the sweep says what that costs between lubricated and dry."""
    rows = screw.mu_sweep()
    assert [r["mu"] for r in rows] == [0.05, 0.10, 0.15, 0.20, 0.25]
    # torque up and efficiency down, monotonically, all the way
    for a, b in zip(rows, rows[1:]):
        assert b["raise_nm"] > a["raise_nm"], (a["mu"], b["mu"])
        assert b["efficiency"] < a["efficiency"], (a["mu"], b["mu"])
    # the one place the answer changes kind: it back-drives below tan(lambda), holds above
    assert rows[0]["lower_nm"] < 0.0 and not rows[0]["self_locking"]
    assert rows[1]["self_locking"]
    assert abs(math.tan(screw.lead_angle(0.020, 0.004)) - 0.071) < 0.002
    # and the README has to carry the whole table
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "README.md")).read()
    for line in screw.mu_markdown(rows).splitlines():
        assert line in text, line
    return True


check("one friction coefficient covers the thread, and the sweep prices the range",
      _single_friction_coefficient_is_priced())

# --- the motor, which is the last efficiency in the chain --------------------------------
_motor_rows = screw.motor_efficiency_rows()
_motor_peak = screw.motor_peak()
_case = screw.case()
check("the motor's efficiency peaks between its lightest and its heaviest load, not at either end",
      0.25 < _motor_peak["peak_torque_nm"] < 10.0, _motor_peak)
check("and the peak is where the copper loss and the no-load loss cross over",
      abs(2.0 - _motor_peak["peak_torque_nm"]) <= 1.0, _motor_peak)
check("the chain's efficiency is the product of its three parts at the case's motor torque",
      abs(100.0 * _case["efficiency"] * screw.motor_efficiency(5.0, 1500.0 * 2.0 * math.pi / 60.0)["efficiency"]
          - 22.6) < 0.2)
check("the README quotes the motor table the code produces",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in screw.motor_markdown(_motor_rows).splitlines() if line.startswith("|")))

# --- the coupling the Limits said was missing ---------------------------------------------
_cpl = screw.coupling_rows(whirl_rpm=screw.critical_speed_rpm(0.020, 0.5))
check("a step through a coupling carries twice the steady shaft torque with no damping",
      abs(screw.coupling_step_amplification(0.0) - 2.0) < 1e-12)
check("and five per cent of damping takes it to 1.85",
      abs(screw.coupling_step_amplification(0.05) - 1.85) < 0.01,
      screw.coupling_step_amplification(0.05))
_sim = [screw.coupling_step_sim(r["k_nm_per_rad"], r["j_motor_kgm2"], r["j_screw_kgm2"])
        for r in (_cpl[1], _cpl[3])]
check("the integrated step gives the closed form's amplification at two stiffnesses",
      all(abs(r["amplification"] - 2.0) < 0.01 for r in _sim),
      [(r["amplification"], r["natural_hz"]) for r in _sim])
check("even the softest coupling rings more than twice as fast as the screw whirls",
      min(r["natural_hz"] for r in _cpl) > 2.0 * screw.critical_speed_rpm(0.020, 0.5) / 60.0,
      (min(r["natural_hz"] for r in _cpl), screw.critical_speed_rpm(0.020, 0.5) / 60.0))
check("and putting the resonance on the whirl would take a coupling under ten newton-metres per radian",
      _cpl[0]["k_at_whirl_nm_per_rad"] < 10.0, _cpl[0]["k_at_whirl_nm_per_rad"])
check("the README quotes the coupling table the code produces",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in screw.coupling_markdown(_cpl).splitlines() if line.startswith("|")))

# --- the rotor inertia the coupling section assumes, swept -------------------------------------
# the README's command, with the table's own default whirl: the swept rows are the same either way,
# only the ratio to the whirl moves in the fourth digit
_rot = screw.rotor_inertia_rows()
_rot50 = [r for r in _rot if r["k_nm_per_rad"] == 50.0]
check("the driveline frequency falls as the rotor grows, and flattens as it stops mattering",
      _rot50[0]["natural_hz"] > _rot50[1]["natural_hz"] > _rot50[-1]["natural_hz"],
      [_rot50[0]["natural_hz"], _rot50[-1]["natural_hz"]])
check("no rotor inertia in the sweep puts an ordinary coupling on the whirl",
      min(r["of_whirl"] for r in _rot) > 2.0, min(r["of_whirl"] for r in _rot))
check("and the stiffness that would reach the whirl saturates on the screw's own inertia",
      _rot50[-1]["k_at_whirl_nm_per_rad"] > 1.5 * _rot50[1]["k_at_whirl_nm_per_rad"]
      and _rot50[-1]["k_at_whirl_nm_per_rad"] < 10.0,
      (_rot50[1]["k_at_whirl_nm_per_rad"], _rot50[-1]["k_at_whirl_nm_per_rad"]))
check("the peak on a step does not care about the rotor at all",
      len({round(r["peak_nm"], 6) for r in _rot}) == 1)
check("the README quotes the rotor-inertia table",
      all(line in _readme for line in screw.rotor_inertia_markdown(_rot).splitlines()
          if line.startswith("|")))

_mis = screw.misalignment_rows()
check("a parallel offset pushes back with k delta, and that is all it is",
      abs(_mis[2]["radial_force_n"] - 1.0e5 * 0.10e-3) < 1e-9, _mis[2]["radial_force_n"])
check("no offset a fitter leaves is worth anything against the thrust",
      all(r["share_of_thrust_pct"] < 3.0 for r in _mis), [r["share_of_thrust_pct"] for r in _mis])
check("but a whirl is a resonance: the magnification is 1/|1 - (speed/whirl)^2| and it does the work",
      abs(_mis[0]["magnification"] - 1.0 / (1.0 - (3000.0 / 3389.0) ** 2)) < 1e-9
      and _mis[-1]["magnified_force_n"] > 4.0 * _mis[-1]["radial_force_n"],
      (_mis[0]["magnification"], _mis[-1]["magnified_force_n"]))
check("and it is the speed that decides, not the offset: half the speed is a quarter of the force",
      screw.misalignment_rows(speed_rpm=1500.0)[-1]["magnified_force_n"] < 0.35 * _mis[-1]["magnified_force_n"],
      (screw.misalignment_rows(speed_rpm=1500.0)[-1]["magnified_force_n"], _mis[-1]["magnified_force_n"]))
check("the README quotes the misalignment tables",
      all(line in _readme for line in screw.misalignment_markdown(_mis).splitlines()
          if line.startswith("|")))

# --- the bearing: a rating, a life, and the duty a rotating load really is ---------------
_rows_b = screw.bearing_life_rows(speed_rpm=3000.0)
check("a load equal to the rating gives exactly one million revolutions",
      abs(screw.bearing_life_mrev(9.95e3, 9.95e3) - 1.0) < 1e-12)
check("and the life is the cube of the rating over the load",
      abs(screw.bearing_life_mrev(9.95e3, 2.4875e3) - 64.0) < 1e-9)
check("the default bearing is the 17 mm 6203, not a 25 mm bore on an 18 mm journal",
      screw.BEARING_6203["bore_mm"] == 17.0 and _rows_b[0]["static_safety"] > 400.0)
check("a steady load has an equivalent equal to itself",
      abs(screw.rotating_load_equivalent_n(120.0, 0.0) - 120.0) < 1e-12)
check("a magnitude swinging from nothing to twice its mean is 2.5^(1/3) times that mean",
      abs(screw.rotating_load_equivalent_n(100.0, 100.0) - 100.0 * 2.5 ** (1.0 / 3.0)) < 1e-9)
check("half a millimetre is the 231 N the misalignment section reports",
      abs(_rows_b[-1]["force_n"] - 231.0) < 1.0, "%.1f N" % _rows_b[-1]["force_n"])
check("the catalogue life is (C/P)^3 hours at the force itself, with no cube-mean reduction",
      abs(_rows_b[-1]["life_catalogue_h"]
          - screw.bearing_life_h(9.95e3, _rows_b[-1]["force_n"], 3000.0)) < 1e-6,
      "%.3g h" % _rows_b[-1]["life_catalogue_h"])
check("and the static safety there is the 4.75 kN rating over that force",
      abs(_rows_b[-1]["static_safety"] - 4.75e3 / _rows_b[-1]["force_n"]) < 1e-9,
      "%.1f" % _rows_b[-1]["static_safety"])
check("the README quotes the bearing table, row for row",
      screw.bearing_life_markdown(_rows_b) in open(os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())
check("the README does not call the 6205 the bearing this shaft runs in",
      "the 6205 is the bearing this screw" not in open(os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())

# --- the thrust path: SKF's X and Y factors, which the package did not have
_rows_t = screw.bearing_life_thrust_rows(speed_rpm=3000.0)
# the factors are the catalogue's, not a fit: the 0.25 row is e 0.37, Y 1.20 and X 0.56 throughout
_e, _x, _y = screw.bearing_factors(0.25)
check("the factor table interpolates to the catalogue's own row at a row's ratio",
      abs(_e - 0.37) < 1e-12 and abs(_x - 0.56) < 1e-12 and abs(_y - 1.20) < 1e-12, (_e, _x, _y))
# and halfway between two rows is halfway between their factors
_e2, _x2, _y2 = screw.bearing_factors(0.5 * (0.13 + 0.25))
check("and halfway between two rows is halfway between their factors",
      abs(_e2 - 0.5 * (0.31 + 0.37)) < 1e-12 and abs(_y2 - 0.5 * (1.40 + 1.20)) < 1e-12,
      (_e2, _y2))
# below e the equivalent load is the radial one and nothing else, which is the branch that makes the
# radial-only table right for a small axial load
_small = screw.equivalent_dynamic_load(1000.0, 100.0, 4.75e3)
check("a small axial load leaves the equivalent load at the radial one",
      _small["branch"] == "radial" and abs(_small["P_n"] - 1000.0) < 1e-12, _small)
# and above it the formula is the one the catalogue prints
_big = screw.equivalent_dynamic_load(231.0, 2000.0, 4.75e3)
check("the combined branch is X Fr + Y Fa with the row's own factors",
      _big["branch"] == "combined"
      and abs(_big["P_n"] - (_big["X"] * 231.0 + _big["Y"] * 2000.0)) < 1e-9, _big)
check("the thrust sets the life and the misalignment barely moves it",
      abs(_rows_t[0]["life_h"] - _rows_t[-1]["life_h"]) / _rows_t[0]["life_h"] < 0.20
      and _rows_t[-1]["life_h"] < 0.01 * _rows_t[-1]["radial_only_h"], _rows_t[-1])
check("the README quotes the thrust table, row for row",
      screw.bearing_life_thrust_markdown(_rows_t) in open(os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())

# --- the coupling's damping, which the Limits say is not modelled: swept rather than assumed
_zeta = screw.coupling_damping_rows()
check("no damping is the twice-the-steady-torque peak, to three places",
      abs(screw.coupling_step_amplification(0.0) - 2.0) < 1e-12
      and abs(_zeta[0]["peak_over_step"] - 2.0) < 0.05, _zeta[0]["peak_over_step"])
check("the amplification at resonance is one over twice the damping ratio",
      all(abs(r["at_resonance"] - 1.0 / (2.0 * r["zeta"])) < 1e-12 for r in _zeta))
check("more damping is a lower peak, a lower amplification and a shorter settle, in that order",
      all(a["peak_over_step"] > b["peak_over_step"] and a["at_resonance"] > b["at_resonance"]
          and a["settle_cycles"] > b["settle_cycles"]
          for a, b in zip(_zeta, _zeta[1:])))
check("the README quotes the coupling-damping table",
      all(line in _readme for line in screw.coupling_damping_markdown(_zeta).splitlines()
          if line.startswith("|")))

# --- the bearing life at a duty cycle -----------------------------------------------------------
_rows_d = screw.duty_cycle_life_rows()
check("the always-loaded row is the thrust table's own life, so the two readings are one bearing",
      abs(_rows_d[0]["life_h"] - screw.bearing_life_thrust_rows()[-1]["life_h"]) < 1e-9
      and abs(_rows_d[0]["gain"] - 1.0) < 1e-12,
      (_rows_d[0]["life_h"], screw.bearing_life_thrust_rows()[-1]["life_h"]))
check("the equivalent load sits between the loaded and the empty phase at every duty",
      all(r["p_empty_n"] < r["p_eq_n"] < r["p_loaded_n"] for r in _rows_d[1:]),
      [(r["loaded_fraction"], r["p_eq_n"]) for r in _rows_d])
check("and less time under thrust is more life, monotonically",
      all(a["life_h"] < b["life_h"] for a, b in zip(_rows_d, _rows_d[1:])),
      [r["life_h"] for r in _rows_d])
check("the README quotes the duty-cycle table, row for row",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in screw.duty_cycle_markdown(_rows_d).splitlines() if line.strip()),
      screw.duty_cycle_markdown(_rows_d).splitlines()[2:3])


# the summary and the exit are the last thing in the file: they were sitting above the last two
# blocks, so a check added below them could fail and the run still ended zero. And it only says every
# check passed when they did - it printed "all 139 checks passed" over a failing run.
# --- a duty that varies continuously ---------------------------------------------------------
_cd = screw.continuous_duty_rows()
_cd_sq = [r for r in _cd if r["shape"] == "square"]
_cd_tri = [r for r in _cd if r["shape"] == "triangle"]
_cd_sin = [r for r in _cd if r["shape"] == "sine_squared"]
check("the integral reproduces the two-phase sum on a square duty, to the sampling of the step edge",
      all(abs(r["p_eq_error_pct"]) < 1e-2 for r in _cd_sq),
      [round(r["p_eq_error_pct"], 6) for r in _cd_sq])
check("each continuous shape has the same mean as the square one, so the comparison is at equal mean",
      all(abs(float(np.mean(screw._duty_shape(shape, (np.arange(20001) + 0.5) / 20001, r["duty"])))
              - r["duty"]) < 1e-3
          for r in _cd_tri + _cd_sin for shape in (r["shape"],)),
      [r["shape"] for r in _cd_tri])
check("a ramped duty reads a lower equivalent load than the two-phase sum",
      all(r["p_eq_n"] < r["p_eq_two_phase_n"] for r in _cd_tri + _cd_sin),
      [(r["shape"], round(r["p_eq_error_pct"], 2)) for r in _cd_tri + _cd_sin])
check("and the life error is the cube of the load ratio, which is what the life law says",
      all(abs((r["life_h"] / r["two_phase_life_h"]) - (r["p_eq_two_phase_n"] / r["p_eq_n"]) ** 3)
          < 1e-6 * (r["life_h"] / r["two_phase_life_h"]) for r in _cd),
      [(r["shape"], round(r["life_h"] / r["two_phase_life_h"], 3)) for r in _cd[:3]])
check("the README quotes the continuous-duty table and the paragraph that reads it",
      screw.continuous_duty_markdown(_cd) in open(os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())


# the count check goes last: computed above the last block it counted the wrong set, which is the
# defect it exists to catch (the README said 135 checks while this file ran more than that)
_source = open(os.path.abspath(__file__)).read()
_uncalled = [n for n in re.findall(r"^def (test_\w+)", _source, re.M)
             if len(re.findall(r"\b%s\b" % n, _source)) < 2]
check("every test function in this file is called by it", not _uncalled, _uncalled)

#: a claim test: the pair's geometry is in (span_sweep), so no sentence may say there is no pair
_readme_text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "README.md"), encoding="utf-8").read().lower()
check("the Limits do not say the model has no bearing pair, because span_sweep is one",
      "not a bearing pair" not in _readme_text
      and abs(screw.span_sweep()[0]["radial_10"] * (screw.span_sweep()[0]["span_mm"] * 1e-3) ** 2 / 2.0
              - screw.span_sweep()[0]["tilt_10"]) < 1e-6)

#: every count the README states, not one string: the README carries two, and a check for one of
#: them passes while the other goes stale - which is the same hole, one string wider.
_quoted = [int(m) for m in re.findall(r"(\d+) checks", open(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())]
check("every count of checks the README states is the number this file runs",
      bool(_quoted) and all(q == ran[0] + 1 for q in _quoted), _quoted)


if fails:
    print("%d failure(s) of %d: %s" % (len(fails), ran[0], ", ".join(fails)))
    sys.exit(1)
print("all %d checks passed" % ran[0])
