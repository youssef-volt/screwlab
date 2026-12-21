"""Every number and figure in the README, from the model in screwlab/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from screwlab import screw

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")


def write_figures(sweep):
    os.makedirs(FIG, exist_ok=True)
    lam = [r["lead_angle_deg"] for r in sweep]
    torque = [r["raise_torque_nm"] for r in sweep]
    eff = [100.0 * r["efficiency"] for r in sweep]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    ax.plot(lam, torque, "o-", color="#1f77b4", label="torque to raise 5 kN")
    ax.set_xlabel("lead angle (degrees)")
    ax.set_ylabel("torque (N m)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(lam, eff, "s--", color="#d62728", label="efficiency")
    ax2.set_ylabel("efficiency (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("A 20 mm lead screw at 5 kN: the lead angle trades torque for efficiency")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lead_angle.png"))
    plt.close(fig)

    # self-locking boundary: mu against lead angle
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=140)
    import math
    mus = [0.02 + 0.005 * i for i in range(60)]
    lams = [math.degrees(math.atan(m)) for m in mus]
    ax.plot(lams, mus, color="#333333", label="self-locking boundary: mu = tan(lambda)")
    ax.fill_between(lams, mus, 0.35, color="#d62728", alpha=0.15, label="locks: the load holds itself")
    ax.fill_between(lams, 0.0, mus, color="#1f77b4", alpha=0.15, label="back-drives: it runs down")
    ax.set_xlabel("lead angle (degrees)")
    ax.set_ylabel("friction coefficient")
    ax.set_ylim(0.0, 0.32)
    ax.set_title("When a lead screw holds its load without a brake")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "self_locking.png"))
    plt.close(fig)


def lead_angle_table(sweep):
    lines = ["| lead angle | lead | torque to raise 5 kN | efficiency | holds itself |",
             "| ---: | ---: | ---: | ---: | --- |"]
    for r in sweep:
        lines.append("| %.0f deg | %.2f mm | %.2f N m | %.0f%% | %s |" % (
            r["lead_angle_deg"], 1000 * r["lead_m"], r["raise_torque_nm"],
            100 * r["efficiency"], "yes" if r["self_locking"] else "no"))
    return "\n".join(lines)


def friction_table(nominal_m=0.020, lead_m=0.004, thrust_n=5000.0,
                   mus=(0.05, 0.10, 0.15, 0.20, 0.30)):
    lines = ["| friction | torque to raise 5 kN | efficiency | holds itself |",
             "| ---: | ---: | ---: | --- |"]
    for mu in mus:
        t = screw.raise_torque(thrust_n, nominal_m, lead_m, mu)
        lines.append("| %.2f | %.2f N m | %.0f%% | %s |" % (
            mu, t, 100 * screw.efficiency(nominal_m, lead_m, mu),
            "yes" if screw.self_locking(nominal_m, lead_m, mu) else "no"))
    return "\n".join(lines)


def length_table(nominal_m=0.020, lengths=(0.2, 0.3, 0.5, 0.8, 1.2)):
    lines = ["| screw length | critical speed, one fixed end | pinned both ends |",
             "| ---: | ---: | ---: |"]
    for L in lengths:
        lines.append("| %.1f m | %.0f rpm | %.0f rpm |" % (
            L, screw.critical_speed_rpm(nominal_m, L, end_fixed=True),
            screw.critical_speed_rpm(nominal_m, L, end_fixed=False)))
    return "\n".join(lines)


THREAD_START = "<!-- thread:start -->"
THREAD_END = "<!-- thread:end -->"


def write_thread_figure(thread):
    """Efficiency against collar friction, one line per flank angle."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    for flank in sorted({r["flank_deg"] for r in thread["rows"]}):
        mine = [r for r in thread["rows"] if r["flank_deg"] == flank]
        ax.plot([r["collar_mu"] for r in mine], [100.0 * r["efficiency"] for r in mine],
                "o-", label="%s flank" % ("square" if flank == 0 else "%.0f deg" % flank))
    ax.set_xlabel("collar friction coefficient")
    ax.set_ylabel("efficiency, thread and collar (%)")
    ax.set_title("Where a lead screw's efficiency actually goes: the collar, not the flank")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "collar.png"))
    plt.close(fig)


def thread_case(nominal_m=0.020, lead_m=0.004, mu=0.15, thrust_n=5000.0,
                collar_radius_m=0.012, flanks=(0.0, 15.0, 30.0), collar_mus=(0.0, 0.10, 0.20),
                steep_lead_m=0.008, steep_mu=0.05):
    """What the two thread omissions cost: the flank angle and the collar.

    Every row is the same 20 mm screw at 5 kN. The flank angle is the thread's own geometry - zero is
    the square thread the rest of the package assumes, fifteen is an ordinary metric trapezoid, thirty
    is a stub Acme - and the collar is the thrust bearing, at a 12 mm mean radius, which is where a
    real screw loses much of its torque.

    The last block is the case where an omission changes a verdict rather than a number: a steep-lead
    screw that back-drives on its thread alone and holds once the collar is in.
    """
    rows = []
    for flank in flanks:
        for cmu in collar_mus:
            rows.append({
                "flank_deg": flank, "collar_mu": cmu, "collar_radius_m": collar_radius_m,
                "raise_torque_nm": screw.raise_torque(thrust_n, nominal_m, lead_m, mu, flank, cmu,
                                                      collar_radius_m),
                "lower_torque_nm": screw.lower_torque(thrust_n, nominal_m, lead_m, mu, flank, cmu,
                                                      collar_radius_m),
                "efficiency": screw.efficiency(nominal_m, lead_m, mu, thrust_n, flank, cmu,
                                               collar_radius_m),
                "self_locking": screw.self_locking(nominal_m, lead_m, mu, flank, cmu,
                                                   collar_radius_m, thrust_n),
            })
    steep = {}
    for cmu in (0.0, 0.15):
        steep["%.2f" % cmu] = {
            "lower_torque_nm": screw.lower_torque(thrust_n, nominal_m, steep_lead_m, steep_mu,
                                                  0.0, cmu, collar_radius_m),
            "self_locking": screw.self_locking(nominal_m, steep_lead_m, steep_mu, 0.0, cmu,
                                               collar_radius_m, thrust_n),
        }
    return {"rows": rows, "steep": steep, "thrust_n": thrust_n, "mu": mu,
            "collar_radius_m": collar_radius_m, "nominal_m": nominal_m, "lead_m": lead_m,
            "steep_lead_m": steep_lead_m, "steep_mu": steep_mu}


def thread_markdown(rep):
    lines = [THREAD_START,
             "| flank angle | collar friction | torque to raise 5 kN | torque to lower | efficiency"
             " | holds itself |",
             "| ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rep["rows"]:
        lines.append("| %.0f deg | %.2f | %.2f N m | %+.2f N m | %.1f%% | %s |" % (
            r["flank_deg"], r["collar_mu"], r["raise_torque_nm"], r["lower_torque_nm"],
            100.0 * r["efficiency"], "yes" if r["self_locking"] else "no"))
    lines.append(THREAD_END)
    return "\n".join(lines)


def write_pair_figure(spans, thrust):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    span = np.array([r["span_mm"] for r in spans], dtype=float)
    for loss, colour in ((10, "#1a5fb4"), (50, "#b3261e")):
        radial = np.array([r["radial_%d" % loss] for r in spans], dtype=float)
        axes[0].loglog(span, radial, "o-", color=colour, lw=1.4, ms=4,
                       label="%d%% of the clamped speed" % loss)
    axes[0].set_xticks(span)
    axes[0].set_xticklabels(["%g" % v for v in span])
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("span between the bearings, mm")
    axes[0].set_ylabel("radial stiffness per bearing, N/m")
    axes[0].set_title("the span is squared: a wider pair needs softer bearings")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=0.3, which="both")

    ratio = [r["thrust_over_preload"] for r in thrust]
    axes[1].plot(ratio, [100.0 * r["stiffness_ratio"] for r in thrust], "o-",
                 color="#26a269", lw=1.4, ms=4, label="pair tilt stiffness")
    axes[1].plot(ratio, [100.0 * r["speed_ratio"] / thrust[0]["speed_ratio"] for r in thrust], "s-",
                 color="#1a5fb4", lw=1.4, ms=4, label="whirl speed")
    axes[1].axvline(2.0, color="0.5", ls=":", lw=1)
    axes[1].text(2.03, 70, "second bearing\nunloads", fontsize=8, color="0.4")
    axes[1].set_xlabel("thrust / preload")
    axes[1].set_ylabel("of the unloaded pair, %")
    axes[1].set_title("a thrust softens the pair, then takes a bearing out")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bearing_pair.png"), dpi=140)
    plt.close(fig)


def main():
    os.makedirs(RES, exist_ok=True)
    sweep = screw.lead_angle_sweep()
    case = screw.case()
    write_figures(sweep)
    thread = thread_case()
    write_thread_figure(thread)
    gear = screw.gearbox_sweep()
    loss_gear = screw.loss_gearbox_sweep()
    spans = screw.span_sweep()
    thrust = screw.thrust_sweep()
    write_pair_figure(spans, thrust)
    rep = {"case": case, "lead_angle": sweep, "thread": thread,
           "bearing_pair_spans": spans, "bearing_pair_thrust": thrust,
           "friction_table": friction_table(), "length_table": length_table(),
           "mu_sweep": screw.mu_sweep(), "gearbox": gear,
           "loss_gearbox": loss_gear}
    with open(os.path.join(RES, "screw.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(lead_angle_table(sweep))
    print()
    print(friction_table())
    print()
    print(length_table())
    print()
    print(thread_markdown(thread))
    print()
    print(screw.mu_markdown(rep["mu_sweep"]))
    print()
    print(screw.gearbox_markdown(gear))
    print()
    print(screw.loss_gearbox_markdown(loss_gear))
    print()
    print(screw.span_markdown(spans))
    print()
    print(screw.thrust_markdown(thrust))
    print()
    print("case:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in case.items()})
    return rep


if __name__ == "__main__":
    main()
