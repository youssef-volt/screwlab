"""Every number and figure in the README, from the model in screwlab/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def main():
    os.makedirs(RES, exist_ok=True)
    sweep = screw.lead_angle_sweep()
    case = screw.case()
    write_figures(sweep)
    rep = {"case": case, "lead_angle": sweep,
           "friction_table": friction_table(), "length_table": length_table()}
    with open(os.path.join(RES, "screw.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(lead_angle_table(sweep))
    print()
    print(friction_table())
    print()
    print(length_table())
    print()
    print("case:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in case.items()})
    return rep


if __name__ == "__main__":
    main()
