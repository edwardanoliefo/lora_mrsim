"""Figures for each scenario. Metrology-aware outputs in blue, conventional baseline in orange."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_M, C_B, C_T = "#1f5fa8", "#d9822b", "#555555"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def level_sweep(df, path):
    sfs = sorted(df["sf"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for sf in sfs:
        d = df[(df["sf"] == sf) & (df["silicon"] == "SX1276")]
        for drv, g in d.groupby("driver"):
            m = g.groupby("P_in")["rssi"].median()
            ax[0].plot(m.index, m.values, ".-", ms=3, label=f"SF{sf} {drv}")
        pdr = d.groupby("P_in")["D"].apply(lambda s: (s == 3).mean())
        ax[1].plot(pdr.index, pdr.values, "-", color=C_M, alpha=0.5 + 0.5 * (sf == sfs[0]), label=f"model SF{sf}")
        bpdr = d.groupby("P_in")["base_D"].apply(lambda s: (s == 3).mean())
        ax[1].plot(bpdr.index, bpdr.values, "--", color=C_B, label=f"conventional SF{sf}")
    x = np.array([df["P_in"].min(), df["P_in"].max()])
    ax[0].plot(x, x, color=C_B, ls="--", label="conventional: RSSI = P_in")
    ax[0].set_xlabel("Input power at antenna port (dBm)"); ax[0].set_ylabel("Reported RSSI (dBm)")
    ax[0].legend(fontsize=6); ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("Input power (dBm)"); ax[1].set_ylabel("Valid-decode fraction")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    _save(fig, path)


def noise_sweep(df, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for sf, d in df.groupby("sf"):
        d = d[d["driver"] == d["driver"].iloc[0]]
        g = d.groupby("cn_in_channel_db")
        ax[0].plot(g["rssi"].median() - g["rssi"].median().iloc[-1], ".-", color=C_M, label=f"model SF{sf}")
        ax[0].plot(g["base_rssi"].median() - g["base_rssi"].median().iloc[-1], "--", color=C_B,
                   label=f"conventional SF{sf}")
        ax[1].plot(g["snr"].mean(), ".-", label=f"reported SNR SF{sf}")
    xs = np.array(sorted(df["cn_in_channel_db"].unique()))
    ax[1].plot(xs, xs, color=C_T, ls=":", label="true in-channel C/N")
    ax[0].set_xlabel("In-channel C/N (dB)"); ax[0].set_ylabel("RSSI change from lowest-noise step (dB)")
    ax[1].set_xlabel("In-channel C/N (dB)"); ax[1].set_ylabel("SNR (dB)")
    for a in ax:
        a.invert_xaxis(); a.grid(alpha=0.3); a.legend(fontsize=7)
    _save(fig, path)


def distance_walk(df, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    drv = "RAW" if "RAW" in set(df["driver"]) else df["driver"].iloc[0]
    sf = sorted(df["sf"].unique())[0]
    for d in [df[(df["sf"] == sf) & (df["driver"] == drv)]]:
        g = d.groupby("location_id")
        dist = g["distance_m"].first()
        ax[0].semilogx(dist, g["rssi"].mean(), ".", ms=4, color=C_M, alpha=0.8, label=f"model, decoded only (SF{sf} {drv})")
        ax[0].semilogx(dist, g["base_rssi"].mean(), ".", ms=4, color=C_B, alpha=0.8, label="conventional, decoded only")
        ax[0].semilogx(dist, g["P_in"].mean(), "-", color=C_T, lw=0.8, label="true mean input power")
        ax[1].semilogx(dist, g["D"].apply(lambda s: (s == 3).mean()), ".-", color=C_M, ms=3, label=f"model SF{sf}")
        ax[1].semilogx(dist, g["base_D"].apply(lambda s: (s == 3).mean()), ".--", color=C_B, ms=3, label="conventional")
    ax[0].set_xlabel("Distance (m)"); ax[0].set_ylabel("Mean RSSI per location (dBm)")
    ax[1].set_xlabel("Distance (m)"); ax[1].set_ylabel("Delivery fraction")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend(fontsize=7)
    _save(fig, path)


def receiver_comparison(df, path):
    d = df[df["D"] == 3]
    labels, data = [], []
    for (sil, drv, sf), g in d.groupby(["silicon", "driver", "sf"]):
        labels.append(f"{sil}\n{drv}\nSF{sf}")
        data.append(g["rssi"].to_numpy())
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels)), 4))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=6)
    ax.axhline(df["P_in"].mean(), color=C_B, ls="--", label="conventional: RSSI = mean input")
    ax.set_ylabel("Reported RSSI (dBm)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    _save(fig, path)


def network(df, path):
    g = df.groupby("node")
    fig, ax = plt.subplots(figsize=(6, 4))
    dist = g["distance_m"].first()
    ax.scatter(dist, g["D"].apply(lambda s: (s == 3).mean()), s=6, color=C_M, label="model")
    ax.scatter(dist, g["base_D"].apply(lambda s: (s == 3).mean()), s=6, color=C_B, marker="x", label="conventional")
    ax.set_xlabel("Distance (m)"); ax.set_ylabel("Node delivery fraction"); ax.grid(alpha=0.3); ax.legend()
    _save(fig, path)


def validation(per, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, d in per.groupby("pipeline"):
        c = {"metrology_aware": C_M, "conventional": C_B}.get(name, "#7f7f7f")
        d = d.sort_values("distance_m")
        ax[0].semilogx(d["distance_m"], d["p_pred"], ".-", color=c, label=f"{name} predicted")
        ax[1].semilogx(d["distance_m"], d["rssi_crps"], ".-", color=c, label=name)
    d = per[per["pipeline"] == "metrology_aware"].sort_values("distance_m")
    ax[0].semilogx(d["distance_m"], d["p_obs"], "k.", label="observed")
    ax[0].set_ylabel("Delivery fraction"); ax[1].set_ylabel("RSSI CRPS (dB, lower is better)")
    for a in ax:
        a.set_xlabel("Distance (m), held-out locations"); a.grid(alpha=0.3, which="both"); a.legend(fontsize=7)
    _save(fig, path)


PLOTS = {"level_sweep": level_sweep, "noise_sweep": noise_sweep, "distance_walk": distance_walk,
         "receiver_comparison": receiver_comparison, "network": network}
