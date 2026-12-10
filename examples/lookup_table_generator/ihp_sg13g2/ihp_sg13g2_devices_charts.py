"""Charts of the device tables of ihp_sg13g2_devices.py, one PNG per topic, from a folder of tables:

    ./kit python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_devices_charts.py ~/work/gmid_luts_devices --out ~/work/gmid_luts_devices/charts
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mosplot.lookup import load_tables

LABEL = {-40: "minus40C", 27: "27C", 125: "125C"}
COLORS = {-40: "tab:blue", 27: "tab:green", 125: "tab:red"}


def table_file(folder, family, corner, temperature):
    path = os.path.join(folder, f"sg13g2_{family}_{corner}_{LABEL[temperature]}.npz")
    return load_tables(path) if os.path.exists(path) else None


def save(figure, out, name):
    os.makedirs(out, exist_ok=True)
    figure.tight_layout()
    figure.savefig(os.path.join(out, name), dpi=110)
    plt.close(figure)
    print("wrote", name)


def hbt(folder, out):
    file = table_file(folder, "hbt", "typ", 27)
    if file is None:
        return
    devices = {"npn13G2": dict(nx=1), "npn13G2l": dict(nx=1, el=1.0), "npn13G2v": dict(nx=1, el=1.0)}
    colors = {"npn13G2": "tab:blue", "npn13G2l": "tab:orange", "npn13G2v": "tab:green"}
    vbe = np.linspace(0.5, 0.95, 200)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, geometry in devices.items():
        table = file[key]
        for vce, style in ((1.0, "-"), (2.0, "--")):
            ic = table.lookup("ic", extrapolate="clip", vbe=vbe, vce=vce, **geometry)
            axes[0].semilogy(vbe, ic, style, color=colors[key], label=f"{key} {geometry}, VCE {vce:g} V")
            axes[1].semilogx(ic, table.lookup("gm", extrapolate="clip", vbe=vbe, vce=vce, **geometry) / ic, style, color=colors[key])
    for table, style in ((file["pnpMPA"], ":"),):
        veb = np.linspace(0.5, 0.95, 200)
        ic = table.lookup("ic", extrapolate="clip", veb=veb, vec=1.0)
        axes[0].semilogy(veb, ic, style, color="tab:purple", label="pnpMPA, VEC 1 V (axis: VEB)")
        axes[1].semilogx(ic, table.lookup("gm", extrapolate="clip", veb=veb, vec=1.0) / ic, style, color="tab:purple")
    axes[0].set(xlabel="VBE (V)", ylabel="IC (A)", title="Collector current, 27 C, typical corner")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, which="both", alpha=0.3)
    axes[1].set(xlabel="IC (A)", ylabel="gm / IC (1/V)", title="gm / IC (the ideal is 1 / (n VT) = 38 /V)", ylim=(0, 42))
    axes[1].grid(True, which="both", alpha=0.3)
    save(figure, out, "hbt_ic_gm_over_ic.png")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, geometry in devices.items():
        table = file[key]
        for vce, style in ((1.0, "-"), (1.5, "--")):
            ic = table.lookup("ic", extrapolate="clip", vbe=vbe, vce=vce, **geometry)
            axes[0].loglog(ic, table.lookup("ft", extrapolate="clip", vbe=vbe, vce=vce, **geometry), style, color=colors[key], label=f"{key} {geometry}, VCE {vce:g} V")
            axes[1].loglog(ic, table.lookup("fmax", extrapolate="clip", vbe=vbe, vce=vce, **geometry), style, color=colors[key])
            axes[2].loglog(ic, ic / table.lookup("ib", extrapolate="clip", vbe=vbe, vce=vce, **geometry), style, color=colors[key])
    for axis, title in zip(axes, ("fT (|h21| = 1)", "fmax (Mason's U = 1)", "current gain IC / IB")):
        axis.set(xlabel="IC (A)", title=title)
        axis.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=7)
    save(figure, out, "hbt_ft_fmax_beta.png")

    table = file["npn13G2_noise"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ic_axis = file["npn13G2"]
    vbe_n = np.linspace(0.62, 0.98, 90)
    for frequency in (2.4e9, 5e9, 10e9, 20e9, 40e9):
        ic = ic_axis.lookup("ic", vbe=vbe_n, vce=1.0, nx=2)
        parameters = table.noise_parameters(extrapolate="clip", nx=2, vbe=vbe_n, vce=1.0, f=frequency)
        axes[0].semilogx(ic, parameters["nfmin"], label=f"NFmin {frequency / 1e9:g} GHz")
        axes[0].semilogx(ic, parameters["nf50"], ":", color=axes[0].lines[-1].get_color())
        axes[1].loglog(ic, parameters["zopt"].real, label=f"{frequency / 1e9:g} GHz")
    axes[0].set(xlabel="IC (A)", ylabel="dB", title="npn13G2, Nx = 2, VCE 1 V\nNFmin (solid), NF with 50 ohm (dotted)", ylim=(0, 8))
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="IC (A)", ylabel="ohm", title="Re(Zopt)")
    axes[1].legend(fontsize=7)
    vbe_ref = ic_axis.solve("vbe", "ic", 1e-3, nx=2, vce=1.0)
    frequencies = table.axes["f"]
    sen = np.array([table.lookup("sen", extrapolate="clip", nx=2, vbe=vbe_ref, vce=1.0, f=f) for f in frequencies])
    sin_ = np.array([table.lookup("sin", extrapolate="clip", nx=2, vbe=vbe_ref, vce=1.0, f=f) for f in frequencies])
    axes[2].loglog(frequencies, np.sqrt(sen) * 1e9, label="en (nV/rtHz)")
    axes[2].loglog(frequencies, np.sqrt(sin_) * 1e12, label="in (pA/rtHz)")
    axes[2].set(xlabel="frequency (Hz)", title="equivalent input noise, IC = 1 mA")
    axes[2].legend(fontsize=7)
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "hbt_noise.png")

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for temperature, color in COLORS.items():
        for corner, style in (("typ", "-"), ("bcs", "--"), ("wcs", ":")):
            other = table_file(folder, "hbt", corner, temperature)
            if other is not None:
                axis.semilogy(vbe, other["npn13G2"].lookup("ic", extrapolate="clip", nx=1, vbe=vbe, vce=1.0), style, color=color, label=f"{corner} {temperature} C")
    axis.set(xlabel="VBE (V)", ylabel="IC (A)", title="npn13G2 Nx = 1, VCE 1 V: corners and temperatures")
    axis.legend(fontsize=7, ncol=3)
    axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "hbt_corners_temperature.png")


def moscap(folder, out):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for column, key in enumerate(("sg13_moscap_n", "sg13_moscap_p")):
        for temperature, color in COLORS.items():
            file = table_file(folder, "moscap", "tt", temperature)
            if file is None:
                continue
            table = file[key]
            v = np.linspace(-1.5, 1.5, 241)
            area = 10.0 * 10.0
            axes[0, column].plot(v, table.lookup("c_1M", w=10, l=10, v=v) / area * 1e15, color=color, label=f"{temperature} C, 1 MHz")
            axes[0, column].plot(v, table.lookup("c_10G", w=10, l=10, v=v) / area * 1e15, "--", color=color)
            axes[1, column].semilogy(v, np.abs(table.lookup("i_g", w=10, l=10, v=v)) / area * 1e12, color=color)
        axes[0, column].set(title=f"{key}: C per area at 10 um x 10 um\n(10 GHz, dashed, lies on the 1 MHz curve)", ylabel="fF/um^2")
        axes[0, column].legend(fontsize=7)
        axes[1, column].set(xlabel="V(G) - V(well) (V)", ylabel="|gate current| (pA/um^2)")
        for axis in axes[:, column]:
            axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "moscap_cv_leakage.png")


def varactor(folder, out):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    v = np.linspace(-3.3, 3.3, 200)
    for (l, w), style in (((0.3, 3.74), "-"), ((0.3, 9.74), "--"), ((0.8, 3.74), ":"), ((0.8, 9.74), "-.")):
        for temperature, color in COLORS.items():
            file = table_file(folder, "varactor", "tt", temperature)
            if file is None:
                continue
            table = file["sg13_hv_svaricap"]
            c = table.lookup("c_diff_1M", l=l, w=w, nx=1, vgw=v, vw=0.0)
            axes[0].plot(v, c * 1e15, style, color=color, label=f"l {l}, w {w}, {temperature} C" if temperature == 27 else None)
            if temperature == 27:
                axes[1].plot(v, table.lookup("q_diff_1G", l=l, w=w, nx=1, vgw=v, vw=0.0), style, color="tab:green", label=f"l {l}, w {w}: 1 GHz")
                axes[1].plot(v, table.lookup("q_diff_10G", l=l, w=w, nx=1, vgw=v, vw=0.0), style, color="tab:purple")
                axes[2].semilogy(v, np.abs(table.lookup("i_g1", l=l, w=w, nx=1, vgw=v, vw=0.0)), style, color="tab:red")
    axes[0].set(xlabel="V(G) - V(W) (V)", ylabel="fF", title="sg13_hv_svaricap, Nx = 1: C between the gates (1 MHz)")
    axes[1].set(xlabel="V(G) - V(W) (V)", title="Q of the gate pair at 1 GHz (green) and 10 GHz (purple), 27 C", ylim=(0, 60))
    axes[2].set(xlabel="V(G) - V(W) (V)", ylabel="A", title="gate leakage, 27 C")
    axes[0].legend(fontsize=7)
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "varactor.png")


def esd(folder, out):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    v = np.linspace(-1.5, 5.0, 300)
    for key, style in (("nmoscl_2", "-"), ("nmoscl_4", "--")):
        for temperature, color in COLORS.items():
            file = table_file(folder, "esd_clamp", "tt", temperature)
            if file is None:
                continue
            table = file[key]
            axes[0].semilogy(v, np.abs(table.lookup("i_vdd", v=v)), style, color=color, label=f"{key} {temperature} C")
            axes[1].plot(v, table.lookup("c_1M", v=v) * 1e12, style, color=color)
            axes[2].loglog(np.maximum(table.axes["v"][table.axes["v"] > 0], 1e-3), table.lookup("sn_vdd_1M", v=table.axes["v"][table.axes["v"] > 0]), style, color=color)
    axes[0].set(xlabel="V(VDD) - V(VSS) (V)", ylabel="|I| (A)", title="grounded-gate NMOS clamp (W = 168 um)")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="V (V)", ylabel="pF", title="capacitance at 1 MHz")
    axes[2].set(xlabel="V (V)", ylabel="A^2/Hz", title="noise current density at 1 MHz")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "esd_clamp.png")


def diodes(folder, out):
    file = table_file(folder, "diode", "tt", 27)
    if file is None:
        return
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    v = np.linspace(-13, 1.0, 400)
    for key in ("dantenna", "dpantenna"):
        axes[0].semilogy(v, np.abs(file[key].lookup("i_a", l=1, w=1, v=v)), label=f"{key} 1 um x 1 um")
    iso = file["ddnwpsub"]
    axes[0].semilogy(np.linspace(-14, 1, 300), np.abs(iso.lookup("i_a", l=10, w=10, v=np.linspace(-14, 1, 300))), label="ddnwpsub 10 um x 10 um")
    inner = file["dpwdnw"]
    axes[0].semilogy(np.linspace(-9.7, 1, 300), np.abs(inner.lookup("i_a", l=10, w=10, v=np.linspace(-9.7, 1, 300))), label="dpwdnw 10 um x 10 um")
    axes[0].set(xlabel="V(anode) - V(cathode) (V)", ylabel="|I| (A)", title="junction diodes, 27 C", ylim=(1e-18, 1))
    axes[0].legend(fontsize=7)
    vf = np.linspace(-1.0, 1.0, 300)
    for corner, style in (("tt", "-"), ("ss", "--"), ("ff", ":")):
        for temperature, color in COLORS.items():
            other = table_file(folder, "diode", corner, temperature)
            if other is None:
                continue
            axes[1].semilogy(vf, np.abs(other["schottky_nbl1"].lookup("i_a", nx=1, ny=1, vac=vf, vcs=0.0)), style, color=color, label=f"{corner} {temperature} C")
    axes[1].set(xlabel="V(A) - V(C) (V)", ylabel="|I| (A)", title="schottky_nbl1, Nx = Ny = 1", ylim=(1e-15, 1e-1))
    axes[1].legend(fontsize=6, ncol=3)
    vp = np.linspace(-3, 2.0, 300)
    for key in ("diodevdd_2kv", "diodevdd_4kv"):
        axes[2].semilogy(vp, np.abs(file[key].lookup("i_pad", vpd=vp, vdd=1.2)), label=f"{key}: PAD vs VDD = 1.2 V")
    vq = np.linspace(-2, 3.0, 300)
    for key in ("diodevss_2kv", "diodevss_4kv"):
        axes[2].semilogy(vq, np.abs(file[key].lookup("i_pad", vpad=vq, vdd=1.2)), "--", label=f"{key}: PAD vs VSS")
    axes[2].set(xlabel="voltage across the diode, forward positive for vdd diodes (V)", ylabel="|I| (A)", title="ESD diodes", ylim=(1e-18, 1))
    axes[2].legend(fontsize=6)
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
    save(figure, out, "diodes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    for function in (hbt, moscap, varactor, esd, diodes):
        function(arguments.folder, arguments.out)


if __name__ == "__main__":
    main()
