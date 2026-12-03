
import scipy.optimize as optimize
import numpy as np
import matplotlib.pyplot as plt
from pylab import loadtxt

def load_data(filename):
    data=loadtxt(filename, usecols=(0,1,2,3), skiprows=1, unpack=True)
    return data

def plot_fit(my_func, xdata, ydata, xerror=None, yerror=None, init_guess=None, font_size=14,
             xlabel="Independant Variable (units)", ylabel="Dependent Variable (units)", 
             title="My Graph Needs a Better Title", filename='graph.png', data='data',
             legend_position = 'upper right', xlim=None, ylim=None):    
    
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams['figure.figsize'] = 8, 8 
               
    popt, pcov = optimize.curve_fit(my_func, xdata, ydata, sigma=yerror, p0=init_guess, absolute_sigma=True)

    puncert = np.sqrt(np.diagonal(pcov))
    
    print("Best fit parameters, with uncertainties, but not rounded off properly:")
    for i in range(len(popt)):
        print(popt[i], "+/-", puncert[i])
    
    start = min(xdata)
    stop = max(xdata)    
    xs = np.arange(start,stop,(stop-start)/1000) 
    curve = my_func(xs, *popt) 
    
    residual = ydata - my_func(xdata, *popt)
    
    if yerror is not None:
        chi_sq = np.sum((residual / yerror)**2)
    else:
        chi_sq = 0.0

    print("Chi-square: ", chi_sq)
    print("Reduced chi-square: ", chi_sq / (len(ydata) - 2))

    m, b = popt[0], popt[1]
    dm, db = puncert[0], puncert[1]
    fit_label = f"Fit: y = mx + b\n$\chi^2$ = {chi_sq:.2f}\nm = {m:.1f} ± {dm:.2g}\nb = {b:.3f} ± {db:.3f}"
    
    fig, (ax1,ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2, 1]})
    
    ax1.errorbar(xdata, ydata, yerr=yerror, xerr=xerror, fmt=".", capsize=4, label=data, color="blue")
    
    ax1.plot(xs, curve, label=fit_label, color="red", linewidth=2.0)
    ax1.grid(True, linestyle='--', alpha=0.7)

    ax1.legend(loc=legend_position)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)

    if ylim is not None:
        ax1.set_ylim(ylim)
    if xlim is not None:
        ax1.set_xlim(xlim)
    
    ax2.errorbar(xdata, residual, yerr=yerror, xerr=xerror, fmt=".", capsize=4, color="green", elinewidth=2)
    ax2.axhline(y=0, color="black", linestyle="--")    
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Residuals")

    ax2.set_xlim(ax1.get_xlim())

    fig.tight_layout()
    plt.show()
    fig.savefig(filename)

    return None

def plot_wavelength_comparison(theo_wl, exp_wl, exp_err=None, labels=None, font_size=14,
                               xlabel="Wavelength λ (nm)",
                               title="Theoretical vs. Experimental Spectral Lines",
                               filename="wavelength_comparison.png",
                               legend_position="upper right", xlim=None):
    """
    Plots theoretical wavelengths on a top horizontal track and experimental
    wavelengths with x-uncertainty bars on a bottom horizontal track.
    """
    plt.rcParams.update({'font.size': font_size})
    fig, ax = plt.subplots(figsize=(10, 4))

    # Y-positions for the two horizontal tracks
    y_theo = 1.0
    y_exp = 0.0

    # Draw the two horizontal reference lines/tracks
    ax.axhline(y=y_theo, color="gray", linestyle="-", linewidth=1.2, alpha=0.6, zorder=1)
    ax.axhline(y=y_exp, color="gray", linestyle="-", linewidth=1.2, alpha=0.6, zorder=1)

    # Optional: vertical faint dotted lines from theoretical dots down to experimental track
    # Makes visual comparison of small shifts much easier
    ax.vlines(theo_wl, ymin=y_exp, ymax=y_theo, color="red", linestyle=":", alpha=0.35, zorder=1)

    # Top track: Theoretical wavelengths (dots only)
    ax.plot(theo_wl, np.full_like(theo_wl, y_theo, dtype=float),
            marker="o", markersize=8, linestyle="None", color="red",
            label="Theoretical", zorder=3)

    # Bottom track: Experimental wavelengths (dots + horizontal xerr bars)
    ax.errorbar(exp_wl, np.full_like(exp_wl, y_exp, dtype=float),
                xerr=exp_err, fmt="o", markersize=8, capsize=5, capthick=1.5,
                elinewidth=1.5, color="blue", label="Experimental", zorder=3)

    # Optional: annotate each theoretical point with its wavelength or line name
    if labels is not None:
        for wl, lbl in zip(theo_wl, labels):
            ax.annotate(lbl, xy=(wl, y_theo), xytext=(0, 12),
                        textcoords="offset points", ha="center",
                        fontsize=font_size - 3, color="darkred")

    # Format y-axis to display the two track names cleanly
    ax.set_yticks([y_exp, y_theo])
    ax.set_yticklabels(["Experimental", "Theoretical"])
    ax.set_ylim(-0.6, 1.7 if labels is not None else 1.5)

    # Clean up top/right spines so it looks like a clean spectrum comparison track
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)  # Hide tick marks on the y-axis

    ax.grid(True, axis='x', linestyle='--', alpha=0.6)
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    if xlim is not None:
        ax.set_xlim(xlim)

    ax.legend(loc=legend_position, frameon=True)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.show()

    return None

def plot_wavelength_comparison(theo_wl, exp_wl, exp_err=None, labels=None, font_size=14,
                               xlabel="Wavelength λ (nm)",
                               title="Theoretical vs. Experimental Spectral Lines",
                               filename="wavelength_comparison.png",
                               legend_position="upper right", xlim=None):
    """
    Plots theoretical wavelengths as small dots on a top horizontal track and
    experimental wavelength uncertainty ranges (without center dots) on a bottom track.
    """
    plt.rcParams.update({'font.size': font_size})
    fig, ax = plt.subplots(figsize=(10, 4))

    # Y-positions for the two horizontal tracks
    y_theo = 1.0
    y_exp = 0.0

    # Draw the two horizontal reference lines/tracks
    ax.axhline(y=y_theo, color="gray", linestyle="-", linewidth=1.2, alpha=0.6, zorder=1)
    ax.axhline(y=y_exp, color="gray", linestyle="-", linewidth=1.2, alpha=0.6, zorder=1)

    # Vertical faint dotted lines from theoretical dots down to experimental track
    ax.vlines(theo_wl, ymin=y_exp, ymax=y_theo, color="red", linestyle=":", alpha=0.35, zorder=1)

    # Top track: Theoretical wavelengths (smaller dots)
    ax.plot(theo_wl, np.full_like(theo_wl, y_theo, dtype=float),
            marker="o", markersize=4, linestyle="None", color="red",
            label="Theoretical", zorder=3)

    # Bottom track: Experimental wavelengths (horizontal xerr bars only, no center dot)
    ax.errorbar(exp_wl, np.full_like(exp_wl, y_exp, dtype=float),
                xerr=exp_err, fmt="none", capsize=5, capthick=1.5,
                elinewidth=1.5, ecolor="blue", label="Experimental", zorder=3)

    # Optional: annotate each theoretical point with its wavelength or line name
    if labels is not None:
        for wl, lbl in zip(theo_wl, labels):
            ax.annotate(lbl, xy=(wl, y_theo), xytext=(0, 12),
                        textcoords="offset points", ha="center",
                        fontsize=font_size - 3, color="darkred")

    # Format y-axis to display the two track names cleanly
    ax.set_yticks([y_exp, y_theo])
    ax.set_yticklabels(["Experimental", "Theoretical"])
    ax.set_ylim(-0.6, 1.7 if labels is not None else 1.5)

    # Clean up top/right/left spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)

    ax.grid(True, axis='x', linestyle='--', alpha=0.6)
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    if xlim is not None:
        ax.set_xlim(xlim)

    ax.legend(loc=legend_position, frameon=True)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.show()

    return None