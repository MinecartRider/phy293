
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
    fit_label = f"Fit: y = mx + b\n$\chi^2$ = {chi_sq:.2f}\nm = {m:.2f} ± {dm:.2g}\nb = {b:.3f} ± {db:.2g}"
    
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