import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import t


def four_pl(conc, bottom, top, ic50, hill):
    """4-Parameter Logistic model for cell viability (%)."""
    return bottom + (top - bottom) / (1.0 + (conc / ic50) ** hill)


def r2_and_rmse(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return r2, rmse


def make_synthetic_data():
    rng = np.random.default_rng(42)
    concs = np.logspace(-3, 2, 10)  # 0.001 to 100 uM

    # 1. Clean sigmoid
    clean = four_pl(concs, bottom=5.0, top=100.0, ic50=1.0, hill=1.1) + rng.normal(0, 1.5, len(concs))

    # 2. Noisy curve
    noisy = four_pl(concs, bottom=8.0, top=100.0, ic50=1.4, hill=1.0) + rng.normal(0, 8.0, len(concs))

    # 3. Hook effect (drops, then rebounds at highest doses)
    hook = four_pl(concs, bottom=10.0, top=100.0, ic50=0.8, hill=1.2) + rng.normal(0, 2.0, len(concs))
    hook[-2:] += [28.0, 48.0]

    # 4. Incomplete sigmoid (highest tested dose only starts dropping)
    incomplete = four_pl(concs, bottom=5.0, top=100.0, ic50=85.0, hill=1.0) + rng.normal(0, 2.0, len(concs))

    # 5. Inactive compound (stays flat near 100%)
    inactive = np.full_like(concs, 99.0) + rng.normal(0, 2.5, len(concs))

    return concs, {
        "Compound_A_Clean": np.clip(clean, 0, 115),
        "Compound_B_Noisy": np.clip(noisy, 0, 120),
        "Compound_C_Hook": np.clip(hook, 0, 125),
        "Compound_D_Incomplete": np.clip(incomplete, 0, 115),
        "Compound_E_Inactive": np.clip(inactive, 0, 115),
    }


def fit_and_summarize(concs, compounds):
    rows = []
    fits = {}
    p0 = [5.0, 100.0, 1.0, 1.0]
    bounds = ([0.0, 50.0, 1e-6, 0.1], [40.0, 130.0, 1e4, 6.0])

    for name, y in compounds.items():
        try:
            popt, pcov = curve_fit(four_pl, concs, y, p0=p0, bounds=bounds, maxfev=10000)
            perr = np.sqrt(np.diag(pcov))
            dof = max(1, len(y) - len(popt))
            t_val = t.ppf(0.975, dof)

            ic50 = popt[2]
            ic50_err = perr[2]
            ci_low = max(0.0, ic50 - t_val * ic50_err)
            ci_high = ic50 + t_val * ic50_err

            y_pred = four_pl(concs, *popt)
            r2, rmse = r2_and_rmse(y, y_pred)

            rows.append({
                "Compound": name,
                "IC50_uM": round(ic50, 4),
                "95%_CI_Low": round(ci_low, 4),
                "95%_CI_High": round(ci_high, 4),
                "Hill_Slope": round(popt[3], 2),
                "R2": round(r2, 4),
                "RMSE_%": round(rmse, 2),
            })
            fits[name] = popt
        except Exception as exc:
            rows.append({
                "Compound": name,
                "IC50_uM": None,
                "95%_CI_Low": None,
                "95%_CI_High": None,
                "Hill_Slope": None,
                "R2": None,
                "RMSE_%": None,
                "Error": str(exc),
            })
            fits[name] = None

    return pd.DataFrame(rows), fits


def plot_curves(concs, compounds, fits, out_file="ic50_curves.png"):
    x_smooth = np.logspace(np.log10(concs.min()), np.log10(concs.max()), 200)
    fig, axes = plt.subplots(1, len(compounds), figsize=(18, 3.6), sharey=True)

    for ax, (name, y) in zip(axes, compounds.items()):
        ax.scatter(concs, y, s=25, label="Observed")
        popt = fits.get(name)
        if popt is not None:
            ax.plot(x_smooth, four_pl(x_smooth, *popt), label="4PL Fit")
            ax.axvline(popt[2], linestyle="--", linewidth=1, label=f"IC50={popt[2]:.2f}")
        ax.set_xscale("log")
        ax.set_title(name.replace("_", " "), fontsize=9)
        ax.set_xlabel("Conc (uM)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Viability (%)")
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    print(f"Saved plot to {out_file}")


if __name__ == "__main__":
    concs, compounds = make_synthetic_data()
    summary_df, fits = fit_and_summarize(concs, compounds)
    print("\n=== 4PL Fit Summary ===")
    print(summary_df.to_string(index=False))
    plot_curves(concs, compounds, fits)