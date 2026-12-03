import base64
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import t

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==========================================
# 1. 4PL Model & Statistical Quality Metrics
# ==========================================
def four_pl(conc, bottom, top, ic50, hill):
    """4-Parameter Logistic model for dose-response / cell viability (%)."""
    return bottom + (top - bottom) / (1.0 + (conc / ic50) ** hill)


def r2_and_rmse(y_true, y_pred):
    """Compute R-squared and RMSE (%) between observed and fitted response."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rmse_pct = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return float(r2), rmse_pct


def ic50_confidence_interval_95(popt, pcov, n_points, alpha=0.05):
    """Compute 95% confidence interval for fitted IC50 (parameter index 2)."""
    if pcov is None or np.any(~np.isfinite(pcov)):
        return np.nan, np.nan
    dof = max(n_points - len(popt), 1)
    t_crit = t.ppf(1.0 - alpha / 2.0, df=dof)
    ic50_se = np.sqrt(max(pcov[2, 2], 0.0))
    margin = t_crit * ic50_se
    ic50_est = float(popt[2])
    return float(max(ic50_est - margin, 0.0)), float(ic50_est + margin)


def initial_guesses_and_bounds(concs, y_obs):
    """Data-driven initial parameter guesses and bounds for scipy.optimize.curve_fit."""
    top_guess = float(np.clip(np.percentile(y_obs, 90), 50.0, 120.0))
    bottom_guess = float(np.clip(np.percentile(y_obs, 10), 0.0, 40.0))
    mid_target = 0.5 * (top_guess + bottom_guess)
    idx_mid = int(np.argmin(np.abs(y_obs - mid_target)))
    ic50_guess = float(np.clip(concs[idx_mid], 1e-4, 1e3))
    hill_guess = 1.0

    p0 = [bottom_guess, top_guess, ic50_guess, hill_guess]
    lower_bounds = [0.0, 40.0, 1e-6, 0.1]
    upper_bounds = [50.0, 130.0, 1e4, 6.0]
    return p0, (lower_bounds, upper_bounds)


# ==========================================
# 2. Five Realistic Compound Scenarios
# ==========================================
def make_synthetic_data():
    """Generate 10-point dose-response data across 5 compound scenarios."""
    rng = np.random.default_rng(42)
    concs = np.logspace(-3, 2, 10)  # 0.001 to 100 uM

    # 1. Clean sigmoid
    clean = np.clip(
        four_pl(concs, bottom=5.0, top=100.0, ic50=1.0, hill=1.1) + rng.normal(0.0, 1.5, len(concs)),
        0.0,
        110.0,
    )

    # 2. Noisy curve with biological variability
    noisy = np.clip(
        four_pl(concs, bottom=8.0, top=102.0, ic50=0.8, hill=1.0) + rng.normal(0.0, 9.0, len(concs)),
        0.0,
        120.0,
    )

    # 3. Hook effect (viability rebounds at highest doses)
    hook = four_pl(concs, bottom=10.0, top=100.0, ic50=0.5, hill=1.2) + rng.normal(0.0, 1.5, len(concs))
    hook[-2:] += [22.0, 48.0]
    hook = np.clip(hook, 0.0, 120.0)

    # 4. Incomplete sigmoid (bottom plateau not reached)
    incomplete = np.clip(
        four_pl(concs, bottom=0.0, top=100.0, ic50=80.0, hill=1.0) + rng.normal(0.0, 1.5, len(concs)),
        0.0,
        110.0,
    )

    # 5. Inactive compound (flat response near 100%)
    inactive = np.clip(100.0 + rng.normal(0.0, 2.0, len(concs)), 0.0, 115.0)

    compounds = {
        "Compound_A_Clean": clean,
        "Compound_B_Noisy": noisy,
        "Compound_C_Hook": hook,
        "Compound_D_Incomplete": incomplete,
        "Compound_E_Inactive": inactive,
    }
    return concs, compounds


# ==========================================
# 3. Plotting Fitted Curves
# ==========================================
def plot_all_curves(concs, compounds, fit_results, output_path):
    """Save a 5-panel dose-response plot showing observed points, 4PL fits, and IC50 markers."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=True)
    conc_grid = np.logspace(-3, 2, 200)

    for ax, (name, y_obs) in zip(axes, compounds.items()):
        res = fit_results[name]
        popt = res["popt"]
        ic50_val = res["ic50"]

        ax.scatter(concs, y_obs, s=22, alpha=0.85, label="Observed")
        if popt is not None:
            y_curve = four_pl(conc_grid, *popt)
            ax.plot(conc_grid, y_curve, linewidth=2.0, label="4PL Fit")
            if np.isfinite(ic50_val) and 1e-3 <= ic50_val <= 1e2:
                ax.axvline(ic50_val, linestyle="--", linewidth=1.1, label="IC50")

        ax.set_xscale("log")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Concentration (uM)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Viability (%)")
    axes[0].legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# ==========================================
# 4. Multimodal LLM Visual Quality Review
# ==========================================
def encode_image_base64(image_path):
    """Encode plot image as base64 string."""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def assess_curves_with_llm(image_path):
    """
    Encode the curve plot as base64 and send a structured medicinal-chemistry review prompt
    to Anthropic Claude or OpenAI if an API key is configured.
    """
    prompt = (
        "You are an experienced medicinal chemist reviewing cell viability dose-response curves "
        "(y-axis = cell viability %, starting near 100% at low concentration). "
        "For each curve, assess: Quality (good / acceptable / poor), "
        "IC50_Reliable (yes / uncertain / no), Issues (e.g., hook effect, incomplete plateau, noise), "
        "Reasoning (2-3 sentences), and Recommendation (accept / flag for repeat / reject)."
    )

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if anthropic_key:
        try:
            import anthropic

            b64_data = encode_image_base64(image_path)
            client = anthropic.Anthropic(api_key=anthropic_key)
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": b64_data,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            return response.content[0].text.strip()
        except Exception as exc:
            return f"Anthropic LLM review error: {exc}"

    if openai_key:
        try:
            from openai import OpenAI

            b64_data = encode_image_base64(image_path)
            client = OpenAI(api_key=openai_key)
            response = client.responses.create(
                model="gpt-4.1-mini",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{b64_data}",
                            },
                        ],
                    }
                ],
            )
            return response.output_text.strip()
        except Exception as exc:
            return f"OpenAI LLM review error: {exc}"

    return (
        "No ANTHROPIC_API_KEY or OPENAI_API_KEY found in environment; skipping live API call. "
        "Base64 image encoding and structured medicinal-chemist prompt are configured."
    )


# ==========================================
# 5. Optional ChEMBL Bioactivity Fetch
# ==========================================
def fetch_chembl_ic50_records(limit=5):
    """Fetch sample IC50 records from ChEMBL if chembl_webresource_client is installed."""
    try:
        from chembl_webresource_client.new_client import new_client

        activity = new_client.activity
        records = list(activity.filter(standard_type="IC50", standard_units="nM")[:limit])
        rows = [
            {
                "molecule_chembl_id": r.get("molecule_chembl_id"),
                "standard_type": r.get("standard_type"),
                "standard_value": r.get("standard_value"),
                "standard_units": r.get("standard_units"),
            }
            for r in records
        ]
        return pd.DataFrame(rows)
    except Exception as exc:
        return f"ChEMBL lookup skipped ({exc})"


# ==========================================
# 6. Main Pipeline
# ==========================================
def main():
    concs, compounds = make_synthetic_data()
    fit_results = {}
    summary_rows = []

    for name, y_obs in compounds.items():
        p0, bounds = initial_guesses_and_bounds(concs, y_obs)
        try:
            popt, pcov = curve_fit(four_pl, concs, y_obs, p0=p0, bounds=bounds, maxfev=15000)
            y_pred = four_pl(concs, *popt)
            r2, rmse_pct = r2_and_rmse(y_obs, y_pred)
            ci_low, ci_high = ic50_confidence_interval_95(popt, pcov, len(concs))
            ic50_val = float(popt[2])
            hill_val = float(popt[3])
        except Exception:
            popt = None
            ic50_val, ci_low, ci_high, hill_val, r2, rmse_pct = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )

        fit_results[name] = {
            "popt": popt,
            "ic50": ic50_val,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "hill": hill_val,
            "r2": r2,
            "rmse_pct": rmse_pct,
        }

        summary_rows.append(
            {
                "Compound": name,
                "IC50_uM": round(ic50_val, 4) if np.isfinite(ic50_val) else None,
                "95%_CI_Low": round(ci_low, 4) if np.isfinite(ci_low) else None,
                "95%_CI_High": round(ci_high, 4) if np.isfinite(ci_high) else None,
                "Hill_Slope": round(hill_val, 2) if np.isfinite(hill_val) else None,
                "R2": round(r2, 4) if np.isfinite(r2) else None,
                "RMSE_%": round(rmse_pct, 2) if np.isfinite(rmse_pct) else None,
            }
        )

    plot_path = os.path.join(BASE_DIR, "ic50_curves.png")
    plot_all_curves(concs, compounds, fit_results, plot_path)

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== 4PL Fit Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved plot to: {plot_path}")

    print("\n=== LLM Curve Quality Assessment ===")
    print(assess_curves_with_llm(plot_path))

    print("\n=== Optional ChEMBL Bioactivity Sample ===")
    chembl_output = fetch_chembl_ic50_records(limit=5)
    print(chembl_output.to_string(index=False) if isinstance(chembl_output, pd.DataFrame) else chembl_output)


if __name__ == "__main__":
    main()