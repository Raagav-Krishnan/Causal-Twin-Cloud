from config import NICE


def explain(best, base, evidence, path, effect, tau, ev_flags):
    """Fill the recommendation template from blueprint §8.4. Everything is simulator-based."""
    lo, hi = best["fail_share_p10"], best["fail_share_p90"]
    path_txt = " → ".join(NICE.get(p, p) for p in path) if path else "n/a"
    return {
        "Recommended action": best["name"],
        "Why": f"Candidate upstream driver with propagation path: {path_txt}. "
               + (f"Estimated DB→API effect per step: {effect['estimate']:.2f} ms/ms (simulator truth {effect['simulator_truth']:.2f})." if effect else ""),
        "Estimated effect": f"Simulated failure share {base['fail_share']:.0%} → {best['fail_share']:.0%} "
                            f"(10–90% band {lo:.0%}–{hi:.0%}); min availability {base['min_availability']:.1f}% → {best['min_availability']:.1f}%; "
                            f"mean API latency {base['mean_api_latency']:.0f} → {best['mean_api_latency']:.0f} ms.",
        "Estimated cost/effort": f"{best['cost']} illustrative cost units (NOT vendor pricing).",
        "Constraints checked": f"Reliability target (simulated failure share ≤ {tau:.0%}); safety caps; feasibility evidence {ev_flags}; customer-impact penalty.",
        "Uncertainty": "Monte-Carlo noise + ±15% perturbation of key SCM coefficients; synthetic data; hidden confounders not modelled.",
        "Validation status": "simulator-tested only (NOT production-validated). Human approval required before any real change.",
    }
