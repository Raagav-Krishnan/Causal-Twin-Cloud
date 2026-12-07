"""Plain-English incident report generated from the numbers (templated, not free-form: every figure comes from the analysis)."""
from config import NICE


def _fmt_path(path):
    return " → ".join(NICE.get(p, p) for p in path)


def incident_narrative(df, t0, path, base, table, expl, tau, scenario_label, horizon=40):
    r = df.loc[t0]
    s = [f"**What is happening.** At minute {t0} of the “{scenario_label}” scenario, ShopSphere's API latency is {r.api_latency:.0f} ms "
         f"(normal ≈ 100 ms), database latency is {r.db_latency:.0f} ms, CPU is {r.cpu:.0f}% and availability is {r.availability:.1f}%. "
         f"The failure-risk model rates the chance of a failure within 3 minutes at {r.get('predicted_failure_risk', float('nan')):.0%}."]
    if path:
        s.append(f"**Likely cause.** The causal graph traces the problem upstream along: {_fmt_path(path)}. "
                 f"The earliest link in that chain, {NICE.get(path[0], path[0])}, is the candidate root cause; the other metrics are downstream symptoms.")
    s.append(f"**If nobody acts.** The simulator expects the system to be in a failure state for about {base['fail_share']:.0%} of the next "
             f"{horizon} minutes, with availability dropping to about {base['min_availability']:.0f}%.")
    scale = table[table.family == "scale"].sort_values("fail_share").head(1)
    if len(scale):
        sc = scale.iloc[0]
        if sc.fail_share > tau:
            s.append(f"**A tempting but weak fix.** “{sc['name']}” was tested and still leaves failures in about {sc.fail_share:.0%} of minutes, "
                     f"because it adds CPU headroom but does not remove the upstream bottleneck.")
        else:
            s.append(f"**Scaling works here.** “{sc['name']}” brings the simulated failure share to {sc.fail_share:.0%}, so extra capacity "
                     f"does address this incident.")
    if expl:
        b = table[table.feasible].iloc[0]
        s.append(f"**Recommendation.** {b['name']}. In simulation it cuts failures from {base['fail_share']:.0%} to {b.fail_share:.0%} "
                 f"(plausible range {b.fail_share_p10:.0%}–{b.fail_share_p90:.0%}), keeps availability at about {b.min_availability:.0f}% or better, "
                 f"and costs {b.cost} illustrative units, which is the cheapest option that meets your target of ≤{tau:.0%} and passes the safety checks.")
        rej = table[(~table.feasible)].sort_values("fail_share").head(1)
        if len(rej):
            s.append(f"**Closest rejected option.** “{rej.iloc[0]['name']}”: {rej.iloc[0]['reasons']}.")
    else:
        s.append("**Recommendation.** No candidate meets the reliability target within the safety limits, so this needs a human decision.")
    s.append("**Caveat.** This is based on synthetic data and a simulated model, not on production validation. Please have an engineer review before changing anything real.")
    return "\n\n".join(s)
