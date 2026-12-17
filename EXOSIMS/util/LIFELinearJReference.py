"""Detection-only LinearJ reference adapter for LIFE.

Use the upstream least-visited OR due-revisit filter and two-step cost
function. The dynamic completeness table is Brown-style: visit-indexed
additional detections from the independent planning population at nominal
epochs. Physical planning uses reference geometry/backgrounds; the survey
still executes each visit at the actual epoch with native time-dependent
physics. No held-out information enters scheduling.
"""
from dataclasses import dataclass
import numpy as np


def revisit_candidates(feasible, counts, due, epoch, cap):
    """Upstream filter: least visited feasible stars OR overdue stars."""
    feasible = np.asarray(feasible, dtype=int)
    if not feasible.size:
        return feasible
    c = counts[feasible]
    return feasible[(c < cap) & ((c == c.min()) | (due[feasible] < epoch))]


def incremental_visit_counts(detected):
    """New unique planets and first-success systems, by nominal visit."""
    d = np.asarray(detected, dtype=bool)
    if d.ndim != 3:
        raise ValueError("Expected (visit, universe, planet) detections.")
    seen = np.zeros(d.shape[1:], dtype=bool)
    counts = []
    first = []
    for hit in d:
        new = hit & ~seen
        counts.append(new.sum(axis=1))
        first.append(hit.any(axis=1) & ~seen.any(axis=1))
        seen |= hit
    return np.asarray(counts), np.asarray(first)


def cost_choice(candidates, old, counts, reward, epoch, budget, rng):
    """Upstream detection-only cost, no occulter; fixed seeded first tie.

    No slew; omit common normalization of [1,1,1,1,2,1].
    E rewards must already be scaled to [0,1], like P completeness.
    Includes the previous star as the adjacency origin as upstream does.
    """
    candidates = np.asarray(candidates, dtype=int)
    if not candidates.size:
        raise ValueError("No feasible candidates.")
    nodes = candidates.copy()
    if old is None or len(candidates) == 1 and candidates[0] == old:
        best = candidates[reward[candidates] == reward[candidates].max()]
        return int(rng.choice(best))
    if old not in nodes:
        nodes = np.append(nodes, old)
    costs = (1 - reward[nodes]) - (counts[nodes] == 0) * (epoch / budget)**2
    costs = costs + (counts[nodes] == 0)  # not on revisit list yet
    A = np.broadcast_to(costs, (len(nodes), len(nodes))).copy()
    np.fill_diagonal(A, np.inf)
    origin = int(np.flatnonzero(nodes == old)[0])
    first = A[origin, :, None] + A
    # Only actual feasible candidates may be selected for the first step.
    first[~np.isin(nodes, candidates), :] = np.inf
    if not np.isfinite(first).any():
        return int(candidates[np.argmax(reward[candidates])])
    k, _ = np.unravel_index(np.argmin(first), first.shape)
    return int(nodes[k])


@dataclass(frozen=True)
class ReferenceVisit:
    star: int
    departure: float
    start: float
    end: float
    exposure: float


def select_reference_visits(reference, windows, counts_table, first_table, budget,
                            overhead, multiplier, cutoff, objective, cap=5,
                            revisit_wait=91.25, seed=42):
    """Deterministic reserved traversal with upstream no-hard-delay filter.

    Original LinearJ P = star-local visit completeness, not joint mission P.
    E is the explicit LIFE extension using normalized unique planet gain.
    """
    t = np.asarray(reference, dtype=float)
    ctab = np.asarray(counts_table)
    ptab = np.asarray(first_table)
    if (ctab.ndim != 3 or ptab.shape != ctab.shape
        or ctab.shape[:2] != (len(t), cap) or not ctab.shape[2]
        or len(windows) != len(t) or objective not in ("E", "P")
        or budget <= 0 or overhead < 0 or multiplier < 1 or cutoff <= 0):
        raise ValueError("Invalid reference traversal input.")
    stat = (ctab if objective == "E" else ptab).mean(axis=2)
    if objective == "E":
        stat = stat / max(float(stat.max()), 1.0)
    count = np.zeros(len(t), dtype=int)
    due = np.full(len(t), np.inf)
    rng = np.random.default_rng(seed)
    now, old, result = 0., None, []
    # Carry physically eligible zero-completeness targets too, as upstream.
    eligible = np.flatnonzero(np.isfinite(t) & (t > 0) & (t <= cutoff)
                              & (overhead + multiplier*t <= budget))
    ws = [np.asarray(w,dtype=float).reshape(-1,2) for w in windows]
    while True:
        actions = {}
        for star in eligible:
            if count[star] >= cap:
                continue
            w = ws[star]
            starts = np.maximum(now+overhead, w[:,0])
            ends = starts + multiplier*t[star]
            valid = np.flatnonzero(ends <= np.minimum(w[:,1],budget))
            if len(valid):
                j = valid[0]
                actions[star] = ReferenceVisit(int(star), float(starts[j]-overhead),
                    float(starts[j]), float(ends[j]), float(t[star]))
        if not actions:
            break
        departure = min(v.departure for v in actions.values())
        feasible = np.array([i for i,v in actions.items() if v.departure <= departure+1e-10],int)
        candidates = revisit_candidates(feasible,count,due,departure+overhead,cap)
        if not len(candidates):
            raise RuntimeError("Nonempty physically eligible targets unexpectedly filtered.")
        reward = stat[np.arange(len(t)),np.minimum(count,cap-1)].copy()
        reward[count>=cap]=0
        star = cost_choice(candidates,old,count,reward,departure,budget,rng)
        v = actions[star]
        result.append(v)
        count[star] += 1
        due[star] = v.end + revisit_wait
        now, old = v.end, star
    return tuple(result)


def propagated_positions(systems, star_mass, epochs_days):
    """Use the same initial state and Kepler integrator as LIFESimulatedUniverse.

    Returns lists of per-system sky positions for each nominal epoch. All
    companions remain in the physical observation, including prior detections.
    """
    import astropy.units as u
    from astropy.constants import G
    from keplertools.keplerSTM import planSys
    from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import LIFESimulatedUniverse

    sizes = np.array([len(s["Rp"]) for s in systems], dtype=int)
    offsets = np.r_[0,np.cumsum(sizes)]
    if not offsets[-1]:
        return [[np.empty((0,2))*u.rad for s in systems] for _ in epochs_days]
    def cat(key, unit=None):
        return np.concatenate([s[key].to_value(unit) if unit else np.asarray(s[key])
                               for s in systems])
    a,e,nu = cat("a",u.AU),cat("e"),cat("nu",u.rad)
    p,q = LIFESimulatedUniverse._orbital_basis(cat("I",u.rad),cat("O",u.rad),cat("w",u.rad))
    mu = (G*(cat("Mp",u.kg)*u.kg+star_mass)).to_value(u.AU**3/u.day**2)
    r = cat("r_orbit",u.AU)[:,None]*(np.cos(nu)[:,None]*p+np.sin(nu)[:,None]*q)
    v = np.sqrt(mu/(a*(1-e**2)))[:,None]*(-np.sin(nu)[:,None]*p+(e+np.cos(nu))[:,None]*q)
    dist = cat("star_distance",u.AU)
    state=np.column_stack((r,v)).ravel()
    for k,sys in enumerate(systems):
        np.testing.assert_allclose(r[offsets[k]:offsets[k+1],:2]/dist[offsets[k]:offsets[k+1],None],
            sys["planet_sky_positions"].to_value(u.rad),rtol=1e-10,atol=1e-15)
    result=[]
    previous=0.
    for epoch in epochs_days:
        delta=float(epoch)-previous
        if delta<0:
            raise ValueError("Epochs must be ascending.")
        if delta:
            integrator=planSys(state,mu,epsmult=10.)
            try:
                integrator.takeStep(delta)
            except ValueError:
                integrator=planSys(state,mu,epsmult=100.)
                integrator.takeStep(delta/2)
                integrator.takeStep(delta/2)
            state=np.asarray(integrator.x0).copy()
        xy=state.reshape(-1,6)[:,:2]/dist[:,None]
        result.append([xy[offsets[i]:offsets[i+1]]*u.rad for i in range(len(sizes))])
        previous=float(epoch)
    return result


def build_star_visit_table(comp, TL, star, mode, reference_days, matrix_days,
                           sample_ids, cap=5):
    """Brown-style visit table at the same nominal cadence as upstream Brown.

    First visit uses audited cached reference thresholds. Later visits use
    fresh physical reference rates at propagated positions. The fixed
    reference background and frozen within-exposure geometry match the
    existing reference completeness approximation, not physical evaluation.
    """
    import astropy.units as u
    pop=comp.PlanetPopulation
    ids=np.asarray(sample_ids,dtype=int)
    if not np.isfinite(reference_days) or reference_days<=0:
        return np.zeros((cap,len(ids)),dtype=int),np.zeros((cap,len(ids)),dtype=bool),0.
    matrix=np.asarray(matrix_days)[ids]
    systems_all=pop.get_ppop_systems(pop.get_ppop_star_id(TL.Name[star]))
    systems=[systems_all[i] for i in ids]
    del systems_all
    assert all(s["universe_id"]==int(i) for s,i in zip(systems,ids))
    nplan=matrix.shape[1]
    assert all(len(s["Rp"])<=nplan for s in systems)
    for k,sys in enumerate(systems):
        assert np.allclose(sys["star_distance"].to_value(u.pc), TL.dist[star].to_value(u.pc),
                           rtol=1e-4,atol=1e-4)
        assert not np.any(np.isfinite(matrix[k,len(sys["Rp"]):]))
    first = np.isfinite(matrix) & (matrix>0) & (matrix<=reference_days)
    detected=np.zeros((cap,len(ids),nplan),dtype=bool)
    detected[0]=first
    # BrownCompleteness's nominal luminosity/mass timescale, not actual waits.
    cadence=float(58*(TL.L[star]/.83)**.75*(TL.MsTrue[star].to_value(u.M_sun)/.91)**.5)
    if not np.isfinite(cadence) or cadence<=0:
        raise ValueError("Invalid Brown cadence.")
    if cap==1 or nplan==0:
        c,p=incremental_visit_counts(detected)
        return c,p,cadence
    OS=TL.OpticalSystem
    wavelengths,widths=OS.get_spectral_bins_from_mode(mode)
    context=dict(TL.life_reference_context(TL,star,None,None,mode,None))
    for k in ("temperature","position_angle","nEZ"):
        context.pop(k)
    static=dict(TL=TL,sInd=int(star),wavelengths=wavelengths,bin_widths=widths,
        stellar_angular_radius=TL.diameter[star]/2,
        stellar_spectral_flux=TL.blackbody_photon_flux_density(wavelengths,TL.Teff[star],
            TL.radius[star],TL.dist[star])[0],mode=mode,**context)
    spectra=[comp.PlanetPhysicalModel.get_thermal_spectrum(wavelengths=wavelengths,
        temperatures=s["Tp"],radii=s["Rp"],distances=s["star_distance"]) for s in systems]
    positions=propagated_positions(systems,TL.MsTrue[star],np.arange(1,cap)*cadence)
    seen=first.copy()
    for j,xy in enumerate(positions,start=1):
        for k,s in enumerate(systems):
            n=len(s["Rp"])
            if n==0 or seen[k,:n].all():
                continue
            dust=np.asarray(s["nEZ"])
            if not np.all(dust==dust[0]) or np.any(~np.isfinite(dust)) or np.any(dust<0):
                raise ValueError("Invalid system dust.")
            metrics=OS.get_life_reference_detection_metrics(**static,planet_sky_positions=xy[k],
                planet_spectral_fluxes=spectra[k],nEZ=float(dust[0]),integration_time=1*u.s)
            times=metrics["required_integration_time"].to_value(u.day)
            if times.shape!=(n,) or np.any(np.isneginf(times)|(times<=0)):
                raise ValueError("Invalid propagated threshold.")
            hit=np.isfinite(times)&(times<=reference_days)
            detected[j,k,:n]=hit
            seen[k,:n]|=hit
    c,p=incremental_visit_counts(detected)
    return c,p,cadence
