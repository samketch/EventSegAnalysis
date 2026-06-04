# =============================================================================
# PCA RSA within vs across analyses: Bootstrap, Middle-point, Control, and
# Fake-boundary (Sequential schematic)
# Author: Sam Ketcheson
# =============================================================================

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import percentileofscore

# ------------------ FLAGS ------------------
RUN_BOOTSTRAP   = True
RUN_MIDDLEPOINT = True
RUN_CONTROL     = True      # old fake-boundary (split each event)
RUN_FAKEBOUNDARY = True     # new schematic sequential fake-boundary

# ------------------ PATHS ------------------
PCA_RSA_ROOT = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_RSA"
KDE_ALL_CSV = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\KDE_Results\all_videos_consensus_boundaries.csv"
OUTPUT_ROOT = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across"



BOOTSTRAP_DIR    = os.path.join(OUTPUT_ROOT, "Bootstrap")
MIDDLEPOINT_DIR  = os.path.join(OUTPUT_ROOT, "Middlepoint")
CONTROL_DIR      = os.path.join(OUTPUT_ROOT, "Control")
FAKEBOUNDARY_DIR = os.path.join(OUTPUT_ROOT, "Fake_Boundary_Sequential")

for d in [OUTPUT_ROOT, BOOTSTRAP_DIR, MIDDLEPOINT_DIR, CONTROL_DIR, FAKEBOUNDARY_DIR]:
    os.makedirs(d, exist_ok=True)

# ------------------ CONFIG ------------------
LONG_TOKENS = ["lms", "c4", "summer"]
STEP_SHORT = 10
STEP_LONG  = 15
BOOTSTRAPS = 1000
COMBINE_LEFT_RIGHT = True
SHIFT_RADIUS = 0
MIDPOINT_FRAC = 0.25
SEG_LEN = 5
EXCLUDE_DIAGONAL = 0

# ------------------ Helpers ------------------

def save_histogram(diffs, out_path, title):
    """Simple standardized histogram saver."""
    if diffs is None or len(diffs) == 0:
        return
    plt.figure()
    plt.hist(diffs, bins=40, edgecolor="k")
    plt.xlabel("Within minus across similarity")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def is_long_video(name: str) -> bool:
    return any(tok in name.lower() for tok in LONG_TOKENS)

def step_seconds_for_video(name: str) -> int:
    return STEP_LONG if is_long_video(name) else STEP_SHORT

def load_boundaries_for_video(base_name: str):
    if not os.path.exists(KDE_ALL_CSV):
        print(f"  ! Boundaries file not found: {KDE_ALL_CSV}")
        return None
    df = pd.read_csv(KDE_ALL_CSV)
    vid_col_candidates = [c for c in df.columns if "video" in c.lower() or "name" in c.lower()]
    time_col_candidates = [c for c in df.columns if any(k in c.lower() for k in ["bound", "time", "second"])]
    if not vid_col_candidates or not time_col_candidates:
        print("  ! Could not find video or time columns in boundaries CSV.")
        return None
    vid_col = vid_col_candidates[0]
    time_col = time_col_candidates[0]
    sub = df[df[vid_col].astype(str).str.contains(base_name, case=False, na=False)]
    if sub.empty:
        return None
    vals = pd.to_numeric(sub[time_col], errors="coerce").dropna().to_numpy()
    return np.sort(vals) if len(vals) > 0 else None

def seconds_to_indices(boundary_seconds: np.ndarray, n_time: int, step_sec: int, video_name: str) -> np.ndarray:
    """
    Convert real boundary times (in seconds) to RSA probe indices,
    accounting for the fact that RSA starts at 60 s (short) or 75 s (long).
    """
    if boundary_seconds is None or len(boundary_seconds) == 0:
        return np.array([n_time])

    # --- determine the RSA start offset ---
    rsa_start_sec = 75 if any(tok in video_name.lower() for tok in ["lms", "c4", "summer"]) else 60

    # --- convert seconds to probe indices relative to RSA start ---
    idx = np.ceil((boundary_seconds - rsa_start_sec) / step_sec).astype(int)

    # --- keep only boundaries that occur after the first RSA probe ---
    idx = idx[idx >= 0]

    # --- clip to the valid RSA index range ---
    idx = np.clip(idx, 0, n_time)
    idx = np.unique(idx)

    # --- ensure the last RSA index (end of movie) is always included ---
    if len(idx) == 0 or idx[-1] < n_time:
        idx = np.append(idx, n_time)

    return idx


def upper_triangle_mean(block: np.ndarray, min_lag: int = 0):
    if block.size == 0:
        return np.nan, 0
    iu = np.triu_indices_from(block, k=min_lag)
    vals = block[iu]
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, 0
    return float(np.mean(vals)), int(vals.size)

def bootstrap_across(vals: np.ndarray, n_samples: int, bootstraps: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0 or n_samples <= 0:
        return np.array([])
    return np.array([np.mean(rng.choice(vals, size=n_samples, replace=True)) for _ in range(bootstraps)])

def clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))

def compute_middle_point_values(M, start, end, n_time, shift_radius=0, frac=0.25, seg_len=5):
    length = end - start
    if length < (seg_len * 2 + 1):
        return None
    half_len = length // 2
    d = max(1, int(np.floor(half_len * frac)))
    center = start + half_len
    within_vals, across_vals = [], []
    for s in range(-shift_radius, shift_radius + 1):
        seg1_start = clamp(center - d - seg_len + s, start, end - seg_len)
        seg1_end   = seg1_start + seg_len
        seg2_start = clamp(center + d + s, start, end - seg_len)
        seg2_end   = seg2_start + seg_len
        wb = M[seg1_start:seg1_end, seg2_start:seg2_end]
        if wb.size == 0:
            continue
        within_vals.append(float(np.nanmean(wb)))
        b = end
        seg3_start = clamp(b - d - seg_len + s, 0, n_time - seg_len)
        seg3_end   = seg3_start + seg_len
        seg4_start = clamp(b + d + s, 0, n_time - seg_len)
        seg4_end   = seg4_start + seg_len
        if seg4_end > n_time:
            continue
        ab = M[seg3_start:seg3_end, seg4_start:seg4_end]
        if ab.size > 0:
            across_vals.append(float(np.nanmean(ab)))
    if not within_vals:
        return None
    return {
        "within_value": float(np.mean(within_vals)),
        "across_value": float(np.mean(across_vals)) if across_vals else np.nan,
        "lag_used": int(d),
        "center_idx": int(center),
        "segment_length": int(seg_len),
        "type": "segment_middle"
    }

def compute_control_values(M, start, end, next_start, n_time):
    length = end - start
    if length < 4:
        return None
    mid = start + length // 2
    mid1 = start + (mid - start) // 2
    mid2 = mid + (end - mid) // 2
    patch = 5
    half = patch // 2
    r1 = slice(max(0, mid1 - half), min(n_time, mid1 + half + 1))
    r2 = slice(max(0, mid2 - half), min(n_time, mid2 + half + 1))
    within_value = float(np.nanmean(M[r1, r2]))
    if next_start is not None and next_start < n_time:
        next_mid = next_start + (length // 4)
        r_next = slice(max(0, next_mid - half), min(n_time, next_mid + half + 1))
        across_value = float(np.nanmean(M[r2, r_next])) if (mid2 < n_time and next_mid < n_time) else np.nan
    else:
        across_value = np.nan
    return {
        "within_value": within_value,
        "across_value": across_value,
        "difference": within_value - across_value,
        "mid1": int(mid1),
        "mid2": int(mid2),
        "type": "control_fake_boundary"
    }
def compute_fake_boundary(
    M: np.ndarray,
    boundary_seconds: np.ndarray,
    step_sec: int,
    rsa_start_sec: int,
    n_time: int
) -> tuple[pd.DataFrame, dict]:
    """
    Sequential fake-boundary analysis (schematic-accurate)
    - Only filter: drop boundaries before RSA start
    - No deduplication of boundaries after that
    - Always include RSA start (probe 0) and RSA end (probe n_time-1)
    - Two midpoints per event, then compare every consecutive midpoint pair
    - Label each pair as crossing a real boundary or not
    """

    # 1) Keep boundaries at/after RSA start
    valid_bounds = boundary_seconds[boundary_seconds >= rsa_start_sec]
    if valid_bounds.size == 0:
        return None, None

    # 2) Convert times -> probe indices; do not dedupe
    # Use exact division, then round to nearest probe index
    idx_float = (valid_bounds - rsa_start_sec) / float(step_sec)
    idx = np.rint(idx_float).astype(int)

    # Clamp to valid probe range
    idx[idx < 0] = 0
    idx[idx >= n_time] = n_time - 1

    # 3) Build event boundary index array including start and end
    # This does not remove repeats; zero-length events are allowed
    bounds_idx = np.concatenate(([0], idx, [n_time - 1]))

    # 4) Build events as consecutive [start, end] pairs
    starts = bounds_idx[:-1]
    ends   = bounds_idx[ 1:]

    # 5) Two midpoints per event, in probe space
    mids = []
    for s, e in zip(starts, ends):
        # allow zero-length events, midpoints collapse to s == e
        mid  = (s + e) // 2
        m1   = (s + mid) // 2            # midpoint of first half
        m2   = (mid + e) // 2            # midpoint of second half
        mids.extend([m1, m2])

    mids = np.asarray(mids, dtype=int)
    # Clip again for absolute safety
    mids[mids < 0] = 0
    mids[mids >= n_time] = n_time - 1

    # 6) Build all consecutive midpoint pairs across the whole video
    records = []
    for i in range(len(mids) - 1):
        m1, m2 = int(mids[i]), int(mids[i + 1])
        sim = float(M[m1, m2])

        # A pair “crosses” if any real boundary lies strictly between m1 and m2
        # Use the post-RSA boundary set (without start/end sentinels)
        crosses = np.any((idx > m1) & (idx <= m2))

        records.append({
            "pair_index": i,
            "mid1": m1,
            "mid2": m2,
            "similarity": sim,
            "crosses": bool(crosses)
        })

    if not records:
        return None, None

    df_pairs = pd.DataFrame(records)

    # 7) Summary: mean within vs across over pairs
    within_mean = df_pairs.loc[~df_pairs["crosses"], "similarity"].mean()
    across_mean = df_pairs.loc[df_pairs["crosses"],  "similarity"].mean()
    summary = {
        "within_mean": within_mean,
        "across_mean": across_mean,
        "n_pairs": int(len(df_pairs))
    }

    # Optional debug print to verify counts
    print(f"     Boundaries after RSA: {len(valid_bounds)} | Events: {len(starts)} | Midpoints: {len(mids)} | Pairs: {len(df_pairs)}")

    return df_pairs, summary

def load_rsa_csv(path):
    df = pd.read_csv(path, header=0)
    if df.shape[0] == df.shape[1] - 1 and df.columns[0] == 'Unnamed: 0':
        df = df.drop(columns=df.columns[0])
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.shape[0] != df.shape[1]:
        df = df.iloc[:, 1:]
    M = df.to_numpy(dtype=float)
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"RSA CSV not square: {path} has shape {M.shape}")
    return M

# ------------------ Main ------------------
all_boot_rows, all_middle_rows = [], []
all_control_rows, all_fake_rows = [], []

pca_dirs = sorted(glob.glob(os.path.join(PCA_RSA_ROOT, "Mean_PCA_*")))

for pca_dir in pca_dirs:
    pca_name = os.path.basename(pca_dir)
    print(f"\n=== Processing {pca_name} ===")

    out_sub_boot = os.path.join(BOOTSTRAP_DIR, pca_name)
    out_sub_mid = os.path.join(MIDDLEPOINT_DIR, pca_name)
    out_sub_ctrl = os.path.join(CONTROL_DIR, pca_name)
    out_sub_fake = os.path.join(FAKEBOUNDARY_DIR, pca_name)
    for d in [out_sub_boot, out_sub_mid, out_sub_ctrl, out_sub_fake]:
        os.makedirs(os.path.join(d, "Figures"), exist_ok=True)

    rsa_files = sorted(glob.glob(os.path.join(pca_dir, "*_PCA_timecourse_RSA.csv")))
    per_video_boot, per_video_mid, per_video_ctrl, per_video_fake = [], [], [], []

    for path in rsa_files:
        base = os.path.basename(path).replace("_PCA_timecourse_RSA.csv", "")
        print(f"  -> {base}")
        M = load_rsa_csv(path)
        n_time = M.shape[0]
        step_sec = step_seconds_for_video(base)
        boundaries_sec = load_boundaries_for_video(base)
        if boundaries_sec is None:
            print("     ! No boundaries found. Skipping video.")
            continue
        idx = seconds_to_indices(boundaries_sec, n_time, step_sec, base)
        starts, ends = np.concatenate(([0], idx[:-1])), idx
        event_rows_boot, event_rows_mid, event_rows_ctrl, event_rows_fake = [], [], [], []

        for e_idx, (start, end) in enumerate(zip(starts, ends), start=1):
            within_mean, n_pairs = upper_triangle_mean(M[start:end, start:end], min_lag=EXCLUDE_DIAGONAL)

            if RUN_BOOTSTRAP:
                right_block = M[start:end, end:n_time]
                left_block = M[0:start, start:end]
                across_vals = np.concatenate([left_block.flatten(), right_block.flatten()]) if COMBINE_LEFT_RIGHT else right_block.flatten()
                across_vals = across_vals[~np.isnan(across_vals)]
                if across_vals.size > 0 and n_pairs > 0 and not np.isnan(within_mean):
                    boot = bootstrap_across(across_vals, n_pairs, BOOTSTRAPS)
                    across_mean = np.mean(boot)
                    z = (within_mean - np.mean(boot)) / np.std(boot)
                    p = 1 - percentileofscore(boot, within_mean) / 100.0
                else:
                    across_mean, z, p = np.nan, np.nan, np.nan
                event_rows_boot.append({
                    "PCA": pca_name, "video": base, "event_index": e_idx,
                    "start_idx": start, "end_idx": end,
                    "within_mean": within_mean, "across_mean": across_mean,
                    "z": z, "p": p, "n_pairs": n_pairs
                })

            if RUN_MIDDLEPOINT:
                mp = compute_middle_point_values(M, start, end, n_time, SHIFT_RADIUS, MIDPOINT_FRAC, SEG_LEN)
                if mp: event_rows_mid.append({"PCA": pca_name, "video": base, "event_index": e_idx, **mp})

            if RUN_CONTROL:
                next_start = int(starts[e_idx]) if e_idx < len(starts) else None
                ctrl = compute_control_values(M, start, end, next_start, n_time)
                if ctrl: event_rows_ctrl.append({"PCA": pca_name, "video": base, "event_index": e_idx, **ctrl})

        # --- save per-video bootstrap/middle/control ---
        if event_rows_boot:
            dfb = pd.DataFrame(event_rows_boot)
            dfb.to_csv(os.path.join(out_sub_boot, f"{base}_bootstrap.csv"), index=False)
            per_video_boot.append(dfb)
            all_boot_rows.extend(dfb.to_dict("records"))
            diffs = (dfb["within_mean"] - dfb["across_mean"]).dropna()
            if not diffs.empty:
                plt.hist(diffs, bins=30, edgecolor="k")
                plt.title(f"{pca_name} | {base} | Bootstrap")
                plt.xlabel("Within − across similarity"); plt.ylabel("Count")
                plt.tight_layout()
                plt.savefig(os.path.join(out_sub_boot, "Figures", f"{base}_bootstrap_hist.png")); plt.close()

        if event_rows_mid:
            dfm = pd.DataFrame(event_rows_mid)
            dfm.to_csv(os.path.join(out_sub_mid, f"{base}_middlepoint.csv"), index=False)
            per_video_mid.append(dfm)
            all_middle_rows.extend(dfm.to_dict("records"))

        if event_rows_ctrl:
            dfc = pd.DataFrame(event_rows_ctrl)
            dfc.to_csv(os.path.join(out_sub_ctrl, f"{base}_control.csv"), index=False)
            per_video_ctrl.append(dfc)
            all_control_rows.extend(dfc.to_dict("records"))

        # --- schematic fake-boundary (whole video once) ---
        if RUN_FAKEBOUNDARY:
            rsa_start_sec = 75 if any(tok in base.lower() for tok in ["lms","c4","summer"]) else 60
            fb_pairs, fb_summary = compute_fake_boundary(
                M, boundaries_sec, step_sec, rsa_start_sec, n_time
            )
            if fb_pairs is not None:
                # Save per-pair data
                out_seq_dir = os.path.join(FAKEBOUNDARY_DIR, pca_name)
                os.makedirs(out_seq_dir, exist_ok=True)
                fb_pairs["PCA"] = pca_name
                fb_pairs["video"] = base
                fb_pairs.to_csv(os.path.join(out_seq_dir, f"{base}_fakeboundary_pairs.csv"), index=False)



                # Save summary
                fb_summary["PCA"] = pca_name
                fb_summary["video"] = base
                per_video_fake.append(pd.DataFrame([fb_summary]))
                all_fake_rows.append(fb_summary)
                event_rows_fake.append(fb_summary)

        if RUN_FAKEBOUNDARY and per_video_fake:
            df_pca_fake = pd.concat(per_video_fake, ignore_index=True)
            df_pca_fake.to_csv(os.path.join(FAKEBOUNDARY_DIR, f"{pca_name}_fakeboundary_summary.csv"), index=False)
            diffs_fake_pca = (df_pca_fake["within_mean"] - df_pca_fake["across_mean"]).dropna()
            if not diffs_fake_pca.empty:
                pca_fig_dir = os.path.join(FAKEBOUNDARY_DIR, pca_name, "Figures")
                os.makedirs(pca_fig_dir, exist_ok=True)
                save_histogram(
                    diffs_fake_pca,
                    os.path.join(pca_fig_dir, f"{pca_name}_fakeboundary_diff_hist_global.png"),
                    f"{pca_name}: Combined Schematic Fake-Boundary Differences"
                )


    


    # --- per-PCA summaries ---
    def save_hist(df, outdir, fig_name, label):
        diffs = (df["within_mean"] - df["across_mean"]).dropna()
        if not diffs.empty:
            plt.hist(diffs, bins=40, edgecolor="k")
            plt.xlabel("Within − across similarity"); plt.ylabel("Count")
            plt.title(f"{pca_name}: {label}")
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, "Figures", fig_name)); plt.close()

    if per_video_boot:
        dfp = pd.concat(per_video_boot, ignore_index=True)
        dfp.to_csv(os.path.join(BOOTSTRAP_DIR, f"{pca_name}_summary.csv"), index=False)
        save_hist(dfp, out_sub_boot, f"{pca_name}_bootstrap_hist_global.png", "Bootstrap differences")

    if per_video_ctrl:
        dfc = pd.concat(per_video_ctrl, ignore_index=True)
        dfc.to_csv(os.path.join(CONTROL_DIR, f"{pca_name}_summary.csv"), index=False)
        diffs = (dfc["within_value"] - dfc["across_value"]).dropna()
        if not diffs.empty:
            plt.hist(diffs, bins=40, edgecolor="k")
            plt.title(f"{pca_name}: Control Fake-Boundary differences")
            plt.xlabel("Within − across similarity"); plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(os.path.join(out_sub_ctrl, "Figures", f"{pca_name}_control_hist_global.png")); plt.close()

    if per_video_fake:
        dff = pd.concat(per_video_fake, ignore_index=True)
        dff.to_csv(os.path.join(FAKEBOUNDARY_DIR, f"{pca_name}_summary.csv"), index=False)
        save_hist(dff, out_sub_fake, f"{pca_name}_fakeboundary_hist_global.png", "Sequential Fake-Boundary differences")

# --- global summaries ---
def global_hist(df, outdir, name, label):
    diffs = (df["within_mean"] - df["across_mean"]).dropna()
    if not diffs.empty:
        plt.hist(diffs, bins=40, edgecolor="k")
        plt.xlabel("Within − across similarity"); plt.ylabel("Count")
        plt.title(label); plt.tight_layout()
        plt.savefig(os.path.join(outdir, "Figures", f"ALL_{name}_hist.png")); plt.close()
# --- Sequential fake-boundary per-pair global histogram ---
per_pair_globs = glob.glob(os.path.join(FAKEBOUNDARY_DIR, "Mean_PCA_*", "*_fakeboundary_pairs.csv"))
if per_pair_globs:
    df_pairs_all = pd.concat([pd.read_csv(g) for g in per_pair_globs], ignore_index=True)
    if "similarity" in df_pairs_all.columns and "crosses" in df_pairs_all.columns:
        within_vals = df_pairs_all.loc[~df_pairs_all["crosses"], "similarity"].dropna()
        across_vals = df_pairs_all.loc[df_pairs_all["crosses"], "similarity"].dropna()
        diffs_pb = within_vals.mean() - across_vals.mean()
        plt.figure()
        plt.hist(within_vals, bins=40, alpha=0.6, label="Within", edgecolor="k")
        plt.hist(across_vals, bins=40, alpha=0.6, label="Across", edgecolor="k")
        plt.xlabel("Similarity")
        plt.ylabel("Count")
        plt.legend()
        plt.title("Sequential Fake-Boundary Pairwise Similarity (All PCAs)")
        plt.tight_layout()
        plt.savefig(os.path.join(FAKEBOUNDARY_DIR, "Figures", "ALL_fakeboundary_pair_hist_global.png"))
        plt.close()
        print(f"  ✅ Global sequential fake-boundary histogram saved (mean diff = {diffs_pb:.3f})")


if all_boot_rows:
    df_all = pd.DataFrame(all_boot_rows)
    df_all.to_csv(os.path.join(BOOTSTRAP_DIR, "ALL_summary.csv"), index=False)
    global_hist(df_all, BOOTSTRAP_DIR, "bootstrap", "Bootstrap (All PCAs)")

if all_fake_rows:
    df_allf = pd.DataFrame(all_fake_rows)
    df_allf.to_csv(os.path.join(FAKEBOUNDARY_DIR, "ALL_summary.csv"), index=False)
    global_hist(df_allf, FAKEBOUNDARY_DIR, "fakeboundary", "Sequential Fake-Boundary (All PCAs)")

print("\n✅ Finished bootstrap, middle-point, control, and sequential fake-boundary analyses.")
