#!/usr/bin/env python3
import re
import subprocess
from pathlib import Path

# ==========================================================
# USER CONFIG (EDIT THESE)
# ==========================================================
TEMPLATE_FSF = "/mnt/c/Users/Sam/Documents/GitHub/EventSegAnalysis/Analysis/citizenfour/citizenfour/design.fsf"
OUT_FSF_DIR  = "/mnt/c/Users/Sam/Documents/GitHub/EventSegAnalysis/fsl_generated/citizenfour"

START_SUB = 26
END_SUB   = 38  # adjust if citizenfour has more/less

RUN_FEAT = True         # set True to actually run FEAT
SKIP_MISSING = True     # skip subjects with missing NIfTI
# If you only want to run one subject, set e.g. ONLY_SUB = 3, else None
ONLY_SUB = None
# ==========================================================

# Paths that should NOT change across subjects
OUT_BASE = "/mnt/c/Users/Sam/Documents/GitHub/EventSegAnalysis/Analysis/citizenfour/citizenfour"
IN_BASE  = "/mnt/c/Users/Sam/Documents/GitHub/EventSegAnalysis/data/8_movies_fmri/allmovies/citizenfour"

OUTPUTDIR_RE = re.compile(
    r'^\s*(set\s+fmri\(outputdir\)\s+)(["\'])(.*?)\2\s*$',
    re.MULTILINE
)
FEATFILES_RE = re.compile(
    r'^\s*(set\s+feat_files\(1\)\s+)(["\'])(.*?)\2\s*$',
    re.MULTILINE
)

def rewrite_fsf(text: str, sub: int) -> str:
    sub_tag = f"sub-{sub}"
    outdir_path = f"{OUT_BASE}/{sub_tag}"

    # Use the *_MEAN.nii.gz files (no extension in FSF path)
    feat_path_no_ext = (
        f"{IN_BASE}/{sub_tag}/func/"
        f"{sub_tag}_task-citizenfour_bold_blur_censor_cut_MEAN"
    )

    def repl_outdir(m):
        prefix, quote = m.group(1), m.group(2)
        return f"{prefix}{quote}{outdir_path}{quote}"

    def repl_feat(m):
        prefix, quote = m.group(1), m.group(2)
        return f"{prefix}{quote}{feat_path_no_ext}{quote}"

    new_text, _ = OUTPUTDIR_RE.subn(repl_outdir, text, count=1)
    new_text, _ = FEATFILES_RE.subn(repl_feat, new_text, count=1)
    return new_text

def run_feat(fsf_path: Path) -> None:
    subprocess.run(["feat", str(fsf_path)], check=True)

def main():
    template_path = Path(TEMPLATE_FSF)
    if not template_path.exists():
        raise FileNotFoundError(f"fsf not found: {template_path}")

    out_dir = Path(OUT_FSF_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    template_text = template_path.read_text(encoding="utf-8")

    for sub in range(START_SUB, END_SUB + 1):
        if ONLY_SUB is not None and sub != ONLY_SUB:
            continue

        sub_tag = f"sub-{sub}"

        # Check for MEAN input (actual file on disk)
        input_nii = Path(
            f"{IN_BASE}/{sub_tag}/func/"
            f"{sub_tag}_task-citizenfour_bold_blur_censor_cut_MEAN.nii.gz"
        )

        if RUN_FEAT and SKIP_MISSING and not input_nii.exists():
            print(f"Skipping {sub_tag}: missing {input_nii}")
            continue

        fsf_text = rewrite_fsf(template_text, sub)
        fsf_out = out_dir / f"citizenfour_{sub:02d}.fsf"
        fsf_out.write_text(fsf_text, encoding="utf-8")
        print(f"Wrote: {fsf_out}")

        if RUN_FEAT:
            out_feat_dir = Path(f"{OUT_BASE}/{sub_tag}")
            out_feat_dir.mkdir(parents=True, exist_ok=True)

            print(f"Running FEAT for {sub_tag}...")
            run_feat(fsf_out)

if __name__ == "__main__":
    main()

