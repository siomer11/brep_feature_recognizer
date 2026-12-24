"""Project-relative, pinned inference checkpoints."""
from pathlib import Path

DEFAULT_UNIFIED_CHECKPOINT = Path("outputs/cad_4090_reports/weight_search_18000/best.pt")
DEFAULT_UNIFIED_CHECKPOINT_SHA256 = "721ffceda0984d69249f99180df0ef6721de2875cfa1d09da8cf1248709b1910"
STEP_CHECKPOINT = Path("outputs/step_completion_20261214/step_completion.pt")
STEP_SHA256 = "db9e7db18c44cd9d130a5c8f38905c054df07ae910f086645d1a6f915ac15e02"
FEATURE_CANDIDATE_CHECKPOINT = Path("outputs/feature_candidates_confirm_20261223/selected/candidates.pt")
FEATURE_CANDIDATE_SHA256 = "b59cce79007c61228b8a7e6d06899b92892f3096c55ba3d9eab3f0267c53af09"
PLATE_CHECKPOINT = Path("outputs/vp01_20261223/model/plate_v1.pt")
PLATE_SHA256 = "2f32a353eecca28e790eecf467fd375f22c5061b8b97089f37f7ec135313e26c"
PROFILE_CANDIDATE_CHECKPOINT = Path("outputs/candidate_profile_20261224/selected/profile.pt")
PROFILE_CANDIDATE_SHA256 = "ce3b607eee51423b997a62b9f44073c6842d54a39d7475aab5df426992662e74"
