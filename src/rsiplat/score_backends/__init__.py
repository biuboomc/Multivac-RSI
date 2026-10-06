"""ScoreBackend plugin slots (fixtures / thin shells). Not Host production defaults."""

from rsiplat.score_backends.ai4ai_formal import Ai4aiFormalBackend
from rsiplat.score_backends.ai4ai_dpo import Ai4aiDpoBackend, Ai4aiDpoSourceScorer
from rsiplat.score_backends.fake import FakeScoreBackend
from rsiplat.score_backends.harbor_fixture import HarborFixtureBackend
from rsiplat.score_backends.lm_eval_fixture import LmEvalFixtureBackend
from rsiplat.score_backends.opencompass_stub import OpenCompassStubBackend
from rsiplat.score_backends.rsibench_gpqa_heval import RsibenchGpqaHevalBackend
from rsiplat.score_backends.posttrain_aime import PostTrainAimeBackend
from rsiplat.score_backends.command import CommandScoreBackend
from rsiplat.score_backends.godel_solver import GodelSolverBackend, GodelSourceScorer

__all__ = [
    "Ai4aiFormalBackend",
    "Ai4aiDpoBackend",
    "Ai4aiDpoSourceScorer",
    "FakeScoreBackend",
    "HarborFixtureBackend",
    "LmEvalFixtureBackend",
    "OpenCompassStubBackend",
    "RsibenchGpqaHevalBackend",
    "PostTrainAimeBackend",
    "CommandScoreBackend",
    "GodelSolverBackend",
    "GodelSourceScorer",
]
