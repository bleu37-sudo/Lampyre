import os
import subprocess
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@unittest.skipUnless(
    os.environ.get("LAMPYRE_MODEL_SMOKE") == "1" and torch.cuda.is_available(),
    "Test GPU réel : définir LAMPYRE_MODEL_SMOKE=1 (charge les vrais modèles, 10 à 20 min).",
)
class RealModelSmokeTest(unittest.TestCase):
    def test_quick_model_matrix_has_no_failure(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        result = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "check_models.py"), "--quick"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        summary = [line for line in result.stdout.splitlines() if line.startswith(("[ÉCHEC]", "[BILAN]"))]
        self.assertEqual(result.returncode, 0, "\n".join(summary) or result.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
