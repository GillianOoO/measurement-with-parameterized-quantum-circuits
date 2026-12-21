"""Check electronic inputs, CLI validation and output safety."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mpqc_measurement import ElectronicIntegrals, decompose, load_integrals, run_srdd
from mpqc_measurement.cli import main


class MolecularInputTests(unittest.TestCase):
    def test_electronic_integral_contract_and_particle_consistency(self):
        one = np.asarray([[-1.0, 0.1], [0.1, 0.5]])
        two = np.zeros((2, 2, 2, 2))
        electronic = ElectronicIntegrals(0.0, one, two, 2)
        self.assertIs(load_integrals(electronic, 2), electronic)

        invalid_cases = [
            (0.0, one.astype(np.complex128), two, 2),
            (float("nan"), one, two, 2),
            (0.0, np.asarray([[1.0, 0.2], [0.0, 1.0]]), two, 2),
            (0.0, one, np.full_like(two, np.inf), 2),
            (0.0, one, two, 1),
        ]
        asymmetric_two = two.copy()
        asymmetric_two[0, 1, 0, 0] = 0.2
        invalid_cases.append((0.0, one, asymmetric_two, 2))
        for index, arguments in enumerate(invalid_cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ElectronicIntegrals(*arguments)

        with self.assertRaisesRegex(ValueError, "Inconsistent electron count"):
            load_integrals(electronic, particle_number=0)

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(TypeError):
                run_srdd(np.eye(4), 20, output=temp)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                run_srdd("H4", 1.9, output=temp)

    def test_srdd_refuses_a_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            sentinel = Path(temp) / "keep.txt"
            sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                run_srdd("H4", 500, output=temp)
            self.assertEqual(sentinel.read_text(), "keep")

    def test_electronic_npz_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "electronic.npz"
            np.savez_compressed(
                source,
                constant=0.1,
                one_body=np.asarray([[-1.0, 0.08], [0.08, 0.45]]),
                two_body_chemist=np.zeros((2, 2, 2, 2)),
                n_electrons=2,
            )
            data = load_integrals(source)
            self.assertEqual(data.n_electrons, 2)
            self.assertAlmostEqual(data.constant, 0.1)
            captured = io.StringIO()
            with patch("sys.argv", ["mpqc-measure", "validate", str(source)]), redirect_stdout(captured):
                main()
            self.assertEqual(json.loads(captured.getvalue()), {
                "valid": True, "orbitals": 2, "electrons": 2, "electronic_integrals": True,
            })

    def test_decompose_dispatch(self):
        with patch("mpqc_measurement.api.run_srdd") as run:
            self.assertIs(decompose("H4", "SRDD", 100, output="out"), run.return_value)
            run.assert_called_once_with("H4", 100, output="out")
            with self.assertRaisesRegex(ValueError, "algorithm"):
                decompose("H4", "unsupported", 100, output="out")


if __name__ == "__main__":
    unittest.main()
