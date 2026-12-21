import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mpqc_measurement.api import run_srdd
from mpqc_measurement.io import load_hamiltonian, save_result
from mpqc_measurement.models import ElectronicIntegrals, HamiltonianData
from mpqc_measurement.pauli import dense_to_pauli, pauli_terms_to_dense
from mpqc_measurement.srdd import load_integrals


class PauliAndIOTests(unittest.TestCase):
    def test_pauli_round_trip(self):
        terms = [("II", -0.2), ("XX", 0.3), ("YI", -0.1), ("IZ", 0.4)]
        matrix = pauli_terms_to_dense(2, terms)
        reconstructed = pauli_terms_to_dense(2, dense_to_pauli(matrix))
        np.testing.assert_allclose(reconstructed, matrix, atol=1.0e-12)

    def test_json_input_and_safe_output(self):
        payload = {
            "schema_version": 1,
            "n_qubits": 2,
            "qubit_order": "q0-most-significant",
            "terms": [
                {"pauli": "II", "coefficient": -0.2},
                {"pauli": "XX", "coefficient": 0.3},
                {"pauli": "IZ", "coefficient": 0.4},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "hamiltonian.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            data = load_hamiltonian(source)
            self.assertEqual(data.matrix.shape, (4, 4))
            with self.assertRaises(TypeError):
                run_srdd(data, 20, output=root / "design")

    def test_pauli_json_version_order_and_coefficients_fail_closed(self):
        valid = {
            "schema_version": 1,
            "n_qubits": 1,
            "qubit_order": "q0-most-significant",
            "terms": [{"pauli": "Z", "coefficient": 1.0}],
        }
        invalid_payloads = []
        for key in ("schema_version", "qubit_order"):
            payload = dict(valid)
            del payload[key]
            invalid_payloads.append(payload)
        wrong_version = dict(valid)
        wrong_version["schema_version"] = 2
        invalid_payloads.append(wrong_version)
        wrong_order = dict(valid)
        wrong_order["qubit_order"] = "q0-least-significant"
        invalid_payloads.append(wrong_order)
        nonfinite = dict(valid)
        nonfinite["terms"] = [{"pauli": "Z", "coefficient": float("nan")}]
        invalid_payloads.append(nonfinite)
        fractional_particle_number = dict(valid)
        fractional_particle_number["particle_number"] = 0.5
        invalid_payloads.append(fractional_particle_number)

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "hamiltonian.json"
            for index, payload in enumerate(invalid_payloads):
                with self.subTest(index=index):
                    source.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_hamiltonian(source)

    def test_electronic_integral_contract_and_particle_consistency(self):
        one = np.asarray([[-1.0, 0.1], [0.1, 0.5]])
        two = np.zeros((2, 2, 2, 2))
        electronic = ElectronicIntegrals(0.0, one, two, 2)
        data = HamiltonianData(np.eye(16), electronic=electronic)
        self.assertEqual(data.particle_number, 2)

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

        with self.assertRaisesRegex(ValueError, "must equal"):
            HamiltonianData(
                np.eye(16),
                particle_number=0,
                electronic=electronic,
            )

    def test_dense_inputs_never_fall_back_to_srdd(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(TypeError):
                run_srdd(np.eye(4), 20, output=temp)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                run_srdd("H4", 1.9, output=temp)

    def test_save_result_refuses_a_nonempty_directory(self):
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
            with self.assertRaisesRegex(ValueError,"load_integrals"):
                load_hamiltonian(source)


if __name__ == "__main__":
    unittest.main()
