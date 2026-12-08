"""
Unit and Integration Tests for OPM-Synth Studio.
"""

import unittest
from pathlib import Path
import numpy as np

from engine.deck_io import DeckParser
from engine.geostats import GeostatisticalEngine
from engine.petrophysics import PetrophysicsEngine
from engine.proxy_flow import ReservoirProxySimulator
from engine.validator import ReservoirValidator
from generator import SyntheticDataGenerator


class TestDeckIO(unittest.TestCase):
    def test_load_base_model(self):
        primary = Path("data/baseline_deck/HEAD_OF_MODEL_1.DATA")
        fallback = Path("Материалы для работы/HEAD_OF_MODEL_1.DATA")
        base_path = primary if primary.is_file() else fallback
        self.assertTrue(base_path.is_file())
        model = DeckParser.load_reservoir_model(base_path)
        self.assertEqual(model["dimens"], (15, 15, 6))
        for prop in ["PORO", "PERMX", "PERMY", "PERMZ", "NTG"]:
            self.assertIn(prop, model["properties"])
            self.assertEqual(model["properties"][prop].shape, (6, 15, 15))


class TestGeostatistics(unittest.TestCase):
    def test_grf_shape_and_standardization(self):
        shape = (6, 15, 15)
        field = GeostatisticalEngine.generate_gaussian_random_field_3d(shape, rx=3.0, ry=3.0, rz=2.0, seed=123)
        self.assertEqual(field.shape, shape)
        self.assertAlmostEqual(float(field.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(field.std()), 1.0, places=3)

    def test_vertical_correlation_preservation(self):
        shape = (6, 15, 15)
        # With vertical correlation rz=3.0
        field_correlated = GeostatisticalEngine.generate_gaussian_random_field_3d(shape, rx=3.0, ry=3.0, rz=3.0, seed=42)
        lags, gamma_z = GeostatisticalEngine.compute_experimental_variogram(field_correlated, "z")
        # With rz=3.0, lag 1 semi-variance should be well below total variance (~1.0)
        self.assertLess(gamma_z[0], 0.60)


class TestPetrophysics(unittest.TestCase):
    def test_cosimulation_correlation(self):
        poro = np.random.uniform(0.10, 0.28, size=(6, 15, 15))
        props = PetrophysicsEngine.cosimulate_properties(poro, corr_factor=0.92, aniso_z=0.25, seed=999)
        kx = props["PERMX"]
        corr = np.corrcoef(poro.flatten(), np.log10(kx.flatten()))[0, 1]
        self.assertGreater(corr, 0.80)
        # Check anisotropy
        ratio_z = np.mean(props["PERMZ"] / props["PERMX"])
        self.assertAlmostEqual(ratio_z, 0.25, delta=0.08)


class TestProxyFlow(unittest.TestCase):
    def test_simulation_runs(self):
        sim = ReservoirProxySimulator(dimens=(15, 15, 6))
        poro = np.full((6, 15, 15), 0.18)
        perm = np.full((6, 15, 15), 100.0)
        res = sim.simulate(poro, perm, perm * 0.8, perm * 0.2, timesteps_days=[30.0, 60.0])
        self.assertIn("field", res)
        self.assertEqual(len(res["field"]["FOPR"]), 2)
        self.assertGreater(res["field"]["FOPR"][0], 0.0)


class TestValidator(unittest.TestCase):
    def test_validation_pass(self):
        poro = np.full((6, 15, 15), 0.18)
        perm = np.full((6, 15, 15), 100.0)
        props = {
            "PORO": poro,
            "PERMX": perm,
            "PERMY": perm * 0.7,
            "PERMZ": perm * 0.2,
            "NTG": np.full((6, 15, 15), 0.85)
        }
        report = ReservoirValidator.validate_property_set(props)
        self.assertEqual(report["status"], "PASS")
        self.assertGreaterEqual(report["score"], 80)


class TestEndToEndPhysicsAndAPI(unittest.TestCase):
    def test_petrophysics_exact_correlation_control(self):
        poro = GeostatisticalEngine.generate_gaussian_random_field_3d((6, 15, 15), rx=4.0, ry=4.0, rz=2.5, seed=7)
        poro = np.clip(0.18 + 0.04 * poro, 0.05, 0.35)
        props = PetrophysicsEngine.cosimulate_properties(poro, corr_factor=0.90, aniso_z=0.20, seed=11)
        r = np.corrcoef(poro.flatten(), np.log10(props["PERMX"].flatten()))[0, 1]
        self.assertGreater(r, 0.85)
        self.assertLess(r, 0.95)

    def test_proxy_flow_distinct_and_physical_water_cut(self):
        sim = ReservoirProxySimulator(dimens=(15, 15, 6))
        p1 = np.full((6, 15, 15), 0.16)
        k1 = np.full((6, 15, 15), 40.0)
        p2 = np.full((6, 15, 15), 0.24)
        k2 = np.full((6, 15, 15), 140.0)
        r1 = sim.simulate(p1, k1, k1 * 0.7, k1 * 0.2)
        r2 = sim.simulate(p2, k2, k2 * 0.7, k2 * 0.2)
        self.assertEqual(r1["field"]["FWCT"][0], 0.0)
        self.assertGreater(r1["field"]["FWCT"][-1], r1["field"]["FWCT"][0])
        self.assertFalse(np.allclose(r1["field"]["FOPR"], r2["field"]["FOPR"]))

    def test_fastapi_endpoints(self):
        from fastapi.testclient import TestClient
        from web.app import app

        with TestClient(app) as client:
            # 1. Docs hidden by default
            self.assertEqual(client.get("/docs").status_code, 404)
            self.assertEqual(client.get("/redoc").status_code, 404)
            self.assertEqual(client.get("/openapi.json").status_code, 404)

            # 2. Health, security headers, and safe system info
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(h.headers.get("x-frame-options"), "DENY")
            self.assertEqual(client.get("/favicon.ico").status_code, 204)

            sys_resp = client.get("/api/system")
            self.assertEqual(sys_resp.status_code, 200)
            sys_json = sys_resp.json()
            self.assertTrue(sys_json["base_model"]["loaded"])
            self.assertNotIn("path", sys_json["opm_flow"])

            # 3. No host path leakage in ensembles list
            ens_list = client.get("/api/ensembles").json()
            self.assertGreater(len(ens_list), 0)
            for item in ens_list:
                self.assertNotIn("path", item)

            # 4. Path traversal & identifier validation across all read endpoints
            bad_ids = ["..", ".", "../etc", "a/b", "C:/Windows"]
            for bad in bad_ids:
                self.assertEqual(client.get(f"/api/ensemble-details?ensemble_id={bad}").status_code, 400)
                self.assertEqual(client.get(f"/api/model-slice?ensemble_id={bad}&model_id=SYNTH_001").status_code, 400)
                self.assertEqual(client.get(f"/api/model-3d?ensemble_id={bad}&model_id=SYNTH_001").status_code, 400)
                self.assertEqual(client.get(f"/api/flow-curves?ensemble_id={bad}&model_id=SYNTH_001").status_code, 400)
                self.assertEqual(client.get(f"/api/qc-diagnostic?ensemble_id={bad}&model_id=SYNTH_001").status_code, 400)
                self.assertEqual(client.get(f"/api/file-list?ensemble_id={bad}&model_id=SYNTH_001").status_code, 400)
                self.assertEqual(client.get(f"/api/file-content?ensemble_id={bad}&model_id=SYNTH_001&rel_path=x.inc").status_code, 400)
                self.assertEqual(client.get(f"/api/export-zip?ensemble_id={bad}").status_code, 400)
                self.assertEqual(client.get(f"/api/download-single-file?ensemble_id={bad}&model_id=SYNTH_001&rel_path=x.inc").status_code, 400)

            # Reject binary/disallowed extensions on file preview & download
            eid = ens_list[0]["id"]
            self.assertEqual(
                client.get(f"/api/file-content?ensemble_id={eid}&model_id=SYNTH_001&rel_path=dataset_ml_features_targets.npz").status_code,
                403
            )
            self.assertEqual(
                client.get(f"/api/download-single-file?ensemble_id={eid}&model_id=SYNTH_001&rel_path=dataset_ml_features_targets.npz").status_code,
                403
            )

            # 5. Request validation bounds
            self.assertEqual(client.post("/api/generate", json={"n_models": 999}).status_code, 422)
            self.assertEqual(client.post("/api/generate", json={"sim_engine": "evil"}).status_code, 422)
            self.assertEqual(client.post("/api/generate", json={"variogram_type": "bad"}).status_code, 422)
            self.assertEqual(client.post("/api/generate", json={"base_seed": -5}).status_code, 422)

    def test_deck_parser_and_runner_hardening(self):
        from engine.opm_runner import OpmFlowRunner

        with self.assertRaises(ValueError):
            DeckParser._append_token_values("99999999*0.2", [])
        with self.assertRaises(ValueError):
            DeckParser.resolve_include_path("data/baseline_deck", "../../etc/passwd")
        with self.assertRaises(ValueError):
            OpmFlowRunner._to_wsl_path(Path("//unc-server/share/passwd"))

        # Ensure METRIC is pure ASCII
        deck_txt = Path("data/baseline_deck/HEAD_OF_MODEL_1.DATA").read_text(encoding="utf-8")
        self.assertIn("\nMETRIC\n", deck_txt.replace("\r\n", "\n"))

    def test_builder_single_layer_and_well_patterns(self):
        import tempfile
        from engine.deck_builder import compute_builder_grid, generate_well_pattern, parse_deck_simulation_params

        g = compute_builder_grid(1000.0, 1000.0, 4.0, 100.0, "single")
        self.assertEqual((g["nx"], g["ny"], g["nz"]), (10, 10, 1))
        self.assertEqual(g["total_cells"], 100)

        g_cm = compute_builder_grid(1000.0, 1000.0, 2.0, 100.0, "0.2")
        self.assertEqual((g_cm["nx"], g_cm["ny"], g_cm["nz"]), (10, 10, 10))

        for pat in ("five_spot", "inverted_five_spot", "line_drive", "peripheral"):
            wells = generate_well_pattern(10, 10, 1, pattern=pat, initial_pressure=200.0)
            self.assertGreaterEqual(len(wells), 4)
            self.assertTrue(any(w["type"] == "INJ" for w in wells))
            self.assertTrue(any(w["type"] == "PROD" for w in wells))

        with tempfile.TemporaryDirectory() as tmpdir:
            gen = SyntheticDataGenerator()
            res = gen.generate_ensemble(
                mode="builder",
                domain_x_m=1000.0,
                domain_y_m=1000.0,
                domain_z_m=10.0,
                dxy_m=100.0,
                dz_mode="single",
                oil_viscosity=3.5,
                oil_density=860.0,
                initial_pressure=220.0,
                well_pattern="line_drive",
                collector_preset="carbonate",
                n_models=2,
                output_dir=tmpdir,
                run_simulation=True,
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["n_generated"], 2)
            qc = res["models"][0]["qc"]
            self.assertEqual(qc["metrics"]["variogram"]["vertical_continuity"], "SINGLE_LAYER")

            data_file = Path(tmpdir) / "SYNTH_001" / "SYNTH_001.DATA"
            parsed = parse_deck_simulation_params(data_file)
            self.assertEqual(parsed["dimens"], (10, 10, 1))
            self.assertAlmostEqual(parsed["oil_density"], 860.0, delta=1.0)
            self.assertAlmostEqual(parsed["initial_pressure"], 220.0, delta=1.0)
            self.assertEqual(len(parsed["wells"]), 6)

    def test_zip_upload_security_and_builder_api(self):
        import io
        import zipfile
        from fastapi.testclient import TestClient
        from web.app import app

        with TestClient(app) as client:
            # 1. Cell limit guard on builder generate
            r_big = client.post(
                "/api/generate",
                json={
                    "mode": "builder",
                    "domain_x_m": 2000.0,
                    "domain_y_m": 2000.0,
                    "domain_z_m": 15.0,
                    "dxy_m": 25.0,
                    "dz_mode": "0.1",
                    "n_models": 1,
                },
            )
            self.assertEqual(r_big.status_code, 400)

            # 2. Zip-Slip rejection on upload
            slip_buf = io.BytesIO()
            with zipfile.ZipFile(slip_buf, "w") as zf:
                zf.writestr("../../evil.DATA", "DIMENS\n 4 4 1 /\n")
            slip_buf.seek(0)
            r_slip = client.post(
                "/api/upload-model",
                files={"file": ("evil.zip", slip_buf.getvalue(), "application/zip")},
            )
            self.assertEqual(r_slip.status_code, 400)

            # 3. Valid custom ZIP upload
            good_buf = io.BytesIO()
            with zipfile.ZipFile(good_buf, "w") as zf:
                zf.writestr(
                    "TEST.DATA",
                    "RUNSPEC\nDIMENS\n 5 5 2 /\nGRID\nDX\n 50*50.0 /\nDY\n 50*50.0 /\nDZ\n 50*2.0 /\n"
                    "INCLUDE\n 'PORO.INC' /\nINCLUDE\n 'PERMX.INC' /\nEND\n",
                )
                zf.writestr("PORO.INC", "PORO\n 50*0.22 /\n")
                zf.writestr("PERMX.INC", "PERMX\n 50*150.0 /\n")
            good_buf.seek(0)

            import time
            time.sleep(2.1)
            r_up = client.post(
                "/api/upload-model",
                files={"file": ("custom_model.zip", good_buf.getvalue(), "application/zip")},
            )
            self.assertEqual(r_up.status_code, 200)
            up_meta = r_up.json()
            self.assertEqual(up_meta["dimens"], [5, 5, 2])
            self.assertIn("upload_id", up_meta)


if __name__ == "__main__":
    unittest.main()
