"""
Unit, Physics, Security, and API Integration Tests for SynthFlowGen.
All API tests run inside isolated temporary directories to avoid workspace pollution.
"""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from engine.deck_builder import (
    compute_builder_grid,
    generate_well_pattern,
    parse_deck_simulation_params,
)
from engine.deck_io import DeckParser
from engine.geostats import GeostatisticalEngine
from engine.petrophysics import PetrophysicsEngine
from engine.proxy_flow import ReservoirProxySimulator
from engine.validator import ReservoirValidator
from generator import SyntheticDataGenerator


class TestDeckIO(unittest.TestCase):
    def test_load_base_model_and_schedule_wells(self):
        base_path = Path("data/baseline_deck/HEAD_OF_MODEL_1.DATA")
        self.assertTrue(base_path.is_file())
        model = DeckParser.load_reservoir_model(base_path)
        self.assertEqual(model["dimens"], (15, 15, 6))
        for prop in ["PORO", "PERMX", "PERMY", "PERMZ", "NTG"]:
            self.assertIn(prop, model["properties"])
            self.assertEqual(model["properties"][prop].shape, (6, 15, 15))

        parsed = parse_deck_simulation_params(base_path)
        self.assertEqual(parsed["dimens"], (15, 15, 6))
        self.assertAlmostEqual(parsed["oil_density"], 719.0, delta=1.0)
        self.assertGreaterEqual(len(parsed["wells"]), 10)
        well_names = {w["name"] for w in parsed["wells"]}
        self.assertIn("G1", well_names)
        self.assertIn("D1", well_names)

    def test_deck_parser_hardening_and_inline_fallback(self):
        with self.assertRaises(ValueError):
            DeckParser._append_token_values("99999999*0.2", [], max_values=100)
        with self.assertRaises(ValueError):
            DeckParser._append_token_values("50*0.2", [0.1] * 60, max_values=100)
        with self.assertRaises(ValueError):
            DeckParser._append_token_values("1*FOO", [], max_values=100)
        with self.assertRaises(ValueError):
            DeckParser.resolve_include_path("data/baseline_deck", "../../etc/passwd")

        deck_txt = Path("data/baseline_deck/HEAD_OF_MODEL_1.DATA").read_text(encoding="utf-8")
        self.assertIn("\nMETRIC\n", deck_txt.replace("\r\n", "\n"))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "INLINE.DATA"
            p.write_text(
                "RUNSPEC\nDIMENS\n 3 2 1 /\nGRID\nPORO\n 6*0.21 /\nPERMX\n 6*120.0 /\nEND\n",
                encoding="utf-8",
            )
            loaded = DeckParser.load_reservoir_model(p)
            self.assertEqual(loaded["dimens"], (3, 2, 1))
            self.assertIn("PORO", loaded["properties"])
            self.assertEqual(loaded["properties"]["PORO"].shape, (1, 2, 3))


class TestGeostatistics(unittest.TestCase):
    def test_grf_shape_and_variogram_models(self):
        shape = (6, 15, 15)
        for vtype in ("exponential", "gaussian", "spherical"):
            field = GeostatisticalEngine.generate_gaussian_random_field_3d(
                shape, rx=3.0, ry=3.0, rz=2.0, variogram_type=vtype, seed=123
            )
            self.assertEqual(field.shape, shape)
            self.assertAlmostEqual(float(field.mean()), 0.0, places=5)
            self.assertAlmostEqual(float(field.std()), 1.0, places=3)

    def test_vertical_correlation_and_single_layer_variogram(self):
        shape = (6, 15, 15)
        field_correlated = GeostatisticalEngine.generate_gaussian_random_field_3d(
            shape, rx=3.0, ry=3.0, rz=3.0, seed=42
        )
        _, gamma_z = GeostatisticalEngine.compute_experimental_variogram(field_correlated, "z")
        self.assertLess(gamma_z[0], 0.60)

        single = np.random.default_rng(1).normal(0.2, 0.03, size=(1, 10, 10))
        lags_z, gz = GeostatisticalEngine.compute_experimental_variogram(single, "z")
        self.assertEqual(len(lags_z), 0)
        self.assertEqual(len(gz), 0)

        long_1d = np.linspace(0.1, 0.3, 200).reshape((1, 1, 200))
        lags_x, _ = GeostatisticalEngine.compute_experimental_variogram(long_1d, "x")
        self.assertLessEqual(len(lags_x), 30)


class TestPetrophysics(unittest.TestCase):
    def test_cosimulation_correlation(self):
        poro = np.random.default_rng(42).uniform(0.10, 0.28, size=(6, 15, 15))
        props = PetrophysicsEngine.cosimulate_properties(poro, corr_factor=0.92, aniso_z=0.25, seed=999)
        corr = np.corrcoef(poro.flatten(), np.log10(props["PERMX"].flatten()))[0, 1]
        self.assertGreater(corr, 0.80)
        ratio_z = np.mean(props["PERMZ"] / props["PERMX"])
        self.assertAlmostEqual(ratio_z, 0.25, delta=0.08)


class TestProxyFlow(unittest.TestCase):
    def test_simulation_runs_and_handles_edge_cases(self):
        sim = ReservoirProxySimulator(dimens=(15, 15, 6), initial_pressure=35.0)
        poro = np.full((6, 15, 15), 0.18)
        perm = np.full((6, 15, 15), 100.0)
        wells = generate_well_pattern(15, 15, 6, pattern="five_spot", initial_pressure=35.0)
        prod_bhps = [w["bhp"] for w in wells if w["type"] == "PROD"]
        inj_bhps = [w["bhp"] for w in wells if w["type"] == "INJ"]
        self.assertLess(max(prod_bhps), min(inj_bhps))

        # Inverted k1 > k2 perforation safeguard (no NaN WBHP)
        wells[0]["k1"], wells[0]["k2"] = 4, 1
        res = sim.simulate(poro, perm, perm * 0.8, perm * 0.2, timesteps_days=[30.0, 60.0], wells=wells)
        self.assertEqual(len(res["field"]["FOPR"]), 2)
        self.assertGreater(res["field"]["FOPR"][0], 0.0)
        self.assertTrue(np.isfinite(res["wells"][wells[0]["name"]]["WBHP"]).all())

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


class TestValidator(unittest.TestCase):
    def test_validation_pass_warn_fail_and_nan_safety(self):
        poro_g = GeostatisticalEngine.generate_gaussian_random_field_3d((6, 15, 15), rx=4.0, ry=4.0, rz=2.5, seed=7)
        poro = np.clip(0.18 + 0.03 * poro_g, 0.05, 0.35)
        props_pass = PetrophysicsEngine.cosimulate_properties(poro, corr_factor=0.90, aniso_z=0.20, seed=11)
        report_pass = ReservoirValidator.validate_property_set(props_pass)
        self.assertEqual(report_pass["status"], "PASS")
        self.assertGreaterEqual(report_pass["score"], 85)

        # Uniform field must warn cleanly with finite petro_corr_r (never NaN)
        props_uniform = {
            "PORO": np.full((6, 15, 15), 0.18),
            "PERMX": np.full((6, 15, 15), 100.0),
            "PERMY": np.full((6, 15, 15), 80.0),
            "PERMZ": np.full((6, 15, 15), 20.0),
            "NTG": np.full((6, 15, 15), 0.85),
        }
        report_warn = ReservoirValidator.validate_property_set(props_uniform)
        self.assertEqual(report_warn["status"], "WARN")
        self.assertEqual(report_warn["metrics"]["petro_corr_r"], 0.0)
        json.dumps(report_warn, allow_nan=False)

        # Out-of-bounds porosity -> FAIL
        props_fail = dict(props_uniform, PORO=np.full((6, 15, 15), 0.85))
        self.assertEqual(ReservoirValidator.validate_property_set(props_fail)["status"], "FAIL")


class TestEndToEndPhysicsAndAPI(unittest.TestCase):
    def test_petrophysics_exact_correlation_control(self):
        poro = GeostatisticalEngine.generate_gaussian_random_field_3d((6, 15, 15), rx=4.0, ry=4.0, rz=2.5, seed=7)
        poro = np.clip(0.18 + 0.04 * poro, 0.05, 0.35)
        props = PetrophysicsEngine.cosimulate_properties(poro, corr_factor=0.90, aniso_z=0.20, seed=11)
        r = np.corrcoef(poro.flatten(), np.log10(props["PERMX"].flatten()))[0, 1]
        self.assertGreater(r, 0.85)
        self.assertLess(r, 0.95)

    def test_builder_and_deck_ex1_generation(self):
        g = compute_builder_grid(1000.0, 1000.0, 4.0, 100.0, "single")
        self.assertEqual((g["nx"], g["ny"], g["nz"]), (10, 10, 1))
        g_cm = compute_builder_grid(1000.0, 1000.0, 2.0, 100.0, "0.2")
        self.assertEqual((g_cm["nx"], g_cm["ny"], g_cm["nz"]), (10, 10, 10))

        gen = SyntheticDataGenerator()
        with tempfile.TemporaryDirectory() as tmp_builder:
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
                output_dir=tmp_builder,
                run_simulation=True,
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["models"][0]["qc"]["metrics"]["variogram"]["vertical_continuity"], "SINGLE_LAYER")

            data_file = Path(tmp_builder) / "SYNTH_001" / "SYNTH_001.DATA"
            deck_txt = data_file.read_text(encoding="utf-8")
            self.assertIn("PVDO.INC", deck_txt)
            self.assertNotIn("PVTO.INC", deck_txt)

            sched_txt = (Path(tmp_builder) / "SYNTH_001" / "LIBRARY_OF_MODULS" / "SCHEDULE.SCH").read_text(encoding="utf-8")
            self.assertIn("'G1'", sched_txt)

            parsed = parse_deck_simulation_params(data_file)
            self.assertEqual(parsed["dimens"], (10, 10, 1))
            self.assertAlmostEqual(parsed["oil_density"], 860.0, delta=1.0)
            self.assertAlmostEqual(parsed["initial_pressure"], 220.0, delta=1.0)
            self.assertEqual(len(parsed["wells"]), 6)

        with tempfile.TemporaryDirectory() as tmp_deck:
            res_ex1 = gen.generate_ensemble(mode="deck", n_models=2, output_dir=tmp_deck, run_simulation=True)
            self.assertTrue(res_ex1["success"])
            self.assertEqual(res_ex1["n_generated"], 2)
            # Ensure EX1 realized PORO differs from baseline
            base_poro = gen.base_model["properties"]["PORO"]
            _, synth_arr = DeckParser.parse_include_array(
                Path(tmp_deck) / "SYNTH_001" / "LIBRARY_OF_MODULS" / "EX1_PORO.inc",
                expected_size=1350,
            )
            self.assertFalse(np.allclose(base_poro.flatten(), synth_arr))

    def test_isolated_fastapi_endpoints_upload_and_generate(self):
        from fastapi.testclient import TestClient
        import web.app as webapp

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "output"
            tmp_up = tmp_out / "_uploads"
            with patch.object(webapp, "OUTPUT_DIR", tmp_out), \
                 patch.object(webapp, "UPLOADS_DIR", tmp_up), \
                 patch.object(webapp, "GENERATE_COOLDOWN_SEC", 0.0):
                webapp._rate_limit_last.clear()
                with TestClient(webapp.app) as client:
                    # 1. Docs hidden & root HTML/assets served cleanly
                    self.assertEqual(client.get("/docs").status_code, 404)
                    self.assertEqual(client.get("/redoc").status_code, 404)
                    self.assertEqual(client.get("/openapi.json").status_code, 404)
                    root_resp = client.get("/")
                    self.assertEqual(root_resp.status_code, 200)
                    self.assertIn("SynthFlowGen", root_resp.text)
                    self.assertEqual(client.get("/vendor/fonts/pt-serif.css").status_code, 200)

                    # 2. Health, security headers & system info
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.headers.get("x-content-type-options"), "nosniff")
                    self.assertEqual(h.headers.get("x-frame-options"), "DENY")
                    sys_json = client.get("/api/system").json()
                    self.assertEqual(sys_json["app_name"], "SynthFlowGen")
                    self.assertNotIn("opm_flow", sys_json)
                    self.assertEqual(sys_json["solver"]["engine"], "proxy")

                    # 3. Initial seeded demo endpoints
                    ens_list = client.get("/api/ensembles").json()
                    self.assertGreater(len(ens_list), 0)
                    eid = ens_list[0]["ensemble_id"]
                    self.assertEqual(client.get(f"/api/ensemble-details?ensemble_id={eid}").status_code, 200)
                    self.assertEqual(client.get(f"/api/model-slice?ensemble_id={eid}&model_id=SYNTH_001&property_name=PORO&layer_k=1").status_code, 200)
                    self.assertEqual(client.get(f"/api/model-3d?ensemble_id={eid}&model_id=SYNTH_001&property_name=PORO").status_code, 200)
                    self.assertEqual(client.get(f"/api/qc-diagnostic?ensemble_id={eid}&model_id=SYNTH_001").status_code, 200)
                    self.assertEqual(client.get(f"/api/flow-curves?ensemble_id={eid}&model_id=SYNTH_001").status_code, 200)
                    flist = client.get(f"/api/file-list?ensemble_id={eid}&model_id=SYNTH_001").json()
                    self.assertGreater(len(flist), 5)
                    self.assertEqual(client.get(f"/api/export-zip?ensemble_id={eid}&model_id=SYNTH_001").status_code, 200)

                    # 4. Path traversal & extension guards
                    for bad in ["..", ".", "../etc", "a/b", "C:/Windows"]:
                        self.assertEqual(client.get(f"/api/ensemble-details?ensemble_id={bad}").status_code, 400)
                        self.assertEqual(client.get(f"/api/file-content?ensemble_id={bad}&model_id=SYNTH_001&rel_path=x.inc").status_code, 400)
                    self.assertEqual(
                        client.get(f"/api/file-content?ensemble_id={eid}&model_id=SYNTH_001&rel_path=dataset_ml_features_targets.npz").status_code,
                        403,
                    )

                    # 5. Grid budget & validation bounds
                    self.assertEqual(
                        client.post(
                            "/api/generate",
                            json={"mode": "builder", "domain_x_m": 2000.0, "domain_y_m": 2000.0, "domain_z_m": 15.0, "dxy_m": 25.0, "dz_mode": "0.1"},
                        ).status_code,
                        400,
                    )
                    self.assertEqual(client.post("/api/generate", json={"n_models": 999}).status_code, 422)
                    self.assertEqual(client.post("/api/generate", json={"sim_engine": "opm"}).status_code, 422)

                    # 6. Upload security checks: Zip-Slip, NTFS colon, oversized DIMENS
                    slip_buf = io.BytesIO()
                    with zipfile.ZipFile(slip_buf, "w") as zf:
                        zf.writestr("../../evil.DATA", "DIMENS\n 4 4 1 /\n")
                    self.assertEqual(
                        client.post("/api/upload-model", files={"file": ("evil.zip", slip_buf.getvalue(), "application/zip")}).status_code,
                        400,
                    )

                    webapp._rate_limit_last.clear()
                    big_buf = io.BytesIO()
                    with zipfile.ZipFile(big_buf, "w") as zf:
                        zf.writestr("BIG.DATA", "RUNSPEC\nDIMENS\n 200 200 20 /\nEND\n")
                    self.assertEqual(
                        client.post("/api/upload-model", files={"file": ("big.zip", big_buf.getvalue(), "application/zip")}).status_code,
                        400,
                    )

                    # 7. Valid ZIP upload (.txt inline/include) -> generate deck ensemble -> check files
                    webapp._rate_limit_last.clear()
                    good_buf = io.BytesIO()
                    with zipfile.ZipFile(good_buf, "w") as zf:
                        zf.writestr(
                            "CUSTOM.DATA",
                            "RUNSPEC\nDIMENS\n 5 5 2 /\nGRID\nDX\n 50*50.0 /\nDY\n 50*50.0 /\nDZ\n 50*2.0 /\n"
                            "INCLUDE\n 'poro.txt' /\nPERMX\n 50*140.0 /\nEND\n",
                        )
                        zf.writestr("poro.txt", "PORO\n 50*0.22 /\n")
                    up_resp = client.post("/api/upload-model", files={"file": ("custom.zip", good_buf.getvalue(), "application/zip")})
                    self.assertEqual(up_resp.status_code, 200)
                    uid = up_resp.json()["upload_id"]

                    gen_resp = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "upload", "upload_id": uid, "n_models": 2},
                    )
                    self.assertEqual(gen_resp.status_code, 200)
                    new_eid = gen_resp.json()["ensemble_id"]
                    st = client.get("/api/generation-status").json()
                    self.assertFalse(st["is_running"])
                    self.assertTrue(st["last_result"]["success"])
                    self.assertEqual(client.get(f"/api/model-slice?ensemble_id={new_eid}&model_id=SYNTH_001&property_name=PERMX&layer_k=1").status_code, 200)

    def test_run_py_env_port_validation(self):
        import run as app_run

        with patch.dict(os.environ, {"PORT": "8123"}):
            self.assertEqual(app_run._parse_env_port(), 8123)
        with patch.dict(os.environ, {"PORT": "99999"}):
            with self.assertRaises(SystemExit):
                app_run._parse_env_port()


if __name__ == "__main__":
    unittest.main()
