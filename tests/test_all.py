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
from engine.upscaling import ReservoirUpscaler, suggest_upscale_factors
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
                collector_preset="channel",
                n_models=2,
                output_dir=tmp_builder,
                run_simulation=True,
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["models"][0]["qc"]["metrics"]["variogram"]["vertical_continuity"], "SINGLE_LAYER")

            data_file = Path(tmp_builder) / "SYNTH_001" / "SYNTH_001.DATA"
            deck_txt = data_file.read_text(encoding="utf-8")
            self.assertIn("PROPS/PVDO.INC", deck_txt)
            self.assertIn("PROPS/SWOF.INC", deck_txt)
            self.assertIn("SOLUTION/EQUIL.INC", deck_txt)
            self.assertNotIn("PVTO.INC", deck_txt)

            sched_txt = (Path(tmp_builder) / "SYNTH_001" / "SCHEDULE" / "SCHEDULE.SCH").read_text(encoding="utf-8")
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
                 patch.object(webapp, "GENERATE_COOLDOWN_SEC", 0.0), \
                 patch.object(webapp, "UPSCALE_COOLDOWN_SEC", 0.0):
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
                    builtin_ids = {d["id"]: d for d in sys_json["builtin_decks"]}
                    self.assertIn("ex1", builtin_ids)
                    self.assertIn("spe9", builtin_ids)
                    self.assertIn("spe10_model1", builtin_ids)
                    self.assertTrue(builtin_ids["spe9"]["available"])
                    self.assertTrue(builtin_ids["spe10_model1"]["available"])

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

                    # 8. Built-in SPE9 generation via API (must keep data/benchmarks/spe9 intact)
                    spe9_gen = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "spe9", "n_models": 1},
                    )
                    self.assertEqual(spe9_gen.status_code, 200)
                    spe9_st = client.get("/api/generation-status").json()
                    self.assertFalse(spe9_st["is_running"])
                    self.assertTrue(spe9_st["last_result"]["success"])
                    self.assertTrue(Path("data/benchmarks/spe9/SPE9.DATA").is_file())

                    # 9. Upscale existing model across methods + export upscaled ZIP
                    for m_name in ("cardwell_parsons", "flow_based", "geometric"):
                        up_m = client.post(
                            "/api/upscale-model",
                            json={
                                "ensemble_id": eid,
                                "model_id": "SYNTH_001",
                                "fx": 2,
                                "fy": 2,
                                "fz": 1,
                                "method": m_name,
                                "property_name": "PERMX",
                                "layer_k": 1,
                                "compare_flow": True,
                            },
                        )
                        self.assertEqual(up_m.status_code, 200)
                        um_json = up_m.json()
                        self.assertEqual(um_json["method"], m_name)
                        self.assertLess(um_json["metrics"]["pv_rel_error_pct"], 1e-4)
                        self.assertIsNotNone(um_json["flow_comparison"])
                        self.assertGreaterEqual(um_json["flow_comparison"]["fwct_mae_pct"], 0.0)
                        self.assertLessEqual(um_json["flow_comparison"]["fwct_mae_pct"], 100.0)
                        json.dumps(um_json, allow_nan=False)

                    self.assertEqual(
                        client.post(
                            "/api/upscale-model",
                            json={"ensemble_id": eid, "model_id": "SYNTH_001", "fx": 1, "fy": 1, "fz": 1, "method": "flow_based"},
                        ).status_code,
                        400,
                    )
                    self.assertEqual(
                        client.get(
                            f"/api/export-upscaled-zip?ensemble_id={eid}&model_id=SYNTH_001&fx=1&fy=1&fz=1&method=flow_based"
                        ).status_code,
                        400,
                    )

                    up_zip = client.get(
                        f"/api/export-upscaled-zip?ensemble_id={eid}&model_id=SYNTH_001&fx=2&fy=2&fz=1&method=flow_based"
                    )
                    self.assertEqual(up_zip.status_code, 200)
                    with zipfile.ZipFile(io.BytesIO(up_zip.content)) as zf:
                        names = zf.namelist()
                        self.assertTrue(any(n.endswith("_UPSCALED.DATA") for n in names))
                        self.assertTrue(any(n.endswith("_PORO.inc") for n in names))

                    # 10. Large ZIP workflow (25,000 cells): upload -> block generate -> upscale -> generate
                    webapp._rate_limit_last.clear()
                    large_buf = io.BytesIO()
                    with zipfile.ZipFile(large_buf, "w") as zf:
                        zf.writestr(
                            "LARGE.DATA",
                            "RUNSPEC\nDIMENS\n 25 25 40 /\nMETRIC\nGRID\n"
                            "DX\n 25000*50.0 /\nDY\n 25000*50.0 /\nDZ\n 25000*2.0 /\n"
                            "PORO\n 25000*0.21 /\nPERMX\n 25000*120.0 /\nEND\n",
                        )
                    lup_resp = client.post(
                        "/api/upload-model",
                        files={"file": ("large.zip", large_buf.getvalue(), "application/zip")},
                    )
                    self.assertEqual(lup_resp.status_code, 200)
                    lup_json = lup_resp.json()
                    self.assertTrue(lup_json["requires_upscaling"])
                    self.assertEqual(lup_json["dimens"], [25, 25, 40])
                    large_uid = lup_json["upload_id"]

                    blocked = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "upload", "upload_id": large_uid, "n_models": 1},
                    )
                    self.assertEqual(blocked.status_code, 400)

                    coarsened = client.post(
                        "/api/upscale-upload",
                        json={
                            "upload_id": large_uid,
                            "fx": 2,
                            "fy": 2,
                            "fz": 2,
                            "method": "cardwell_parsons",
                        },
                    )
                    self.assertEqual(coarsened.status_code, 200)
                    c_json = coarsened.json()
                    self.assertFalse(c_json["requires_upscaling"])
                    self.assertEqual(c_json["dimens"], [13, 13, 20])

                    gen_up = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "upload", "upload_id": c_json["upload_id"], "n_models": 1},
                    )
                    self.assertEqual(gen_up.status_code, 200)
                    st_up = client.get("/api/generation-status").json()
                    self.assertFalse(st_up["is_running"])
                    self.assertTrue(st_up["last_result"]["success"])

    def test_tnavigator_buckley_leverett_multi_well_and_gravity(self):
        buckley_deck = """RUNSPEC
TITLE
  BUCKLEY LEVERETT
DIMENS
  100 3 1 /
OIL
WATER
METRIC
GRID
DX
  20 98*10 20 20 98*10 20 20 98*10 20 /
DY
  300*166.3 /
DZ
  300*10 /
TOPS
  300*2000 /
PORO
  300*0.2 /
PERMX
  300*300 /
PROPS
PVDO
  70 1.172 5
  170 1.171999 5 /
GRAVITY
  35 1.0096 0.75 /
SOLUTION
EQUIL
  2005 200 2160 0 2260 0 /
SCHEDULE
WELSPECS
  'WU1_1' 'PROD' 100 3 1* 'OIL' /
/
COMPDAT
  'WU1_1' 100 3 1 1 'OPEN' 1* 1* 0.16 /
/
WCONPROD
  'WU1_1' 'OPEN' 'BHP' 1* 1* 1* 1* 1* 150 /
/
WELSPECS
  'WU1_2' 'PROD' 100 2 1* 'OIL' /
/
COMPDAT
  'WU1_2' 100 2 1 1 'OPEN' 1* 1* 0.16 /
/
WCONPROD
  'WU1_2' 'OPEN' 'BHP' 1* 1* 1* 1* 1* 150 /
/
WELSPECS
  'WU1_3' 'PROD' 100 1 1* 'OIL' /
/
COMPDAT
  'WU1_3' 100 1 1 1 'OPEN' 1* 1* 0.16 /
/
WCONPROD
  'WU1_3' 'OPEN' 'BHP' 1* 1* 1* 1* 1* 150 /
/
WELSPECS
  'INJ_1' 'INJ' 1 3 1* 'WATER' /
/
COMPDAT
  'INJ_1' 1 3 1 1 'OPEN' 1* 1* 0.16 /
/
WCONINJE
  'INJ_1' WATER OPEN RESV 1* 333 /
/
WELSPECS
  'INJ_2' 'INJ' 1 2 1* 'WATER' /
/
COMPDAT
  'INJ_2' 1 2 1 1 'OPEN' 1* 1* 0.16 /
/
WCONINJE
  'INJ_2' WATER OPEN RESV 1* 333 /
/
WELSPECS
  'INJ_3' 'INJ' 1 1 1* 'WATER' /
/
COMPDAT
  'INJ_3' 1 1 1 1 'OPEN' 1* 1* 0.16 /
/
WCONINJE
  'INJ_3' WATER OPEN RESV 1* 333 /
/
END
"""
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            deck_path = src_dir / "BUCKLEY.DATA"
            deck_path.write_text(buckley_deck, encoding="utf-8")

            loaded = DeckParser.load_reservoir_model(deck_path)
            self.assertEqual(loaded["dimens"], (100, 3, 1))
            self.assertEqual(loaded["properties"]["PORO"].shape, (1, 3, 100))
            self.assertAlmostEqual(float(loaded["properties"]["PERMX"].mean()), 300.0, places=3)

            parsed = parse_deck_simulation_params(deck_path)
            self.assertAlmostEqual(parsed["dx"], 10.2, places=3)
            self.assertAlmostEqual(parsed["dy"], 166.3, places=3)
            self.assertAlmostEqual(parsed["dz"], 10.0, places=3)
            self.assertAlmostEqual(parsed["oil_density"], 849.85, delta=1.0)
            self.assertAlmostEqual(parsed["oil_viscosity"], 5.0, places=3)
            self.assertAlmostEqual(parsed["initial_pressure"], 200.0, places=3)
            self.assertEqual(len(parsed["wells"]), 6)
            self.assertEqual(sum(1 for w in parsed["wells"] if w["type"] == "PROD"), 3)
            self.assertEqual(sum(1 for w in parsed["wells"] if w["type"] == "INJ"), 3)

            gen = SyntheticDataGenerator(deck_path)
            out_dir = Path(tmp) / "out"
            res = gen.generate_ensemble(mode="deck", n_models=2, output_dir=out_dir, run_simulation=True)
            self.assertTrue(res["success"])
            _, synth_poro = DeckParser.parse_include_array(
                out_dir / "SYNTH_001" / "GRID" / "SYNTH_001_PORO.inc",
                expected_size=300,
            )
            self.assertGreater(float(np.std(synth_poro)), 0.003)
            self.assertLess(float(np.std(synth_poro)), 0.06)
            _, synth_permx = DeckParser.parse_include_array(
                out_dir / "SYNTH_001" / "GRID" / "SYNTH_001_PERMX.inc",
                expected_size=300,
            )
            self.assertGreater(float(np.mean(synth_permx)), 100.0)
            self.assertLess(float(np.mean(synth_permx)), 600.0)
            self.assertTrue(res["models"][0]["simulation"]["completed"])
            with np.load(res["npz_dataset"]) as npz:
                self.assertTrue(np.isfinite(npz["fopr"]).all())
                self.assertEqual(npz["fopr"].shape[0], 2)

    def test_tnavigator_equals_copy_dxv_and_comma_wells(self):
        horiz_deck = """RUNSPEC
TITLE
  HORIZONTAL WELL MODEL
DIMENS
  20 9 9 /
OIL
WATER
GAS
METRIC
GRID
DXV
  20*30 /
DYV
  90 35 12 6 3 6 12 35 90 /
DZ
  1620*5 /
TOPS
  1620*2000 /
EQUALS
  'PORO'   0.25 /
  'PERMX'  100 /
  'PERMZ'  5    1 20 1 9 1 5 /
  'PERMZ'  25   1 20 1 9 6 9 /
/
COPY
  'PERMX' 'PERMY' /
/
EDIT
PROPS
GRAVITY
  35.0 1.0096 0.75 /
SOLUTION
EQUIL
  2045 300 2040 0 2020 0 /
SCHEDULE
WELSPECS
  'prod    ','G       ',  6,  1,2008,'OIL' /
/
COMPDAT
  'prod    ', 6, 5, 5, 5, 'OPEN', 1*, 1*, 0.1 /
  'prod    ', 7, 5, 5, 5, 'OPEN', 1*, 1*, 0.1 /
/
WCONPROD
  'prod    ','OPEN', 'BHP' 1* 1* 1* 1* 1* 150.0 /
/
END
"""
        from fastapi.testclient import TestClient
        import web.app as webapp

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            deck_path = src_dir / "HORIZ.DATA"
            deck_path.write_text(horiz_deck, encoding="utf-8")

            loaded = DeckParser.load_reservoir_model(deck_path)
            self.assertEqual(loaded["dimens"], (20, 9, 9))
            self.assertAlmostEqual(float(loaded["properties"]["PORO"].mean()), 0.25, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMX"].mean()), 100.0, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMY"].mean()), 100.0, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMZ"][0, 0, 0]), 5.0, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMZ"][8, 0, 0]), 25.0, places=6)

            parsed = parse_deck_simulation_params(deck_path)
            self.assertAlmostEqual(parsed["dx"], 30.0, places=3)
            self.assertAlmostEqual(parsed["dy"], 289.0 / 9.0, places=3)
            self.assertAlmostEqual(parsed["dz"], 5.0, places=3)
            self.assertAlmostEqual(parsed["oil_density"], 849.85, delta=1.0)
            self.assertEqual(len(parsed["wells"]), 1)
            self.assertEqual(parsed["wells"][0]["name"], "prod")
            self.assertEqual(parsed["wells"][0]["type"], "PROD")
            self.assertAlmostEqual(parsed["wells"][0]["bhp"], 150.0, places=3)
            self.assertEqual((parsed["wells"][0]["k1"], parsed["wells"][0]["k2"]), (4, 4))

            # Generated deck must insert unmapped INCLUDE before EDIT (inside GRID section)
            gen = SyntheticDataGenerator(deck_path)
            out_dir = Path(tmp) / "out_horiz"
            res = gen.generate_ensemble(mode="deck", n_models=1, output_dir=out_dir, run_simulation=True)
            self.assertTrue(res["success"])
            out_data = (out_dir / "SYNTH_001" / "SYNTH_001.DATA").read_text(encoding="utf-8")
            self.assertIn("GRID/SYNTH_001_PORO.inc", out_data)
            self.assertLess(out_data.index("SYNTH_001_PORO.inc"), out_data.index("\nEDIT\n"))

            # Verify upload endpoint handles EQUALS + COPY + GRAVITY + DXV ZIP cleanly
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                zf.writestr("HORIZ.DATA", horiz_deck)
            tmp_out = Path(tmp) / "web_out"
            tmp_up = tmp_out / "_uploads"
            with patch.object(webapp, "OUTPUT_DIR", tmp_out), \
                 patch.object(webapp, "UPLOADS_DIR", tmp_up), \
                 patch.object(webapp, "GENERATE_COOLDOWN_SEC", 0.0), \
                 patch.object(webapp, "UPSCALE_COOLDOWN_SEC", 0.0):
                webapp._rate_limit_last.clear()
                with TestClient(webapp.app) as client:
                    resp = client.post(
                        "/api/upload-model",
                        files={"file": ("horiz.zip", zip_buf.getvalue(), "application/zip")},
                    )
                    self.assertEqual(resp.status_code, 200)
                    up_json = resp.json()
                    self.assertEqual(up_json["dimens"], [20, 9, 9])
                    self.assertEqual(up_json["n_wells"], 1)
                    self.assertAlmostEqual(up_json["fluid"]["oil_density"], 849.85, delta=1.0)

    def test_opm_data_spe9_and_spe10_field_units_copy_multiply(self):
        spe9_path = Path("data/benchmarks/spe9/SPE9.DATA")
        spe10_path = Path("data/benchmarks/spe10_model1/SPE10_MODEL1.DATA")
        self.assertTrue(spe9_path.is_file())
        self.assertTrue(spe10_path.is_file())

        # SPE9: unquoted COPY + MULTIPLY + FIELD units
        spe9_loaded = DeckParser.load_reservoir_model(spe9_path)
        self.assertEqual(spe9_loaded["dimens"], (24, 25, 15))
        for prop in ("PORO", "PERMX", "PERMY", "PERMZ"):
            self.assertIn(prop, spe9_loaded["properties"])
            self.assertEqual(spe9_loaded["properties"][prop].shape, (15, 25, 24))
        self.assertTrue(np.allclose(spe9_loaded["properties"]["PERMY"], spe9_loaded["properties"]["PERMX"]))
        self.assertTrue(np.allclose(spe9_loaded["properties"]["PERMZ"], 0.01 * spe9_loaded["properties"]["PERMX"]))

        spe9_sim = parse_deck_simulation_params(spe9_path)
        self.assertEqual(spe9_sim["units"], "FIELD")
        self.assertTrue(spe9_sim["has_gas"])
        self.assertAlmostEqual(spe9_sim["dx"], 91.44, delta=0.1)
        self.assertAlmostEqual(spe9_sim["dy"], 91.44, delta=0.1)
        self.assertAlmostEqual(spe9_sim["dz"], 7.295, delta=0.15)
        self.assertAlmostEqual(spe9_sim["oil_density"], 720.83, delta=2.0)
        self.assertAlmostEqual(spe9_sim["initial_pressure"], 248.21, delta=1.5)
        self.assertEqual(len(spe9_sim["wells"]), 26)
        produ_wells = [w for w in spe9_sim["wells"] if w["name"].startswith("PRODU")]
        self.assertGreater(len(produ_wells), 10)
        self.assertAlmostEqual(produ_wells[0]["bhp"], 68.95, delta=0.2)

        # SPE10 Model 1: 100x1x20 FIELD deck
        spe10_loaded = DeckParser.load_reservoir_model(spe10_path)
        self.assertEqual(spe10_loaded["dimens"], (100, 1, 20))
        self.assertIn("PORO", spe10_loaded["properties"])
        self.assertIn("PERMX", spe10_loaded["properties"])

        spe10_sim = parse_deck_simulation_params(spe10_path)
        self.assertEqual(spe10_sim["units"], "FIELD")
        self.assertAlmostEqual(spe10_sim["dx"], 7.62, delta=0.05)
        self.assertAlmostEqual(spe10_sim["dz"], 0.762, delta=0.05)
        self.assertAlmostEqual(spe10_sim["initial_pressure"], 6.895, delta=0.2)
        self.assertEqual(len(spe10_sim["wells"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out9 = Path(tmp) / "out_spe9"
            res9 = SyntheticDataGenerator(spe9_path).generate_ensemble(
                mode="deck", n_models=1, output_dir=out9, run_simulation=True
            )
            self.assertTrue(res9["success"])
            self.assertEqual(res9["models"][0]["qc"]["status"], "PASS")
            self.assertGreater(res9["models"][0]["qc"]["metrics"]["petro_corr_r"], 0.70)
            self.assertTrue((out9 / "SYNTH_001" / "SYNTH_001.DATA").is_file())
            with np.load(res9["npz_dataset"]) as npz9:
                self.assertTrue(np.isfinite(npz9["fopr"]).all())

            out10 = Path(tmp) / "out_spe10"
            res10 = SyntheticDataGenerator(spe10_path).generate_ensemble(
                mode="deck", n_models=1, output_dir=out10, run_simulation=True
            )
            self.assertTrue(res10["success"])
            self.assertTrue((out10 / "SYNTH_001" / "SYNTH_001.DATA").is_file())
            with np.load(res10["npz_dataset"]) as npz10:
                self.assertTrue(np.isfinite(npz10["fopr"]).all())

    def test_adversarial_parser_and_deck_edge_cases(self):
        from engine.deck_builder import _expand_numeric_array, _parse_finite_float

        self.assertIsNone(_parse_finite_float("NaN"))
        self.assertIsNone(_parse_finite_float("inf"))
        self.assertAlmostEqual(_parse_finite_float("1.5D+2"), 150.0, places=6)
        self.assertEqual(_expand_numeric_array(["10.0", "NaN", "inf", "20.0"]), [10.0, 20.0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid_dir = root / "grid"
            grid_dir.mkdir()
            (grid_dir / "nested_poro.inc").write_text("PORO\n 16*0.24 /\n", encoding="utf-8")
            (grid_dir / "perm.inc").write_text(
                "INCLUDE\n 'grid/nested_poro.inc' /\n"
                "PERMX\n 16*100.0 /\n"
                "COPY\n PERMX PERMY /\n/\n"
                "BOX\n 1 2 1 2 1 1 /\n"
                "EQUALS\n PERMY 250.0 /\n/\n"
                "ENDBOX\n"
                "MULTIPLY\n PERMZ 0.2 /\n/\n",
                encoding="utf-8",
            )
            # Duplicate INCLUDE 50x + unquoted INCLUDE path + slash inside comments + unquoted well names
            dup_includes = "\n".join(["INCLUDE\n grid/perm.inc /"] * 50)
            master_txt = (
                "RUNSPEC\nDIMENS\n 4 2 2 /\nMETRIC\n"
                "GRID\n"
                "-- Comment with / and PERMX\n"
                "DX\n 16*50.0 /\nDY\n 16*50.0 /\nDZ\n 16*5.0 /\n"
                + dup_includes + "\n"
                "SOLUTION\nEQUIL\n 2000 220 /\n"
                "SCHEDULE\n"
                "WELSPECS\n"
                " INJ1 G 1 1 2000 WATER /\n"
                " PROD1 G 4 2 2000 OIL /\n"
                "/\n"
                "COMPDAT\n"
                " INJ1 1 1 1 2 OPEN 1* 1* 0.1 /\n"
                " PROD1 4 2 1 2 OPEN 1* 1* 0.1 /\n"
                "/\n"
                "WCONINJE\n"
                " INJ1 WATER OPEN BHP 1* 1* 260.0 /\n"
                "/\n"
                "WCONHIST\n"
                " PROD1 OPEN ORAT 50.0 /\n"
                "/\n"
                "WCONPROD\n"
                " PROD1 OPEN BHP 1* 1* 1* 1* 1* 140.0 /\n"
                "/\n"
                "END\n"
            )
            deck_path = root / "TEST_EDGE.DATA"
            deck_path.write_text(master_txt, encoding="utf-8")

            loaded = DeckParser.load_reservoir_model(deck_path)
            self.assertEqual(loaded["dimens"], (4, 2, 2))
            self.assertAlmostEqual(float(loaded["properties"]["PORO"].mean()), 0.24, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMX"].mean()), 100.0, places=6)
            # Box 1..2, 1..2, 1..1 overridden to 250.0 while layer k=1 stays 100.0
            self.assertAlmostEqual(float(loaded["properties"]["PERMY"][0, 0, 0]), 250.0, places=6)
            self.assertAlmostEqual(float(loaded["properties"]["PERMY"][1, 0, 0]), 100.0, places=6)

            sim_params = parse_deck_simulation_params(deck_path)
            by_name = {w["name"]: w for w in sim_params["wells"]}
            self.assertEqual(by_name["INJ1"]["type"], "INJ")
            self.assertAlmostEqual(by_name["INJ1"]["bhp"], 260.0, places=3)
            self.assertEqual(by_name["PROD1"]["type"], "PROD")
            self.assertAlmostEqual(by_name["PROD1"]["bhp"], 140.0, places=3)

            out_edge = root / "out_edge"
            gen_res = SyntheticDataGenerator(deck_path).generate_ensemble(
                mode="deck", n_models=1, output_dir=out_edge, run_simulation=True
            )
            self.assertTrue(gen_res["success"])
            out_data = (out_edge / "SYNTH_001" / "SYNTH_001.DATA").read_text(encoding="utf-8")
            self.assertIn("-- Comment with / and PERMX", out_data)
            self.assertIn("GRID/SYNTH_001_PERMX.inc", out_data)
            self.assertLess(out_data.index("SYNTH_001_PERMX.inc"), out_data.index("SOLUTION"))
            poro_inc_out = out_edge / "SYNTH_001" / "grid" / "nested_poro.inc"
            self.assertTrue(poro_inc_out.is_file())
            _, realized_poro = DeckParser.parse_include_array(poro_inc_out, expected_size=16)
            self.assertFalse(np.allclose(realized_poro, 0.24))

    def test_run_py_env_port_validation(self):
        import run as app_run

        with patch.dict(os.environ, {"PORT": "8123"}):
            self.assertEqual(app_run._parse_env_port(), 8123)
        with patch.dict(os.environ, {"PORT": "99999"}):
            with self.assertRaises(SystemExit):
                app_run._parse_env_port()


class TestUpscaling(unittest.TestCase):
    def test_layered_analytical_and_flow_based_bounds(self):
        # 2-layer system along Z: top layer 10 mD, bottom layer 1000 mD
        perm = np.zeros((2, 4, 4), dtype=np.float64)
        perm[0, :, :] = 10.0
        perm[1, :, :] = 1000.0
        poro = np.full((2, 4, 4), 0.20, dtype=np.float64)
        props = {"PORO": poro, "PERMX": perm, "PERMY": perm, "PERMZ": perm}

        k_harm = ReservoirUpscaler._upscale_block_k(perm, 2, "harmonic", 50.0, 50.0, 5.0)
        k_arith = ReservoirUpscaler._upscale_block_k(perm, 2, "arithmetic", 50.0, 50.0, 5.0)
        k_cp_x = ReservoirUpscaler._upscale_block_k(perm, 2, "cardwell_parsons", 50.0, 50.0, 5.0)
        k_fb_x = ReservoirUpscaler._upscale_block_k(perm, 2, "flow_based", 50.0, 50.0, 5.0)
        k_cp_z = ReservoirUpscaler._upscale_block_k(perm, 0, "cardwell_parsons", 50.0, 50.0, 5.0)
        k_fb_z = ReservoirUpscaler._upscale_block_k(perm, 0, "flow_based", 50.0, 50.0, 5.0)

        # Parallel to bedding -> exact arithmetic mean (505.0); perpendicular -> exact harmonic mean (~19.802)
        self.assertAlmostEqual(k_arith, 505.0, places=3)
        self.assertAlmostEqual(k_harm, 2.0 / (0.1 + 0.001), places=3)
        self.assertAlmostEqual(k_cp_x, 505.0, places=3)
        self.assertAlmostEqual(k_fb_x, 505.0, places=2)
        self.assertAlmostEqual(k_cp_z, k_harm, places=3)
        self.assertAlmostEqual(k_fb_z, k_harm, places=2)

        # Heterogeneous 3D block obeys Wiener inequality for all methods
        rng = np.random.default_rng(7)
        het = rng.lognormal(mean=4.0, sigma=1.2, size=(4, 4, 4))
        props_het = {"PORO": rng.uniform(0.1, 0.28, size=(4, 4, 4)), "PERMX": het}
        res_h = ReservoirUpscaler.upscale_properties(props_het, (4, 4, 4), "harmonic")
        res_a = ReservoirUpscaler.upscale_properties(props_het, (4, 4, 4), "arithmetic")
        res_g = ReservoirUpscaler.upscale_properties(props_het, (4, 4, 4), "geometric")
        res_cp = ReservoirUpscaler.upscale_properties(props_het, (4, 4, 4), "cardwell_parsons")
        res_fb = ReservoirUpscaler.upscale_properties(props_het, (4, 4, 4), "flow_based")
        kh = float(res_h["properties"]["PERMX"][0, 0, 0])
        ka = float(res_a["properties"]["PERMX"][0, 0, 0])
        for res_m in (res_g, res_cp, res_fb):
            val = float(res_m["properties"]["PERMX"][0, 0, 0])
            self.assertLessEqual(kh, val)
            self.assertLessEqual(val, ka)

    def test_non_divisible_pv_conservation_and_well_remap(self):
        # SPE9 grid (24, 25, 15) -> (12, 13, 8)
        rng = np.random.default_rng(11)
        nx, ny, nz = 24, 25, 15
        props = {
            "PORO": rng.uniform(0.08, 0.22, size=(nz, ny, nx)),
            "PERMX": rng.lognormal(mean=4.0, sigma=0.8, size=(nz, ny, nx)),
            "PERMY": rng.lognormal(mean=4.0, sigma=0.8, size=(nz, ny, nx)),
            "PERMZ": rng.lognormal(mean=2.0, sigma=0.8, size=(nz, ny, nx)),
            "NTG": rng.uniform(0.6, 1.0, size=(nz, ny, nx)),
        }
        res = ReservoirUpscaler.upscale_properties(props, (2, 2, 2), "cardwell_parsons", (91.44, 91.44, 5.49))
        self.assertEqual(res["coarse_dimens"], (12, 13, 8))
        self.assertLess(res["metrics"]["pv_rel_error_pct"], 1e-6)

        sf = suggest_upscale_factors((46, 112, 22), 20_000)
        cnx = int(np.ceil(46 / sf[0]))
        cny = int(np.ceil(112 / sf[1]))
        cnz = int(np.ceil(22 / sf[2]))
        self.assertLessEqual(cnx * cny * cnz, 20_000)

        wells = [
            {"name": "P_EDGE", "i": 23, "j": 24, "k1": 2, "k2": 14, "type": "PROD", "bhp": 150.0, "zero_based": True},
        ]
        remapped = ReservoirUpscaler.remap_wells(wells, (nx, ny, nz), res["partitions"])
        self.assertEqual((remapped[0]["i"], remapped[0]["j"]), (11, 12))
        self.assertEqual((remapped[0]["k1"], remapped[0]["k2"]), (1, 7))

    def test_adversarial_upscaling_physics_and_limits(self):
        # Full-tensor flow-based upscaling handles anisotropic PERMX/PERMY/PERMZ & NaN/Inf cleanly
        kx = np.full((3, 3, 3), 200.0, dtype=np.float64)
        ky = np.full((3, 3, 3), 50.0, dtype=np.float64)
        kz = np.full((3, 3, 3), 5.0, dtype=np.float64)
        kz[1, :, :] = 0.05  # tight vertical baffle in middle layer
        kx[0, 0, 0] = np.nan
        kx[0, 0, 1] = np.inf
        props = {
            "PORO": np.full((3, 3, 3), 0.20, dtype=np.float64),
            "PERMX": kx,
            "PERMY": ky,
            "PERMZ": kz,
        }
        res = ReservoirUpscaler.upscale_properties(props, (3, 3, 3), "flow_based", (50.0, 50.0, 5.0))
        eff_x = float(res["properties"]["PERMX"][0, 0, 0])
        eff_y = float(res["properties"]["PERMY"][0, 0, 0])
        eff_z = float(res["properties"]["PERMZ"][0, 0, 0])
        self.assertTrue(np.isfinite(eff_x) and np.isfinite(eff_y) and np.isfinite(eff_z))
        self.assertGreater(eff_x, eff_y)
        self.assertLess(eff_z, 1.0)

        # Invalid cell dimensions raise ValueError
        with self.assertRaises(ValueError):
            ReservoirUpscaler.upscale_properties(props, (2, 2, 2), "harmonic", (50.0, 0.0, 5.0))

        # Flow-based coarse block cap (MAX_FLOW_COARSE_CELLS = 4000) raises ValueError
        large_props = {
            "PORO": np.full((10, 62, 62), 0.2, dtype=np.float64),
            "PERMX": np.full((10, 62, 62), 100.0, dtype=np.float64),
        }
        with self.assertRaises(ValueError):
            ReservoirUpscaler.upscale_properties(large_props, (2, 2, 2), "flow_based", (25.0, 25.0, 2.0))
        # Analytical succeeds on the same grid (31 * 31 * 5 = 4805 coarse cells)
        res_geo = ReservoirUpscaler.upscale_properties(large_props, (2, 2, 2), "geometric", (25.0, 25.0, 2.0))
        self.assertEqual(res_geo["coarse_dimens"], (31, 31, 5))

    def test_adversarial_upscale_api_guards_xz_and_ratelimit(self):
        from fastapi.testclient import TestClient
        import web.app as webapp

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "output"
            tmp_up = tmp_out / "_uploads"
            with patch.object(webapp, "OUTPUT_DIR", tmp_out), \
                 patch.object(webapp, "UPLOADS_DIR", tmp_up), \
                 patch.object(webapp, "GENERATE_COOLDOWN_SEC", 0.0), \
                 patch.object(webapp, "UPSCALE_COOLDOWN_SEC", 5.0):
                webapp._rate_limit_last.clear()
                with TestClient(webapp.app) as client:
                    # Invalid IDs blocked across upscale endpoints
                    self.assertEqual(
                        client.post("/api/upscale-model", json={"ensemble_id": "..", "model_id": "SYNTH_001", "fx": 2, "fy": 2, "fz": 1}).status_code,
                        400,
                    )
                    self.assertEqual(
                        client.post("/api/upscale-upload", json={"upload_id": "../bad", "fx": 2, "fy": 2, "fz": 1}).status_code,
                        400,
                    )
                    self.assertEqual(
                        client.get("/api/export-upscaled-zip?ensemble_id=..&model_id=SYNTH_001&fx=2&fy=2&fz=1").status_code,
                        400,
                    )

                    # SPE10 (100x1x20) triggers X-Z slice orientation on model-slice and upscale-model
                    spe10_gen = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "spe10_model1", "n_models": 1},
                    )
                    self.assertEqual(spe10_gen.status_code, 200)
                    spe10_eid = spe10_gen.json()["ensemble_id"]

                    sl = client.get(f"/api/model-slice?ensemble_id={spe10_eid}&model_id=SYNTH_001&property_name=PERMX&layer_k=1")
                    self.assertEqual(sl.status_code, 200)
                    self.assertEqual(sl.json().get("plane"), "xz")

                    webapp._rate_limit_last.clear()
                    up1 = client.post(
                        "/api/upscale-model",
                        json={"ensemble_id": spe10_eid, "model_id": "SYNTH_001", "fx": 5, "fy": 1, "fz": 2, "method": "flow_based"},
                    )
                    self.assertEqual(up1.status_code, 200)
                    self.assertEqual(up1.json().get("plane"), "xz")

                    # Second rapid call triggers 429 rate limit
                    up2 = client.post(
                        "/api/upscale-model",
                        json={"ensemble_id": spe10_eid, "model_id": "SYNTH_001", "fx": 5, "fy": 1, "fz": 2, "method": "harmonic"},
                    )
                    self.assertEqual(up2.status_code, 429)

                    # Tampered upload_meta.json without requires_upscaling must still fail closed on dimens > 20,000
                    fake_uid = "deadbeefdeadbeef"
                    fake_dir = tmp_up / fake_uid
                    fake_dir.mkdir(parents=True, exist_ok=True)
                    (fake_dir / "BIG.DATA").write_text("RUNSPEC\nDIMENS\n 25 25 40 /\nEND\n", encoding="utf-8")
                    (fake_dir / "upload_meta.json").write_text(
                        json.dumps({"upload_id": fake_uid, "master_rel_path": "BIG.DATA", "dimens": [25, 25, 40]}),
                        encoding="utf-8",
                    )
                    gen_blocked = client.post(
                        "/api/generate",
                        json={"mode": "deck", "deck_source": "upload", "upload_id": fake_uid, "n_models": 1},
                    )
                    self.assertEqual(gen_blocked.status_code, 400)


class TestRelpermPetroStructure(unittest.TestCase):
    def test_relperm_corey_let_endpoints_and_swof_monotonicity(self):
        from engine.relperm import build_swof_table, evaluate_relperm, format_swof_inc, normalize_relperm_config

        with self.assertRaises(ValueError):
            normalize_relperm_config({"swc": 0.50, "sor": 0.45})

        for model_name in ("corey", "let"):
            cfg = normalize_relperm_config(
                {
                    "model": model_name,
                    "swc": 0.18,
                    "sor": 0.22,
                    "krw_max": 0.72,
                    "kro_max": 0.95,
                    "lw": 2.4,
                    "ew": 1.3,
                    "tw": 1.8,
                    "lo": 2.2,
                    "eo": 0.9,
                    "to": 2.5,
                }
            )
            krw, kro = evaluate_relperm(np.array([0.18, 0.78, 1.0]), cfg)
            self.assertAlmostEqual(float(krw[0]), 0.0, places=6)
            self.assertAlmostEqual(float(kro[0]), 0.95, places=6)
            self.assertAlmostEqual(float(krw[1]), 0.72, places=6)
            self.assertAlmostEqual(float(kro[1]), 0.0, places=6)
            self.assertAlmostEqual(float(krw[2]), 1.0, places=6)
            self.assertAlmostEqual(float(kro[2]), 0.0, places=6)

            rows = build_swof_table(cfg)
            self.assertEqual(rows[-1][0], 1.0)
            for i in range(1, len(rows)):
                self.assertGreater(rows[i][0], rows[i - 1][0])
                self.assertGreaterEqual(rows[i][1], rows[i - 1][1])
                self.assertLessEqual(rows[i][2], rows[i - 1][2])
                self.assertLessEqual(rows[i][3], rows[i - 1][3])

            swof_txt = format_swof_inc(cfg)
            self.assertIn("SWOF", swof_txt)
            self.assertTrue(swof_txt.strip().endswith("/"))

    def test_petrophysics_laws_and_impes_owc_large_grid(self):
        rng = np.random.default_rng(13)
        poro = np.clip(rng.normal(0.20, 0.03, size=(4, 8, 8)), 0.05, 0.35)
        for law, a, b in (("log10", 6.0, 0.7), ("power", 12000.0, 2.8), ("exp", 1.2, 18.0)):
            res = PetrophysicsEngine.cosimulate_properties(
                poro, corr_factor=0.92, seed=21, perm_law=law, perm_a=a, perm_b=b
            )
            kx = res["PERMX"]
            self.assertTrue(np.isfinite(kx).all())
            self.assertGreater(float(kx.min()), 0.0)
            curve_y = PetrophysicsEngine.evaluate_perm_curve(poro, perm_law=law, perm_a=a, perm_b=b)
            corr = float(np.corrcoef(np.log10(curve_y.ravel()), np.log10(kx.ravel()))[0, 1])
            self.assertGreater(corr, 0.80)

        # LET vs Corey and shallow OWC -> high initial water cut
        p5 = np.full((5, 8, 8), 0.22)
        k5 = np.full((5, 8, 8), 150.0)
        sim_corey = ReservoirProxySimulator(
            dimens=(8, 8, 5), dx=50.0, dy=50.0, dz=4.0,
            relperm_config={"model": "corey", "swc": 0.20, "sor": 0.25, "nw": 2.0, "no": 2.0},
            top_depth=2400.0, owc_depth=2450.0,
        )
        sim_let = ReservoirProxySimulator(
            dimens=(8, 8, 5), dx=50.0, dy=50.0, dz=4.0,
            relperm_config={"model": "let", "swc": 0.20, "sor": 0.25, "lw": 1.2, "ew": 2.5, "tw": 1.5, "lo": 2.5, "eo": 0.7, "to": 1.8},
            top_depth=2400.0, owc_depth=2450.0,
        )
        sim_wet = ReservoirProxySimulator(
            dimens=(8, 8, 5), dx=50.0, dy=50.0, dz=4.0,
            top_depth=2400.0, owc_depth=2408.0,
        )
        wells = generate_well_pattern(8, 8, 5, "five_spot", 250.0)
        r_c = sim_corey.simulate(p5, k5, k5, k5 * 0.2, timesteps_days=[30.0, 90.0, 180.0], wells=wells)
        r_l = sim_let.simulate(p5, k5, k5, k5 * 0.2, timesteps_days=[30.0, 90.0, 180.0], wells=wells)
        r_w = sim_wet.simulate(p5, k5, k5, k5 * 0.2, timesteps_days=[30.0, 90.0], wells=wells)
        self.assertFalse(np.allclose(r_c["field"]["FWCT"], r_l["field"]["FWCT"]))
        self.assertGreater(r_w["field"]["FWCT"][0], 0.15)

        # Large >4000 cell grid solves purely with iterative CG/BiCGSTAB path cleanly
        p_big = np.full((6, 30, 30), 0.20)
        k_big = np.full((6, 30, 30), 120.0)
        sim_big = ReservoirProxySimulator(dimens=(30, 30, 6), dx=40.0, dy=40.0, dz=2.0)
        r_big = sim_big.simulate(p_big, k_big, k_big, k_big * 0.2, timesteps_days=[30.0, 60.0], wells=generate_well_pattern(30, 30, 6, "five_spot", 250.0))
        self.assertTrue(np.isfinite(r_big["field"]["FOPR"]).all())

    def test_structure_sections_and_fastapi_integration(self):
        from fastapi.testclient import TestClient
        import web.app as webapp
        from engine.deck_builder import build_top_surface

        tops = build_top_surface(10, 10, top_depth=2400.0, structure_type="anticline", amplitude_m=24.0)
        self.assertEqual(tops.shape, (10, 10))
        self.assertAlmostEqual(float(tops.max() - tops.min()), 24.0, places=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "output"
            tmp_up = tmp_out / "_uploads"
            with patch.object(webapp, "OUTPUT_DIR", tmp_out), \
                 patch.object(webapp, "UPLOADS_DIR", tmp_up), \
                 patch.object(webapp, "GENERATE_COOLDOWN_SEC", 0.0), \
                 patch.object(webapp, "UPSCALE_COOLDOWN_SEC", 0.0):
                webapp._rate_limit_last.clear()
                with TestClient(webapp.app) as client:
                    bad_rp = client.post("/api/generate", json={"mode": "builder", "swc": 0.45, "sor": 0.45})
                    self.assertEqual(bad_rp.status_code, 400)

                    gen = client.post(
                        "/api/generate",
                        json={
                            "mode": "builder",
                            "domain_x_m": 500.0,
                            "domain_y_m": 500.0,
                            "domain_z_m": 4.0,
                            "dxy_m": 50.0,
                            "dz_mode": "0.4",
                            "top_depth_m": 2400.0,
                            "owc_depth_m": 2418.0,
                            "structure_type": "anticline",
                            "structure_amplitude_m": 20.0,
                            "relperm_model": "let",
                            "swc": 0.20,
                            "sor": 0.22,
                            "let_lw": 2.2,
                            "let_ew": 1.1,
                            "let_tw": 1.9,
                            "perm_law": "power",
                            "perm_a": 14000.0,
                            "perm_b": 2.9,
                            "n_models": 1,
                        },
                    )
                    self.assertEqual(gen.status_code, 200)
                    eid = gen.json()["ensemble_id"]

                    fl = client.get(f"/api/file-list?ensemble_id={eid}&model_id=SYNTH_001").json()
                    rels = {item["rel_path"] for item in fl}
                    self.assertIn("GRID/SYNTH_001_PORO.inc", rels)
                    self.assertIn("GRID/SYNTH_001_TOPS.inc", rels)
                    self.assertIn("PROPS/SWOF.INC", rels)
                    self.assertIn("SOLUTION/EQUIL.INC", rels)
                    self.assertIn("SCHEDULE/SCHEDULE.SCH", rels)
                    self.assertFalse(any(r.startswith("LIBRARY_OF_MODULS/") for r in rels))

                    equil_txt = client.get(
                        f"/api/file-content?ensemble_id={eid}&model_id=SYNTH_001&rel_path=SOLUTION/EQUIL.INC"
                    ).json()["content"]
                    self.assertIn("2418.00", equil_txt)

                    m3d = client.get(f"/api/model-3d?ensemble_id={eid}&model_id=SYNTH_001&property_name=PORO").json()
                    self.assertTrue(m3d["has_structure"])
                    self.assertEqual(m3d["structure"]["owc_depth_m"], 2418.0)
                    self.assertGreater(max(m3d["z_m"]) - min(m3d["z_m"]), 15.0)

                    qc = client.get(f"/api/qc-diagnostic?ensemble_id={eid}&model_id=SYNTH_001").json()
                    self.assertEqual(qc["petro_curve"]["law"], "power")
                    self.assertEqual(qc["relperm"]["model"], "let")


if __name__ == "__main__":
    unittest.main()
