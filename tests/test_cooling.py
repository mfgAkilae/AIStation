"""Cooling signals, board identification, and telemetry regression tests."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ai_station import cooling, hardware, metrics


def gpu(**overrides):
    card = dict(index=0, name="NVIDIA GeForce RTX 5090", discrete=True, vendor="nvidia",
                fan=0, util=0, power=20, power_limit=575)
    return {**card, **overrides}


class CoolingTests(unittest.TestCase):
    def test_idle_load_gaps_and_fan_restart(self):
        for fan in (0, None):
            state = cooling.CoolingState()
            card = gpu(fan=fan)
            for now in range(20):
                state.update(card, cooling.Sensors(), now)
                self.assertNotIn("cooling", card)
            card.update(util=87, power=270)
            for now in [20, 21, 22, *range(31, 43)]:
                state.update(card, cooling.Sensors(), now)
                self.assertNotIn("cooling", card)
            state.update(card, cooling.Sensors(), 43)
            self.assertEqual(card["cooling"], "inferred")
            self.assertNotIn("flow_lph", card)
            card.update(power=22, util=1)
            state.update(card, cooling.Sensors(), 44)
            self.assertEqual(card["cooling"], "inferred")
            card.update(fan_rpm=400)
            state.update(card, cooling.Sensors(), 45)
            self.assertNotIn("cooling", card)

    def test_loop_is_shared_and_spinning_fan_is_evidence_against_it(self):
        state = cooling.CoolingState()
        card = gpu()
        sensor = cooling.Sensors([("Board Water Sensor", 37.5)])
        state.update(card, sensor, 0)
        self.assertEqual((card["cooling"], card["coolant_temp"]), ("loop", 37.5))
        for now, speed in enumerate([20, 0], 1):
            card.update(fan=speed)
            state.update(card, sensor, now)
            self.assertNotIn("cooling", card)
            self.assertNotIn("coolant_temp", card)
        for excluded in [gpu(discrete=False), gpu(name="RTX 5090 Laptop GPU"), gpu(name="NVIDIA H100 PCIe")]:
            cooling.CoolingState().update(excluded, sensor, 4)
            self.assertNotIn("cooling", excluded)

    def test_gpu_label_precedes_shared_and_never_leaks_to_other_card(self):
        sensors = cooling.Sensors([("GPU [#0]: RTX 5090 Water", 33)], [("GPU #0 Flow", 0)])
        card = gpu(fan=15)
        other = gpu(name="RTX 3080 Ti", index=1)
        mon = hardware.GpuMonitor()
        with mock.patch.object(cooling, "read_sensors", return_value=sensors):
            mon._update_cooling([card, other])
        self.assertEqual((card["cooling"], card["coolant_temp"], card["flow_lph"]), ("sensor", 33, 0))
        self.assertNotIn("cooling", other)
        self.assertNotIn("flow_lph", other)
        self.assertNotIn("coolant_temp", other)

    def test_hwinfo_units_missing_data_and_unrelated_sensors(self):
        values = {}
        for i, (label, raw, unit) in enumerate([
            ("Water Sensor", "35,4", "°C"), ("CPU Water", "45", "°C"),
            ("GPU Liquid Temperature", "95", "°F"), ("Pump", "2800", "RPM"),
            ("Flow", "2.5", "L/min"), ("Flow rate", "0", "L/h"), ("CPU Flow", "340", "L/h"),
            ("Wassertemperatur", "nan", "°C"), ("Coolant", "-1", "°C"), ("Flow", "bad", "l/h"),
        ]):
            values.update({f"Label{i}": label, f"ValueRaw{i}": raw, f"Value{i}": f"{raw} {unit}"})
        sensors = cooling._hwinfo_sensors(values)
        self.assertEqual([v for _, v in sensors.temperatures], [35.4, 35])
        self.assertEqual([v for _, v in sensors.flows], [150, 0])

    def test_hwinfo_keeps_aquacomputer_flow_and_pump_devices_while_excluding_cpu_and_rpm(self):
        rows = [
            ("Aquacomputer high flow NEXT", "Water temperature", "31,4", "°C"),
            ("Aquacomputer high flow NEXT", "Flow", "142.5", "l/h"),
            ("Aquacomputer D5 NEXT Pump", "Water temperature", "32.8", "°C"),
            ("Aquacomputer D5 NEXT Pump", "Pump speed", "2800", "RPM"),
            ("Aquacomputer D5 NEXT Pump", "Water Pump Temp", "39.0", "°C"),
            ("CPU AIO Cooler", "Water temperature", "35.0", "°C"),
            ("AMD Ryzen Processor Loop", "Coolant", "36.0", "°C"),
            ("CPU_Loop_Sensor", "Water Temp", "34.5", "°C"),
            ("Aquacomputer QUADRO Fan Controller", "Coolant Temp", "30.2", "°C"),
        ]
        values = {}
        for i, (sensor, label, raw, unit) in enumerate(rows):
            values.update({
                f"Sensor{i}": sensor,
                f"Label{i}": label,
                f"ValueRaw{i}": raw,
                f"Value{i}": f"{raw} {unit}",
            })
        sensors = cooling._hwinfo_sensors(values)
        self.assertEqual(
            sensors.temperatures,
            [
                ("Aquacomputer high flow NEXT Water temperature", 31.4),
                ("Aquacomputer D5 NEXT Pump Water temperature", 32.8),
                ("Aquacomputer QUADRO Fan Controller Coolant Temp", 30.2),
            ],
        )
        self.assertEqual(sensors.flows, [("Aquacomputer high flow NEXT Flow", 142.5)])

    def test_linux_gpu_and_shared_hwmon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "card0/device"
            hm = d / "hwmon/hwmon0"
            hm.mkdir(parents=True)
            for name, value in {"mem_info_vram_total": "17179869184", "mem_info_vram_used": "0",
                                "vendor": "0x1002", "device": "0x744c"}.items():
                (d / name).write_text(value)
            for name, value in {"temp1_input": "52000", "temp2_input": "33600",
                                "temp2_label": "Coolant temp", "fan1_input": "750"}.items():
                (hm / name).write_text(value)
            sensor = root / "hwmon1"
            sensor.mkdir()
            (sensor / "name").write_text("highflownext")
            (sensor / "fan1_label").write_text("Flow [dL/h]")
            (sensor / "fan1_input").write_text("1420")
            with mock.patch.object(cooling.os, "name", "posix"):
                sensors = cooling.read_sensors(root)
            card = hardware.annotate_gpus(hardware.query_linux_sysfs(root))[0]
            cooling.CoolingState().update(card, sensors, 1)
            self.assertEqual((card["cooling"], card["coolant_temp"], card["temp"]), ("sensor", 33.6, 52))
            self.assertEqual((card["fan_rpm"], card["flow_lph"]), (750, 142))

    def test_history_keeps_zero_flow_and_separates_engine_gpu(self):
        tracker = metrics.Tracker()
        card = gpu(coolant_temp=36.5, flow_lph=0)
        tracker.record_hardware_tick(card, now=1)
        point = tracker.snapshot()["history"][-1]
        self.assertEqual((point["flow_lph"], point["coolant_temp"], point["fan"]), (0, 36.5, 0))
        tracker._append_history_locked(2, gen_tps=0, prompt_tps=0, kv_pct=0, kv_active_pct=0,
                                       kv_cache_pct=0, running=0, waiting=0, gpu=card,
                                       hw_ext={"gpu": {"engine_gpu": True, "matches_monitor": False}})
        self.assertNotIn("coolant_temp", tracker.snapshot()["history"][-1])
        self.assertNotIn("flow_lph", tracker.snapshot()["history"][-1])

    def test_board_identity_and_legacy_driver(self):
        line = "0, NVIDIA GeForce RTX 5090, 5, 1024, 32607, 31583, 25, 575, 32, 0, 1260, 500, 4, 16"
        for code, expected in [("176119DA", "SOLID OC"), ("89EE1043", "TUF Gaming OC"),
                               ("89EF1043", "TUF Gaming"), ("89e31043", "Astral OC"), ("89E41043", "Astral")]:
            self.assertIn(expected, hardware.parse_nvidia_line(line + ", 0x" + code)["board"])
        self.assertNotIn("board", hardware.parse_nvidia_line(line + ", N/A"))
        self.assertNotIn("board", hardware.parse_nvidia_line(line.replace("5090", "4090") + ", 0x176119DA"))
        with mock.patch.object(hardware.subprocess, "run", side_effect=[
            mock.Mock(returncode=1, stdout="pci.sub_device_id unsupported", stderr=""),
            mock.Mock(returncode=0, stdout=line),
        ]) as run:
            self.assertEqual(hardware._query_nvidia()[0]["fan"], 0)
            self.assertNotIn("pci.sub_device_id", run.call_args.args[0][1])
