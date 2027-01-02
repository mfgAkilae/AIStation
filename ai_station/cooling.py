"""Optional coolant sensors and per-adapter cooling hints for the dashboard."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path


_WATER = re.compile(r"\b(?:water|coolant|liquid|wasser|kühlmittel|kühlwasser)(?:temp(?:eratur[e]?)?|sensor)?\b", re.I)
_EXCLUDE = re.compile(r"\b(?:CPU|processor|pump|flow|fan|rpm|pumpe|durchfluss)\b", re.I)
_CPU = re.compile(r"\b(?:CPU|processor)\b", re.I)
_MODEL = re.compile(r"\b(?:RTX|GTX|RX|ARC)\s*(?:PRO\s*)?[A-Z]?\d{3,4}(?:\s*(?:TI|XTX|XT))?\b", re.I)
_MOBILE_OR_PASSIVE = re.compile(
    r"\b(?:laptop|mobile|notebook|max.q|tesla|instinct|server edition|[AVHBLP]\d{2,3}[AS]?|MI\d{2,3}[A-Z]*)\b", re.I
)


def _water_label(label: str) -> bool:
    label = label.replace("_", " ")
    return bool(_WATER.search(label) and not _EXCLUDE.search(label))


@dataclass
class Sensors:
    temperatures: list[tuple[str, float]] = field(default_factory=list)
    flows: list[tuple[str, float]] = field(default_factory=list)

    def add_flow(self, source: str, display: str, raw: float) -> None:
        # Some Linux hwmon drivers expose flow as a fan input in dL/h.
        # Require a flow unit. Pump RPM is never a volumetric measurement.
        if re.search(r"\b(?:cpu|processor|airflow|air flow)\b", source, re.I):
            return
        unit = re.search(r"(?<![a-z])(dl/h|l/h|l/min|lph|lpm)\b", display.replace(" ", ""), re.I)
        if unit and raw >= 0:
            factor = {"dl/h": .1, "l/min": 60, "lpm": 60}.get(unit[0].lower(), 1)
            if raw * factor < 5000:
                self.flows.append((source, round(raw * factor, 2)))


def _hwinfo_sensors(values: dict) -> Sensors:
    readings = Sensors()
    for key, label in values.items():
        if not re.fullmatch(r"Label\d+", key):
            continue
        slot = key[5:]
        display = str(values.get("Value" + slot, "")).strip().upper()
        sensor = str(values.get("Sensor" + slot, ""))
        source = f"{sensor} {label}"
        try:
            temp = float(str(values["ValueRaw" + slot]).replace(",", "."))
        except (KeyError, ValueError):
            continue
        if not display.endswith(("°C", "°F")):
            readings.add_flow(source, display, temp)
            continue
        if _CPU.search(sensor.replace("_", " ")) or not _water_label(str(label)):
            continue
        if display.endswith("°F"):
            temp = (temp - 32) / 1.8
        if 0 < temp < 100:
            readings.temperatures.append((source, round(temp, 1)))
    return readings


def _read_hwinfo() -> Sensors:
    import winreg

    # HWiNFO's Gadget integration writes only the values the user exports.
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\HWiNFO64\VSB") as key:
        _, count, written = winreg.QueryInfoKey(key)
        # Registry values may survive HWiNFO exit. A stable reading can also
        # stay unchanged for many polls, so allow a bounded idle interval.
        if time.time() - (written / 10_000_000 - 11644473600) > 1800:
            return Sensors()
        return _hwinfo_sensors(dict(winreg.EnumValue(key, i)[:2] for i in range(count)))


def hwmon_water(directory: Path) -> list[tuple[str, float]]:
    readings = []
    for path in directory.glob("temp*_label"):
        try:
            label = path.read_text().strip()
            if _water_label(label):
                raw = path.with_name(path.name.replace("_label", "_input")).read_text()
                temp = int(raw) / 1000
                if 0 < temp < 100:
                    readings.append((label, round(temp, 1)))
        except (OSError, ValueError):
            continue
    return readings


def read_sensors(root: Path = Path("/sys/class/hwmon")) -> Sensors:
    try:
        if os.name == "nt":
            return _read_hwinfo()
        readings = Sensors()
        for directory in root.glob("hwmon*"):
            try:
                # Per-device DRM sensors are read with their owning GPU.
                if (directory / "name").read_text().strip() not in ("amdgpu", "nouveau", "nvidia", "i915", "xe"):
                    readings.temperatures.extend(hwmon_water(directory))
                    for path in directory.glob("fan*_label"):
                        label = path.read_text().strip()
                        if "/h" in label or "/min" in label:
                            raw = path.with_name(path.name.replace("_label", "_input")).read_text()
                            readings.add_flow(label, label, float(raw))
            except (OSError, ValueError):
                continue
        return readings
    except (OSError, ValueError):
        return Sensors()


def _sensor_for(card: dict, sensors: list[tuple[str, float]], single: bool) -> tuple[str, float] | None:
    shared = None
    for source, value in sensors:
        model = _MODEL.search(source)
        index = re.search(r"\bGPU\s*\[?#?(\d+)\b", source, re.I)
        if model or index:
            if model:
                gpu_model = _MODEL.search(card["name"])
                if not gpu_model or model[0].upper().replace(" ", "") != gpu_model[0].upper().replace(" ", ""):
                    continue
            if index and int(index[1]) != card["index"]:
                continue
            return "sensor", value
        if not re.search(r"\b(?:GPU|NVIDIA|Radeon|GeForce|Arc)\b", source, re.I):
            shared = value
        elif single:
            if re.search(r"\b(?:NVIDIA|GeForce)\b", source, re.I) and card.get("vendor") != "nvidia":
                continue
            if re.search(r"\bRadeon\b", source, re.I) and card.get("vendor") != "amd":
                continue
            return "sensor", value
    return ("loop", shared) if shared is not None else None


@dataclass
class CoolingState:
    """Only fresh samples from this adapter can establish a sustained load."""

    started: float | None = None
    last: float | None = None
    fanless: bool = False
    seen_fan: bool = False

    def update(self, card: dict, sensors: Sensors, now: float, *, single: bool = False) -> None:
        card.pop("cooling", None)
        card.pop("coolant_temp", None)
        card.pop("flow_lph", None)
        if not card.get("discrete") or _MOBILE_OR_PASSIVE.search(card["name"]):
            return
        spinning = (card.get("fan") or 0) > 0 or (card.get("fan_rpm") or 0) > 0
        power = card.get("power")
        limit = card.get("power_limit") or 0
        high_util = (card.get("util") or 0) >= 70
        loaded = high_util and (power is None or power >= 75)
        if power is not None:
            loaded = loaded or power >= (limit * .4 if limit > 0 else 100)
        if spinning:
            self.seen_fan = True
            self.fanless = False
        if spinning or not loaded:
            self.started = None
        elif self.started is None or self.last is None or now - self.last > 5:
            self.started = now
        elif now - self.started >= 12:
            self.fanless = True
        self.last = now

        sensor = _sensor_for(card, sensors.temperatures, single)
        if card.get("device_coolant") is not None:
            sensor = ("sensor", card["device_coolant"])
        flow = _sensor_for(card, sensors.flows, single)
        # Shared loops can be CPU-only. Avoid switching artwork each time an
        # air-cooled card enters its zero-RPM idle mode.
        direct = any(item and item[0] == "sensor" for item in (sensor, flow))
        if (sensor or flow) and (direct or not self.seen_fan or self.fanless):
            card["cooling"] = "sensor" if direct else "loop"
            if sensor:
                card["coolant_temp"] = sensor[1]
            if flow:
                card["flow_lph"] = flow[1]
        elif self.fanless:
            card["cooling"] = "inferred"
