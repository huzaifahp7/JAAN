"""Tool for discovering and controlling connected devices.

Simulated for now. The registry owns the truth about what exists and where each
device sits; a `DeviceBackend` is the thing that would actually move hardware.
Same seam as `LLMBackend`: swapping simulation for GPIO, Home Assistant, or an
IR blaster changes one object and no routing logic.

`read()` returns Optional[int] on purpose. A GPIO pin or a Home Assistant entity
can be read back, so the commanded value can be checked against the real one. An
IR blaster cannot -- it only transmits. That open loop is a property of the
transport, and it matters more than it looks: RL needs the observed state, not
the state we hoped for. The type records which transports can supply it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Protocol

from jaan.brain.schemas import Device, DeviceKind, utc_now_iso


class UnknownDevice(KeyError):
    def __init__(self, name: str, known: List[str]):
        self.name = name
        self.known = known
        super().__init__(f"no device {name!r}; known: {', '.join(known)}")


class ValueOutOfRange(ValueError):
    def __init__(self, device: Device, value: int):
        self.device = device
        self.value = value
        super().__init__(
            f"{device.name} takes {device.min_value}-{device.max_value}, got {value}"
        )


class DeviceBackend(Protocol):
    name: str

    def apply(self, device: Device, value: int) -> None:
        """Drive the real thing. No-op when simulated."""
        ...

    def read(self, device: Device) -> Optional[int]:
        """Observed value, or None if this transport cannot be read back."""
        ...


class SimulatedBackend:
    """No hardware. The registry's stored value is the truth."""

    name = "simulated"

    def apply(self, device: Device, value: int) -> None:
        return None

    def read(self, device: Device) -> Optional[int]:
        return device.value



DEFAULT_DEVICES = [
    Device(
        id="desk_led",
        name="desk led",
        kind=DeviceKind.LED,
        room="study",
        min_value=0,
        max_value=1,
        unit="on/off",
    ),
    Device(
        id="wall_led",
        name="wall led",
        kind=DeviceKind.LED,
        room="study",
        min_value=0,
        max_value=1,
        unit="on/off",
    ),
    Device(
        id="night_led",
        name="night led",
        kind=DeviceKind.LED,
        room="bedroom",
        min_value=0,
        max_value=1,
        unit="on/off",
    ),
    Device(
        id="room_fan",
        name="room fan",
        kind=DeviceKind.FAN,
        room="study",
        min_value=0,
        max_value=3,
        unit="speed",
    ),
    Device(
        id="bathroom_fan",
        name="bathroom fan",
        kind=DeviceKind.FAN,
        room="bathroom",
        min_value=0,
        max_value=3,
        unit="speed",
    ),
]


def _normalize(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


class DeviceRegistry:
    def __init__(
        self,
        path: str | Path = "data/devices.json",
        backend: DeviceBackend | None = None,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.backend = backend or SimulatedBackend()

    def load(self) -> Dict[str, Device]:
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            devices = raw.get("devices") if isinstance(raw, dict) else None
            if devices:
                return {d["id"]: Device.model_validate(d) for d in devices}

        seeded = {d.id: d.model_copy(deep=True) for d in DEFAULT_DEVICES}
        self._write(seeded)
        return seeded

    def list_devices(self) -> List[Device]:
        return list(self.load().values())

    def find(self, name: str) -> Device:
        """Match by id or name, ignoring case, spaces, and underscores.

        "desk lamp", "desk_lamp" and "DeskLamp" are the same device; a router is
        not going to be consistent about which one it emits.
        """
        devices = self.load()
        wanted = _normalize(name)

        for device in devices.values():
            if _normalize(device.id) == wanted or _normalize(device.name) == wanted:
                return device

        for device in devices.values():
            if wanted and wanted in _normalize(device.name):
                return device

        raise UnknownDevice(name, [d.name for d in devices.values()])

    def set_value(self, name: str, value: int) -> Device:
        devices = self.load()
        device = self.find(name)

        if not device.in_range(value):
            raise ValueOutOfRange(device, value)

        self.backend.apply(device, value)

        device.value = value
        device.updated_at = utc_now_iso()
        devices[device.id] = device
        self._write(devices)

        return device

    def observe(self) -> Dict[str, int]:
        """Current value of every device: the device half of the RL state.

        Read through the backend, so once real hardware is attached this reports
        what the devices are actually doing rather than what they were told.
        """
        observed: Dict[str, int] = {}
        for device_id, device in self.load().items():
            reading = self.backend.read(device)
            observed[device_id] = device.value if reading is None else reading
        return observed

    def _write(self, devices: Dict[str, Device]) -> None:
        payload = {"devices": [d.model_dump() for d in devices.values()]}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
