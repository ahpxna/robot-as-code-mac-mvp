"""Feetech STS3215 serial-bus servos: the wire protocol, and a simulated chain that speaks the same bytes.

One half-duplex data wire carries everything (1 Mbaud, 8N1): the computer sends a packet that names one
servo, then releases the wire, and that servo answers. Packets are

    FF FF  ID  LEN  INSTRUCTION|ERROR  P1..Pn  CHECKSUM      LEN = n + 2, CHECKSUM = ~(sum after FF FF)

Register addresses follow the vendor's STS memory table; 16-bit registers are little endian.
"""
from __future__ import annotations

import glob
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

COUNTS_PER_TURN = 4096                  # 12-bit magnetic encoder on the output shaft: 0.088 deg per count
BROADCAST = 0xFE
PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83

ID = (5, 1)                             # register address, size in bytes
BAUD_RATE = (6, 1)
RETURN_DELAY = (7, 1)                   # pause before a servo answers, 2 us per unit (250 from the factory)
MIN_ANGLE = (9, 2)                      # the servo itself refuses goals beyond these two
MAX_ANGLE = (11, 2)
MAX_TORQUE = (16, 2)                    # 0.1 %; becomes TORQUE_LIMIT at power-on
OPERATING_MODE = (33, 1)                # 0 = position servo
TORQUE_ENABLE = (40, 1)
OFF, ON, CENTRE = 0, 1, 128             # its values. CENTRE makes the present position 2048
GOAL_POSITION = (42, 2)
TORQUE_LIMIT = (48, 2)                  # 0.1 % of the stall torque
LOCK = (55, 1)
PRESENT_POSITION = (56, 2)              # followed by speed (2), load (2), voltage, temperature
PRESENT_VOLTAGE = (62, 1)               # 0.1 V
PRESENT_TEMPERATURE = (63, 1)           # deg C
EEPROM_END = 40                         # registers below survive power-off and are write-protected by LOCK

ERROR_BITS = {0: "voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}


class BusError(RuntimeError):
    """A servo did not answer, or reported a fault."""


def encoder_count(servo: int, raw: int) -> int:
    if not 0 <= raw < COUNTS_PER_TURN:
        raise BusError(f"servo {servo}: invalid encoder position {raw} (expected 0..4095)")
    return raw


def packet(servo: int, code: int, params: bytes = b"") -> bytes:
    body = bytes([servo, len(params) + 2, code]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def split_packets(buffer: bytearray) -> list[tuple[int, int, bytes]]:
    """Take every complete, valid packet (id, code, params) out of `buffer`, skipping garbage; an
    unfinished packet at the end stays in the buffer."""
    found = []
    i = 0
    while i + 4 <= len(buffer):
        if buffer[i] != 0xFF or buffer[i + 1] != 0xFF or buffer[i + 2] == 0xFF or buffer[i + 3] < 2:
            i += 1
            continue
        end = i + 4 + buffer[i + 3]
        if end > len(buffer):
            # Either the rest is still on its way, or the length byte is wrong and a good packet follows.
            if buffer.find(b"\xff\xff", i + 2) < 0:
                break
            i += 1
            continue
        if ~sum(buffer[i + 2:end - 1]) & 0xFF != buffer[end - 1]:
            i += 1
            continue
        found.append((buffer[i + 2], buffer[i + 4], bytes(buffer[i + 5:end - 1])))
        i = end
    del buffer[:i]
    return found


def signed(value: int, bit: int = 15) -> int:
    """Sign-magnitude register value (bit 15 is the sign) as an integer."""
    return -(value & ((1 << bit) - 1)) if value >> bit & 1 else value


@dataclass(frozen=True)
class ServoState:
    counts: int
    load: float                         # -1..1 of the full motor voltage
    voltage: float
    temperature: int                    # deg C
    faults: tuple[str, ...]


def fault_names(error: int) -> tuple[str, ...]:
    return tuple(ERROR_BITS.get(bit, f"fault bit {bit}") for bit in range(8) if error >> bit & 1)


class Transport(Protocol):
    def write(self, data: bytes) -> None: ...

    def read(self, n: int, timeout: float) -> bytes:
        """Up to n bytes; fewer when the timeout passes first."""

    def clear(self) -> None:
        """Drop input that has not been read."""

    def close(self) -> None: ...


class SerialTransport:
    """A USB serial port (the bus servo adapter board)."""

    def __init__(self, port: str, baud: int = 1_000_000):
        try:
            import serial
        except ImportError as exc:
            raise BusError("pyserial is missing; install it with: pip install -e '.[leader]'") from exc
        try:
            self._port = serial.Serial(port, baud, timeout=0, write_timeout=0.1, exclusive=True)
        except (serial.SerialException, ValueError) as exc:
            raise BusError(f"cannot open {port}: {exc}") from exc

    def write(self, data: bytes) -> None:
        self._port.write(data)

    def read(self, n: int, timeout: float) -> bytes:
        self._port.timeout = timeout
        return self._port.read(n)

    def clear(self) -> None:
        self._port.reset_input_buffer()

    def close(self) -> None:
        self._port.close()


def find_ports() -> list[str]:
    """Serial ports that look like a USB adapter (macOS and Linux names)."""
    patterns = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/ttyACM*", "/dev/ttyUSB*")
    return sorted(p for pattern in patterns for p in glob.glob(pattern))


class FeetechBus:
    def __init__(self, transport: Transport, *, timeout: float = 0.01, retries: int = 2):
        self.transport = transport
        self.timeout = timeout
        self.retries = retries

    # ---- packets --------------------------------------------------------------------------------
    def _answers(self, ids: list[int], sizes: int) -> dict[int, tuple[int, bytes]]:
        """Collect one status packet with `sizes` data bytes from each servo in `ids`, until the timeout."""
        waiting = set(ids)
        got: dict[int, tuple[int, bytes]] = {}
        buffer = bytearray()
        deadline = time.monotonic() + self.timeout + len(ids) * 0.0005
        while waiting:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            missing = len(waiting) * (sizes + 6) - len(buffer)
            chunk = self.transport.read(max(1, missing), remaining)
            if not chunk:
                time.sleep(min(0.00025, max(0.0, deadline - time.monotonic())))
                continue
            buffer += chunk
            for servo, error, data in split_packets(buffer):
                if servo in waiting and len(data) == sizes:
                    got[servo] = (error, data)
                    waiting.discard(servo)
        return got

    def _ask(self, servo: int, code: int, params: bytes, size: int, tries: int) -> tuple[int, bytes] | None:
        for _ in range(tries):
            self.transport.clear()
            self.transport.write(packet(servo, code, params))
            answer = self._answers([servo], size).get(servo)
            if answer is not None:
                return answer
        return None

    def _checked(self, servo: int, code: int, params: bytes, size: int) -> bytes:
        what = f"servo {servo}, register {params[0]}"
        answer = self._ask(servo, code, params, size, 1 + self.retries)
        if answer is None:
            raise BusError(f"{what}: no valid answer (power, cable, ID or baud rate?)")
        error, data = answer
        if error:
            raise BusError(f"{what}: servo reports {', '.join(fault_names(error))}")
        return data

    # ---- one servo ------------------------------------------------------------------------------
    def ping(self, servo: int, *, tries: int | None = None) -> bool:
        return self._ask(servo, PING, b"", 0, tries or 1 + self.retries) is not None

    def scan(self, ids: Iterable[int] = range(1, 41)) -> list[int]:
        return [i for i in ids if self.ping(i, tries=1)]

    def read(self, servo: int, address: int, size: int) -> int:
        return int.from_bytes(self._checked(servo, READ, bytes([address, size]), size), "little")

    def position(self, servo: int) -> int:
        return encoder_count(servo, self.read(servo, *PRESENT_POSITION))

    def write(self, servo: int, address: int, value: int, size: int) -> None:
        self._checked(servo, WRITE, bytes([address]) + int(value).to_bytes(size, "little"), 0)

    def set_id(self, old: int, new: int) -> None:
        """Give a servo a new ID (kept after power-off) and make it answer without delay. Only one servo
        with the old ID may be connected."""
        if not 1 <= new <= 253:
            raise ValueError(f"servo ID must be 1..253, got {new}")
        if self.ping(new):
            raise BusError(f"ID {new} is already used by a servo on this bus")
        self.write(old, LOCK[0], 0, 1)
        # The servo may answer with its old or its new ID, so the ping afterwards is the check.
        self.transport.write(packet(old, WRITE, bytes([ID[0], new])))
        time.sleep(0.02)
        if not self.ping(new):
            raise BusError(f"servo {old} did not take ID {new}")
        self.write(new, RETURN_DELAY[0], 0, 1)
        self.write(new, LOCK[0], 1, 1)

    def configure(self, servo: int, settings: dict[tuple[int, int], int]) -> None:
        """Change registers that are kept after power-off, and read them back."""
        self.write(servo, LOCK[0], 0, 1)
        try:
            for (address, size), value in settings.items():
                self.write(servo, address, value, size)
                if self.read(servo, address, size) != value:
                    raise BusError(f"servo {servo} did not keep register {address} = {value}")
        finally:
            self.write(servo, LOCK[0], 1, 1)

    def health(self, servo: int) -> dict:
        return {"voltage": self.read(servo, *PRESENT_VOLTAGE) / 10.0, "temperature": self.read(servo, *PRESENT_TEMPERATURE)}

    # ---- the whole chain ------------------------------------------------------------------------
    def sync_read(self, ids: Iterable[int], address: int, size: int) -> dict[int, int]:
        """One question, one answer per servo. Servos that did not answer correctly are left out."""
        ids = list(ids)
        self.transport.clear()
        self.transport.write(packet(BROADCAST, SYNC_READ, bytes([address, size, *ids])))
        return {i: int.from_bytes(data, "little") for i, (error, data) in self._answers(ids, size).items()
                if not error}

    def positions(self, ids: Iterable[int]) -> dict[int, int]:
        """Encoder counts of the output shafts (0..4095 within one turn)."""
        return {i: encoder_count(i, v) for i, v in self.sync_read(ids, *PRESENT_POSITION).items()}

    def torque(self, ids: Iterable[int], on: bool) -> None:
        """Motors on or off. Off = the joint turns freely by hand while the encoder keeps working."""
        self.sync_write(TORQUE_ENABLE, {i: ON if on else OFF for i in ids})

    def sync_write(self, register: tuple[int, int], values: dict[int, int]) -> None:
        """Write one register of many servos in a single packet, so they start together. Nobody answers."""
        data = b"".join(bytes([i]) + int(v).to_bytes(register[1], "little") for i, v in values.items())
        self.transport.write(packet(BROADCAST, SYNC_WRITE, bytes(register) + data))

    def states(self, ids: Iterable[int]) -> dict[int, ServoState]:
        """Position, load, voltage, temperature and faults of every servo that answers, in one round."""
        ids = list(ids)
        self.transport.clear()
        self.transport.write(packet(BROADCAST, SYNC_READ, bytes([PRESENT_POSITION[0], 8, *ids])))
        word = lambda data, k: int.from_bytes(data[k:k + 2], "little")
        return {i: ServoState(encoder_count(i, word(d, 0)), signed(word(d, 4), 10) / 1000,
                              d[6] / 10, d[7], fault_names(error))
                for i, (error, d) in self._answers(ids, 8).items()}

    def close(self) -> None:
        self.transport.close()


class SimulatedChain:
    """A Transport that behaves like servos on one wire, optionally noisy, to run without hardware."""

    def __init__(self, ids: Iterable[int], *, position: Callable[[int], float] | None = None,
                 drop: float = 0.0, corrupt: float = 0.0, seed: int = 0):
        self._memory = {i: bytearray(128) for i in ids}
        for i, memory in self._memory.items():
            memory[ID[0]], memory[LOCK[0]] = i, 1
            memory[PRESENT_VOLTAGE[0]], memory[PRESENT_TEMPERATURE[0]] = 50, 30
        self._position = position
        self._drop, self._corrupt = drop, corrupt
        self._rng = np.random.default_rng(seed)
        self._from_host = bytearray()
        self._to_host = bytearray()

    def write(self, data: bytes) -> None:
        self._from_host += data
        for servo, code, params in split_packets(self._from_host):
            self._handle(servo, code, params)

    def read(self, n: int, timeout: float) -> bytes:
        out = bytes(self._to_host[:n])
        del self._to_host[:n]
        return out

    def clear(self) -> None:
        self._to_host.clear()

    def close(self) -> None:
        self.clear()

    def torque_on(self, servo: int) -> bool:
        return bool(self._memory[servo][TORQUE_ENABLE[0]])

    def _handle(self, servo: int, code: int, params: bytes) -> None:
        if code == SYNC_READ:
            for i in params[2:]:
                if i in self._memory:
                    self._answer(i, self._load(i, params[0], params[1]))
        elif code == SYNC_WRITE:
            address, size = params[0], params[1]
            for k in range(2, len(params), size + 1):
                self._store(params[k], address, params[k + 1:k + 1 + size])
        elif servo not in self._memory:
            return
        elif code == PING:
            self._answer(servo, b"")
        elif code == READ:
            self._answer(servo, self._load(servo, params[0], params[1]))
        elif code == WRITE:
            self._store(servo, params[0], params[1:])
            self._answer(servo, b"")

    def _load(self, servo: int, address: int, size: int) -> bytes:
        memory = self._memory[servo]
        if self._position is not None:
            counts = round(self._position(servo)) % COUNTS_PER_TURN
            memory[PRESENT_POSITION[0]:PRESENT_POSITION[0] + 2] = counts.to_bytes(2, "little")
        return bytes(memory[address:address + size])

    def _store(self, servo: int, address: int, data: bytes) -> None:
        memory = self._memory.get(servo)
        if memory is None or (address < EEPROM_END and memory[LOCK[0]]):
            return
        memory[address:address + len(data)] = data
        if memory[ID[0]] != servo:
            self._memory[memory[ID[0]]] = self._memory.pop(servo)

    def _answer(self, servo: int, data: bytes) -> None:
        if self._rng.random() < self._drop:
            return
        out = bytearray(packet(servo, 0, data))
        if self._rng.random() < self._corrupt:
            out[self._rng.integers(len(out))] ^= 1 << int(self._rng.integers(8))
        self._to_host += out
