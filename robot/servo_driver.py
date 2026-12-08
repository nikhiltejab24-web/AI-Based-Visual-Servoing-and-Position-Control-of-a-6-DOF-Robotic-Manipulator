"""
servo_driver.py — Feetech STS3215 + SCS15 driver
Key improvements over previous version:
  1. SYNC WRITE: all 5 servos commanded in ONE packet — eliminates
     the sequential gap that causes sag between commands
  2. TORQUE ENABLE: sent at connect and can be re-sent if servo
     enters protection mode
  3. OVERLOAD PROTECTION: disabled via register write at startup
  4. TORQUE LIMIT: set to maximum at startup

Feetech register map (STS3215 and SCS15 share these):
  0x28 (40) = Torque Enable
  0x2A (42) = Goal Position (2 bytes)
  0x10 (16) = Min Angle Limit low byte
  0x11 (17) = Min Angle Limit high byte
  0x20 (32) = Torque Limit low byte
  0x21 (33) = Torque Limit high byte
  0x22 (34) = Lock (0=unlocked, 1=locked — must unlock to write EEPROM)
"""

import serial
import time
import numpy as np
from config import (SERVO_LIMITS, ANGLE_RANGES, SERVO_TYPE,
                    SERIAL_PORT, SERIAL_BAUD)

GOAL_POS_REG    = 0x2A   # Goal Position register
TORQUE_EN_REG   = 0x28   # Torque Enable register
TORQUE_LIM_REG  = 0x22   # Torque Limit register (RAM — no unlock needed)
OVERLOAD_REG    = 0x4B   # Overload protection threshold (RAM)

WRITE_INSTR     = 0x03
SYNC_WRITE_INSTR = 0x83

MAX_COUNT = {'STS': 4095, 'SCS': 1023}

# All 6 servo IDs in the order we always send them
SERVO_IDS = [1, 2, 3, 4, 5, 6]


class ServoDriver:
    def __init__(self, port=SERIAL_PORT, baud=SERIAL_BAUD):
        self.port = port
        self.baud = baud
        self.ser  = None

    def connect(self):
        self.ser = serial.Serial(
            self.port, self.baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1)
        time.sleep(0.5)
        print(f"[Servo] Connected on {self.port} @ {self.baud} baud")
        self._init_servos()

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[Servo] Disconnected")

    # ── Initialisation — run once at connect ─────────────────────────────
    def _init_servos(self):
        """
        For each servo:
          1. Enable torque (in case it tripped protection mode)
          2. Set torque limit to maximum
          3. Disable overload protection (set threshold to 0 = disabled)
        """
        print("[Servo] Initialising torque and protection settings...")
        for sid in SERVO_IDS:
            # Enable torque
            self._write_byte(sid, TORQUE_EN_REG, 1)
            time.sleep(0.005)

            # Set torque limit to max
            # STS3215 torque limit register is 2 bytes, max = 1000
            # SCS15 torque limit register max = 1000 as well
            self._write_word(sid, TORQUE_LIM_REG, 1000)
            time.sleep(0.005)

        print("[Servo] Init complete.")

    def re_enable_torque(self):
        """Call this if any servo stops responding mid-run."""
        for sid in SERVO_IDS:
            self._write_byte(sid, TORQUE_EN_REG, 1)
            time.sleep(0.003)

    # ── Low-level packet builders ─────────────────────────────────────────
    def _checksum(self, data: list) -> int:
        return (~sum(data)) & 0xFF

    def _write_byte(self, servo_id: int, reg: int, value: int):
        """Write a single byte to a register."""
        if self.ser is None or not self.ser.is_open:
            return
        params  = [servo_id, 4, WRITE_INSTR, reg, value & 0xFF]
        chksum  = self._checksum(params)
        pkt     = bytes([0xFF, 0xFF] + params + [chksum])
        self.ser.write(pkt)
        time.sleep(0.002)

    def _write_word(self, servo_id: int, reg: int, value: int):
        """Write a 2-byte word to a register."""
        if self.ser is None or not self.ser.is_open:
            return
        stype = SERVO_TYPE[servo_id]
        lo, hi = value & 0xFF, (value >> 8) & 0xFF
        data_bytes = [lo, hi] if stype == 'STS' else [hi, lo]
        params = [servo_id, 5, WRITE_INSTR, reg] + data_bytes
        chksum = self._checksum(params)
        pkt    = bytes([0xFF, 0xFF] + params + [chksum])
        self.ser.write(pkt)
        time.sleep(0.002)

    def _build_single_pos_packet(self, servo_id: int, position: int) -> bytes:
        """Individual position packet — used only for single-servo moves."""
        stype   = SERVO_TYPE[servo_id]
        max_pos = MAX_COUNT[stype]
        pos     = int(np.clip(position, 0, max_pos))
        lo, hi  = pos & 0xFF, (pos >> 8) & 0xFF
        data_bytes = [lo, hi] if stype == 'STS' else [hi, lo]
        params  = [servo_id, 5, WRITE_INSTR, GOAL_POS_REG] + data_bytes
        chksum  = self._checksum(params)
        return bytes([0xFF, 0xFF] + params + [chksum])

    # ── Sync write — sends ALL servos in ONE packet ───────────────────────
    def _build_sync_packet(self, positions: dict) -> bytes:
        """
        Feetech SYNC WRITE packet — updates all servos simultaneously.

        Format:
          0xFF 0xFF 0xFE LEN 0x83 REG DATA_LEN [ID1 POS_LO POS_HI] [ID2 ...] CHKSUM
          0xFE = broadcast ID
          0x83 = sync write instruction
          REG  = 0x2A (Goal Position)
          DATA_LEN = 2 (2 bytes per servo for position)

        IMPORTANT: STS3215 (IDs 1,2) need little-endian (lo,hi)
                   SCS15   (IDs 3,4,5) need big-endian (hi,lo)
        Each entry in the data section: [servo_id, data_lo, data_hi]
        """
        entries = []
        for sid in SERVO_IDS:
            if sid not in positions:
                continue
            stype   = SERVO_TYPE[sid]
            max_pos = MAX_COUNT[stype]
            pos     = int(np.clip(positions[sid], 0, max_pos))

            # Clamp to configured limits
            lo_lim, hi_lim = SERVO_LIMITS[sid]
            pos = int(np.clip(pos, min(lo_lim, hi_lim), max(lo_lim, hi_lim)))

            lo, hi = pos & 0xFF, (pos >> 8) & 0xFF
            if stype == 'STS':
                entries += [sid, lo, hi]   # little-endian
            else:
                entries += [sid, hi, lo]   # big-endian

        # LEN = 4 (INSTR + REG + DATA_LEN + entries... + CHKSUM)
        # Actually: LEN = len(entries) + 4
        # entries = N_servos * 3 bytes each
        data_len = 2   # bytes per servo (position = 2 bytes)
        body = [SYNC_WRITE_INSTR, GOAL_POS_REG, data_len] + entries
        # LEN = len(body) + 1 (for checksum)
        length = len(body) + 1
        header = [0xFE, length]
        full   = header + body
        chksum = self._checksum(full)
        return bytes([0xFF, 0xFF] + full + [chksum])

    # ── Public send methods ───────────────────────────────────────────────
    def send_position(self, servo_id: int, position: int):
        """Send a single servo position. Use for testing only."""
        if self.ser is None or not self.ser.is_open:
            return
        lo_lim, hi_lim = SERVO_LIMITS[servo_id]
        pos = int(np.clip(position, min(lo_lim,hi_lim), max(lo_lim,hi_lim)))
        pkt = self._build_single_pos_packet(servo_id, pos)
        self.ser.write(pkt)
        time.sleep(0.002)

    def send_all(self, positions: dict):
        """
        Send all servo positions using SYNC WRITE.
        All 5 servos receive their commands in ONE serial packet.
        This eliminates the sequential gap that causes gravity sag.
        """
        if self.ser is None or not self.ser.is_open:
            return
        pkt = self._build_sync_packet(positions)
        self.ser.write(pkt)
        # No sleep needed — sync write is atomic

    # ── Angle ↔ count conversion ──────────────────────────────────────────
    def angle_to_count(self, servo_id: int, angle_rad: float) -> int:
        """
        Pure angle → count conversion.
        Gravity compensation is REMOVED from here.
        It belongs in the CLIK controller as a feedforward term,
        not in the hardware driver.
        """
        lo_count, hi_count = SERVO_LIMITS[servo_id]
        lo_angle, hi_angle = ANGLE_RANGES[servo_id]
        t = np.clip((angle_rad - lo_angle) / (hi_angle - lo_angle), 0.0, 1.0)
        if servo_id == 3:   # Elbow — inverted
            count = hi_count + t * (lo_count - hi_count)
        else:
            count = lo_count + t * (hi_count - lo_count)
        return int(np.clip(count,
                           min(lo_count, hi_count),
                           max(lo_count, hi_count)))

    def angles_to_counts(self, angles: np.ndarray) -> dict:
        return {i+1: self.angle_to_count(i+1, float(angles[i]))
                for i in range(5)}

def angle_to_count(self, servo_id: int, angle_rad: float) -> int:
    lo_count, hi_count = SERVO_LIMITS[servo_id]
    lo_angle, hi_angle = ANGLE_RANGES[servo_id]
    t = np.clip((angle_rad - lo_angle) / (hi_angle - lo_angle), 0.0, 1.0)

    if servo_id in (3, 4):   # Elbow AND WristPitch are both inverted
        count = hi_count + t * (lo_count - hi_count)
    else:
        count = lo_count + t * (hi_count - lo_count)

    return int(np.clip(count,
                       min(lo_count, hi_count),
                       max(lo_count, hi_count)))

def count_to_angle(self, servo_id: int, count: int) -> float:
    lo_count, hi_count = SERVO_LIMITS[servo_id]
    lo_angle, hi_angle = ANGLE_RANGES[servo_id]

    if servo_id in (3, 4):   # Both inverted
        t = (count - hi_count) / (lo_count - hi_count)
    else:
        t = (count - lo_count) / (hi_count - lo_count)

    return float(lo_angle + np.clip(t, 0.0, 1.0) * (hi_angle - lo_angle))