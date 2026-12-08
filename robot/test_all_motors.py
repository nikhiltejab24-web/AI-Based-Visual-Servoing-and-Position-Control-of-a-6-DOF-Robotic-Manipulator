"""
test_all_motors_6dof.py
=======================
Moves each motor ONE AT A TIME through min → mid → max → mid.
Motor 6 = Gripper (SCS15): 200=open, 800=closed.

Motor limits:
  1: Base       STS3215   0    → 500  → 1000
  2: Shoulder   STS3215   163  → 1223 → 2284
  3: Elbow      SCS15     146  → 484  → 822
  4: WristPitch SCS15     120  → 470  → 820
  5: WristRot   SCS15     200  → 500  → 800
  6: Gripper    SCS15     200  → 500  → 800   (200=open, 800=closed)
"""

import serial
import time

PORT = 'COM3'
BAUD = 1000000

# (id, type, min_count, mid_count, max_count, name, note)
MOTORS = [
    (1, 'STS', 0,   500,  1000, 'Base',       ''),
    (2, 'STS', 163, 1223, 2284, 'Shoulder',   ''),
    (3, 'SCS', 146, 484,  822,  'Elbow',      ''),
    (4, 'SCS', 120, 470,  820,  'WristPitch', 'inverted: 820=down, 120=up'),
    (5, 'SCS', 200, 500,  800,  'WristRot',   ''),
    (6, 'SCS', 200, 500,  800,  'Gripper',    '200=OPEN  800=CLOSED'),
]

def checksum(data):
    return (~sum(data)) & 0xFF

def enable_torque(ser, sid):
    p = [sid, 4, 0x03, 0x28, 1]
    ser.write(bytes([0xFF, 0xFF] + p + [checksum(p)]))
    time.sleep(0.01)

def set_torque_limit(ser, sid, stype):
    val = 1000
    if stype == 'STS':
        lo, hi = val & 0xFF, (val >> 8) & 0xFF
        data = [lo, hi]
    else:
        hi, lo = (val >> 8) & 0xFF, val & 0xFF
        data = [hi, lo]
    p = [sid, 5, 0x03, 0x22] + data
    ser.write(bytes([0xFF, 0xFF] + p + [checksum(p)]))
    time.sleep(0.01)

def send_pos(ser, sid, stype, count):
    max_c = 4095 if stype == 'STS' else 1023
    count = max(0, min(max_c, int(count)))
    lo = count & 0xFF
    hi = (count >> 8) & 0xFF
    data = [lo, hi] if stype == 'STS' else [hi, lo]
    p = [sid, 5, 0x03, 0x2A] + data
    ser.write(bytes([0xFF, 0xFF] + p + [checksum(p)]))
    time.sleep(0.005)

print("=" * 55)
print("  6-DOF MOTOR TEST — one motor at a time")
print("=" * 55)
print()

ser = serial.Serial(PORT, BAUD, timeout=0.1)
time.sleep(0.5)
print(f"Connected on {PORT} @ {BAUD}")
print()

# Enable torque + set limit on ALL motors including gripper
print("Enabling torque on all 6 motors...")
for mid, mtype, *_ in MOTORS:
    enable_torque(ser, mid)
    set_torque_limit(ser, mid, mtype)
time.sleep(0.5)
print("Done.\n")

# Test each motor one at a time
for mid, mtype, mn, mm, mx, name, note in MOTORS:
    print(f"─── Motor {mid}: {name} ({mtype}) ───")
    print(f"    Counts: min={mn}  mid={mm}  max={mx}")
    if note:
        print(f"    Note: {note}")
    input(f"    Press ENTER to test motor {mid} ({name})...")

    steps = [
        (mm, f"MID    ({mm})"),
        (mn, f"MIN    ({mn})"),
        (mm, f"MID    ({mm})"),
        (mx, f"MAX    ({mx})"),
        (mm, f"MID    ({mm})"),
    ]

    for count, label in steps:
        print(f"    → {label}", end="  ", flush=True)
        enable_torque(ser, mid)        # always re-enable before move
        send_pos(ser, mid, mtype, count)
        time.sleep(1.5)
        print("done")

    result = input(f"    Did motor {mid} ({name}) move? (y/n): ")
    print(f"    Result: {'✓ OK' if result.lower() == 'y' else '✗ PROBLEM'}")
    print()

# Return all to mid position
print("Returning all motors to mid position...")
for mid, mtype, mn, mm, mx, name, note in MOTORS:
    enable_torque(ser, mid)
    send_pos(ser, mid, mtype, mm)
    time.sleep(0.1)

ser.close()
print("\nAll 6 motors tested. Disconnected.")