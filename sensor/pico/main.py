# KY-024 (AH49E linear Hall) front-end for the ElRobot gripper - PHASE 0 (raw streaming)
# MicroPython, Raspberry Pi Pico / Pico 2. Copy as main.py: it starts on power-up.
#
# Wiring (power the KY-024 from 3.3 V, NEVER 5 V: AO could exceed the ADC's 3.3 V max):
#   KY-024 "+"  -> 3V3(OUT)  pin 36
#   KY-024 "G"  -> AGND      pin 33 (analog ground, next to the ADC pins)
#   KY-024 "A0" -> GP26/ADC0 pin 31
#   KY-024 "D0" -> GP15      pin 20 (optional: comparator contact output)
#
# Output, one line per sample at RATE_HZ (default 200 Hz):
#   D,<seq>,<t_us>,<mv>,<delta_mv>,<contact>,<do>
#     mv        averaged sensor voltage (OVERSAMPLE ADC reads per line)
#     delta_mv  mv - zero (zero set by TARE); sign depends on the magnet's pole
#     contact   1 if |delta_mv| > max(K * noise_std, MIN_THR_MV)
#     do        KY-024 digital output (comparator, threshold = module potentiometer)
#   I,<text>    info / replies
# Commands (newline-terminated): TARE | K <float> | RATE <hz> | OS <n> | INFO | PING
# Phase 0 only measures: no motor control here (the gripper servo belongs to Station).

import sys
import time
import select
from machine import ADC, Pin

ADC_PIN = 26
DO_PIN = 15
VREF_MV = 3300.0

rate_hz = 200
oversample = 32
k_sigma = 5.0
MIN_THR_MV = 2.0
TARE_SAMPLES = 100

try:
    Pin(23, Pin.OUT, value=1)  # on-board SMPS to PWM mode: less ripple on 3V3 / ADC
except Exception:
    pass

adc = ADC(ADC_PIN)
do_pin = Pin(DO_PIN, Pin.IN)  # module has its own pull-up; no internal pull (RP2350-E9)
try:
    led = Pin("LED", Pin.OUT)
except Exception:
    led = None

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)
cmd_buf = ""

zero_mv = 0.0
noise_mv = 0.0
thr_mv = MIN_THR_MV


def read_mv():
    s = 0
    for _ in range(oversample):
        s += adc.read_u16()
    return s * VREF_MV / (oversample * 65535.0)


def tare():
    global zero_mv, noise_mv, thr_mv
    period = 1000000 // rate_hz
    vals = []
    for _ in range(TARE_SAMPLES):
        t0 = time.ticks_us()
        vals.append(read_mv())
        wait = period - time.ticks_diff(time.ticks_us(), t0)
        if wait > 0:
            time.sleep_us(wait)
    zero_mv = sum(vals) / len(vals)
    noise_mv = (sum((v - zero_mv) ** 2 for v in vals) / len(vals)) ** 0.5
    thr_mv = max(k_sigma * noise_mv, MIN_THR_MV)
    print("I,TARE,zero_mv=%.2f,noise_mv=%.3f,thr_mv=%.2f" % (zero_mv, noise_mv, thr_mv))


def info():
    print("I,INFO,rate_hz=%d,oversample=%d,k=%.1f,zero_mv=%.2f,noise_mv=%.3f,thr_mv=%.2f"
          % (rate_hz, oversample, k_sigma, zero_mv, noise_mv, thr_mv))


def handle(line):
    global rate_hz, oversample, k_sigma, thr_mv
    parts = line.strip().split()
    if not parts:
        return
    c = parts[0].upper()
    try:
        if c == "TARE":
            tare()
        elif c == "K":
            k_sigma = float(parts[1])
            thr_mv = max(k_sigma * noise_mv, MIN_THR_MV)
            info()
        elif c == "RATE":
            rate_hz = max(10, min(500, int(parts[1])))
            info()
        elif c == "OS":
            oversample = max(1, min(256, int(parts[1])))
            info()
        elif c == "INFO":
            info()
        elif c == "PING":
            print("I,PONG")
        else:
            print("I,ERR,unknown command " + c)
    except Exception as e:
        print("I,ERR," + str(e))


def poll_commands():
    global cmd_buf
    while poll.poll(0):
        ch = sys.stdin.read(1)
        if ch in ("\n", "\r"):
            if cmd_buf:
                handle(cmd_buf)
            cmd_buf = ""
        else:
            cmd_buf += ch
            if len(cmd_buf) > 64:
                cmd_buf = ""


time.sleep_ms(500)
tare()
info()

seq = 0
next_t = time.ticks_us()
while True:
    mv = read_mv()
    d = mv - zero_mv
    contact = 1 if abs(d) > thr_mv else 0
    if led:
        led.value(contact)
    print("D,%d,%d,%.2f,%.2f,%d,%d" % (seq, time.ticks_us(), mv, d, contact, do_pin.value()))
    seq += 1
    poll_commands()
    next_t = time.ticks_add(next_t, 1000000 // rate_hz)
    wait = time.ticks_diff(next_t, time.ticks_us())
    if wait > 0:
        time.sleep_us(wait)
    else:
        next_t = time.ticks_us()  # overrun: resync instead of bursting
