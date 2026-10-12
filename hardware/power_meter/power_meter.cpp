/*
 * power_meter.ino -- separate-host power meter for the SNN hardware rig.
 *
 * Runs on the ESP32 SUPERMINI (NOT a device under test). It reads an INA226 whose
 * shunt is in series with the DUT's 5 V supply, and watches the DUT's MARKER pin:
 *     marker LOW  -> DUT idle    (accumulate into the idle window)
 *     marker HIGH -> DUT running (accumulate into the active window)
 * Because the supermini is powered from its own USB (upstream of the shunt), it
 * adds ZERO self-load to the measured DUT current -- this is the whole point of
 * the separate-host design (vs. the old INA219 self-measurement). See README.md.
 *
 * On every active->idle transition (a completed active window) it prints one line:
 *     POWER idle_mW=.. active_mW=.. bus_V=.. n_idle=.. n_active=..
 * The DUT loops idle/active forever, so many POWER lines stream out; the host
 * (hardware/measure_serial.py) medians over several cycles for robustness.
 *
 * Wiring (see README.md): INA226 IN+ = buck 5 V out, IN- = DUT 5 V/VSYS; INA226
 * VCC = supermini 3V3, GND = common; INA226 SDA/SCL -> supermini I2C; DUT MARKER
 * pin -> MARKER_IN. All grounds common; only GND + marker cross to the DUT.
 *
 * Library: "INA226" by Rob Tillaart (install via Arduino Library Manager).
 */
#include <Arduino.h>
#include <Wire.h>
#include "INA226.h"

// ---------------------------------------------------------------------------
// ADJUST THESE THREE PINS to your supermini variant. Defaults suit a common
// ESP32-C3 SuperMini. (An ESP32-S3 SuperMini typically uses different GPIOs.)
// ---------------------------------------------------------------------------
#define I2C_SDA     8
#define I2C_SCL     9
#define MARKER_IN   3     // <- DUT MARKER_PIN (3.3 V logic; no level shifting)

// ---- INA226 calibration: MATCH your module's shunt marking -----------------
// Common purple/blue INA226 breakouts ship a 2 mOhm shunt ("R002"). If yours is
// different (e.g. "R010" = 10 mOhm, "R100" = 100 mOhm), set R_SHUNT_OHMS to match.
// CRITICAL: the INA226's shunt ADC is fixed at +-81.92 mV full scale, so the
// library requires MAX_CURRENT_A * R_SHUNT_OHMS <= 0.08192 V. If it is exceeded,
// setMaxCurrentShunt() aborts without writing the calibration register, leaving
// current_LSB = 0 -- and then getCurrent_mA()/getPower_mW() silently return 0
// (while getBusVoltage()/getShuntVoltage_mV() still read fine). With a 0.1 ohm
// shunt keep MAX_CURRENT_A <= 0.8 (0.8 * 0.1 = 80 mV); the DUTs peak well below.
#define R_SHUNT_OHMS   0.100f
#define MAX_CURRENT_A  0.8f
#define INA226_ADDR    0x40

// ---- windowing ----
#define MIN_SAMPLES    20      // ignore spurious sub-windows shorter than this
#define POLL_DELAY_MS  5       // spacing between register reads

INA226 INA(INA226_ADDR);

// idle (marker LOW) and active (marker HIGH) accumulators for the current cycle
static double idle_sum = 0.0,   active_sum = 0.0;
static double bus_sum  = 0.0;
static uint32_t idle_n = 0,     active_n = 0, bus_n = 0;
static float idle_mW_frozen = 0.0f;   // idle mean captured at the LOW->HIGH edge
static bool  have_idle = false;
static int   prev_marker = LOW;

static void reset_idle()   { idle_sum = 0.0;   idle_n = 0; }
static void reset_active() { active_sum = 0.0; active_n = 0; bus_sum = 0.0; bus_n = 0; }

void setup() {
  Serial.begin(115200);
  delay(300);
  pinMode(MARKER_IN, INPUT_PULLDOWN);   // reads LOW (idle) if the DUT is absent

  Wire.begin(I2C_SDA, I2C_SCL);
  if (!INA.begin()) {
    Serial.println("ERROR: INA226 not found (check wiring / I2C address / pins)");
    while (1) delay(1000);
  }
  // Calibrate. Guard the +-81.92 mV shunt-ADC limit: if MAX_CURRENT_A*R_SHUNT
  // overflows it, setMaxCurrentShunt() returns non-zero and the calibration
  // register is never written (getCurrent/getPower would read 0). We still
  // compute power directly from the shunt voltage below, so the number is
  // correct regardless -- but fail loudly so a bad config is obvious.
  int rc = INA.setMaxCurrentShunt(MAX_CURRENT_A, R_SHUNT_OHMS);
  if (rc != 0x0000) {
    Serial.print("WARNING: setMaxCurrentShunt failed rc=0x"); Serial.println(rc, HEX);
    Serial.println("  (need MAX_CURRENT_A * R_SHUNT_OHMS <= 0.08192 V; power still");
    Serial.println("   computed from shunt voltage, so readings remain valid)");
  }
  INA.setAverage(2);                    // 16-sample hardware average
  INA.setBusVoltageConversionTime(4);   // 1.1 ms
  INA.setShuntVoltageConversionTime(4); // 1.1 ms

  Serial.println("=== SNN power meter (INA226, separate host) ===");
  Serial.print("shunt_ohm="); Serial.print(R_SHUNT_OHMS, 4);
  Serial.print(" max_A="); Serial.println(MAX_CURRENT_A, 2);
  Serial.println("waiting for DUT marker activity...");
  prev_marker = digitalRead(MARKER_IN);
}

void loop() {
  int marker = digitalRead(MARKER_IN);
  // Power from first principles so the reading does NOT depend on the calibration
  // register: P = I * V = (shunt_mV / R_shunt) * bus_V.  (mV/ohm = mA; mA*V = mW.)
  // This is immune to the setMaxCurrentShunt() overflow that makes getPower_mW()
  // silently return 0. fabsf() guards against a reversed IN+/IN- sense wiring.
  float shunt_mV = INA.getShuntVoltage_mV();
  float v_V      = INA.getBusVoltage();
  float p_mW     = (fabsf(shunt_mV) / R_SHUNT_OHMS) * v_V;

  if (marker == HIGH) {
    active_sum += p_mW; active_n++;
    bus_sum += v_V;     bus_n++;
  } else {
    idle_sum += p_mW;   idle_n++;
  }

  // LOW->HIGH: freeze the idle mean just gathered, then start a fresh active window
  if (prev_marker == LOW && marker == HIGH) {
    if (idle_n >= MIN_SAMPLES) { idle_mW_frozen = (float)(idle_sum / idle_n); have_idle = true; }
    reset_active();
  }
  // HIGH->LOW: a complete active window -> emit one POWER line, pair with idle
  if (prev_marker == HIGH && marker == LOW) {
    if (active_n >= MIN_SAMPLES && have_idle) {
      float active_mW = (float)(active_sum / active_n);
      float bus_V     = bus_n ? (float)(bus_sum / bus_n) : 0.0f;
      Serial.print("POWER idle_mW=");  Serial.print(idle_mW_frozen, 2);
      Serial.print(" active_mW=");     Serial.print(active_mW, 2);
      Serial.print(" bus_V=");         Serial.print(bus_V, 3);
      Serial.print(" n_idle=");        Serial.print(idle_n);
      Serial.print(" n_active=");      Serial.println(active_n);
    }
    reset_idle();   // next idle window starts fresh
  }

  prev_marker = marker;
  delay(POLL_DELAY_MS);
}
