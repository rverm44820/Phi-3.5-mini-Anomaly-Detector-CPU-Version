// =============================================================================
// ESP32-S3 — Ultrasonic Sensor → Serial JSON Stream
// Sends clean JSON readings to PC for Phi-3.5-mini anomaly detection
// Baud: 115200
// Output format: {"ts":12345,"cm":23.45,"valid":true}
// =============================================================================

#define TRIG_PIN     5
#define ECHO_PIN     6
#define DIST_MIN_CM  2.0f
#define DIST_MAX_CM  150.0f
#define SAMPLE_MS    500   // Send a reading every 500ms

unsigned long lastSample = 0;

void setup() {
    Serial.begin(115200);
    pinMode(TRIG_PIN, OUTPUT);
    pinMode(ECHO_PIN, INPUT);
    delay(500);
    // Signal to PC that the device is ready
    Serial.println("{\"status\":\"ready\",\"device\":\"ESP32-S3\"}");
}

void loop() {
    if (millis() - lastSample >= SAMPLE_MS) {
        lastSample = millis();

        // Trigger pulse
        digitalWrite(TRIG_PIN, LOW);
        delayMicroseconds(2);
        digitalWrite(TRIG_PIN, HIGH);
        delayMicroseconds(10);
        digitalWrite(TRIG_PIN, LOW);

        long duration = pulseIn(ECHO_PIN, HIGH, 30000);

        if (duration == 0) {
            // Timeout — send invalid marker so PC can track gaps
            Serial.print("{\"ts\":");
            Serial.print(millis());
            Serial.println(",\"cm\":null,\"valid\":false}");
        } else {
            float cm = duration * 0.034f / 2.0f;
            if (cm < DIST_MIN_CM) cm = DIST_MIN_CM;
            if (cm > DIST_MAX_CM) cm = DIST_MAX_CM;

            Serial.print("{\"ts\":");
            Serial.print(millis());
            Serial.print(",\"cm\":");
            Serial.print(cm, 2);
            Serial.println(",\"valid\":true}");
        }
    }
}
