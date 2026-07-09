#include <Arduino.h>
#include <DHT.h>
#include "model_data.h"

// ============ TFLite ============
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <esp_timer.h>

// ============ 引脚 ============
#define PIN_DHT22          4
#define PIN_SOIL_MOISTURE  5
#define PIN_UART2_TX       13
#define PIN_UART2_RX       12
#define PIN_LED            2
#define PIN_CAM_TX         17
#define PIN_CAM_RX         18
#define UART_BAUD          57600

#define IMG_W    96
#define IMG_H    96
#define PIXELS   (IMG_W * IMG_H)      // 9216
#define RAW_SIZE (PIXELS * 2)         // 18432  RGB565

#define SOIL_DRY_THRESHOLD   1800
#define WATER_DURATION_MS    6000
#define WATER_COOLDOWN_MS    60000
#define SENSOR_INTERVAL_MS   2000
#define AUTO_CHECK_MS        3000
#define DETECT_INTERVAL_MS   300000
#define DISEASE_COOLDOWN_MS  300000

DHT dht(PIN_DHT22, DHT22);
uint8_t imageBuf[RAW_SIZE];
bool frameReady = false;

unsigned long lastSensor = 0, lastAuto = 0, lastDetect = 0;
unsigned long waterEnd = 0, lastWaterDone = 0, lastDiseaseDetect = 0;
bool watering = false, fertilizing = false;

// ============ 帧接收 (RGB565: FF AA W H [RAW_SIZE] BB CC) ============
enum RxState { W_HEAD1, W_HEAD2, READ_W, READ_H, READ_DATA, W_TAIL1, W_TAIL2 };
RxState rs = W_HEAD1;
int rxIdx = 0;
uint8_t rxW = 0, rxH = 0;

// ============ TFLite ============
static tflite::MicroErrorReporter micro_error_reporter;
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
constexpr int kArena = 1024 * 1024 * 2;
static uint8_t* arena = nullptr;
const char* class_names[] = {"Early_blight", "Late_blight", "Healthy"};

void sendToSTM32(const char* cmd, int act) {
    char b[64];
    sprintf(b, "{\"cmd\":\"%s\",\"act\":%d}", cmd, act);
    Serial2.println(b);
    Serial.printf("[TX] %s\n", b);
}

void triggerCamera() { Serial1.println("cam_test"); }

void receiveFrame() {
    while (Serial1.available()) {
        uint8_t b = Serial1.read();
        switch (rs) {
            case W_HEAD1: rs = (b == 0xFF) ? W_HEAD2 : W_HEAD1; break;
            case W_HEAD2: rs = (b == 0xAA) ? READ_W    : W_HEAD1; break;
            case READ_W:  rxW = b; rs = READ_H;                  break;
            case READ_H:
                rxH = b;
                if (rxW == IMG_W && rxH == IMG_H)
                    { rxIdx = 0; rs = READ_DATA; }
                else {
                    Serial.printf("[CAM] size %dx%d\n", rxW, rxH);
                    rs = W_HEAD1;
                }
                break;
            case READ_DATA:
                imageBuf[rxIdx++] = b;
                if (rxIdx >= RAW_SIZE) rs = W_TAIL1;
                break;
            case W_TAIL1: rs = (b == 0xBB) ? W_TAIL2 : W_HEAD1; break;
            case W_TAIL2:
                if (b == 0xCC) { frameReady = true; Serial.printf("[CAM] OK %d bytes\n", rxIdx); }
                rs = W_HEAD1;
                break;
        }
    }
}

// RGB565 → RGB888 位扩展
static inline void rgb565to888(uint8_t hi, uint8_t lo,
                               uint8_t* r, uint8_t* g, uint8_t* b) {
    uint8_t r5 = (hi >> 3) & 0x1F;
    uint8_t g6 = ((hi & 0x07) << 3) | ((lo >> 5) & 0x07);
    uint8_t b5 = lo & 0x1F;
    *r = (r5 << 3) | (r5 >> 2);
    *g = (g6 << 2) | (g6 >> 4);
    *b = (b5 << 3) | (b5 >> 2);
}

void analyzeImage() {
    if (!frameReady) return;
    frameReady = false;

    int64_t t0 = esp_timer_get_time();

    // RGB565 → RGB → int8 (uint8[0,255] → int8 by -128)
    for (int i = 0; i < PIXELS; i++) {
        uint8_t hi = imageBuf[i * 2];
        uint8_t lo = imageBuf[i * 2 + 1];
        uint8_t rr, gg, bb;
        rgb565to888(hi, lo, &rr, &gg, &bb);
        input_tensor->data.int8[i * 3 + 0] = (int8_t)((int)rr - 128);
        input_tensor->data.int8[i * 3 + 1] = (int8_t)((int)gg - 128);
        input_tensor->data.int8[i * 3 + 2] = (int8_t)((int)bb - 128);
    }
    int64_t t1 = esp_timer_get_time();

    if (interpreter->Invoke() != kTfLiteOk) {
        Serial.println("[AI] Invoke FAIL");
        return;
    }
    int64_t t2 = esp_timer_get_time();

    int nOut = output_tensor->dims->data[1];
    float best_score = -999;
    int   best_class = 0;
    for (int k = 0; k < nOut; k++) {
        float s = (output_tensor->data.int8[k] - output_tensor->params.zero_point)
                * output_tensor->params.scale;
        if (s > best_score) { best_score = s; best_class = k; }
    }
    int64_t t3 = esp_timer_get_time();

    int64_t tCopy = (t1 - t0) / 1000;
    int64_t tInv  = (t2 - t1) / 1000;
    int64_t tDq   = (t3 - t2) / 1000;

    Serial.printf("[AI] %s | scores=[%.2f, %.2f, %.2f] | copy=%lld invoke=%lld total=%lldms\n",
                  class_names[best_class],
                  (output_tensor->data.int8[0] - output_tensor->params.zero_point) * output_tensor->params.scale,
                  (output_tensor->data.int8[1] - output_tensor->params.zero_point) * output_tensor->params.scale,
                  (output_tensor->data.int8[2] - output_tensor->params.zero_point) * output_tensor->params.scale,
                  tCopy, tInv, tCopy + tInv + tDq);

    if (best_class != 2) {  // Healthy = 2
        Serial.println("[AI] Disease! Triggering fertilize + water");
        sendToSTM32("fertilize", 1); fertilizing = true;
        delay(500);
        sendToSTM32("water", 1); watering = true;
    } else {
        Serial.println("[AI] Healthy");
    }
}

bool initTFLite() {
    Serial.println("[TFLite] Init...");
    error_reporter = &micro_error_reporter;
    model = tflite::GetModel(model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("[TFLite] Schema mismatch: %d vs %d\n",
                      model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    arena = (uint8_t*)heap_caps_malloc(kArena, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena)
        arena = (uint8_t*)heap_caps_malloc(kArena, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!arena) { Serial.printf("[TFLite] malloc %d FAIL\n", kArena); return false; }

    static tflite::MicroMutableOpResolver<13> resolver;
    resolver.AddConv2D(); resolver.AddDepthwiseConv2D(); resolver.AddAveragePool2D();
    resolver.AddSoftmax(); resolver.AddReshape(); resolver.AddConcatenation();
    resolver.AddResizeBilinear(); resolver.AddFullyConnected(); resolver.AddRelu();
    resolver.AddRelu6(); resolver.AddAdd(); resolver.AddPad(); resolver.AddMean();

    static tflite::MicroInterpreter si(model, resolver, arena, kArena, error_reporter);
    interpreter = &si;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("[TFLite] AllocateTensors FAIL");
        return false;
    }
    input_tensor  = interpreter->input(0);
    output_tensor = interpreter->output(0);
    Serial.printf("[TFLite] In:%dx%dx%dx%d  Out:%dx%d  OK\n",
                  input_tensor->dims->data[0], input_tensor->dims->data[1],
                  input_tensor->dims->data[2], input_tensor->dims->data[3],
                  output_tensor->dims->data[0], output_tensor->dims->data[1]);
    return true;
}

void setup() {
    Serial.begin(115200); delay(2000);
    Serial.println("=== SmartAgri S3 ===");
    Serial2.begin(115200, SERIAL_8N1, PIN_UART2_RX, PIN_UART2_TX);
    Serial1.begin(UART_BAUD, SERIAL_8N1, PIN_CAM_RX, PIN_CAM_TX);
    Serial1.setRxBufferSize(4096);
    pinMode(PIN_LED, OUTPUT); dht.begin();
    pinMode(PIN_SOIL_MOISTURE, INPUT);

    if (!initTFLite()) { while (1) { digitalWrite(PIN_LED, !digitalRead(PIN_LED)); delay(200); } }
    Serial.println("[SYS] Ready");
    digitalWrite(PIN_LED, HIGH);
}

void loop() {
    unsigned long now = millis();

    receiveFrame();
    if (frameReady) analyzeImage();

    if (now - lastSensor >= SENSOR_INTERVAL_MS) {
        lastSensor = now;
        if (!frameReady) {
            float t = dht.readTemperature(), h = dht.readHumidity();
            if (!isnan(t) && !isnan(h))
                Serial.printf("[DATA] %.1fC %.1f%% Soil:%d\n", t, h, analogRead(PIN_SOIL_MOISTURE));
        }
    }

    if (now - lastAuto >= AUTO_CHECK_MS) {
        lastAuto = now;
        int soil = analogRead(PIN_SOIL_MOISTURE);
        if (soil > SOIL_DRY_THRESHOLD && !watering && now - lastWaterDone > WATER_COOLDOWN_MS) {
            Serial.println("[AUTO] Watering");
            sendToSTM32("water", 1); watering = true; waterEnd = now + WATER_DURATION_MS;
        }
        // 自动拍照已关闭，用 cam_test 指令手动触发
        // if (now - lastDetect >= DETECT_INTERVAL_MS) {
        //     lastDetect = now; triggerCamera();
        // }
    }

    if (watering && now >= waterEnd) {
        watering = false; lastWaterDone = now;
        sendToSTM32("water", 0);
    }

    if (Serial.available()) {
        String cmd = Serial.readStringUntil('\n'); cmd.trim();
        if (cmd == "cam_test") triggerCamera();
        else if (cmd == "water_on") { sendToSTM32("water",1); watering=true; waterEnd=millis()+WATER_DURATION_MS; }
        else if (cmd == "water_off") { sendToSTM32("water",0); watering=false; }
        else if (cmd == "fertilize_on") { sendToSTM32("fertilize",1); fertilizing=true; }
        else if (cmd == "fertilize_off") { sendToSTM32("fertilize",0); fertilizing=false; }
        else if (cmd == "status") {
            float t = dht.readTemperature(), h = dht.readHumidity();
            Serial.printf("T:%.1f H:%.1f Soil:%d W:%d F:%d\n", t, h, analogRead(PIN_SOIL_MOISTURE), watering, fertilizing);
        }
    }
    delay(10);
}