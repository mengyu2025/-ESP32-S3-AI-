#include <Arduino.h>
#include <esp_camera.h>

// ============ UART 通信 (57600 8N1) ============
// CAM GPIO2  (TX) → S3 GPIO18 (RX)
// CAM GPIO14 (RX) ← S3 GPIO17 (TX)
#define CAM_TX_PIN  2
#define CAM_RX_PIN  14
#define UART_BAUD   57600

#define IMG_WIDTH   96
#define IMG_HEIGHT  96

// AI Thinker ESP32-CAM pins
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

static camera_config_t camera_config;

// 帧协议: FF AA W H [W*H*2 bytes RGB565] BB CC
const uint8_t FRAME_HEAD[2] = {0xFF, 0xAA};
const uint8_t FRAME_TAIL[2] = {0xBB, 0xCC};

bool initCamera() {
    camera_config.ledc_channel = LEDC_CHANNEL_0;
    camera_config.ledc_timer   = LEDC_TIMER_0;
    camera_config.pin_d0       = Y2_GPIO_NUM;
    camera_config.pin_d1       = Y3_GPIO_NUM;
    camera_config.pin_d2       = Y4_GPIO_NUM;
    camera_config.pin_d3       = Y5_GPIO_NUM;
    camera_config.pin_d4       = Y6_GPIO_NUM;
    camera_config.pin_d5       = Y7_GPIO_NUM;
    camera_config.pin_d6       = Y8_GPIO_NUM;
    camera_config.pin_d7       = Y9_GPIO_NUM;
    camera_config.pin_xclk     = XCLK_GPIO_NUM;
    camera_config.pin_pclk     = PCLK_GPIO_NUM;
    camera_config.pin_vsync    = VSYNC_GPIO_NUM;
    camera_config.pin_href     = HREF_GPIO_NUM;
    camera_config.pin_sccb_sda = SIOD_GPIO_NUM;
    camera_config.pin_sccb_scl = SIOC_GPIO_NUM;
    camera_config.pin_pwdn     = PWDN_GPIO_NUM;
    camera_config.pin_reset    = RESET_GPIO_NUM;
    camera_config.xclk_freq_hz = 20000000;
    camera_config.pixel_format = PIXFORMAT_RGB565;
    camera_config.frame_size   = FRAMESIZE_96X96;
    camera_config.jpeg_quality = 12;
    camera_config.fb_count     = 2;
    camera_config.fb_location  = CAMERA_FB_IN_PSRAM;
    camera_config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        Serial.printf("[CAM] Camera init failed: 0x%x\n", err);
        return false;
    }
    Serial.println("[CAM] Camera OK");
    return true;
}

// 拍照并直接发送 RGB565 原始数据: FF AA W H [W*H*2 bytes RGB565] BB CC
void sendImageFrame() {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
        Serial2.println("ERR_capture");
        Serial.println("[CAM] capture failed");
        return;
    }

    int data_len = fb->len;  // IMG_WIDTH * IMG_HEIGHT * 2 for RGB565

    // 帧头
    Serial2.write(FRAME_HEAD, 2);
    Serial2.write((uint8_t)IMG_WIDTH);
    Serial2.write((uint8_t)IMG_HEIGHT);
    // 图像数据 (RGB565 raw)
    Serial2.write(fb->buf, data_len);
    esp_camera_fb_return(fb);
    // 帧尾
    Serial2.write(FRAME_TAIL, 2);
    Serial2.flush();

    Serial.printf("[CAM] Sent frame: %d bytes (RGB565)\n", data_len);
    digitalWrite(4, HIGH); delay(30); digitalWrite(4, LOW);
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("=== ESP32-CAM UART Image Node ===");

    pinMode(4, OUTPUT);
    digitalWrite(4, LOW);

    if (!initCamera()) {
        Serial.println("[CAM] Camera init FAILED!");
        while (1) {
            digitalWrite(4, !digitalRead(4));
            delay(500);
        }
    }

    // UART to S3: begin(baud, config, rxPin, txPin)
    Serial2.begin(UART_BAUD, SERIAL_8N1, CAM_RX_PIN, CAM_TX_PIN);
    Serial2.setRxBufferSize(256);
    Serial.println("[CAM] UART ready (57600 8N1, TX=GPIO2, RX=GPIO14)");
    Serial.println("[CAM] Waiting for 'cam_test' from S3...");

    // 闪一下灯表示就绪
    digitalWrite(4, HIGH); delay(200); digitalWrite(4, LOW);
}

unsigned long lastHeartbeat = 0;
void loop() {
    // 接收 S3 命令
    if (Serial2.available()) {
        String cmd = Serial2.readStringUntil('\n');
        cmd.trim();
        if (cmd == "cam_test") {
            Serial.println("[CAM] got 'cam_test', capturing...");
            sendImageFrame();
        } else if (cmd.length() > 0) {
            Serial.printf("[CAM] unknown cmd: '%s'\n", cmd.c_str());
        }
    }

    // 心跳，每 2 秒
    unsigned long now = millis();
    if (now - lastHeartbeat > 2000) {
        lastHeartbeat = now;
        Serial2.println("heartbeat");
        Serial.println("[CAM] heartbeat (TX on GPIO2)");
    }

    delay(10);
}
