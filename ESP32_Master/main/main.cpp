/**
 * 智慧农业 - ESP32-S3 主控 (ESP-IDF 版本)
 * 含 esp-tflite-micro + ESP-NN 加速推理
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "driver/adc.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_rom_sys.h"
#include "esp_heap_caps.h"
#include "rom/ets_sys.h"

#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char* TAG = "SmartAgri";

// ============ 引脚 ============
#define PIN_DHT22          4
#define PIN_SOIL_MOISTURE  5
#define PIN_LED            2
#define UART_STM32_NUM     2
#define UART_STM32_TX      13
#define UART_STM32_RX      12
#define UART_CAM_NUM       1
#define UART_CAM_TX        17
#define UART_CAM_RX        18

// ============ 图像 ============
#define IMG_WIDTH   96
#define IMG_HEIGHT  96
#define RGB_PIXELS  (IMG_WIDTH * IMG_HEIGHT)
#define RGB565_SIZE (IMG_WIDTH * IMG_HEIGHT * 2)   // 每个像素 2 字节

#define FRAME_HEADER1  0xFF
#define FRAME_HEADER2  0xAA
#define FRAME_TAIL1    0xBB
#define FRAME_TAIL2    0xCC

// ============ 参数 ============
#define SOIL_DRY_THRESHOLD   1800
#define WATER_DURATION_MS    6000
#define WATER_COOLDOWN_MS    60000
#define SENSOR_INTERVAL_MS   2000
#define AUTO_CHECK_MS        3000
#define DETECT_INTERVAL_MS   60000
#define DISEASE_COOLDOWN_MS  300000

// ============ TFLite ============
static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = nullptr;
static const tflite::Model* model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

// ESP-NN 加 O2 优化，用 PSRAM
constexpr int kTensorArenaSize = 1024 * 512;
static uint8_t* tensor_arena = nullptr;

// 类名匹配 PlantVillage 数据集 (按字母序)
const char* class_names[] = {"Early_blight", "Late_blight", "Healthy"};

// ============ 全局状态 ============
static uint8_t image_buf[RGB565_SIZE];
static int img_index = 0;
static bool frame_receiving = false;
static bool frame_ready = false;

static int64_t last_sensor = 0;
static int64_t last_auto = 0;
static int64_t last_detect = 0;
static int64_t water_end = 0;
static int64_t last_water_done = 0;
static int64_t last_disease_detect = 0;
static bool watering = false;
static bool fertilizing = false;

static float temperature = 0, humidity = 0;
static int soil_raw = 0;

// ============ DHT22 简易驱动 ============
static bool dht_read(float* temp, float* hum) {
    uint8_t data[5] = {0};
    // Reset pulse
    gpio_set_direction((gpio_num_t)PIN_DHT22, GPIO_MODE_OUTPUT);
    gpio_set_level((gpio_num_t)PIN_DHT22, 0);
    ets_delay_us(20000);
    gpio_set_level((gpio_num_t)PIN_DHT22, 1);
    ets_delay_us(40);
    gpio_set_direction((gpio_num_t)PIN_DHT22, GPIO_MODE_INPUT);

    // Wait for response
    int timeout = 0;
    while (gpio_get_level((gpio_num_t)PIN_DHT22) == 1) {
        if (++timeout > 100) return false;
        ets_delay_us(1);
    }
    timeout = 0;
    while (gpio_get_level((gpio_num_t)PIN_DHT22) == 0) {
        if (++timeout > 100) return false;
        ets_delay_us(1);
    }
    timeout = 0;
    while (gpio_get_level((gpio_num_t)PIN_DHT22) == 1) {
        if (++timeout > 100) return false;
        ets_delay_us(1);
    }

    // Read 40 bits
    for (int i = 0; i < 40; i++) {
        timeout = 0;
        while (gpio_get_level((gpio_num_t)PIN_DHT22) == 0) {
            if (++timeout > 100) return false;
            ets_delay_us(1);
        }
        ets_delay_us(30);
        int bit = gpio_get_level((gpio_num_t)PIN_DHT22);
        timeout = 0;
        while (gpio_get_level((gpio_num_t)PIN_DHT22) == 1) {
            if (++timeout > 100) return false;
            ets_delay_us(1);
        }
        data[i / 8] = (data[i / 8] << 1) | bit;
    }

    // Verify checksum
    if ((uint8_t)(data[0] + data[1] + data[2] + data[3]) != data[4]) {
        return false;
    }

    *hum = (float)((data[0] << 8) | data[1]) / 10.0f;
    *temp = (float)(((data[2] & 0x7F) << 8) | data[3]) / 10.0f;
    if (data[2] & 0x80) *temp = -*temp;
    return true;
}

// ============ 通信 ============
static void send_to_stm32(const char* cmd, int act) {
    char buf[64];
    snprintf(buf, sizeof(buf), "{\"cmd\":\"%s\",\"act\":%d}\n", cmd, act);
    uart_write_bytes(UART_STM32_NUM, buf, strlen(buf));
    ESP_LOGI(TAG, "[TX] %s", buf);
}

static void trigger_camera() {
    uart_write_bytes(UART_CAM_NUM, "cam_test\n", 9);
    ESP_LOGI(TAG, "[CAM] cam_test");
}

// ============ 图像接收 ============
static void receive_image_frame() {
    uint8_t b;
    while (uart_read_bytes(UART_CAM_NUM, &b, 1, 0) == 1) {
        if (!frame_receiving) {
            static uint8_t last = 0;
            if (last == FRAME_HEADER1 && b == FRAME_HEADER2) {
                frame_receiving = true;
                img_index = 0;
                last = 0;
                continue;
            }
            last = b;
        } else {
            if (img_index < RGB565_SIZE) {
                image_buf[img_index++] = b;
            } else {
                if (b == FRAME_TAIL1) {
                    uint8_t tail;
                    if (uart_read_bytes(UART_CAM_NUM, &tail, 1, pdMS_TO_TICKS(5)) == 1 && tail == FRAME_TAIL2) {
                        frame_receiving = false;
                        frame_ready = true;
                    }
                }
            }
        }
    }
}

// ============ TFLite 推理 ============
static void analyze_image() {
    if (!frame_ready) return;
    frame_ready = false;

    int64_t t0 = esp_timer_get_time();

    // RGB565 → RGB888 → int8: 每个像素 2→3 字节，映射 [0,255] → [-128,127]
    int8_t* in = input_tensor->data.int8;
    for (int i = 0; i < RGB_PIXELS; i++) {
        // RGB565: 低字节在前 (little-endian)
        uint8_t lo = image_buf[i * 2];
        uint8_t hi = image_buf[i * 2 + 1];
        uint16_t px = (hi << 8) | lo;
        // 提取 5-6-5 → 扩展到 8 bit
        uint8_t r = (px >> 11) & 0x1F;  r = (r << 3) | (r >> 2);
        uint8_t g = (px >> 5)  & 0x3F;  g = (g << 2) | (g >> 4);
        uint8_t b =  px        & 0x1F;  b = (b << 3) | (b >> 2);
        // 映射到 int8 [-128,127]
        in[i * 3 + 0] = (int8_t)(r - 128);
        in[i * 3 + 1] = (int8_t)(g - 128);
        in[i * 3 + 2] = (int8_t)(b - 128);
    }
    int64_t t1 = esp_timer_get_time();

    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "[AI] Invoke failed!");
        return;
    }
    int64_t t2 = esp_timer_get_time();

    int8_t s0 = output_tensor->data.int8[0];
    int8_t s1 = output_tensor->data.int8[1];
    int8_t s2 = output_tensor->data.int8[2];

    float f0 = (s0 - output_tensor->params.zero_point) * output_tensor->params.scale;
    float f1 = (s1 - output_tensor->params.zero_point) * output_tensor->params.scale;
    float f2 = (s2 - output_tensor->params.zero_point) * output_tensor->params.scale;

    int best = 0;
    float best_s = f0;
    if (f1 > best_s) { best = 1; best_s = f1; }
    if (f2 > best_s) { best = 2; best_s = f2; }

    int64_t t3 = esp_timer_get_time();
    ESP_LOGI(TAG, "[AI] Class=%d (%s) scores=[%.2f,%.2f,%.2f] copy=%lldms invoke=%lldms total=%lldms",
             best, class_names[best], f0, f1, f2,
             (t1-t0)/1000, (t2-t1)/1000, (t3-t0)/1000);

    // class 2 = Healthy，其余为病害
    if (best != 2) {
        int64_t now = esp_timer_get_time() / 1000;
        if (now - last_disease_detect > DISEASE_COOLDOWN_MS) {
            last_disease_detect = now;
            ESP_LOGW(TAG, "[AI] Disease! Triggering fertilize + water");
            send_to_stm32("fertilize", 1);
            fertilizing = true;
            vTaskDelay(pdMS_TO_TICKS(500));
            send_to_stm32("water", 1);
            watering = true;
            water_end = now + WATER_DURATION_MS;
        }
    } else {
        ESP_LOGI(TAG, "[AI] Healthy");
    }
}

// ============ TFLite 初始化 ============
static bool init_tflite() {
    ESP_LOGI(TAG, "[TFLite] Initializing...");
    error_reporter = &micro_error_reporter;

    model = tflite::GetModel(model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "[TFLite] Schema mismatch: %d != %d", model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!tensor_arena) {
        tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (!tensor_arena) {
        ESP_LOGE(TAG, "[TFLite] Arena alloc failed (%d bytes)", kTensorArenaSize);
        return false;
    }
    ESP_LOGI(TAG, "[TFLite] Arena: %d bytes", kTensorArenaSize);

    static tflite::MicroMutableOpResolver<12> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddAveragePool2D();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddConcatenation();
    resolver.AddResizeBilinear();
    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddAdd();
    resolver.AddPad();

    static tflite::MicroInterpreter static_interp(model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
    interpreter = &static_interp;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "[TFLite] AllocateTensors failed!");
        return false;
    }

    input_tensor  = interpreter->input(0);
    output_tensor = interpreter->output(0);

    ESP_LOGI(TAG, "[TFLite] Input: %dx%dx%dx%d type=%d",
             input_tensor->dims->data[0], input_tensor->dims->data[1],
             input_tensor->dims->data[2], input_tensor->dims->data[3], input_tensor->type);
    ESP_LOGI(TAG, "[TFLite] Output: %dx%d type=%d scale=%.6f zp=%d",
             output_tensor->dims->data[0], output_tensor->dims->data[1],
             output_tensor->type, output_tensor->params.scale, output_tensor->params.zero_point);
    ESP_LOGI(TAG, "[TFLite] Ready!");
    return true;
}

// ============ 串口命令 ============
static void handle_command(const char* cmd) {
    if (strcmp(cmd, "hello") == 0) {
        printf("Hi from S3 + ESP-IDF + ESP-NN\n");
    } else if (strcmp(cmd, "water_on") == 0) {
        send_to_stm32("water", 1);
        watering = true;
        water_end = esp_timer_get_time() / 1000 + WATER_DURATION_MS;
    } else if (strcmp(cmd, "water_off") == 0) {
        send_to_stm32("water", 0);
        watering = false;
    } else if (strcmp(cmd, "fertilize_on") == 0) {
        send_to_stm32("fertilize", 1);
        fertilizing = true;
    } else if (strcmp(cmd, "fertilize_off") == 0) {
        send_to_stm32("fertilize", 0);
        fertilizing = false;
    } else if (strcmp(cmd, "cam_test") == 0) {
        trigger_camera();
    } else if (strcmp(cmd, "status") == 0) {
        printf("T:%.1f H:%.1f Soil:%d Water:%d Fert:%d\n",
               temperature, humidity, soil_raw, watering, fertilizing);
    }
}

static void uart_event_task(void* arg) {
    uint8_t buf[128];
    int pos = 0;
    while (1) {
        int len = uart_read_bytes(UART_NUM_0, buf + pos, 1, pdMS_TO_TICKS(50));
        if (len > 0) {
            if (buf[pos] == '\n' || buf[pos] == '\r') {
                buf[pos] = '\0';
                if (pos > 0) handle_command((char*)buf);
                pos = 0;
            } else if (pos < 127) {
                pos++;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

// ============ 主任务 ============
static void main_task(void* arg) {
    while (1) {
        int64_t now = esp_timer_get_time() / 1000;

        receive_image_frame();
        if (frame_ready) analyze_image();

        // 传感器
        if (now - last_sensor >= SENSOR_INTERVAL_MS) {
            last_sensor = now;
            float t, h;
            if (dht_read(&t, &h)) {
                temperature = t;
                humidity = h;
            }
            soil_raw = adc1_get_raw((adc1_channel_t)(PIN_SOIL_MOISTURE - 1)); // GPIO5 = ADC1_CH4
            ESP_LOGI(TAG, "[DATA] %.1fC %.1f%% Soil:%d", temperature, humidity, soil_raw);
        }

        // 自动控制
        if (now - last_auto >= AUTO_CHECK_MS) {
            last_auto = now;
            if (soil_raw > SOIL_DRY_THRESHOLD && !watering) {
                if (now - last_water_done > WATER_COOLDOWN_MS) {
                    ESP_LOGI(TAG, "[AUTO] Soil dry, watering");
                    send_to_stm32("water", 1);
                    watering = true;
                    water_end = now + WATER_DURATION_MS;
                }
            }
            if (now - last_detect >= DETECT_INTERVAL_MS) {
                last_detect = now;
                trigger_camera();
            }
        }

        // 浇水倒计时
        if (watering && now >= water_end) {
            watering = false;
            last_water_done = now;
            send_to_stm32("water", 0);
            ESP_LOGI(TAG, "[AUTO] Water off");
        }

        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

// ============ 入口 ============
extern "C" void app_main() {
    ESP_LOGI(TAG, "=== SmartAgri S3 + ESP-IDF + ESP-NN ===");

    // LED
    gpio_set_direction((gpio_num_t)PIN_LED, GPIO_MODE_OUTPUT);
    gpio_set_level((gpio_num_t)PIN_LED, 1);

    // ADC for soil
    adc1_config_width(ADC_WIDTH_BIT_12);
    adc1_config_channel_atten((adc1_channel_t)(PIN_SOIL_MOISTURE - 1), ADC_ATTEN_DB_11);

    // UART to STM32
    uart_config_t uart_stm32 = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_STM32_NUM, 256, 0, 0, NULL, 0);
    uart_param_config(UART_STM32_NUM, &uart_stm32);
    uart_set_pin(UART_STM32_NUM, UART_STM32_TX, UART_STM32_RX, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);

    // UART to Camera
    uart_config_t uart_cam = {
        .baud_rate = 57600,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_CAM_NUM, 1024, 1024, 0, NULL, 0);
    uart_param_config(UART_CAM_NUM, &uart_cam);
    uart_set_pin(UART_CAM_NUM, UART_CAM_TX, UART_CAM_RX, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);

    // UART0 (console)
    uart_driver_install(UART_NUM_0, 256, 0, 0, NULL, 0);

    // TFLite
    if (!init_tflite()) {
        ESP_LOGE(TAG, "TFLite init FAILED!");
        while (1) {
            gpio_set_level((gpio_num_t)PIN_LED, 0);
            vTaskDelay(pdMS_TO_TICKS(200));
            gpio_set_level((gpio_num_t)PIN_LED, 1);
            vTaskDelay(pdMS_TO_TICKS(200));
        }
    }

    // Serial command handler task
    xTaskCreate(uart_event_task, "uart_cmd", 4096, NULL, 5, NULL);

    // Main loop task
    xTaskCreate(main_task, "main", 8192, NULL, 5, NULL);

    ESP_LOGI(TAG, "[SYS] Ready");
}
