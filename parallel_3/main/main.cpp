#include "parallel_model_partition_3.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdio.h>
#include <string.h>
//=========================================================================================================
#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_mac.h"
#include "esp_log.h"
#include "esp_err.h"
//#include "tensorflow/lite/version.h"

//##################################################################################
#include "led_strip.h"

#define LED_GPIO 48   // 38 on v1.0 boards

static led_strip_handle_t led;

static void led_init(void)
{
    led_strip_config_t cfg = {};
    cfg.strip_gpio_num = LED_GPIO;
    cfg.max_leds = 1;

    led_strip_rmt_config_t rmt = {};
    rmt.resolution_hz = 10 * 1000 * 1000;

    ESP_ERROR_CHECK(led_strip_new_rmt_device(&cfg, &rmt, &led));
    led_strip_clear(led);
}

static const uint8_t colors[10][3] = {   // R, G, B (keep values low, the LED is bright)
    {16,  0,  0},  // 0 red
    { 0, 16,  0},  // 1 green
    { 0,  0, 16},  // 2 blue
    {16, 16,  0},  // 3 yellow
    { 0, 16, 16},  // 4 cyan
    {16,  0, 16},  // 5 magenta
    {16,  6,  0},  // 6 orange
    {10,  0, 16},  // 7 purple
    { 8, 16,  8},  // 8 light green
    {16, 16, 16},  // 9 white
};

static void show_result(int r)
{
    if (r < 0 || r > 9) { led_strip_clear(led); return; }
    led_strip_set_pixel(led, 0, colors[r][0], colors[r][1], colors[r][2]);
    led_strip_refresh(led);
}

//##################################################################################



static const char *TAG = "ESPNOW_RX";
static int8_t message[1600];
static int8_t msg_buffer[1600];
static int8_t max = -128;
static int8_t max_index = -1;

static volatile bool frame_ready = false;
#define ESPNOW_CHANNEL 1
#define PKT_PAYLOAD   200
#define PKT_HEADER    1
#define PKTS_PER_FRAME 8

static uint8_t rx_mask = 0; 

static uint8_t receiver_mac_1[ESP_NOW_ETH_ALEN] = {
    //80:B5:4E:C3:1E:88
    0x80, 0xB5, 0x4E, 0xC3, 0x1E, 0x88
};
static uint8_t receiver_mac_2_1[ESP_NOW_ETH_ALEN] = {
    //80:B5:4E:C1:1A:AC
    0x80, 0xB5, 0x4E, 0xC1, 0x1A, 0xAC
};
static uint8_t receiver_mac_2_2[ESP_NOW_ETH_ALEN] = {
    //98:C3:77:B5:DD:D8
    0x98, 0xC3, 0x77, 0xB5, 0xDD, 0xD8
};
static const uint8_t BROADCAST_MAC[ESP_NOW_ETH_ALEN] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
};


static void espnow_recv_cb(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int len)
{
    if (recv_info == NULL || data == NULL || len <= 0) {
        return;
    }

    if (len != PKT_HEADER + PKT_PAYLOAD) {
        return;
    }

    uint8_t idx = data[0];
    if (idx >= PKTS_PER_FRAME) {
        return;
    }

    if (idx == 0) rx_mask = 0; //mask clear at the beginig of the transmission of packet 0. this use when previous transmission failed on middle.

    memcpy(message + idx * PKT_PAYLOAD, data + PKT_HEADER, PKT_PAYLOAD);
    rx_mask |= (1u << idx);

    if (rx_mask == 0xFFu) {   // all 32 packets received
        // Drop this frame if the main loop hasn't consumed the last one.
        if (!frame_ready) {
            memcpy(msg_buffer, message, sizeof(msg_buffer));
            frame_ready = true;
        }
        rx_mask = 0;
    }
}

static volatile bool send_done = false;
static volatile esp_now_send_status_t last_status =
    ESP_NOW_SEND_FAIL;


static void espnow_send_cb(
    const esp_now_send_info_t *tx_info,
    esp_now_send_status_t status)
{
    last_status = status;
    send_done = true;
}

static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_ERROR_CHECK(
        esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE)
    );
}

#define UART_PORT UART_NUM_0
constexpr size_t tensor_arena_size = 300 * 1024;
uint8_t* tensor_arena = nullptr;


tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

 


extern "C" void app_main(void) {

    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    ESP_ERROR_CHECK(ret);

    wifi_init();
    led_init();
    uint8_t mac[6];
    ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_STA));
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));
    ESP_ERROR_CHECK(esp_now_register_send_cb(espnow_send_cb));

    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, receiver_mac_1, ESP_NOW_ETH_ALEN);
    peer.channel = ESPNOW_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    memcpy(peer.peer_addr, receiver_mac_2_1, ESP_NOW_ETH_ALEN);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    memcpy(peer.peer_addr, receiver_mac_2_2, ESP_NOW_ETH_ALEN);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    memcpy(peer.peer_addr, BROADCAST_MAC, ESP_NOW_ETH_ALEN);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    tensor_arena = (uint8_t*)heap_caps_malloc(
        tensor_arena_size,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    if (tensor_arena == nullptr) {
        //printf("ERROR: Failed to allocate tensor arena in PSRAM\n");
        //printf("Free PSRAM: %u bytes\n",
            // (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        return;
    }

    //printf("Tensor arena allocated in PSRAM: %u bytes\n",
       //(unsigned)tensor_arena_size);
    //Serial.begin(115200);
    uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_PORT, 4096, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);

    

    // Load model
    const tflite::Model* model = tflite::GetModel(parallel_model_partition_3_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION){
        //printf("Model version mismatch!\n");
        return;
    }

    // Resolver (can optimize later)
    tflite::MicroMutableOpResolver<14> resolver;

    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddQuantize();
    resolver.AddMaxPool2D();
    resolver.AddLogistic();
    resolver.AddRelu();

    // Create interpreter
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, tensor_arena_size
    );
    interpreter = &static_interpreter;

    // Allocate memory
    if (interpreter->AllocateTensors() != kTfLiteOk) {
       //printf("Model size: %d\n", serial_model_partition_3_tflite_len);
       //printf("AllocateTensors() failed\n");
       //printf("Arena size: %d\n", tensor_arena_size);
       //printf("Free heap: %ld\n", esp_get_free_heap_size());
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    //printf("Model loaded!\n");


         while(1) {
           int wait_2 = 0;
           if(frame_ready){
            //ESP_LOG_BUFFER_HEX(TAG, msg_buffer, sizeof(msg_buffer));
            //========================================================================================================
            
            
                //printf("Bytes Received -> %d\n", len);
                for (int i = 0; i < 25; i++) {
                    memcpy(input->data.int8 + i*64,      msg_buffer + i*32,       32);  // COM3 channels 0-31
                    memcpy(input->data.int8 + i*64 + 32, msg_buffer + 800 + i*32, 32);  // COM5 channels 32-63
                }
                
                if (interpreter->Invoke() != kTfLiteOk) {
                      //printf("Invoke failed!\n");
                    return;
                }
                uart_write_bytes(
                        UART_PORT,
                        (const char *)output->data.int8,
                        output->bytes
                );

                for(int j=0;j<10;j++){
                    if(output->data.int8[j]>max){
                        max = output->data.int8[j];
                        max_index = j;
                    }
                }

                
                esp_err_t err = esp_now_send(receiver_mac_1, (const uint8_t *)&max_index, 1);
                

                while (!send_done && wait_2 < 500) {
                    vTaskDelay(pdMS_TO_TICKS(10));
                    wait_2 += 10;
                }
                
                if (err != ESP_OK) {
                    ESP_LOGW(TAG, "broadcast 1 failed: %s", esp_err_to_name(err));
                }
                send_done = false;
                wait_2 = 0;

                err = esp_now_send(receiver_mac_2_1, (const uint8_t *)&max_index, 1);
                while (!send_done && wait_2 < 500) {
                    vTaskDelay(pdMS_TO_TICKS(10));
                    wait_2 += 10;
                }
                
                if (err != ESP_OK) {
                    ESP_LOGW(TAG, "broadcast 1 failed: %s", esp_err_to_name(err));
                }
                send_done = false;
                wait_2 = 0;

                err = esp_now_send(receiver_mac_2_2, (const uint8_t *)&max_index, 1);
                while (!send_done && wait_2 < 500) {
                    vTaskDelay(pdMS_TO_TICKS(10));
                    wait_2 += 10;
                }
                
                if (err != ESP_OK) {
                    ESP_LOGW(TAG, "broadcast 1 failed: %s", esp_err_to_name(err));
                }
                send_done = false;
                wait_2 = 0;

                show_result(max_index);
                vTaskDelay(pdMS_TO_TICKS(10));
                max_index = -1;
                max = -128;

                
                frame_ready = false;
                vTaskDelay(10/portTICK_PERIOD_MS);

            }else{
                vTaskDelay(1);
            }

        }   
}
